"""
Expectation Investing - valuation engine (US default, India optional).

Pure-Python valuation core (no Streamlit dependency) so it can be imported in
web apps, CLI scripts, notebooks, or unit tests.

Method: multi-stage free-cash-flow-to-equity (FCFE) DCF discounted at cost of
equity (CAPM), with:
  - optional margin mean-reversion during the transition phase,
  - optional balance-sheet excess net cash addition (max(cash - debt, 0)),
  - correlated Monte Carlo simulation over growth, discount rate, terminal
    growth, FCF margin, and exit multiple,
  - reverse DCF solver for the market-implied revenue growth rate, and
  - search-grounded qualitative brief via Gemini / OpenAI.

Markets: set config["market"] to "US" (default) or "IN". Each market has a preset
in MARKET_PRESETS.

Public API:
    evaluate_stock(ticker, config_in=None, market_data_fetcher=None, ai_fetcher=None)
        -> (result | None, status, plot_bytes | None)
"""
from __future__ import annotations

import io
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")  # headless backend, safe on servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# --------------------------------------------------------------------------- #
# Market presets. The front end uses these as slider defaults.
# --------------------------------------------------------------------------- #
MARKET_PRESETS = {
    "US": {
        "label": "United States",
        "currency_symbol": "$",
        "benchmark": "^GSPC",
        "benchmark_name": "S&P 500",
        "suffix": "",                        # US tickers need no exchange suffix
        "timezone": "America/New_York",
        "risk_free_rate": 0.05,              # US 10Y Treasury ~5.0%
        "equity_risk_premium": 0.045,        # ~4.5% ERP over the risk-free rate
        "market_return": 0.095,              # risk_free_rate + equity_risk_premium
        "terminal_growth_rate": 0.03,        # long-run nominal growth, below risk-free rate
        "default_discount_rate": 0.09,       # fallback cost of equity if beta unavailable
        "default_analyst_growth_rate": 0.07,
        "cite_example": "[Q3 2026 10-Q]",
        "research_note": (
            "Use SEC filings (10-K, 10-Q, 8-K), earnings calls and consensus estimates. "
            "Frame macro around the Fed, US inflation and tariffs, and legal risk around "
            "DOJ/FTC/SEC where relevant. Quote all figures in USD."
        ),
    },
    "IN": {
        "label": "India",
        "currency_symbol": "₹",
        "benchmark": "^NSEI",
        "benchmark_name": "Nifty 50",
        "suffix": ".NS",                     # appended when the ticker has no "."
        "timezone": "Asia/Kolkata",
        "risk_free_rate": 0.072,             # India 10Y G-Sec ~7.2%
        "equity_risk_premium": 0.048,        # ~4.8% ERP over India 10Y G-Sec
        "market_return": 0.12,               # risk_free_rate + equity_risk_premium
        "terminal_growth_rate": 0.05,
        "default_discount_rate": 0.11,
        "default_analyst_growth_rate": 0.08,
        "cite_example": "[Q2 FY27 results]",
        "research_note": (
            "Use BSE/NSE filings, results press releases and consensus estimates. "
            "Frame macro around RBI policy, Indian inflation and the INR, and legal risk around "
            "CCI/SEBI/RBI where relevant. Quote all figures in INR."
        ),
    },
}

# --------------------------------------------------------------------------- #
# Configuration. Callers may override any key.
# --------------------------------------------------------------------------- #
config = {
    "market": "US",
    # market-dependent defaults (taken from the US preset)
    "risk_free_rate": MARKET_PRESETS["US"]["risk_free_rate"],
    "equity_risk_premium": MARKET_PRESETS["US"]["equity_risk_premium"],
    "market_return": MARKET_PRESETS["US"]["market_return"],
    "terminal_growth_rate": MARKET_PRESETS["US"]["terminal_growth_rate"],
    "default_discount_rate": MARKET_PRESETS["US"]["default_discount_rate"],
    "default_analyst_growth_rate": MARKET_PRESETS["US"]["default_analyst_growth_rate"],
    # shared valuation parameters
    "high_growth_period": 8,              # years at base growth
    "transition_period": 5,               # years fading linearly to terminal growth
    "target_fcf_margin": None,            # optional float; fades FCF margin during transition if set
    "sensitivity_range": 0.04,            # std-dev of growth; other std-devs scale from this
    "num_monte_carlo_sims": 10000,
    "terminal_method": "exit_multiple",   # "exit_multiple" (P/FCF) or "perpetual_growth"
    "exit_multiple": 20,                  # terminal equity value / terminal-year FCF
    "confidence_level": 0.95,
    "growth_source": "user",              # "user" = default_analyst_growth_rate, "historical" = revenue CAGR
    "adjust_for_sbc": False,              # deduct stock-based compensation from FCF
    "include_excess_cash": True,          # add positive net cash max(cash - debt, 0) per share
    "min_spread": 0.02,                   # enforce discount_rate - terminal_growth >= 2%
    "random_seed": 42,                    # deterministic by default for reproducible runs & caching
    # AI brief settings
    "include_ai_analysis": True,
    "gemini_model": "gemini-2.5-flash",
    "openai_model": "gpt-4.1",            # any model that supports the Responses API
    "ai_provider_order": ["gemini", "openai"],  # tried in this order; missing keys are skipped
    "google_api_key": None,               # optional override; falls back to GOOGLE_API_KEY env var
    "openai_api_key": None,               # optional override; falls back to OPENAI_API_KEY env var
}
_DEFAULTS = dict(config)  # snapshot so callers' mutations of `config` never corrupt defaults

# Correlation matrix for Monte Carlo draws: [g0, r, tg, margin_mult, exit_mult]
# Captures operating leverage (g0 & margin), growth-multiple link (g0 & mult),
# rate-multiple compression (r & mult), and nominal inflation link (r & tg).
_MC_CORR = np.array(
    [
        [1.00,  0.00,  0.15,  0.30,  0.50],  # g0
        [0.00,  1.00,  0.25,  0.00, -0.35],  # r
        [0.15,  0.25,  1.00,  0.00,  0.15],  # tg
        [0.30,  0.00,  0.00,  1.00,  0.25],  # margin_mult
        [0.50, -0.35,  0.15,  0.25,  1.00],  # exit_mult
    ],
    dtype=float,
)


def _preset(cfg):
    return MARKET_PRESETS.get(cfg.get("market", "US"), MARKET_PRESETS["US"])


def _money(x, sym):
    for div, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(x) >= div:
            return f"{sym}{x / div:,.2f}{unit}"
    return f"{sym}{x:,.0f}"


# --------------------------------------------------------------------------- #
# Data fetching
# --------------------------------------------------------------------------- #
def normalize_ticker(raw, cfg):
    """US: uppercase, and share-class tickers use Yahoo's dash form (BRK.B -> BRK-B).
    India: append the .NS suffix when no exchange suffix is given."""
    t = (raw or "").strip().upper().replace(" ", "")
    market = cfg.get("market", "US")
    suffix = _preset(cfg)["suffix"]
    if t and suffix and "." not in t and not t.startswith("^"):
        t += suffix
    if market == "US" and re.fullmatch(r"[A-Z]{1,5}\.[ABC]", t):
        t = t.replace(".", "-")
    return t


def _ok(x):
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and np.isfinite(x)


def _pick(df, names, mode):
    """First matching row. mode='ttm' sums the latest 4 quarters (all 4 must be present);
    mode='annual' takes the latest fiscal year. Returns None if unavailable."""
    if df is None or getattr(df, "empty", True):
        return None
    df = df.sort_index(axis=1, ascending=False)  # newest column first
    for name in names:
        if name in df.index:
            row = df.loc[name]
            if mode == "ttm":
                row = row.iloc[:4]
                if len(row) == 4 and row.notna().all():
                    return float(row.sum())
            else:
                val = row.iloc[0]
                if pd.notna(val):
                    return float(val)
    return None


def _free_cash_flow(cf, mode):
    """Returns (fcf, capex_found). Yahoo reports capex as a negative number, so use -abs()."""
    fcf = _pick(cf, ["Free Cash Flow"], mode)
    if fcf is not None:
        return fcf, True
    ocf = _pick(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], mode)
    if ocf is None:
        return None, False
    capex = _pick(cf, ["Capital Expenditure"], mode)
    return ocf - abs(capex if capex is not None else 0.0), capex is not None


def _estimate_beta(ticker, info_beta, market):
    """Weekly 3y regression vs the market benchmark (S&P 500 for US, Nifty 50 for India);
    falls back to Yahoo's beta, then None."""
    p = MARKET_PRESETS[market]
    bench = p["benchmark"]
    domestic = ("." not in ticker) if market == "US" else ticker.endswith((".NS", ".BO"))
    if domestic:
        try:
            px = yf.download(
                [ticker, bench], period="3y", interval="1wk",
                progress=False, auto_adjust=True
            )["Close"].dropna()
            rets = px.pct_change().dropna()
            if len(rets) >= 60 and ticker in rets and bench in rets:
                cov = np.cov(rets[ticker], rets[bench])
                return float(np.clip(cov[0, 1] / cov[1, 1], 0.3, 2.5)), f"regression vs {p['benchmark_name']}"
        except Exception:
            pass
    if _ok(info_beta) and info_beta > 0:
        return float(np.clip(info_beta, 0.3, 2.5)), "Yahoo Finance"
    return None, "unavailable"


class _DataGap(Exception):
    """Required statements are missing; retrying will not help."""


def _fast_info(stock, *keys):
    """Value from yfinance's lighter fast_info endpoint, trying several key spellings."""
    try:
        fi = stock.fast_info
        for k in keys:
            try:
                v = fi[k]
            except Exception:
                v = getattr(fi, k, None)
            if _ok(v) and v > 0:
                return float(v)
    except Exception:
        pass
    return None


def _balance_sheet_item(stock, names):
    """Latest reported balance sheet value (quarterly preferred, then annual)."""
    try:
        for df in (stock.quarterly_balance_sheet, stock.balance_sheet):
            v = _pick(df, names, "annual")
            if _ok(v):
                return float(v)
    except Exception:
        pass
    return None


def _balance_sheet_shares(stock):
    """Latest reported share count from the balance sheet (last resort)."""
    v = _balance_sheet_item(stock, ["Ordinary Shares Number", "Share Issued"])
    return v if (_ok(v) and v > 0) else None


def fetch_market_data(ticker, market="US", max_retries=3):
    """One pass over yfinance; returns plain Python values. Raises on repeated failure."""
    last_err = None
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            try:
                info = stock.info or {}
            except Exception:
                info = {}  # Yahoo sometimes rejects the profile call; fall back to other sources

            hist = stock.history(period="5d")  # 5d so holidays/weekends don't give an empty frame
            if hist is not None and not hist.empty:
                price = float(hist["Close"].dropna().iloc[-1])
            else:
                price = (
                    info.get("currentPrice")
                    or info.get("regularMarketPrice")
                    or _fast_info(stock, "lastPrice", "last_price")
                )

            fin_q, cf_q = stock.quarterly_financials, stock.quarterly_cashflow
            fin_a, cf_a = stock.financials, stock.cashflow

            rev_names = ["Total Revenue", "Operating Revenue"]
            rev, (fcf, capex_found), basis = (
                _pick(fin_q, rev_names, "ttm"),
                _free_cash_flow(cf_q, "ttm"),
                "TTM",
            )
            if rev is None or fcf is None:  # use one consistent period for both
                rev, (fcf, capex_found), basis = (
                    _pick(fin_a, rev_names, "annual"),
                    _free_cash_flow(cf_a, "annual"),
                    "Latest fiscal year",
                )

            # Stock-based compensation, on the same period basis as FCF
            sbc = (
                _pick(cf_q, ["Stock Based Compensation"], "ttm")
                if basis == "TTM"
                else _pick(cf_a, ["Stock Based Compensation"], "annual")
            )

            # Balance-sheet cash and debt for excess net cash calculation
            cash = info.get("totalCash")
            if not _ok(cash):
                cash = _balance_sheet_item(
                    stock,
                    [
                        "Cash Cash Equivalents And Short Term Investments",
                        "Cash And Cash Equivalents",
                    ],
                )
            total_debt = info.get("totalDebt")
            if not _ok(total_debt):
                total_debt = _balance_sheet_item(stock, ["Total Debt"])

            rev_hist = []
            if fin_a is not None and not fin_a.empty:
                for name in rev_names:
                    if name in fin_a.index:
                        s = fin_a.sort_index(axis=1, ascending=False).loc[name].dropna()
                        rev_hist = [float(v) for v in s.values]
                        break

            # Share count. Preferred: market cap / price, which covers ALL share classes (GOOGL, BRK-B).
            market_cap = info.get("marketCap") or _fast_info(stock, "marketCap", "market_cap")
            shares_info = (
                info.get("sharesOutstanding")
                or info.get("impliedSharesOutstanding")
                or _fast_info(stock, "shares")
            )
            implied = market_cap / price if _ok(market_cap) and _ok(price) and price > 0 else None
            shares, shares_source = (implied, "market cap / price") if implied else (None, None)
            if not shares and _ok(shares_info) and shares_info > 0:
                shares, shares_source = shares_info, "Yahoo shares outstanding"
            if not shares:
                bs_shares = _balance_sheet_shares(stock)
                if bs_shares:
                    shares, shares_source = bs_shares, "balance sheet"
            if _ok(shares) and not _ok(market_cap) and _ok(price):
                market_cap = shares * price
            share_mismatch = bool(
                implied and _ok(shares_info) and shares_info > 0 and abs(implied / shares_info - 1) > 0.05
            )

            if not _ok(price) or not _ok(shares) or shares <= 0:
                raise RuntimeError(
                    "Yahoo Finance returned no "
                    + ("price" if not _ok(price) else "share count")
                    + " for "
                    + ticker
                    + ". Check the ticker, or try again in a minute (Yahoo rate-limits shared servers)."
                )
            if not _ok(rev) or not _ok(fcf):
                raise _DataGap("revenue or cash-flow statements are unavailable for " + ticker)

            beta, beta_source = _estimate_beta(ticker, info.get("beta"), market)

            return {
                "price": float(price),
                "revenue": float(rev),
                "fcf": float(fcf),
                "capex_found": capex_found,
                "basis": basis,
                "sbc": float(sbc) if _ok(sbc) else None,
                "cash": float(cash) if _ok(cash) else None,
                "total_debt": float(total_debt) if _ok(total_debt) else None,
                "rev_history": rev_hist,
                "shares": float(shares),
                "share_mismatch": share_mismatch,
                "shares_source": shares_source,
                "market_cap": float(market_cap) if _ok(market_cap) else None,
                "beta": beta,
                "beta_source": beta_source,
                "name": info.get("longName") or info.get("shortName") or ticker,
                "sector": info.get("sector") or "",
                "currency": info.get("currency"),
                "fin_currency": info.get("financialCurrency"),
            }
        except _DataGap:
            raise  # missing statements will not appear on retry
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 1s, 2s backoff
    raise RuntimeError(
        str(last_err) if isinstance(last_err, RuntimeError) else f"{type(last_err).__name__}: {last_err}"
    )


# --------------------------------------------------------------------------- #
# Valuation maths
# --------------------------------------------------------------------------- #
def resolve_erp(cfg):
    """Returns equity risk premium. Uses explicit `equity_risk_premium` when set,
    otherwise derives `market_return - risk_free_rate`."""
    if cfg.get("equity_risk_premium") is not None:
        return float(cfg["equity_risk_premium"])
    return float(cfg["market_return"]) - float(cfg["risk_free_rate"])


def cost_of_equity(beta, cfg):
    if beta is None:
        return float(cfg["default_discount_rate"])
    erp = resolve_erp(cfg)
    ke = float(cfg["risk_free_rate"]) + beta * erp
    return float(np.clip(ke, 0.06, 0.25))


def revenue_cagr(history):
    """history: annual revenues, newest first. CAGR over up to 3 intervals, clipped."""
    vals = [v for v in history if v and v > 0]
    if len(vals) < 2:
        return None
    n = min(len(vals), 4) - 1
    return float(np.clip((vals[0] / vals[n]) ** (1 / n) - 1, -0.10, 0.30))


def dcf_per_share(
    revenue,
    margin,
    g0,
    r,
    tg,
    mult,
    shares,
    cfg,
    target_margin=None,
    excess_cash_per_share=0.0,
):
    """Vectorised multi-stage FCFE DCF.
    margin, g0, r, tg, mult are arrays of shape (n,).
    Growth = g0 for `high_growth_period` years, then fades linearly to tg over `transition_period`.
    If `target_margin` is provided (scalar or shape (n,)), FCF margin also fades linearly from
    `margin` to `target_margin` over `transition_period`.
    """
    H = int(cfg["high_growth_period"])
    T = max(int(cfg["transition_period"]), 1)
    N = H + T
    years = np.arange(1, N + 1)

    fade = np.clip(years - H, 0, None) / T  # 0 in high-growth, ramps to 1
    growth = g0[:, None] + (tg - g0)[:, None] * fade[None, :]
    rev = revenue * np.cumprod(1 + growth, axis=1)

    if target_margin is not None:
        tm = np.broadcast_to(np.asarray(target_margin, dtype=float), margin.shape)
        margins = margin[:, None] + (tm - margin)[:, None] * fade[None, :]
    else:
        margins = margin[:, None]

    fcf = rev * margins

    pv = (fcf / (1 + r[:, None]) ** years[None, :]).sum(axis=1)
    if cfg["terminal_method"] == "perpetual_growth":
        tv = fcf[:, -1] * (1 + tg) / (r - tg)  # spread is enforced > 0 upstream
    else:  # exit_multiple: P/FCF applied to terminal-year FCF
        tv = fcf[:, -1] * mult
    return (pv + tv / (1 + r) ** N) / shares + float(excess_cash_per_share)


def solve_implied_growth(
    stock_price,
    revenue,
    fcf_margin,
    r,
    tg,
    mult,
    shares,
    cfg,
    target_margin=None,
    excess_cash_per_share=0.0,
    lo=-0.50,
    hi=1.50,
    iters=60,
):
    """Reverse DCF: solves for the high-growth-period revenue CAGR `g0` that equates
    the deterministic DCF value per share to `stock_price`. Returns None if no root
    exists within [lo, hi] (e.g., negative FCF margin or extreme valuation)."""
    if stock_price <= 0 or revenue <= 0 or shares <= 0:
        return None
    effective_terminal_margin = target_margin if target_margin is not None else fcf_margin
    if fcf_margin <= 0 and effective_terminal_margin <= 0:
        return None

    tg_eff = min(float(tg), float(r) - float(cfg["min_spread"]))
    one = lambda x: np.array([float(x)])
    tm_arr = one(target_margin) if target_margin is not None else None

    def val_at(g):
        return float(
            dcf_per_share(
                revenue,
                one(fcf_margin),
                one(g),
                one(r),
                one(tg_eff),
                one(mult),
                shares,
                cfg,
                target_margin=tm_arr,
                excess_cash_per_share=excess_cash_per_share,
            )[0]
        )

    v_lo, v_hi = val_at(lo), val_at(hi)
    if not (np.isfinite(v_lo) and np.isfinite(v_hi)):
        return None
    if not (v_lo <= stock_price <= v_hi):
        return None

    a, b = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if val_at(mid) < stock_price:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def monte_carlo_simulation(
    revenue,
    fcf_margin,
    base_growth,
    discount_rate,
    terminal_growth_rate,
    shares,
    cfg,
    excess_cash_per_share=0.0,
):
    """Correlated Monte Carlo simulation. Returns ALL simulated per-share values
    (no filtering, so skew isn't hidden)."""
    seed = cfg.get("random_seed")
    rng = np.random.default_rng(seed)
    n = int(cfg["num_monte_carlo_sims"])
    s = float(cfg["sensitivity_range"])
    scale = s / 0.04  # at default 0.04: growth sd 4pt, discount 1pt, terminal 0.5pt, margin/mult 15%

    stds = np.array(
        [
            s,                                        # g0
            0.01 * scale,                             # r
            0.005 * scale,                            # tg
            0.15 * scale,                             # margin multiplier around 1.0
            0.15 * scale * float(cfg["exit_multiple"]),  # exit multiple
        ],
        dtype=float,
    )
    cov = np.outer(stds, stds) * _MC_CORR
    means = np.array(
        [
            float(base_growth),
            float(discount_rate),
            float(terminal_growth_rate),
            1.0,
            float(cfg["exit_multiple"]),
        ],
        dtype=float,
    )

    draws = rng.multivariate_normal(means, cov, size=n)
    g0 = np.clip(draws[:, 0], -0.20, 0.40)
    r = np.clip(draws[:, 1], 0.06, 0.30)
    tg = np.clip(draws[:, 2], 0.0, 0.08)
    tg = np.minimum(tg, r - float(cfg["min_spread"]))  # guarantees r - tg >= min_spread
    margin_factor = np.clip(draws[:, 3], 0.3, 1.7)
    margin = fcf_margin * margin_factor
    mult = np.clip(draws[:, 4], 3.0, 80.0)

    target_m = cfg.get("target_fcf_margin")
    target_margin_arr = (float(target_m) * margin_factor) if target_m is not None else None

    return dcf_per_share(
        revenue,
        margin,
        g0,
        r,
        tg,
        mult,
        shares,
        cfg,
        target_margin=target_margin_arr,
        excess_cash_per_share=excess_cash_per_share,
    )


def compare_prices(stock_price, implied_price):
    if implied_price <= 0:
        return "Not Meaningful"
    if stock_price < implied_price * 0.9:
        return "Undervalued"
    if stock_price > implied_price * 1.1:
        return "Overvalued"
    return "Fairly Priced"


# --------------------------------------------------------------------------- #
# In-memory plot (no temporary files on disk)
# --------------------------------------------------------------------------- #
def make_plot_bytes(prices, stock_price, median_price, lo, hi, ticker, conf, sym):
    """Renders the Monte Carlo histogram to in-memory PNG bytes."""
    p1, p99 = np.percentile(prices, [1, 99])
    shown = prices[(prices >= p1) & (prices <= p99)]  # trim extreme tails for readability
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(shown, bins=50, alpha=0.82, color="#1f77b4", edgecolor="#0f172a")
    ax.axvline(stock_price, color="#ef4444", linestyle="dashed", linewidth=2,
               label=f"Market price ({sym}{stock_price:,.2f})")
    ax.axvline(median_price, color="#22c55e", linestyle="dashed", linewidth=2,
               label=f"Median value ({sym}{median_price:,.2f})")
    ax.axvline(lo, color="#94a3b8", linestyle="dotted", linewidth=1.5,
               label=f"{conf:.0%} range ({sym}{lo:,.0f} - {sym}{hi:,.0f})")
    ax.axvline(hi, color="#94a3b8", linestyle="dotted", linewidth=1.5)
    ax.set_title(f"Monte Carlo Valuation for {ticker} ({len(prices):,} simulations)")
    ax.set_xlabel(f"Intrinsic value per share ({sym})")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Qualitative brief (search-grounded, aware of the DCF result)
# --------------------------------------------------------------------------- #
def _grounding_sources(resp, limit=5):
    out, seen = [], set()
    try:
        for ch in (resp.candidates[0].grounding_metadata.grounding_chunks or []):
            web = getattr(ch, "web", None)
            if web and web.uri and web.uri not in seen:
                seen.add(web.uri)
                out.append(f"[{web.title or 'source'}]({web.uri})")
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out


def _openai_sources(resp, limit=5):
    """URL citations from the Responses API web_search tool."""
    out, seen = [], set()
    try:
        for item in (resp.output or []):
            for part in (getattr(item, "content", None) or []):
                for ann in (getattr(part, "annotations", None) or []):
                    url = getattr(ann, "url", None)
                    if getattr(ann, "type", "") == "url_citation" and url and url not in seen:
                        seen.add(url)
                        out.append(f"[{getattr(ann, 'title', None) or 'source'}]({url})")
                    if len(out) >= limit:
                        return out
    except Exception:
        pass
    return out


def _build_prompt(ticker, company, context, today, market):
    mk = MARKET_PRESETS[market]
    return f"""You are a senior equity research analyst. Produce a decision-oriented investment brief on {company} ({ticker}) as of {today}. Use current data from search (latest results, filings, news). If a figure is unavailable or uncertain, say so rather than estimating. {mk['research_note']}

Our quantitative model (FCFE DCF with Monte Carlo) reports: {context}
Treat this as one input. In the Verdict, state whether you agree or disagree with it and why.

HARD LIMIT: 500 words maximum. No preamble, no disclaimers, no restating the question.

Use exactly these bold markdown headings, in this order, without printing the word budgets:
**1. Snapshot** (40 words): one-line business description, market cap, price, forward P/E (or EV/Sales if unprofitable), one-sentence investment thesis.
**2. Technology & Innovation** (80): durable moats (IP, scale, switching costs, network effects), R&D intensity vs peers, the 1-2 growth vectors that matter most to earnings over 3-5 years.
**3. Geopolitics & Supply Chain** (70): revenue/manufacturing exposure by region, tariff or export-control sensitivity, single-source dependencies. Quantify exposure (% of revenue/COGS) where possible.
**4. Macro Sensitivity** (70): impact of rates, inflation, FX and the cycle on margins, demand and debt servicing. State sensitivity as high/medium/low and why.
**5. Legal & Regulatory** (70): active or probable antitrust, IP, privacy or compliance matters, each with potential financial impact and timeline.
**6. Management & Governance** (70): capital-allocation record, guidance accuracy, insider ownership and recent insider activity, board independence, dual-class or related-party red flags.
**7. Verdict** (100): Rating Buy/Hold/Avoid with confidence (Low/Med/High); bull/base/bear case, one line each with approximate price target and probability; top 3 catalysts (with dates if known); top 3 risks that would invalidate the thesis; what to monitor next quarter.

Style: direct, quantified, specific to {company}. Prefer numbers over adjectives. Use bullets. Put the single most important insight in bold. Cite data sources and dates inline in brackets, e.g. {mk['cite_example']}."""


def _gemini_brief(prompt, model, api_key):
    from google import genai
    from google.genai import types

    # Search grounding is exposed on the v1beta API.
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.3,
        ),
    )
    text = (resp.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    sources = _grounding_sources(resp)
    if sources:
        text += "\n\n**Sources:** " + " · ".join(sources)
    return text


def _openai_brief(prompt, model, api_key):
    """OpenAI Responses API with web search. Retries without web_search if unsupported."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=90)
    searched = True
    try:
        resp = client.responses.create(model=model, input=prompt, tools=[{"type": "web_search"}])
    except Exception as first:
        msg = str(first).lower()
        if "web_search" not in msg and "tool" not in msg:
            raise
        searched = False
        resp = client.responses.create(model=model, input=prompt)

    text = (getattr(resp, "output_text", "") or "").strip()
    if not text:
        raise RuntimeError("OpenAI returned an empty response")
    if searched:
        sources = _openai_sources(resp)
        if sources:
            text += "\n\n**Sources:** " + " · ".join(sources)
    else:
        text += (
            "\n\n*Note: generated without live web search, so recent figures may be outdated. "
            "Verify against filings.*"
        )
    return text


_QUOTA_MARKERS = ("429", "resource_exhausted", "quota", "rate limit", "rate_limit", "too many requests")
_COOLDOWN_SECONDS = 15 * 60
_provider_cooldown = {}  # provider id -> epoch timestamp until which it is skipped


def _is_quota_error(exc):
    text = f"{type(exc).__name__} {exc}".lower()
    return any(m in text for m in _QUOTA_MARKERS)


def fetch_genai_stock_analysis(
    ticker,
    company_name=None,
    dcf_context="",
    model=None,
    market="US",
    openai_model=None,
    order=None,
    api_keys=None,
):
    """Tries each AI provider in `order` (default Gemini, then OpenAI) until one works.
    `api_keys` is an optional dict like {"GOOGLE_API_KEY": "...", "OPENAI_API_KEY": "..."};
    missing entries fall back to environment variables.
    Returns (text | None, error | None, provider | None, note | None)."""
    today = datetime.now(ZoneInfo(MARKET_PRESETS[market]["timezone"])).strftime("%d %b %Y")
    prompt = _build_prompt(ticker, company_name or ticker, dcf_context, today, market)
    keys = api_keys or {}

    providers = {
        "gemini": (
            "Gemini",
            "GOOGLE_API_KEY",
            lambda key: _gemini_brief(prompt, model or _DEFAULTS["gemini_model"], key),
        ),
        "openai": (
            "OpenAI",
            "OPENAI_API_KEY",
            lambda key: _openai_brief(prompt, openai_model or _DEFAULTS["openai_model"], key),
        ),
    }
    errors, reasons = [], []
    for pid in (order or _DEFAULTS["ai_provider_order"]):
        if pid not in providers:
            continue
        name, secret, run = providers[pid]
        key = keys.get(secret) or os.environ.get(secret)
        if not key:
            errors.append(f"{name}: {secret} not set")
            continue
        until = _provider_cooldown.get(pid, 0)
        if time.time() < until:
            reasons.append(f"{name} limit reached")
            errors.append(
                f"{name}: quota limit reached, skipped until "
                f"{datetime.fromtimestamp(until).strftime('%H:%M')}"
            )
            continue
        try:
            text = run(key)
            note = f"{reasons[0]}, so {name} was used instead." if reasons else None
            return text, None, name, note
        except Exception as e:
            if _is_quota_error(e):
                _provider_cooldown[pid] = time.time() + _COOLDOWN_SECONDS
                reasons.append(f"{name} limit reached")
                errors.append(f"{name} limit reached: {type(e).__name__}: {str(e)[:200]}")
            else:
                reasons.append(f"{name} unavailable")
                errors.append(f"{name} failed: {type(e).__name__}: {str(e)[:300]}")
    return None, " | ".join(errors) or "No AI provider configured", None, None


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate_stock(ticker, config_in=None, market_data_fetcher=None, ai_fetcher=None):
    """Runs the full valuation pipeline.

    Optional hooks `market_data_fetcher(ticker, market)` and `ai_fetcher(...)` let
    front ends (e.g., Streamlit) plug in caching without coupling this module to a UI.
    Returns (result_dict | None, status_str, plot_png_bytes | None).
    """
    cfg = {**_DEFAULTS, **(config_in or {})}
    if cfg["terminal_method"] not in ("perpetual_growth", "exit_multiple"):
        return None, "Invalid terminal method", None
    market = cfg.get("market", "US")
    if market not in MARKET_PRESETS:
        return None, f"Unknown market: {market}", None
    sym = MARKET_PRESETS[market]["currency_symbol"]

    erp = resolve_erp(cfg)
    if erp <= 0:
        return None, "Equity risk premium must be positive (market return must exceed risk-free rate).", None

    ticker = normalize_ticker(ticker, cfg)
    if not ticker:
        return None, "Please enter a stock ticker", None

    fetcher = market_data_fetcher or fetch_market_data
    try:
        d = fetcher(ticker, market)
    except Exception as e:
        return None, f"Failed to fetch stock data: {e}", None

    missing = [
        n
        for n, v in [
            ("price", d.get("price")),
            ("revenue", d.get("revenue")),
            ("free cash flow", d.get("fcf")),
            ("share count", d.get("shares")),
        ]
        if not _ok(v)
    ]
    if missing:
        return None, "Failed to fetch stock data: missing " + ", ".join(missing), None
    if d["revenue"] <= 0:
        return None, "Revenue is zero or negative", None
    if d["shares"] <= 0:
        return None, "Share count is invalid", None

    price, revenue, shares = d["price"], d["revenue"], d["shares"]
    fcf_reported, sbc = d["fcf"], d.get("sbc")
    cash, total_debt = d.get("cash"), d.get("total_debt")

    warnings = []
    # ---- FCF, optionally after stock-based compensation --------------------
    fcf, sbc_adjusted = fcf_reported, False
    if cfg.get("adjust_for_sbc"):
        if _ok(sbc) and sbc > 0:
            fcf, sbc_adjusted = fcf_reported - sbc, True
            warnings.append(
                f"FCF is shown after deducting stock-based compensation of {_money(sbc, sym)} "
                f"(reported FCF: {_money(fcf_reported, sym)})."
            )
        else:
            warnings.append(
                "SBC adjustment is enabled, but Yahoo Finance reported no stock-based compensation "
                "for this period; using unadjusted FCF."
            )
    elif _ok(sbc) and fcf_reported > 0 and sbc / fcf_reported > 0.15:
        warnings.append(
            f"Stock-based compensation is {sbc / fcf_reported:.0%} of reported FCF, so FCF may "
            "overstate owner earnings. Consider enabling the SBC adjustment."
        )
    fcf_margin = fcf / revenue

    # ---- Balance-sheet excess net cash (non-operating cash above debt) -----
    net_cash = (cash - total_debt) if (_ok(cash) and _ok(total_debt)) else None
    excess_cash = max(net_cash, 0.0) if (cfg.get("include_excess_cash") and _ok(net_cash)) else 0.0
    excess_cash_per_share = excess_cash / shares

    # ---- Assumptions -------------------------------------------------------
    ke = cost_of_equity(d["beta"], cfg)
    hist_cagr = revenue_cagr(d["rev_history"])
    if cfg["growth_source"] == "historical" and hist_cagr is not None:
        base_growth = hist_cagr
    else:
        base_growth = float(cfg["default_analyst_growth_rate"])

    target_margin = cfg.get("target_fcf_margin")
    if target_margin is not None:
        target_margin = float(target_margin)

    # ---- Data-quality warnings ---------------------------------------------
    if market == "US" and ticker.endswith((".NS", ".BO")):
        warnings.append(
            "This looks like an Indian listing but the market is set to United States "
            "(US risk-free rate and S&P 500 beta). Switch the market to India."
        )
    if market == "IN" and "." in ticker and not ticker.endswith((".NS", ".BO")):
        warnings.append("This does not look like an NSE/BSE ticker but the market is set to India.")
    if d["basis"] != "TTM":
        warnings.append("Four quarters of data were not available; used the latest fiscal year for revenue and FCF.")
    if not d["capex_found"]:
        warnings.append("Capital expenditure not found; FCF may be overstated.")
    if fcf_margin <= 0:
        warnings.append("Free cash flow is negative; a cash-flow DCF is not meaningful for this company.")
    if d["sector"] in ("Financial Services", "Real Estate"):
        warnings.append(
            f"Sector is {d['sector']}: FCF-based DCF is unreliable for banks, insurers, brokers "
            "and REITs. Use P/B-ROE, residual income or FFO instead."
        )
    if d["currency"] and d["fin_currency"] and d["currency"] != d["fin_currency"]:
        warnings.append(
            f"Price currency ({d['currency']}) differs from financial statement currency "
            f"({d['fin_currency']}), which is common for ADRs. Per-share values are unreliable."
        )
    if d.get("shares_source") not in (None, "market cap / price"):
        warnings.append(
            f"Share count taken from {d['shares_source']} because Yahoo returned no market cap. "
            "Per-share values may be slightly off for dual-class companies."
        )
    if d.get("share_mismatch"):
        warnings.append(
            "Yahoo's share count differs from market cap / price by more than 5% (often dual-class "
            "shares). Using market cap / price."
        )
    if d["beta"] is None:
        warnings.append("Beta unavailable; using the default discount rate.")
    if hist_cagr is not None and abs(hist_cagr - base_growth) > 0.05:
        warnings.append(
            f"Growth assumption ({base_growth:.1%}) differs from historical revenue CAGR "
            f"({hist_cagr:.1%}) by more than 5 points."
        )

    # ---- Simulation --------------------------------------------------------
    paths = monte_carlo_simulation(
        revenue,
        fcf_margin,
        base_growth,
        ke,
        cfg["terminal_growth_rate"],
        shares,
        cfg,
        excess_cash_per_share=excess_cash_per_share,
    )
    paths = paths[np.isfinite(paths)]
    if paths.size == 0:
        return None, "No valid simulations", None

    # Deterministic base case (all inputs at their means)
    one = lambda x: np.array([float(x)])
    tg_base = min(float(cfg["terminal_growth_rate"]), ke - float(cfg["min_spread"]))
    base_case = float(
        dcf_per_share(
            revenue,
            one(fcf_margin),
            one(base_growth),
            one(ke),
            one(tg_base),
            one(cfg["exit_multiple"]),
            shares,
            cfg,
            target_margin=one(target_margin) if target_margin is not None else None,
            excess_cash_per_share=excess_cash_per_share,
        )[0]
    )

    # Reverse DCF: market-implied revenue growth rate
    implied_growth = solve_implied_growth(
        price,
        revenue,
        fcf_margin,
        ke,
        cfg["terminal_growth_rate"],
        cfg["exit_multiple"],
        shares,
        cfg,
        target_margin=target_margin,
        excess_cash_per_share=excess_cash_per_share,
    )

    conf = float(cfg["confidence_level"])
    mean_price = float(np.mean(paths))
    median_price = float(np.median(paths))
    lo = float(np.percentile(paths, (1 - conf) / 2 * 100))
    hi = float(np.percentile(paths, (1 + conf) / 2 * 100))
    frac_nonpos = float(np.mean(paths <= 0))
    if frac_nonpos > 0.2 and fcf_margin > 0:
        warnings.append(f"{frac_nonpos:.0%} of simulations produced a non-positive value; results are unstable.")

    status_label = compare_prices(price, median_price)
    plot_bytes = make_plot_bytes(paths, price, median_price, lo, hi, ticker, conf, sym)

    # ---- AI brief (rounded context avoids busting caches on noisy decimals) ----
    genai_text, genai_error, genai_provider, genai_note = None, None, None, None
    if cfg.get("include_ai_analysis", True):
        implied_str = f"; market-implied growth {implied_growth:.1%}" if implied_growth is not None else ""
        context = (
            f"price {sym}{price:,.0f}; median intrinsic value {sym}{median_price:,.0f} "
            f"({conf:.0%} range {sym}{lo:,.0f}-{sym}{hi:,.0f}); {status_label}; "
            f"probability value > price {np.mean(paths > price):.0%}; cost of equity {ke:.1%}; "
            f"base growth {base_growth:.1%}{implied_str}; FCF margin {fcf_margin:.1%}"
            + (f" fading to {target_margin:.1%}" if target_margin is not None else "")
            + ("; FCF is after stock-based compensation" if sbc_adjusted else "")
            + (f"; includes {sym}{excess_cash_per_share:,.2f}/sh excess net cash" if excess_cash_per_share > 0 else "")
        )
        api_keys = {
            "GOOGLE_API_KEY": cfg.get("google_api_key"),
            "OPENAI_API_KEY": cfg.get("openai_api_key"),
        }
        run_ai = ai_fetcher or fetch_genai_stock_analysis
        genai_text, genai_error, genai_provider, genai_note = run_ai(
            ticker,
            d["name"],
            context,
            cfg["gemini_model"],
            market,
            openai_model=cfg["openai_model"],
            order=cfg["ai_provider_order"],
            api_keys=api_keys,
        )

    output = {
        # core valuation outputs
        "stock_price": price,
        "mean_simulated_price": mean_price,
        "median_simulated_price": median_price,
        "base_case_price": base_case,
        "valuation_status": status_label,
        "revenue": revenue,
        "free_cash_flow": fcf,
        "fcf_margin": fcf_margin,
        "target_fcf_margin": target_margin,
        "genai_analysis": genai_text,
        # company & market metadata
        "ticker": ticker,
        "market": market,
        "currency_symbol": sym,
        "company_name": d["name"],
        "sector": d["sector"],
        # expectations & risk metrics
        "implied_growth_rate": implied_growth,
        "growth_gap": (base_growth - implied_growth) if implied_growth is not None else None,
        "prob_undervalued": float(np.mean(paths > price)),
        "margin_of_safety": (median_price - price) / median_price if median_price > 0 else None,
        "ci_lower": lo,
        "ci_upper": hi,
        "confidence_level": conf,
        "discount_rate": ke,
        "equity_risk_premium": erp,
        "beta": d["beta"],
        "beta_source": d["beta_source"],
        "growth_used": base_growth,
        "hist_revenue_cagr": hist_cagr,
        "data_basis": d["basis"],
        "fcf_reported": fcf_reported,
        "sbc": sbc,
        "sbc_adjusted": sbc_adjusted,
        "cash": cash,
        "total_debt": total_debt,
        "net_cash": net_cash,
        "excess_cash_per_share": excess_cash_per_share,
        "fraction_nonpositive": frac_nonpos,
        "simulated_prices": paths,
        "warnings": warnings,
        "genai_error": genai_error,
        "genai_provider": genai_provider,
        "genai_note": genai_note,
    }
    return output, "Success", plot_bytes


__all__ = [
    "evaluate_stock",
    "fetch_market_data",
    "fetch_genai_stock_analysis",
    "dcf_per_share",
    "solve_implied_growth",
    "monte_carlo_simulation",
    "make_plot_bytes",
    "config",
    "MARKET_PRESETS",
]
