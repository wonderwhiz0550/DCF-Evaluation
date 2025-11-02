from flask import Flask, request, jsonify
from flask_cors import CORS
import yfinance as yf
import requests
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Helper Functions
def validate_data(data, key, default=None):
    if data is not None and key in data and data[key] is not None:
        return data[key]
    return default if default is not None else np.nan

def fetch_stock_data(ticker, max_retries=3):
    stock = yf.Ticker(ticker)
    retries = 0
    while retries < max_retries:
        try:
            stock_price_data = stock.history(period="1d")
            stock_price = validate_data(stock_price_data, "Close").iloc[-1] if not stock_price_data.empty else np.nan
            income_statement = stock.financials
            cashflow = stock.cashflow
            revenue = income_statement.loc['Total Revenue'].iloc[0]
            operating_cash_flow = cashflow.loc['Operating Cash Flow'].iloc[0]
            capital_expenditure = cashflow.loc['Capital Expenditure'].iloc[0] if 'Capital Expenditure' in cashflow.index else 0
            free_cash_flow = operating_cash_flow - capital_expenditure
            shares_outstanding = stock.info.get("sharesOutstanding", 1)
            debt = validate_data(stock.info, "totalDebt", 0)
            market_cap = validate_data(stock.info, "marketCap", np.nan)
            return stock_price, revenue, free_cash_flow, shares_outstanding, debt, market_cap
        except Exception as e:
            retries += 1
            if retries >= max_retries:
                print(f"Error fetching stock data: {e}")
    return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

def fetch_analyst_growth_rate(ticker, default_rate):
    try:
        url = f"https://www.alphavantage.co/query?function=EARNINGS&symbol={ticker}&apikey=demo"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        annual_earnings = data.get("annualEarnings", [])
        if len(annual_earnings) >= 2:
            latest_eps = float(annual_earnings[0]["reportedEPS"])
            previous_eps = float(annual_earnings[1]["reportedEPS"])
            growth_rate = (latest_eps - previous_eps) / previous_eps
            return growth_rate
    except Exception:
        pass
    return default_rate

def calculate_discount_rate(ticker, debt, market_cap, config):
    stock = yf.Ticker(ticker)
    try:
        beta = validate_data(stock.info, "beta", 1)
        cost_of_equity = config["risk_free_rate"] + beta * (config["market_return"] - config["risk_free_rate"])
        cost_of_debt = config["risk_free_rate"]
        if not np.isnan(debt) and not np.isnan(market_cap) and (debt + market_cap) > 0:
            wacc = (cost_of_equity * market_cap + cost_of_debt * debt) / (debt + market_cap)
        else:
            wacc = cost_of_equity
        return wacc
    except Exception:
        return config["default_discount_rate"]

def multi_stage_dcf(revenue, growth_rates, fcf_margin, discount_rate, terminal_growth_rate, shares_outstanding, config):
    high_growth_period = config["high_growth_period"]
    transition_period = config["transition_period"]
    high_growth_rate, transition_growth_rate = growth_rates

    revenues = [revenue * (1 + high_growth_rate)**t for t in range(1, high_growth_period + 1)]
    revenues += [revenues[-1] * (1 + transition_growth_rate)**t for t in range(1, transition_period + 1)]

    if config["terminal_method"] == "perpetual_growth":
        terminal_revenue = revenues[-1] * (1 + terminal_growth_rate)
        terminal_fcf = terminal_revenue * fcf_margin
        terminal_value = terminal_fcf / (discount_rate - terminal_growth_rate)
    elif config["terminal_method"] == "exit_multiple":
        terminal_ebitda = revenues[-1] * fcf_margin
        terminal_value = terminal_ebitda * config["exit_multiple"]
    else:
        raise ValueError("Invalid terminal method.")

    fcfs = [rev * fcf_margin for rev in revenues]
    npv = sum(fcf / (1 + discount_rate)**t for t, fcf in enumerate(fcfs, start=1))
    npv += terminal_value / (1 + discount_rate)**(high_growth_period + transition_period)
    return npv / shares_outstanding

def monte_carlo_simulation(stock_price, revenue, fcf_margin, discount_rate, terminal_growth_rate, shares_outstanding, config):
    simulated_prices = []
    for _ in range(config["num_monte_carlo_sims"]):
        growth_rate = np.clip(np.random.normal(0.05, config["sensitivity_range"]), -0.2, 0.5)
        discount_rate_sim = np.clip(np.random.normal(discount_rate, config["sensitivity_range"] * discount_rate), 0.01, 0.2)
        terminal_growth_rate_sim = np.clip(np.random.normal(terminal_growth_rate, config["sensitivity_range"] * terminal_growth_rate), 0.01, 0.06)

        try:
            price = multi_stage_dcf(
                revenue, [growth_rate, growth_rate * 0.5], fcf_margin, discount_rate_sim,
                terminal_growth_rate_sim, shares_outstanding, config
            )
            if price > 0:
                simulated_prices.append(price)
        except ValueError:
            continue
    return simulated_prices

def compare_prices(stock_price, implied_price):
    if stock_price < implied_price * 0.9:
        return "Undervalued"
    elif stock_price > implied_price * 1.1:
        return "Overvalued"
    return "Fairly Priced"

def evaluate_stock(ticker, config):
    stock_price, revenue, free_cash_flow, shares_outstanding, debt, market_cap = fetch_stock_data(ticker)
    if any(np.isnan(x) for x in [stock_price, revenue, free_cash_flow, shares_outstanding]):
        return None, "Failed to fetch stock data", None

    if revenue == 0:
        return None, "Revenue is zero", None

    fcf_margin = free_cash_flow / revenue
    discount_rate = calculate_discount_rate(ticker, debt, market_cap, config)
    terminal_growth_rate = config["terminal_growth_rate"]

    simulated_prices = monte_carlo_simulation(
        stock_price, revenue, fcf_margin, discount_rate, terminal_growth_rate, shares_outstanding, config
    )

    if not simulated_prices:
        return None, "No valid simulations", None

    mean_price = np.mean(simulated_prices)
    valuation_status = compare_prices(stock_price, mean_price)

    # Create plot
    plt.figure(figsize=(8, 5))
    plt.hist(simulated_prices, bins=50, alpha=0.75, color='white', edgecolor='black')
    plt.axvline(stock_price, color='red', linestyle='dashed', label="Stock Price")
    plt.axvline(mean_price, color='green', linestyle='dashed', label="Mean Simulated Price")
    lower_bound = np.percentile(simulated_prices, (1 - config.get("confidence_level", 0.95)) / 2 * 100)
    upper_bound = np.percentile(simulated_prices, (1 + config.get("confidence_level", 0.95)) / 2 * 100)
    plt.axvline(lower_bound, color='blue', linestyle='dotted', label="CI Lower")
    plt.axvline(upper_bound, color='blue', linestyle='dotted', label="CI Upper")
    plt.title(f"Monte Carlo Valuation for {ticker}")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    
    # Convert plot to base64 string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor='#2a2d34')
    buf.seek(0)
    plot_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    output = {
        "stock_price": float(stock_price),
        "mean_simulated_price": float(mean_price),
        "valuation_status": valuation_status,
        "revenue": float(revenue),
        "free_cash_flow": float(free_cash_flow),
        "fcf_margin": float(fcf_margin)
    }

    return output, "Success", plot_base64

@app.route('/')
def home():
    return jsonify({
        "status": "ok",
        "message": "Stock Valuation API is running"
    })

@app.route('/api/evaluate', methods=['POST'])
def api_evaluate():
    try:
        data = request.get_json()
        
        # Extract ticker and config
        ticker = data.get('ticker', 'MSFT')
        config = {
            "risk_free_rate": data.get('risk_free_rate', 0.035),
            "market_return": data.get('market_return', 0.095),
            "terminal_growth_rate": data.get('terminal_growth_rate', 0.035),
            "default_discount_rate": data.get('default_discount_rate', 0.011),
            "default_analyst_growth_rate": data.get('default_analyst_growth_rate', 0.07),
            "high_growth_period": data.get('high_growth_period', 8),
            "transition_period": data.get('transition_period', 5),
            "sensitivity_range": data.get('sensitivity_range', 0.04),
            "num_monte_carlo_sims": data.get('num_monte_carlo_sims', 10000),
            "terminal_method": data.get('terminal_method', 'exit_multiple'),
            "exit_multiple": data.get('exit_multiple', 20),
            "confidence_level": 0.95,
        }
        
        result, status, plot = evaluate_stock(ticker, config)
        
        return jsonify({
            "status": status,
            "result": result,
            "plot": plot
        })
        
    except Exception as e:
        return jsonify({
            "status": f"Error: {str(e)}",
            "result": None,
            "plot": None
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)