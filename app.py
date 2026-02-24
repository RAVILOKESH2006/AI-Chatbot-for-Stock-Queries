from flask import Flask, request, jsonify, render_template
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

def get_stock_data(ticker):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1mo")
        if hist.empty:
            return None
        
        # Summary
        info = stock.info
        current_price = hist['Close'].iloc[-1]
        summary = info.get('longBusinessSummary', 'No summary available.')[:200] + '...'
        
        # Trend
        open_price = hist['Open'].iloc[0]
        trend_pct = ((current_price - open_price) / open_price) * 100
        trend_dir = "Upward 🟢" if trend_pct > 0 else "Downward 🔴"
        
        # Prediction (Simple Linear Regression on last 30 days)
        hist.reset_index(inplace=True)
        hist['Day'] = np.arange(len(hist))
        
        X = hist[['Day']]
        y = hist['Close']
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict next day
        next_day = len(hist)
        predicted_price = model.predict([[next_day]])[0]
        
        prediction_trend = "Up 📈" if predicted_price > current_price else "Down 📉"
        
        return {
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "summary": summary,
            "trend": f"{trend_dir} ({trend_pct:.2f}% this month)",
            "prediction": f"Expected to go {prediction_trend} (Predicted: ${predicted_price:.2f})"
        }
    except Exception as e:
        print(e)
        return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/query', methods=['POST'])
def query():
    data = request.json
    ticker = data.get('ticker')
    if not ticker:
        return jsonify({"error": "Please provide a stock ticker."}), 400
    
    result = get_stock_data(ticker)
    if result:
        return jsonify(result)
    else:
        return jsonify({"error": "Could not fetch data for this ticker."}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
