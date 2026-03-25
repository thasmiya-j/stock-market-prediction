from flask import Flask, render_template, request, url_for
import os
from bs4 import BeautifulSoup
import logging
import yfinance as yf
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use Agg backend for non-GUI rendering
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure the VADER lexicon is downloaded
nltk.download('vader_lexicon')

# Initialize the Sentiment Analyzer
analyzer = SentimentIntensityAnalyzer()

import tensorflow as tf
import requests
Sequential = tf.keras.models.Sequential
Dense = tf.keras.layers.Dense
LSTM = tf.keras.layers.LSTM
Dropout = tf.keras.layers.Dropout
# Initialize Flask app
app = Flask(__name__)
STATIC_DIR = "static"

# Ensure the static directory exists
os.makedirs(STATIC_DIR, exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")

# Function to fetch stock data
def fetch_stock_data(symbol, start_date="2023-01-01"):
    try:
        logging.info(f"Fetching stock data for {symbol}...")
        data = yf.download(symbol, start=start_date)
        
        if data.empty:
            logging.warning(f"No data fetched for {symbol}. Invalid stock symbol?")
            return None
        
        # Save only necessary columns
        data = data[['Open', 'High', 'Low', 'Close', 'Volume']]
        data.reset_index(inplace=True)

        file_path = os.path.join(STATIC_DIR, f"{symbol}_data.csv")
        data.to_csv(file_path, index=False)
        logging.info(f"Data saved to {file_path}.")
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Function to preprocess stock data
def preprocess_data(file_path):
    try:
        logging.info(f"Preprocessing data from {file_path}...")
        data = pd.read_csv(file_path)
        data['Date'] = pd.to_datetime(data['Date'])
        data.set_index('Date', inplace=True)

        # Convert Close column to numeric and drop invalid entries
        data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
        data.dropna(subset=['Close'], inplace=True)

        logging.info(f"Processed data for {file_path}: {data.head()}")
        return data
    except Exception as e:
        logging.error(f"Error preprocessing data: {e}")
        return None

# Function to plot stock data
def plot_stock_data(data, symbol):
    try:
        logging.info(f"Plotting stock data for {symbol}...")
        plt.ioff()
        plt.figure(figsize=(10, 6))
        plt.plot(data['Close'], label=f"{symbol} Close Prices", color="blue")
        plt.title(f"{symbol} Stock Prices")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()

        plot_path = os.path.join(STATIC_DIR, f"{symbol}_plot.png")
        plt.savefig(plot_path)
        plt.close()
        logging.info(f"Plot saved to {plot_path}.")
        return plot_path
    except Exception as e:
        logging.error(f"Error plotting data: {e}")
        return None

# Function to perform ARIMA analysis
def perform_arima(data, symbol):
    try:
        logging.info(f"Performing ARIMA analysis for {symbol}...")
        arima_data = data['Close'].dropna()

        # Validate data for ARIMA
        if len(arima_data) < 30:  # Ensure enough data points for ARIMA
            logging.warning(f"Insufficient data for ARIMA analysis for {symbol} (minimum 30 data points required).")
            return None, None

        # Fit ARIMA model (Using order=(5,1,0) as an example, can be fine-tuned)
        model = ARIMA(arima_data, order=(5, 1, 0))
        fitted_model = model.fit()

        # Check if model has fitted properly
        logging.info(f"ARIMA model fitting results for {symbol}:\n{fitted_model.summary()}")

        # Forecast next 7 days
        forecast_steps = 7
        forecast = fitted_model.forecast(steps=forecast_steps)

        # Generate date range for predictions
        forecast_dates = pd.date_range(start=arima_data.index[-1], periods=forecast_steps + 1, freq='B')[1:]

        plt.ioff()
        plt.figure(figsize=(10, 6))
        plt.plot(arima_data, label=f"{symbol} Historical Close Prices", color="blue")
        plt.plot(forecast_dates, forecast, label="ARIMA Forecast", color="red", marker="o")
        plt.title(f"ARIMA Forecast for {symbol}")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()

        arima_plot_path = os.path.join(STATIC_DIR, f"{symbol}_arima_forecast.png")
        plt.savefig(arima_plot_path)
        plt.close()
        logging.info(f"ARIMA forecast plot saved to {arima_plot_path}.")

        # Convert forecast to dictionary
        forecast_data = {str(date.date()): round(price, 2) for date, price in zip(forecast_dates, forecast)}

        logging.info(f"Forecast data for {symbol}: {forecast_data}")

        return arima_plot_path, forecast_data
    except Exception as e:
        logging.error(f"Error performing ARIMA analysis for {symbol}: {e}")
        return None, None

# Function to perform LSTM analysis
# Function to perform LSTM analysis and generate plot
def perform_lstm(data, symbol):
    try:
        logging.info(f"Performing LSTM analysis for {symbol}...")

        # Ensure sufficient data points for LSTM (e.g., at least 50)
        if len(data) < 50:
            logging.warning(f"Insufficient data for LSTM analysis for {symbol} (minimum 50 data points required).")
            return None, None
        
        # Prepare the data
        close_prices = data[['Close']].values
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(close_prices)

        # Create dataset for LSTM
        X, y = [], []
        for i in range(60, len(scaled_data)):
            X.append(scaled_data[i-60:i, 0])
            y.append(scaled_data[i, 0])

        X, y = np.array(X), np.array(y)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        # Build the LSTM model
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dense(units=1))
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X, y, epochs=1, batch_size=1, verbose=2)

        # Predict next 7 days
        predicted_stock_price = model.predict(X[-7:])
        predicted_stock_price = scaler.inverse_transform(predicted_stock_price)

        # Generate forecast dates
        forecast_dates = pd.date_range(start=data.index[-1], periods=8, freq='B')[1:]

        lstm_forecast_data = {str(date.date()): round(price[0], 2) for date, price in zip(forecast_dates, predicted_stock_price)}

        # Generate the LSTM plot
        plt.ioff()
        plt.figure(figsize=(10, 6))
        plt.plot(data.index[-60:], data['Close'].tail(60), label=f"{symbol} Recent Close Prices", color="blue")
        plt.plot(forecast_dates, predicted_stock_price, label="LSTM Predicted Prices", color="red", marker="o")
        plt.title(f"LSTM Forecast for {symbol}")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()

        lstm_plot_path = os.path.join(STATIC_DIR, f"{symbol}_lstm_forecast.png")
        plt.savefig(lstm_plot_path)
        plt.close()
        logging.info(f"LSTM forecast plot saved to {lstm_plot_path}.")

        logging.info(f"LSTM forecast data for {symbol}: {lstm_forecast_data}")

        return lstm_plot_path, lstm_forecast_data
    except Exception as e:
        logging.error(f"Error performing LSTM analysis for {symbol}: {e}")
        return None, None
def perform_linear_regression(data, symbol):
    try:
        logging.info(f"Performing Linear Regression for {symbol}...")
        
        if len(data) < 50:
            logging.warning(f"Insufficient data for Linear Regression analysis for {symbol} (minimum 50 data points required).")
            return None, None
        
        # Prepare data
        data['Days'] = (data.index - data.index[0]).days  # Convert dates to numerical values
        X = data[['Days']].values.reshape(-1, 1)
        y = data['Close'].values
        
        # Train Linear Regression model
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict the next 7 days
        future_days = np.array(range(data['Days'].max() + 1, data['Days'].max() + 8)).reshape(-1, 1)
        predictions = model.predict(future_days)
        
        # Generate forecast dates
        forecast_dates = pd.date_range(start=data.index[-1], periods=8, freq='B')[1:]
        
        # Save predictions
        linear_forecast_data = {str(date.date()): round(price, 2) for date, price in zip(forecast_dates, predictions)}
        
        # Generate plot
        plt.ioff()
        plt.figure(figsize=(10, 6))
        plt.plot(data.index, data['Close'], label=f"{symbol} Historical Close Prices", color="blue")
        plt.plot(forecast_dates, predictions, label="Linear Regression Forecast", color="green", marker="o")
        plt.title(f"Linear Regression Forecast for {symbol}")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()
        
        linear_plot_path = os.path.join(STATIC_DIR, f"{symbol}_linear_forecast.png")
        plt.savefig(linear_plot_path)
        plt.close()
        logging.info(f"Linear Regression forecast plot saved to {linear_plot_path}.")
        
        return linear_plot_path, linear_forecast_data
    except Exception as e:
        logging.error(f"Error performing Linear Regression analysis for {symbol}: {e}")
        return None, None


def analyze_sentiment(text):
    analyzer = SentimentIntensityAnalyzer()
    sentiment_score = analyzer.polarity_scores(text)["compound"]
    return sentiment_score


def get_yahoo_finance_sentiment(stock_symbol):
    try:
        url = f"https://finance.yahoo.com/quote/{stock_symbol}/news"
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            print(f"Error: Unable to fetch Yahoo Finance page. Status code: {response.status_code}")
            return None, None

        soup = BeautifulSoup(response.text, "lxml")
        
        # Extract news titles
        news_titles = [item.get_text(strip=True) for item in soup.find_all("h3") if item.get_text(strip=True)]

        if not news_titles:
            print("Error: No news titles found.")
            return None, None

        # Perform sentiment analysis
        sentiment_scores = [analyzer.polarity_scores(title)["compound"] for title in news_titles]
        avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0

        # Labeling sentiment
        if avg_sentiment > 0.05:
            sentiment_label = "Positive"
        elif avg_sentiment < -0.05:
            sentiment_label = "Negative"
        else:
            sentiment_label = "Neutral"

        return sentiment_label, avg_sentiment

    except requests.exceptions.RequestException as e:
        print(f"Error fetching sentiment data: {e}")
        return None, None


@app.route('/test-sentiment')
def test_sentiment():
    stock_symbol = "AAPL"  # Example stock
    sentiment, score = get_yahoo_finance_sentiment(stock_symbol)
    return f"Sentiment: {sentiment}, Score: {score}"


@app.route("/", methods=["GET", "POST"])
def index():
    
    error_message = None
    plot_path = None
    arima_plot_path = None
    lstm_plot_path = None
    linear_plot_path = None
    forecast_data = None
    lstm_forecast_data = None
    linear_forecast_data = None
    stock_symbol = None
    sentiment_label = None
    sentiment_score = None

    if request.method == "POST":
        stock_symbol = request.form.get("stock_symbol", "").strip().upper()

        if stock_symbol:
            # Fetch stock data
            data = fetch_stock_data(stock_symbol)
            if data is not None:
                cleaned_data = preprocess_data(os.path.join(STATIC_DIR, f"{stock_symbol}_data.csv"))
                if cleaned_data is not None:
                    plot_path = plot_stock_data(cleaned_data, stock_symbol)
                    arima_plot_path, forecast_data = perform_arima(cleaned_data, stock_symbol)
                    lstm_plot_path, lstm_forecast_data = perform_lstm(cleaned_data, stock_symbol)
                    linear_plot_path, linear_forecast_data = perform_linear_regression(cleaned_data, stock_symbol)
                    
                    # Fetch sentiment analysis
                    sentiment_label, sentiment_score = get_yahoo_finance_sentiment(stock_symbol)

                    if not plot_path or not arima_plot_path or not lstm_plot_path or not linear_plot_path:
                        error_message = f"Could not generate plots for {stock_symbol}."
                else:
                    error_message = f"Could not process data for {stock_symbol}."
            else:
                error_message = f"No data found for stock symbol: {stock_symbol}."

            # Handle sentiment analysis error
            if sentiment_label is None:
                error_message = "Could not fetch sentiment data."

        else:
            error_message = "Please enter a valid stock symbol."

    # Logging forecast data to debug
    logging.info(f"Forecast data for {stock_symbol}: {forecast_data}")
    logging.info(f"LSTM forecast data for {stock_symbol}: {lstm_forecast_data}")
    logging.info(f"Linear Regression forecast data for {stock_symbol}: {linear_forecast_data}")

    return render_template(
    "index.html",
    error_message=error_message,
    plot_path=url_for("static", filename=f"{stock_symbol}_plot.png") if stock_symbol and plot_path else None,
    arima_plot_path=url_for("static", filename=f"{stock_symbol}_arima_forecast.png") if stock_symbol and arima_plot_path else None,
    lstm_plot_path=url_for("static", filename=f"{stock_symbol}_lstm_forecast.png") if stock_symbol and lstm_plot_path else None,
    linear_plot_path=url_for("static", filename=f"{stock_symbol}_linear_forecast.png") if stock_symbol and linear_plot_path else None,
    arima_forecast_data=forecast_data if forecast_data else [],
    lstm_forecast_data=lstm_forecast_data if lstm_forecast_data else [],
    linear_forecast_data=linear_forecast_data if linear_forecast_data else [],
    stock_symbol=stock_symbol if stock_symbol else "N/A",
    sentiment_label=sentiment_label if sentiment_label else "Neutral",
    sentiment_score=sentiment_score if sentiment_score else 0.0
)



    

# Run the Flask app
if __name__ == "__main__":
    

    logging.info("Starting Flask app...")
    app.run(debug=True, host="127.0.0.1", port=5000)