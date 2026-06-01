
import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(page_title="Stock Price Analyzer", layout="wide")
st.title("📈 Stock Price Analyzer & Predictor")

ticker = st.text_input("Enter stock ticker", "AAPL")
period = st.selectbox("Period", ["1mo","3mo","6mo","1y","5y"])

if ticker:
    df = yf.download(ticker, period=period)
    if not df.empty:
        st.subheader(f"{ticker} Historical Data")
        st.dataframe(df.tail())

        df["MA50"] = df["Close"].rolling(50).mean()
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(df.index, df["Close"], label="Close")
        ax.plot(df.index, df["MA50"], label="50-Day MA")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Basic Prediction (Linear Regression)")
        df = df.dropna()
        df["Days"] = np.arange(len(df))
        X = df[["Days"]]
        y = df["Close"]
        model = LinearRegression().fit(X,y)

        future_days = np.arange(len(df), len(df)+30).reshape(-1,1)
        preds = model.predict(future_days)

        fig2, ax2 = plt.subplots(figsize=(10,5))
        ax2.plot(df.index, y, label="Historical")
        ax2.plot(pd.date_range(df.index[-1], periods=30), preds, label="Prediction")
        ax2.legend()
        st.pyplot(fig2)
    else:
        st.error("Invalid ticker or no data.")
