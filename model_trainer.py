import yfinance as yf
import pandas as pd
import time
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator

def prepare_data(ticker):
    try:
        # Fetch 2 years of data to ensure indicators have enough history
        df = yf.Ticker(ticker).history(period="2y")
        if df.empty or len(df) < 100: return pd.DataFrame()

        df = df.reset_index()
        df.insert(0, 'Ticker', ticker)

        # --- TECHNICAL INDICATORS (The Accuracy Boosters) ---
        # 1. RSI: Momentum indicator (Overbought > 70, Oversold < 30)
        df['RSI'] = RSIIndicator(close=df['Close'], window=14).rsi()
        
        # 2. MACD: Trend-following momentum indicator
        macd = MACD(close=df['Close'])
        df['MACD'] = macd.macd_diff()
        
        # 3. SMA 20: Simple Moving Average (Trend indicator)
        df['SMA_20'] = SMAIndicator(close=df['Close'], window=20).sma_indicator()
        
        # 4. Price vs SMA Ratio: Tells AI if price is "stretched" from the average
        df['Price_vs_SMA'] = df['Close'] / df['SMA_20']

        # Standard Features
        df['Price_Change'] = df['Close'].pct_change()
        df['Volatility'] = (df['High'] - df['Low']) / df['Close']
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df['Sentiment'] = 0.0 # Placeholder for training
        
        return df.dropna()
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return pd.DataFrame()

def build_multi_stock_dataset(tickers):
    all_dfs = []
    for t in tickers:
        print(f"Fetching: {t}...")
        stock_df = prepare_data(t)
        if not stock_df.empty:
            all_dfs.append(stock_df)
        time.sleep(0.1)
    return pd.concat(all_dfs)

if __name__ == "__main__":
    top_50_tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "BRK-B", "JPM",
        "V", "LLY", "NFLX", "MA", "COST", "XOM", "WMT", "PG", "JNJ", "HD",
        "ABBV", "BAC", "UNH", "KO", "PM", "CRM", "ORCL", "CSCO", "GE", "PLTR",
        "IBM", "WFC", "ABT", "MCD", "CVX", "LIN", "NOW", "DIS", "ACN", "T",
        "ISRG", "MRK", "UBER", "GS", "INTU", "VZ", "AMD", "ADBE", "RTX", "PEP"
    ]
    dataset = build_multi_stock_dataset(top_50_tickers)
    dataset.to_csv("training_data.csv", index=False)
    print(f"\n✅ Advanced Dataset Saved! Total Rows: {len(dataset)}")
    