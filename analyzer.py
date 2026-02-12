
# import yfinance as yf

# import pandas as pd

# from transformers import pipeline

# from ta.momentum import RSIIndicator

# from ta.trend import MACD, SMAIndicator



# # Initialize FinBERT once

# classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert")



# def analyze_stock(ticker):

#     try:

#         stock = yf.Ticker(ticker)

       

#         # 1. Fetch 2y data - explicitly setting auto_adjust=True

#         # to ensure 'Close' exists (replaces Adj Close)

#         hist = stock.history(period="2y", auto_adjust=True)

       

#         if hist.empty:

#             # Fallback for some regional or specific tickers

#             hist = yf.download(ticker, period="2y", progress=False)



#         if hist.empty:

#             return pd.DataFrame(), pd.DataFrame()



#         # --- THE CRITICAL FIX: FLATTEN MULTI-INDEX ---

#         # If Yahoo sends ['Ticker', 'Close'] instead of just ['Close'], this fixes it

#         if isinstance(hist.columns, pd.MultiIndex):

#             hist.columns = hist.columns.get_level_values(0)

       

#         # Ensure column names are clean and standard

#         hist.columns = [str(c).capitalize() for c in hist.columns]

#         # Re-map if they are lowercase from download()

#         column_map = {'Close': 'Close', 'High': 'High', 'Low': 'Low', 'Open': 'Open'}

#         hist = hist.rename(columns=column_map)



#         # 2. Calculate Technical Indicators

#         hist['RSI'] = RSIIndicator(close=hist['Close'], window=14).rsi()

#         macd_tool = MACD(close=hist['Close'])

#         hist['MACD'] = macd_tool.macd_diff()

#         hist['SMA_20'] = SMAIndicator(close=hist['Close'], window=20).sma_indicator()

#         hist['Price_vs_SMA'] = hist['Close'] / hist['SMA_20']

       

#         hist['Price_Change'] = hist['Close'].pct_change()

#         hist['Volatility'] = (hist['High'] - hist['Low']) / hist['Close']



#         # 3. News Logic

#         news = stock.news

#         results = []

       

#         if not news:

#             news_df = pd.DataFrame([{"Title": "No news found.", "Sentiment": "Neutral", "Numeric_Score": 0.0}])

#         else:

#             for article in news[:5]:

#                 title = article.get('title') or article.get('headline') or "No Title"

#                 sentiment = classifier(title)[0]

#                 label = sentiment['label']

#                 num_score = sentiment['score'] if label == 'positive' else (-sentiment['score'] if label == 'negative' else 0)



#                 results.append({

#                     "Title": title[:80] + "...",

#                     "Sentiment": label.upper(),

#                     "Numeric_Score": round(num_score, 4)

#                 })

#             news_df = pd.DataFrame(results)



#         return hist.dropna(), news_df



#     except Exception as e:

#         print(f"Error: {e}")

#         return pd.DataFrame(), pd.DataFrame()

# import yfinance as yf
import yfinance as yf
import pandas as pd
from transformers import pipeline
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator

# Initialize FinBERT
classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert")

def analyze_stock(ticker):
    try:
        stock = yf.Ticker(ticker)
        
        # 1. Fetch 2y data - repair=True handles common Yahoo API glitches
        hist = stock.history(period="2y", auto_adjust=True, repair=True)
        
        if hist.empty:
            return pd.DataFrame(), pd.DataFrame()

        # --- FIX: FLATTEN MULTI-INDEX ---
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(-1)
        
        hist.columns = [str(c).capitalize() for c in hist.columns]

        # 2. Technical Indicators (Matches 23,400 training rows)
        hist['RSI'] = RSIIndicator(close=hist['Close'], window=14).rsi()
        macd_tool = MACD(close=hist['Close'])
        hist['MACD'] = macd_tool.macd_diff()
        hist['SMA_20'] = SMAIndicator(close=hist['Close'], window=20).sma_indicator()
        hist['Price_vs_SMA'] = hist['Close'] / hist['SMA_20']
        
        hist['Price_Change'] = hist['Close'].pct_change()
        hist['Volatility'] = (hist['High'] - hist['Low']) / hist['Close']

        # --- ROBUST NEWS LOGIC ---
        news = stock.news 
        results = []
        
        if news and len(news) > 0:
            for article in news[:5]:
                # yfinance 2026 Update: Checking multiple keys and adding Publisher
                title = article.get('title') or article.get('headline') or article.get('summary')
                publisher = article.get('publisher', 'Market Watch')
                
                if not title: continue
                    
                sentiment_out = classifier(title)[0]
                label = sentiment_out['label']
                score = sentiment_out['score']
                num_score = score if label == 'positive' else (-score if label == 'negative' else 0)

                results.append({
                    "Title": f"[{publisher}] {title[:75]}...",
                    "Sentiment": label.upper(),
                    "Numeric_Score": round(num_score, 4)
                })

        # --- FINAL GUARD: Ensure columns always exist to prevent KeyError ---
        if not results:
            news_df = pd.DataFrame([{
                "Title": "Live news feed temporarily unavailable.", 
                "Sentiment": "NEUTRAL", 
                "Numeric_Score": 0.0
            }])
        else:
            news_df = pd.DataFrame(results)

        return hist.dropna(), news_df

    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        return pd.DataFrame(), pd.DataFrame()