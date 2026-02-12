# import streamlit as st
# import pandas as pd
# import joblib
# from analyzer import analyze_stock

# # --- UI CONFIGURATION ---
# st.set_page_config(page_title="AI Portfolio Manager", page_icon="📈", layout="wide")

# # Custom CSS for a professional FinTech look
# st.markdown("""
#     <style>
#     .main { background-color: #f5f7f9; }
#     .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0px 2px 10px rgba(0,0,0,0.05); }
#     </style>
#     """, unsafe_allow_html=True)

# # --- LOAD MODEL ---
# @st.cache_resource
# def load_xgboost_model():
#     return joblib.load("stock_model.pkl")

# try:
#     model = load_xgboost_model()
# except:
#     st.error("⚠️ stock_model.pkl not found! Please run train_classifier.py first.")
#     st.stop()

# # --- SIDEBAR ---
# st.sidebar.title("💎 AI Analyzer")
# st.sidebar.info("Global XGBoost Model (23k Rows) + FinBERT Sentiment")
# ticker_input = st.sidebar.text_input("Enter Tickers (comma separated)", "NVDA, AAPL, TSLA, MSFT")
# analyze_btn = st.sidebar.button("Run Global Analysis", use_container_width=True)

# # --- MAIN DASHBOARD ---
# st.title("📈 AI Stock Portfolio Manager")
# st.write("Leveraging Technical Indicators (RSI, MACD) and Deep Learning Sentiment.")

# if analyze_btn:
#     tickers = [t.strip().upper() for t in ticker_input.split(',')]
    
#     for ticker in tickers:
#         with st.container():
#             st.divider()
#             with st.spinner(f'Analyzing {ticker}...'):
#                 # Fetch live history and sentiment headlines
#                 hist, news_df = analyze_stock(ticker)

#             if not news_df.empty and len(hist) > 0:
#                 # 1. Extract the latest technical features from hist
#                 last_row = hist.iloc[-1]
#                 avg_sent = news_df['Numeric_Score'].mean()

#                 # 2. Build feature set in the CORRECT order for XGBoost
#                 # Order: Price_Change, Volatility, Sentiment, RSI, MACD, Price_vs_SMA
#                 features = pd.DataFrame([[
#                     last_row['Price_Change'], 
#                     last_row['Volatility'], 
#                     avg_sent, 
#                     last_row['RSI'], 
#                     last_row['MACD'], 
#                     last_row['Price_vs_SMA']
#                 ]], columns=['Price_Change', 'Volatility', 'Sentiment', 'RSI', 'MACD', 'Price_vs_SMA'])
                
#                 # 3. Model Prediction
#                 prediction = model.predict(features)[0]
#                 probability = model.predict_proba(features)[0]

#                 # 4. Dashboard Layout
#                 col1, col2, col3 = st.columns([1, 1, 2])

#                 with col1:
#                     st.metric(f"{ticker} Price", f"${last_row['Close']:.2f}")
#                     st.write(f"**RSI (14):** {last_row['RSI']:.2f}")
#                     st.write(f"**MACD Diff:** {last_row['MACD']:.4f}")

#                 with col2:
#                     signal = "🚀 BULLISH" if prediction == 1 else "🔻 BEARISH"
#                     color = "green" if prediction == 1 else "red"
#                     st.markdown(f"### Signal: <span style='color:{color}'>{signal}</span>", unsafe_allow_html=True)
                    
#                     conf = float(max(probability) * 100)
#                     st.write(f"Confidence: **{conf:.1f}%**")
#                     st.progress(conf / 100)

#                 with col3:
#                     st.write("**Recent Sentiment Analysis (FinBERT)**")
#                     display_news = news_df[['Title', 'Sentiment', 'Numeric_Score']].copy()
#                     display_news.columns = ['Headline', 'Signal', 'Score']
#                     st.dataframe(display_news, hide_index=True, use_container_width=True)
#             else:
#                 st.warning(f"Could not retrieve full data for {ticker}. Ensure ticker is correct.")
# else:
#     st.info("👈 Enter stock tickers in the sidebar to begin your AI analysis.")
import streamlit as st
import pandas as pd
import joblib
from analyzer import analyze_stock

# --- UI CONFIG ---
st.set_page_config(page_title="Meraki AI", page_icon="📈", layout="wide")

# Professional Theme
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: white; }
    .stMetric { background-color: #1e2130; padding: 15px; border-radius: 10px; border: 1px solid #3e445e; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_xgboost_model():
    return joblib.load("stock_model.pkl")

try:
    model = load_xgboost_model()
except:
    st.error("⚠️ stock_model.pkl not found! Run train_classifier.py first.")
    st.stop()

# --- SIDEBAR ---
st.sidebar.title("💎 Meraki AI")
st.sidebar.info("XGBoost Hybrid Intelligence (Technical + Sentiment)")
ticker_input = st.sidebar.text_input("Enter Tickers (NVDA, AAPL, TSLA)", "NVDA, AAPL")
analyze_btn = st.sidebar.button("Run Global Analysis", use_container_width=True)

# --- MAIN DASHBOARD ---
st.title("📈 AI Stock Portfolio Manager")

if analyze_btn:
    tickers = [t.strip().upper() for t in ticker_input.split(',')]
    for ticker in tickers:
        with st.container():
            st.divider()
            with st.spinner(f'Predicting {ticker}...'):
                # Call your existing analyzer.py
                hist, news_df = analyze_stock(ticker)

            if not hist.empty:
                last_row = hist.iloc[-1]
                avg_sent = news_df['Numeric_Score'].mean()

                # Build features in exact order
                features = pd.DataFrame([[
                    last_row['Price_Change'], 
                    last_row['Volatility'], 
                    avg_sent,
                    last_row['RSI'], 
                    last_row['MACD'], 
                    last_row['Price_vs_SMA']
                ]], columns=['Price_Change', 'Volatility', 'Sentiment', 'RSI', 'MACD', 'Price_vs_SMA'])

                # Prediction & Probability
                prediction = model.predict(features)[0]
                prob = model.predict_proba(features)[0]

                # --- DASHBOARD DISPLAY ---
                col1, col2, col3 = st.columns([1, 1, 2])
                
                with col1:
                    st.metric(f"{ticker} Price", f"${last_row['Close']:.2f}")
                    st.write(f"**RSI:** {last_row['RSI']:.1f}")
                    st.write(f"**MACD:** {last_row['MACD']:.4f}")
                
                with col2:
                    signal = "🚀 BULLISH" if prediction == 1 else "🔻 BEARISH"
                    color = "#28a745" if prediction == 1 else "#dc3545"
                    st.markdown(f"### Signal: <span style='color:{color}'>{signal}</span>", unsafe_allow_html=True)
                    
                    conf = float(max(prob) * 100)
                    st.write(f"Confidence: **{conf:.1f}%**")
                    st.progress(conf / 100)
                
                with col3:
                    st.write("**Real-Time Market Sentiment**")
                    st.dataframe(news_df[['Title', 'Sentiment']], hide_index=True, use_container_width=True)
            else:
                st.error(f"Failed to fetch data for {ticker}. Check internet/ticker symbol.")
else:
    st.info("👈 Enter stock tickers in the sidebar and click 'Run' to see AI predictions.")