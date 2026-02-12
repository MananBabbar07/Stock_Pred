import yfinance as yf
from transformers import pipeline

print("--- Checking Environment ---")

# 1. Test Stock Data
try:
    data = yf.Ticker("TSLA").history(period="1d")
    print("✅ Stock Data: Connection Successful")
except Exception as e:
    print(f"❌ Stock Data Error: {e}")

# 2. Test FinBERT (This will download the model on the first run)
try:
    print("Loading FinBERT... (this might take a moment)")
    classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    result = classifier("Stock prices are expected to rise after the positive earnings report.")
    print(f"✅ AI Sentiment: {result[0]['label']} (Score: {result[0]['score']:.2f})")
except Exception as e:
    print(f"❌ AI Model Error: {e}")