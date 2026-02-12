import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load your dataset
df = pd.read_csv("training_data.csv")

# 2. Define Features (Must match your app.py exactly)
features_list = ['Price_Change', 'Volatility', 'Sentiment', 'RSI', 'MACD', 'Price_vs_SMA']
X = df[features_list]
y = df['Target']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize & Train XGBoost
print("🚀 Training XGBoost Global Model...")
model = XGBClassifier(
    n_estimators=500,        # More trees for better precision
    max_depth=6,             # Depth to capture complex RSI/MACD patterns
    learning_rate=0.03,      # Slower learning prevents overfitting
    subsample=0.8,           # Use 80% of data per tree to stay robust
    colsample_bytree=0.8,    # Feature sampling
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save the model
joblib.dump(model, "stock_model.pkl")
print("📦 Model saved as stock_model.pkl")