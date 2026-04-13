import os
import joblib
from sklearn.ensemble import RandomForestRegressor

def train_model(df, features, target, model_path="models/random_forest.pkl"):
    """
    Splits data chronologically and trains a Random Forest model.
    """
    print("[INFO] Preparing data for training...")
    
    X = df[features]
    y = df[target]
    
    # Since this is time-series, we don't shuffle! 
    # We want to train on the past and predict the future.
    split_idx = int(len(df) * 0.8) # 80% train, 20% test
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print("[INFO] Training Random Forest Regressor (This might take a moment)...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Ensure model directory exists
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(rf, model_path)
    print(f"[SUCCESS] Model saved to '{model_path}'")
    
    return rf, X_test, y_test
