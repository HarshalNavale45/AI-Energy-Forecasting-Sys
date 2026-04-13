import pandas as pd
import numpy as np

def load_and_preprocess(filepath="data/energy_data.csv"):
    """
    Loads raw data, parses datetime, and engineers time-series features.
    """
    print("[INFO] Loading and preprocessing data...")
    df = pd.read_csv(filepath)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Sort chronologically to be safe
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # --- FEATURE ENGINEERING ---
    # 1. Time-based features
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # 2. Lag Features (What was the consumption exactly 24 hours ago?)
    # This teaches the model about daily patterns without magic
    df['lag_24h'] = df['energy_consumption_mw'].shift(24)
    
    # Drop rows with NaN (the first 24 hours will have NaN for lag_24h)
    df = df.dropna().reset_index(drop=True)
    
    # Features (X) and Target (y)
    target = 'energy_consumption_mw'
    features = ['temperature_celsius', 'hour', 'day_of_week', 'month', 'is_weekend', 'lag_24h']
    
    return df, features, target
