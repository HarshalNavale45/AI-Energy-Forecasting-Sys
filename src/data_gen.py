import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_energy_data(output_path="data/energy_data.csv", start_date="2023-01-01", days=365):
    """
    Simulates hourly energy consumption data for a commercial facility.
    Generates realistic patterns based on time of day, day of week, and temperature.
    """
    print("[INFO] Simulating corporate energy consumption data...")
    
    # 1. Create hourly timestamps
    date_range = pd.date_range(start=start_date, periods=days*24, freq='h')
    df = pd.DataFrame({'datetime': date_range})
    
    # 2. Extract basic time components
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    
    # 3. Simulate Temperature (Seasonal Sine Wave + Daily Sine Wave + Noise)
    # Base temperature varies by month (lowest in Jan, highest in July)
    yearly_temp_pattern = -15 * np.cos(2 * np.pi * (df['month'] - 1) / 12) + 20
    # Daily temperature variation (coldest at 4 AM, hottest at 2 PM)
    daily_temp_pattern = -5 * np.cos(2 * np.pi * (df['hour'] - 4) / 24)
    noise = np.random.normal(0, 2, len(df))
    df['temperature_celsius'] = yearly_temp_pattern + daily_temp_pattern + noise
    df['temperature_celsius'] = df['temperature_celsius'].round(2)
    
    # 4. Simulate Base Energy Consumption (MW)
    base_load = 50.0  # constant load from servers, basic lights
    
    # Simulate Business Hours Peak (8 AM - 6 PM)
    business_hours_multiplier = np.where((df['hour'] >= 8) & (df['hour'] <= 18), 1.5, 1.0)
    
    # Simulate Weekend Drop (Sat=5, Sun=6)
    weekend_multiplier = np.where(df['day_of_week'] >= 5, 0.7, 1.0)
    
    # Simulate Temperature Impact (HVAC load)
    # If temp > 22C, AC kicks in. If temp < 10C, heating kicks in.
    hvac_load = np.where(df['temperature_celsius'] > 22, (df['temperature_celsius'] - 22) * 2, 0)
    hvac_load += np.where(df['temperature_celsius'] < 10, (10 - df['temperature_celsius']) * 2.5, 0)
    
    # Combine signals + random noise
    random_noise = np.random.normal(0, 3, len(df))
    
    df['energy_consumption_mw'] = (base_load * business_hours_multiplier * weekend_multiplier) + hvac_load + random_noise
    df['energy_consumption_mw'] = df['energy_consumption_mw'].clip(lower=20.0).round(2)
    
    # 5. Clean up columns before saving
    final_df = df[['datetime', 'temperature_celsius', 'energy_consumption_mw']]
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    
    print(f"[SUCCESS] Dataset generated and saved to '{output_path}'")
    print(f"[INFO] Total records: {len(final_df)}")
    
    return final_df

if __name__ == "__main__":
    generate_energy_data()
