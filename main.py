import os
from src.data_gen import generate_energy_data
from src.preprocess import load_and_preprocess
from src.model import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_results
import pandas as pd

def main():
    print("=====================================================")
    print("  AI-Powered Energy Consumption Forecasting System   ")
    print("=====================================================\n")
    
    # 1. Generate Virtual Data
    data_path = "data/energy_data.csv"
    if not os.path.exists(data_path):
        generate_energy_data(output_path=data_path)
    else:
        print("[INFO] Found existing dataset. Skipping generation.")
        
    # 2. Preprocess & Feature Engineering
    df, features, target = load_and_preprocess(filepath=data_path)
    
    # 3. Train Model
    model, X_test, y_test = train_model(df, features, target)
    
    # 4. Evaluate
    predictions, _, _, _ = evaluate_model(model, X_test, y_test)
    
    # 5. Save outputs
    os.makedirs("outputs", exist_ok=True)
    results_df = X_test.copy()
    results_df['Actual_MW'] = y_test
    results_df['Predicted_MW'] = predictions.round(2)
    results_df.to_csv("outputs/predictions_output.csv", index=False)
    print("[SUCCESS] Test predictions saved to 'outputs/predictions_output.csv'")
    
    # 6. Visualize
    plot_results(y_test, predictions, model, features)
    
    print("\n=====================================================")
    print("                 PIPELINE COMPLETE                   ")
    print("=====================================================")

if __name__ == "__main__":
    main()
