import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

def plot_results(y_test, predictions, model, features, X_test, output_dir="images"):
    """
    Generates professional plots to showcase model performance.
    """
    print("[INFO] Generating visual plots...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set plotting style
    sns.set_theme(style="whitegrid")
    
    # 1. Actual vs Predicted (Line Plot - just taking a 168-hour / 1-week slice to be readable)
    plt.figure(figsize=(14, 6))
    slice_size = 168 # One week of test data
    
    y_test_slice = y_test.iloc[:slice_size].values
    pred_slice = predictions[:slice_size]
    
    plt.plot(y_test_slice, label='Actual Energy (MW)', color='#1f77b4', linewidth=2)
    plt.plot(pred_slice, label='Predicted Energy (MW)', color='#ff7f0e', linestyle='--', linewidth=2)
    
    plt.title('Actual vs Predicted Energy Consumption (1-Week Test Snapshot)', fontsize=16)
    plt.xlabel('Hours', fontsize=12)
    plt.ylabel('Megawatts (MW)', fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/actual_vs_predicted.png", dpi=300)
    plt.close()
    
    # 2. Feature Importances
    plt.figure(figsize=(10, 6))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    sorted_importances = importances[indices]
    sorted_features = [features[i] for i in indices]
    
    sns.barplot(x=sorted_importances, y=sorted_features, hue=sorted_features, palette="viridis", legend=False)
    plt.title('Random Forest Feature Importances', fontsize=16)
    plt.xlabel('Relative Importance', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_importance.png", dpi=300)
    plt.close()
    
    # 3. Hourly Boxplot of Actual vs Predicted Energy Distribution
    print("[INFO] Generating Hourly Distribution Blockplot...")
    plt.figure(figsize=(12, 6))
    
    if 'hour' in features:
        # Reconstruct hour array for plotting
        hour_idx = features.index('hour')
        
        # If X_test is a dataframe, grab column, else grab index
        hours = X_test['hour'] if hasattr(X_test, 'columns') else X_test[:, hour_idx]
        
        plot_df = pd.DataFrame({
            'Hour': hours,
            'Actual (MW)': np.array(y_test),
            'Predicted (MW)': predictions
        })
        
        melted_df = pd.melt(plot_df, id_vars=['Hour'], value_vars=['Actual (MW)', 'Predicted (MW)'], 
                            var_name='Type', value_name='Energy (MW)')
                            
        sns.boxplot(data=melted_df, x='Hour', y='Energy (MW)', hue='Type', palette='Set2')
        plt.title('Energy Consumption Distribution by Hour of Day', fontsize=16)
        plt.xlabel('Hour of Day (0-23)', fontsize=12)
        plt.ylabel('Energy Consumption (MW)', fontsize=12)
        plt.legend(title='')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/hourly_distribution.png", dpi=300)
        plt.close()
    
    print(f"[SUCCESS] Visualizations saved in '{output_dir}/' directory.")
