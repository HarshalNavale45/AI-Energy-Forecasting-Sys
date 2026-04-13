import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    y_true = np.where(y_true == 0, 1e-6, y_true)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def evaluate_model(model, X_test, y_test):
    """
    Generates predictions and logs evaluation metrics including Industry-standard MAPE.
    """
    print("[INFO] Evaluating model performance...")
    
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test, predictions)
    
    print("-" * 40)
    print(f"Mean Absolute Error (MAE)       : {mae:.2f} MW")
    print(f"Root Mean Squared Error (RMSE)  : {rmse:.2f} MW")
    print(f"Mean Abs Percentage Error (MAPE): {mape:.2f}%")
    print(f"R-squared Score (R2)            : {r2:.2f}")
    print("-" * 40)
    
    return predictions, mae, rmse, r2, mape
