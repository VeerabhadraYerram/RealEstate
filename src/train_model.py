"""
train_model.py
---------------
Model training module for the RealEstate project.

Trains a CatBoost regression model on housing data and saves the trained
model to the /models directory. Includes evaluation metrics (R², MAE)
and logging output for clarity.
"""

import os
import joblib
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from src.utils import log, get_project_root

# ---------------------------------------------------------------------
# 🧠 MODEL TRAINING FUNCTION
# ---------------------------------------------------------------------

def train_catboost(X_train, y_train, X_test, y_test,
                   model_filename="catboost_model.pkl"):
    """
    Train a CatBoost Regressor model for property price prediction.

    Parameters:
        X_train : pandas.DataFrame
            Training features
        y_train : pandas.Series or np.array
            Training target (price)
        X_test : pandas.DataFrame
            Testing features
        y_test : pandas.Series or np.array
            Testing target (price)
        model_filename : str
            Name of model file to save (default = catboost_model.pkl)

    Returns:
        model : trained CatBoostRegressor object
    """

    log("🚀 Starting CatBoost training...")

    # -----------------------------------------------------------------
    # Log-transform target to stabilize variance
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)

    # Initialize model
    model = CatBoostRegressor(
        iterations=1000,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=42,
        verbose=200
    )

    # -----------------------------------------------------------------
    # Train
    model.fit(X_train, y_train_log,
              eval_set=(X_test, y_test_log),
              use_best_model=True)

    # -----------------------------------------------------------------
    # Evaluate on test data
    preds = np.expm1(model.predict(X_test))
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    log("📊 Model Evaluation Results:")
    print(f"   R² Score : {r2:.3f}")
    print(f"   MAE      : ₹{mae:,.0f}")

    # -----------------------------------------------------------------
    # Save trained model safely
    project_root = get_project_root()
    model_dir = os.path.join(project_root, "models")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, model_filename)
    joblib.dump(model, model_path)

    log(f"💾 Model saved successfully at: {model_path}")

    return model


# ---------------------------------------------------------------------
# ✅ OPTIONAL: TEST FUNCTION
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # This allows standalone testing (if you run: python src/train_model.py)
    import pandas as pd
    from src.data_preprocessing import load_data, split_data
    from src.feature_engineering import engineer_features

    log("🧩 Loading dataset...")
    df = load_data()
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    train_catboost(X_train, y_train, X_test, y_test)
