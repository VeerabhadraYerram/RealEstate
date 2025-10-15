"""
visualize_results.py
--------------------
Generates model visualizations and metrics for RealEstate project.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # ✅ Import fix

import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostRegressor
from src.utils import log
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Matplotlib settings
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 6)
plt.rcParams["font.family"] = "DejaVu Sans"


def visualize_model_performance():
    print("\n==================================================")
    print("📊 VISUALIZATION & MODEL EVALUATION")
    print("==================================================")

    # ✅ Load preprocessed dataset if available
    processed_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "training_data.csv")
    if os.path.exists(processed_path):
        print(f"📂 Using preprocessed dataset from training: {processed_path}")
        df = pd.read_csv(processed_path)
    else:
        from src.data_preprocessing import load_data
        from src.feature_engineering import engineer_features
        print("⚠️ Processed data not found. Falling back to reprocessing raw data...")
        df = load_data()
        df = engineer_features(df)

    X = df.drop("Price", axis=1)
    y = df["Price"]

    # ✅ Load trained model
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "catboost_model.pkl")
    model = joblib.load(model_path)

    # ✅ Load metadata for features
    meta_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "model_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        features = metadata["features"]
        X = X[features]
        print(f"🧩 Loaded {len(features)} training features from metadata.")
    else:
        print("⚠️ Metadata not found. Proceeding with all columns...")

    # ✅ Split same way as training
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Predictions
    y_pred = model.predict(X_test)

    # -----------------------------------
    # 1️⃣ Actual vs Predicted Scatter Plot
    # -----------------------------------
    plt.figure()
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Price (₹)")
    plt.ylabel("Predicted Price (₹)")
    plt.title("Actual vs Predicted Property Prices")
    plt.tight_layout()
    plt.savefig("visual_actual_vs_predicted.png", dpi=300)
    plt.show()

    # -----------------------------------
    # 2️⃣ Residual Distribution
    # -----------------------------------
    residuals = y_test - y_pred
    plt.figure()
    sns.histplot(residuals, kde=True, bins=30, color='orange')
    plt.title("Residuals (Prediction Error Distribution)")
    plt.xlabel("Error (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig("visual_residuals.png", dpi=300)
    plt.show()

    # -----------------------------------
    # 3️⃣ Feature Importance
    # -----------------------------------
    try:
        feature_importances = model.get_feature_importance(prettified=True)
        fcol = [c for c in feature_importances.columns if "Feature" in c or "feature" in c][0]
        icol = [c for c in feature_importances.columns if "Importance" in c or "importance" in c][0]
        plt.figure()
        sns.barplot(
            y=feature_importances[fcol],
            x=feature_importances[icol],
            orient='h',
            palette='viridis'
        )
        plt.title("Feature Importance (CatBoost)")
        plt.xlabel("Relative Importance")
        plt.tight_layout()
        plt.savefig("visual_feature_importance.png", dpi=300)
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not generate feature importance plot: {e}")

    # -----------------------------------
    # 4️⃣ Correlation Heatmap
    # -----------------------------------
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("visual_heatmap.png", dpi=300)
    plt.show()

    # -----------------------------------
    # 5️⃣ Sample Prediction Comparison
    # -----------------------------------
    print("\n🔍 Sample Predictions vs Actual:")
    for i in range(5):
        print(f"Actual: ₹{int(y_test.iloc[i]):,} | Predicted: ₹{int(y_pred[i]):,}")

    # -----------------------------------
    # 6️⃣ Model Metrics
    # -----------------------------------
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print("\n==================================================")
    print(f"📈 Model Performance:\nR² Score: {r2:.3f}\nMAE: ₹{mae:,.0f}")
    print("==================================================\n")


if __name__ == "__main__":
    visualize_model_performance()
