"""
main.py
--------
Master pipeline runner for the RealEstate AI system.

Performs:
1. Data Loading
2. Feature Engineering
3. Model Training (CatBoost)
4. Model Saving & Evaluation

Usage:
    python3 main.py
"""

from src.data_preprocessing import load_data, split_data
from src.feature_engineering import engineer_features
from src.train_model import train_catboost
from src.utils import log
import sys
import traceback


def main():
    try:
        print("\n" + "=" * 50)
        print("🏠  REAL ESTATE PRICE PREDICTION PIPELINE")
        print("=" * 50 + "\n")

        # ---------------------------------------------------------------
        log("📂 Loading data...")
        df = load_data()
        log(f"✅ Data shape: {df.shape}")

        # ---------------------------------------------------------------
        log("⚙️  Applying feature engineering...")
        df = engineer_features(df)
        log(f"✅ Feature engineering complete. Columns: {len(df.columns)}")

        # ---------------------------------------------------------------
        log("🧩 Splitting train/test sets...")
        X_train, X_test, y_train, y_test = split_data(df)
        log(f"✅ Train size: {len(X_train)}, Test size: {len(X_test)}")

        # ---------------------------------------------------------------
        log("🚀 Starting model training...")
        model = train_catboost(X_train, y_train, X_test, y_test)

        # ---------------------------------------------------------------
        log("🏁 Pipeline complete. Model ready for use!")
        print("\n" + "=" * 50)
        print("💾 Trained model saved in: models/catboost_model.pkl")
        print("=" * 50 + "\n")

    except Exception as e:
        print("\n❌ ERROR OCCURRED:")
        print("-" * 50)
        traceback.print_exc()
        print("-" * 50)
        sys.exit(1)


if __name__ == "__main__":
    main()
