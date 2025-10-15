import os
import joblib
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from src.utils import log

def train_catboost(X_train, y_train, X_test, y_test):
    log("🚀 Starting CatBoost training...")

    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=8,
        loss_function='RMSE',
        verbose=200
    )

    model.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=200)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    log("📊 Model Evaluation Results:")
    print(f"   R² Score : {r2:.3f}")
    print(f"   MAE      : ₹{mae:,.0f}")

    # Save model
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "catboost_model.pkl")
    joblib.dump(model, model_path)

    # ✅ Save feature metadata
    import json
    meta_path = os.path.join(model_dir, "model_metadata.json")
    metadata = {
        "features": X_train.columns.tolist(),
        "rows": len(X_train),
        "cols": X_train.shape[1],
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"🟩 🧾 Saved model metadata to {meta_path}")

    # ✅ Save processed training data (for visualization)
    processed_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "training_data.csv")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    Xy = X_train.copy()
    Xy["Price"] = y_train
    Xy.to_csv(processed_path, index=False)
    print(f"🟩 💾 Saved processed training data at: {processed_path}")

    log(f"💾 Model saved successfully at: {model_path}")
    return model
