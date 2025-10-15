from sklearn.ensemble import VotingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
import joblib

def train_ensemble(X_train, y_train, model_path="../models/blended_model.pkl"):
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, objective='reg:squarederror')
    cat = joblib.load("../models/catboost_model.pkl")
    ensemble = VotingRegressor([("rf", rf), ("xgb", xgb), ("cat", cat)])
    ensemble.fit(X_train, y_train)
    joblib.dump(ensemble, model_path)
    return ensemble
