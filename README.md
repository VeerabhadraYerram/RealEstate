# RealEstate — Predictive Real Estate Valuation System

A hybrid AI system that predicts property prices and recommends top properties
based on user preferences like budget, distance, and amenities.

## Features
- Price prediction using CatBoost/XGBoost ensemble
- Feature engineering (age, area, geo-distance)
- Interactive Streamlit interface
- Recommendation engine

## Run
```bash
python main.py                         # Train model
python src/recommend_properties.py     # Prediction Model
python -m src.visualize_results        # Create Visualisations
