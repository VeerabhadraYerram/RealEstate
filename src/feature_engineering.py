import numpy as np
from src.utils import haversine

def engineer_features(df):
    YEAR_NOW = 2025

    # 1. Derived age features
    df["house_age"] = YEAR_NOW - df["Built Year"]
    df["since_renovation"] = np.where(
        df["Renovation Year"] > 0,
        YEAR_NOW - df["Renovation Year"],
        0
    )

    # 2. Combined size feature
    df["total_area"] = df["living area"] + df["Area of the basement"]

    # 3. Amenity score
    df["amenity_score"] = (
        0.5 * df["Number of schools nearby"] +
        0.3 * (1 / (1 + df["Distance from the airport"])) +
        0.2 * df["waterfront present"]
    )

    # 4. Distance from city center (vectorized)
    center_lat = df["Lattitude"].mean()
    center_lon = df["Longitude"].mean()
    df["dist_city_center"] = [
        haversine(lat, lon, center_lat, center_lon)
        for lat, lon in zip(df["Lattitude"], df["Longitude"])
    ]

    return df
