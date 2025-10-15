"""
recommend_properties.py
------------------------
Clean Property Recommendation System for RealEstate project.

✅ Only shows buyer-relevant columns
✅ Optional airport distance filter
✅ Bathrooms rounded for clarity
✅ Price formatted neatly (₹)
"""

import sys, os
import pandas as pd
import numpy as np

# ✅ Fix import path so it can run standalone
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_data
from src.feature_engineering import engineer_features
from src.utils import log


def recommend_properties(df,
                         budget,
                         min_bedrooms=2,
                         max_distance_airport=None,
                         top_n=5):
    """
    Recommend top properties within a user's budget and preferences.

    Parameters:
        df (pd.DataFrame): The dataset containing property info.
        budget (float): Max budget in INR.
        min_bedrooms (int): Minimum number of bedrooms.
        max_distance_airport (float | None): Maximum acceptable distance from airport.
        top_n (int): Number of recommendations to show.

    Returns:
        pd.DataFrame: Top recommended properties ranked by score.
    """

    log("🔍 Generating property recommendations...")

    # Basic filters
    conditions = (
        (df["Price"] <= budget) &
        (df["number of bedrooms"] >= min_bedrooms)
    )

    # Apply airport filter only if provided
    if max_distance_airport is not None:
        conditions &= (df["Distance from the airport"] <= max_distance_airport)
        log(f"✈️  Applying airport distance filter: ≤ {max_distance_airport} km")
    else:
        log("ℹ️  Skipping airport distance filter (not provided).")

    filtered = df[conditions].copy()

    if filtered.empty:
        log("⚠️ No properties found matching your criteria.")
        return pd.DataFrame()

    # Compute recommendation score (kept internally)
    filtered["score"] = (
        0.4 * filtered["Number of schools nearby"].apply(lambda x: min(x, 10) / 10) +
        0.3 * (1 / (1 + filtered["Distance from the airport"])) +
        0.2 * filtered["waterfront present"] +
        0.1 * (filtered["grade of the house"] / filtered["grade of the house"].max())
    )

    # Sort and select top N
    filtered = filtered.sort_values(by="score", ascending=False)
    recommendations = filtered.head(top_n)

    # Round bathrooms
    recommendations["number of bathrooms"] = recommendations["number of bathrooms"].round(0).astype(int)

    log(f"✅ Found {len(recommendations)} top property recommendations.")

    # Show only important buyer-facing columns
    display_columns = [
        "Price",
        "number of bedrooms",
        "number of bathrooms",
        "living area",
        "lot area",
        "Distance from the airport",
        "Number of schools nearby",
        "grade of the house",
        "condition of the house",
        "waterfront present",
        "house_age",
        "since_renovation"
    ]

    display_columns = [col for col in display_columns if col in recommendations.columns]
    recommendations = recommendations[display_columns].reset_index(drop=True)

    # Format columns for clarity
    recommendations["Price"] = recommendations["Price"].apply(lambda x: f"₹{x:,.0f}")
    recommendations.rename(columns={
        "Price": "Price",
        "number of bedrooms": "Bedrooms",
        "number of bathrooms": "Bathrooms",
        "living area": "Living Area (sqft)",
        "lot area": "Lot Area (sqft)",
        "Distance from the airport": "Airport Distance (km)",
        "Number of schools nearby": "Schools Nearby",
        "grade of the house": "House Grade",
        "condition of the house": "Condition",
        "waterfront present": "Waterfront View",
        "house_age": "House Age (yrs)",
        "since_renovation": "Since Renovation (yrs)"
    }, inplace=True)

    return recommendations


# ----------------------------------------------------------------------
# 🧩 Runtime Interaction
# ----------------------------------------------------------------------
if __name__ == "__main__":
    df = load_data()
    df = engineer_features(df)

    print("\n🏠 Welcome to the RealEstate Property Recommender!")
    print("--------------------------------------------------")

    try:
        # Gather user input
        budget = float(input("💰 Enter your budget (₹): "))
        min_bedrooms = int(input("🛏 Minimum number of bedrooms: "))

        distance_input = input("✈️  Max distance from airport (km) [press Enter to skip]: ")
        max_distance_airport = float(distance_input) if distance_input.strip() else None

        top_n = int(input("🔢 How many top results do you want to see? "))

        print("\n🔎 Finding best properties for you...\n")

        recs = recommend_properties(
            df,
            budget=budget,
            min_bedrooms=min_bedrooms,
            max_distance_airport=max_distance_airport,
            top_n=top_n
        )

        if not recs.empty:
            print("\n🏘️  TOP PROPERTY RECOMMENDATIONS:\n")
            print(recs.to_string(index=False))
        else:
            print("\n❌ Sorry, no properties matched your criteria.")

    except Exception as e:
        print(f"\n⚠️ Error: {e}")
        print("Please make sure you entered valid numeric inputs.")
