"""
utils.py
---------
General-purpose helper functions for the RealEstate project.

Includes:
- Haversine distance computation
- Year parsing and validation
- Logging utilities
"""

import os
import numpy as np
from math import radians, sin, cos, asin, sqrt
from datetime import datetime

# ---------------------------------------------------------------------
# 📍 GEO-SPATIAL UTILITIES
# ---------------------------------------------------------------------

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance (in kilometers) between two points 
    on the Earth specified by latitude and longitude.

    Parameters:
        lat1, lon1, lat2, lon2 : float
            Latitude and longitude of the two points.

    Returns:
        float : Distance in kilometers
    """
    try:
        lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    except ValueError:
        # In case of invalid or missing coordinates
        return np.nan

    # Convert degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    distance_km = 6371 * c  # Radius of Earth = 6371 km
    return distance_km


# ---------------------------------------------------------------------
# 🕒 TIME UTILITIES
# ---------------------------------------------------------------------

def parse_year(value):
    """
    Extract year (as int) from various date formats or numeric values.

    Handles:
    - Integer year (e.g. 2019)
    - Excel-style dates
    - String formats (e.g. "2019-03-15")

    Parameters:
        value : str | int | float

    Returns:
        int | np.nan : Parsed year
    """
    try:
        s = str(value)
        if len(s) >= 4 and s[:4].isdigit():
            return int(s[:4])
    except Exception:
        pass
    return np.nan


def current_year():
    """Return the current calendar year as an integer."""
    return datetime.now().year


# ---------------------------------------------------------------------
# 🧾 LOGGING UTILITIES
# ---------------------------------------------------------------------

def log(msg):
    """
    Simple formatted console logger for consistent status messages.
    Example:
        log("Loading dataset...")
    """
    print(f"🟩 {msg}")


# ---------------------------------------------------------------------
# 🧰 FILE PATH UTILITIES
# ---------------------------------------------------------------------

def get_project_root():
    """
    Dynamically locate the project root directory (RealEstate/).
    Works regardless of where the script is executed.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_path(filename="House_Price_India.csv", subdir="raw"):
    """
    Construct the absolute path to a dataset inside /data/.

    Parameters:
        filename (str): Name of the file.
        subdir (str): Subfolder name under /data (default: "raw").

    Returns:
        str: Absolute path to the requested data file.
    """
    base = get_project_root()
    return os.path.join(base, "data", subdir, filename)


# ---------------------------------------------------------------------
# ✅ VALIDATION UTILITIES
# ---------------------------------------------------------------------

def validate_dataframe(df, expected_cols=None):
    """
    Ensure a DataFrame contains all expected columns.

    Parameters:
        df : pandas.DataFrame
        expected_cols : list[str] (optional)

    Raises:
        ValueError if columns are missing.
    """
    if expected_cols:
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"❌ Missing columns in DataFrame: {missing}")
    return True


# ---------------------------------------------------------------------
# 🧠 MISC UTILITIES
# ---------------------------------------------------------------------

def safe_divide(a, b):
    """Safely divide two numbers, return 0 if division by zero occurs."""
    try:
        return a / b if b != 0 else 0
    except Exception:
        return 0
