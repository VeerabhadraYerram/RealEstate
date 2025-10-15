import pandas as pd
import os

def load_data(filename="House_Price_India.csv"):
    # Dynamically find the absolute path to the data folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "raw", filename)

    # Debug print — helps confirm it found the right file
    print(f"📂 Loading data from: {data_path}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    df = df.drop(columns=["id"], errors="ignore")
    df = df.dropna()
    print(f"✅ Loaded {len(df)} rows and {len(df.columns)} columns.")
    return df


def split_data(df, target="Price"):
    from sklearn.model_selection import train_test_split
    X = df.drop(target, axis=1)
    y = df[target]
    return train_test_split(X, y, test_size=0.2, random_state=42)
