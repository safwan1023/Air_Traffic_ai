import json
import pandas as pd
import os

RAW = "data/raw/opensky.json"
OUT = "data/processed/sector_data.csv"

def load_opensky(path=RAW):
    """Load and clean OpenSky flight data dynamically based on returned columns."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    states = data.get("states", [])
    if not states:
        print("⚠️ No flight states found in data.")
        return pd.DataFrame()

    # The OpenSky API sometimes returns 17 columns, not 12.
    # We'll map what we know, and name extra columns as "extra_n".
    known_cols = [
        "icao24", "callsign", "origin_country", "time_position", "last_contact",
        "longitude", "latitude", "baro_altitude", "on_ground",
        "velocity", "heading", "vertical_rate"
    ]
    num_cols = len(states[0]) if states else len(known_cols)
    if num_cols > len(known_cols):
        # Add extra columns automatically
        for i in range(len(known_cols), num_cols):
            known_cols.append(f"extra_{i - len(known_cols) + 1}")

    df = pd.DataFrame(states, columns=known_cols)
    print(f"✅ Loaded {len(df)} rows with {len(df.columns)} columns.")

    # Drop rows with missing or invalid essential fields
    df = df.dropna(subset=["latitude", "longitude", "velocity"])

    # Convert numeric columns safely
    numeric_cols = ["longitude", "latitude", "baro_altitude", "velocity", "vertical_rate"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df

def sectorize(df, grid_size=2.0):
    """Divide airspace into sector grids."""
    df["lat_sector"] = (df["latitude"] // grid_size).astype(int)
    df["lon_sector"] = (df["longitude"] // grid_size).astype(int)
    df["sector_id"] = df["lat_sector"].astype(str) + "_" + df["lon_sector"].astype(str)
    return df

def aggregate_features(df):
    """Aggregate data by sector and 5-minute time windows."""
    df["timestamp"] = pd.to_datetime(df["last_contact"], unit="s", errors="coerce")
    df = df.dropna(subset=["timestamp"])
    grouped = df.groupby(["sector_id", pd.Grouper(key="timestamp", freq="5min")]).agg({
        "velocity": "mean",
        "baro_altitude": "mean",
        "icao24": "count"
    }).rename(columns={"icao24": "flight_count"}).reset_index()
    return grouped

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = load_opensky()
    if df.empty:
        print("⚠️ No data to process.")
    else:
        df = sectorize(df)
        df = aggregate_features(df)
        df.to_csv(OUT, index=False)
        print(f"✅ Processed data saved to {OUT}")
