import requests
import json
from datetime import datetime
import os

def fetch_opensky_data(hours=1, out_file="data/raw/opensky.json"):
    """Fetch flight data from OpenSky Network API for the past `hours`."""
    print("🚀 Starting OpenSky data ingestion...")
    try:
        end_time = int(datetime.utcnow().timestamp())
        start_time = end_time - int(hours * 3600)
        url = f"https://opensky-network.org/api/states/all?begin={start_time}&end={end_time}"
        print(f"📡 Fetching from: {url}")

        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        response = requests.get(url, timeout=30)
        print(f"🌐 HTTP Response: {response.status_code}")

        if response.status_code != 200:
            print("❌ Failed to fetch data. Try again later.")
            return

        data = response.json()
        if not data or "states" not in data or data["states"] is None:
            print("⚠️ No flight data returned from OpenSky.")
            return

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"✅ Data saved successfully: {out_file}")
        print(f"💾 File size: {os.path.getsize(out_file)} bytes")

    except Exception as e:
        print("❌ Error:", str(e))

if __name__ == "__main__":
    fetch_opensky_data(hours=1)
