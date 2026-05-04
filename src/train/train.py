"""
Training script - Isolation Forest per device_id
=================================================
Usage:
    python train/train.py --csv data/telemetry.csv

Output:
    src/detector/models/{device_id}.pkl  (one file per device)
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["soil_moisture", "temperature", "humidity"]
MODELS_DIR = Path("src/detector/models")


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Column not found in CSV: {missing}")

    if "device_id" not in df.columns:
        raise ValueError("Column 'device_id' not in CSV")

    return df


def train_per_device(df: pd.DataFrame) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device_ids = df["device_id"].unique()
    print(f"Device found: {list(device_ids)}")

    for device_id in device_ids:
        subset = df[df["device_id"] == device_id][FEATURES].dropna()

        if len(subset) < 10:
            print(f"[SKIP] {device_id} — insufficient data ({len(subset)} row)")
            continue

        print(f"[TRAIN] {device_id} — {len(subset)} row")

        model = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=42,
        )
        model.fit(subset)

        output_path = MODELS_DIR / f"{device_id}.pkl"
        joblib.dump(model, output_path)
        print(f"[SAVED] {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Isolation Forest per device_id")
    parser.add_argument("--csv", required=True, help="Path to CSV telemetry file")
    args = parser.parse_args()

    print(f"Loading data from: {args.csv}")
    df = load_data(args.csv)
    print(f"Total row: {len(df)}")

    train_per_device(df)
    print("Training completed.")


if __name__ == "__main__":
    main()
