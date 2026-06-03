"""
Training script - Isolation Forest (global model)
==================================================
Usage:
    python src/train/train.py --csv src/train/data/telemetry.csv

Output:
    src/detector/models/chlora_iforest_v1.pkl       (Pipeline: StandardScaler + IsolationForest)
    src/detector/models/chlora_iforest_v1.meta.json (model metadata)

Note:
    All devices are trained together because data was collected in the same
    environment under the same controlled conditions (same plant species, age,
    and enclosure). Per-device models are deferred as future work.

    battery_level is intentionally excluded from features — it reflects
    device health, not environmental/plant anomalies.
"""

import json
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── Model identity ────────────────────────────────────────────────────────────
MODEL_IDENTITY = "chlora_iforest_v1"

# ── Training config ───────────────────────────────────────────────────────────
FEATURES = ["soil_moisture", "temperature", "humidity"]
CONTAMINATION = 0.025
SEVERITY_THRESHOLDS = {"high": -0.07, "medium": -0.04}

MODELS_DIR = Path("src/detector/models")
MODEL_PATH = MODELS_DIR / f"{MODEL_IDENTITY}.pkl"
META_PATH = MODELS_DIR / f"{MODEL_IDENTITY}.meta.json"


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in CSV: {missing}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-layer cleaning strategy:
      Layer 1 — drop rows flagged is_valid=False by the rule-based validator
      Layer 2 — range filter + data quality filter (device_id, battery_level)
    """
    original_len = len(df)

    # Layer 1: rule-based validator flag
    if "is_valid" in df.columns:
        df = df[df["is_valid"] == True]
        print(f"[CLEAN] after is_valid filter : {len(df)} rows")

    # Layer 2: conservative physical range + data quality filter
    df = df[
        df["soil_moisture"].between(45, 100) &
        df["temperature"].between(15, 40) &
        df["humidity"].between(40, 100) &
        (df["device_id"] != "sensor-test") &
        (df["battery_level"] > 0)
    ]
    print(f"[CLEAN] after range filter     : {len(df)} rows")

    removed = original_len - len(df)
    print(f"[CLEAN] total removed          : {removed} rows ({removed / original_len * 100:.2f}%)")
    return df


def classify(score: float, prediction: int) -> tuple[str, str]:
    """
    Classify an anomaly score into a severity level.

    Thresholds are calibrated from the actual dataset score range:
        min = -0.0962, max = 0.2304
    Effective anomaly range: 0 to -0.0962
        low    :  0.000 to -0.040
        medium : -0.040 to -0.070
        high   : -0.070 to -0.096
    """
    if prediction == 1:
        return "none", "normal"

    if score < SEVERITY_THRESHOLDS["high"]:
        return "sensor_anomaly", "high"
    elif score < SEVERITY_THRESHOLDS["medium"]:
        return "sensor_anomaly", "medium"
    else:
        return "sensor_anomaly", "low"


def train(df: pd.DataFrame) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    subset = df[FEATURES].dropna()
    print(f"[TRAIN] {MODEL_IDENTITY} — {len(subset)} rows from all devices")

    if len(subset) < 10:
        raise ValueError(f"Insufficient data for training ({len(subset)} rows)")

    model = Pipeline([
        ("scaler",  StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=100,
            contamination=CONTAMINATION,
            random_state=42,
        ))
    ])
    model.fit(subset)

    # Post-training diagnostics
    scores = model.decision_function(subset)
    predictions = model.predict(subset)
    n_anomaly = (predictions == -1).sum()
    print(f"[DIAG] anomaly rate         : {n_anomaly}/{len(subset)} ({n_anomaly / len(subset) * 100:.2f}%)")
    print(f"[DIAG] score  mean={scores.mean():.4f}  std={scores.std():.4f}  "
          f"min={scores.min():.4f}  max={scores.max():.4f}")

    # Severity distribution
    severity_counts = {"high": 0, "medium": 0, "low": 0}
    for _, severity in [classify(s, p) for s, p in zip(scores, predictions)]:
        if severity in severity_counts:
            severity_counts[severity] += 1
    print(f"[DIAG] severity distribution : "
          f"high={severity_counts['high']}  "
          f"medium={severity_counts['medium']}  "
          f"low={severity_counts['low']}")

    # Save model
    joblib.dump(model, MODEL_PATH)
    print(f"[SAVED] {MODEL_PATH}")

    # Save metadata
    metadata = {
        "model_version": pd.Timestamp.now().strftime("%Y%m%d%H%M"),
        "detected_by": MODEL_IDENTITY,
        "trained_at": pd.Timestamp.now().isoformat(),
        "n_samples": len(subset),
        "contamination": CONTAMINATION,
        "features": FEATURES,
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "severity_thresholds": SEVERITY_THRESHOLDS,
    }
    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVED] {META_PATH}")


def main():
    parser = argparse.ArgumentParser(description=f"Train {MODEL_IDENTITY} Isolation Forest model")
    parser.add_argument("--csv", required=True, help="Path to telemetry CSV file")
    args = parser.parse_args()

    print(f"Loading data from : {args.csv}")
    df = load_data(args.csv)
    print(f"Total rows        : {len(df)}")

    df = clean_data(df)
    train(df)
    print("Training completed.")


if __name__ == "__main__":
    main()