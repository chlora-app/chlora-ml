import json
import joblib
from pathlib import Path

_cache: dict = {}

MODELS_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODELS_DIR / "chlora_iforest_v1.pkl"
META_PATH = MODELS_DIR / "chlora_iforest_v1.meta.json"


def get_model():
    if "chlora_iforest_v1" not in _cache:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Isolation Forest model not found: {MODEL_PATH}")

        meta = {}
        if META_PATH.exists():
            with open(META_PATH) as f:
                meta = json.load(f)

        _cache["chlora_iforest_v1"] = {
            "model": joblib.load(MODEL_PATH),
            "meta":  meta,
        }

    return _cache["chlora_iforest_v1"]
