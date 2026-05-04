import joblib
from pathlib import Path

_cache: dict = {}

MODELS_DIR = Path(__file__).parent / "models"


def get_model(device_id: str):
    if device_id not in _cache:
        path = MODELS_DIR / f"{device_id}.pkl"

        if not path.exists():
            raise FileNotFoundError(f"Model not found for device: {device_id}")

        _cache[device_id] = joblib.load(path)

    return _cache[device_id]