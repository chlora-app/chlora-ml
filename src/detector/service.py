import uuid
from datetime import datetime

import pandas as pd

from src.logger import logger
from src.detector.model_registry import get_model
from src.detector.schemas import DetectionRequest, DetectionResponse


def detect(request: DetectionRequest) -> DetectionResponse:
    entry = get_model()
    model = entry["model"]
    meta = entry["meta"]

    x = pd.DataFrame([{
        "soil_moisture": request.soil_moisture,
        "temperature":   request.temperature,
        "humidity":      request.humidity,
    }])

    is_anomaly = model.predict(x)[0] == -1
    score = float(model.decision_function(x)[0])

    thresholds = meta.get("severity_thresholds", {"high": -0.07, "medium": -0.04})

    anomaly_type = _determine_anomaly_type(request)
    detected_by = meta.get("detected_by")

    response = DetectionResponse(
        is_anomaly=is_anomaly,
        anomaly_score=score,
        anomaly_type=anomaly_type if is_anomaly else None,
        severity=_determine_severity(score, thresholds) if is_anomaly else None,
        detected_by=meta.get("detected_by", detected_by),
        model_version=meta.get("model_version", "unknown"),
    )

    logger.info(
        f"log_id={uuid.uuid4()} "
        f"timestamp={datetime.now().isoformat()} "
        f"request={request.model_dump_json()} "
        f"response={response.model_dump_json()}"
    )

    return response


def _determine_severity(score: float, thresholds: dict) -> str:
    if score < thresholds["high"]:
        return "HIGH"
    elif score < thresholds["medium"]:
        return "MEDIUM"
    else:
        return "LOW"


def _determine_anomaly_type(request: DetectionRequest) -> str:
    issues = []

    if not 60 <= request.soil_moisture <= 90:
        issues.append("SOIL_MOISTURE")
    if not 25 <= request.temperature <= 32:
        issues.append("TEMPERATURE")
    if not 60 <= request.humidity <= 90:
        issues.append("HUMIDITY")

    if len(issues) == 0:
        return "MULTIVARIATE_ANOMALY"
    elif len(issues) == 1:
        return f"{issues[0]}_ANOMALY"
    else:
        return "MULTIPLE_ANOMALY"
