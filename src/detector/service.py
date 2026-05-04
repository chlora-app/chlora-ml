import uuid
import datetime
import pandas as pd

from datetime import datetime
from src.logger import logger
from src.detector.model_registry import get_model
from src.detector.schemas import DetectionRequest, DetectionResponse


def detect(request: DetectionRequest) -> DetectionResponse:
    model = get_model(request.device_id)

    x = pd.DataFrame([{
        "soil_moisture": request.soil_moisture,
        "temperature": request.temperature,
        "humidity": request.humidity
    }])

    is_anomaly = model.predict(x)[0] == -1
    score = float(model.decision_function(x)[0])

    response = DetectionResponse(is_anomaly=is_anomaly, score=score)

    logger.info(
        f"log_id={uuid.uuid4()} "
        f"timestamp={datetime.now().isoformat()} "
        f"request={request.model_dump_json()} "
        f"response={response.model_dump_json()}"
    )

    return response
