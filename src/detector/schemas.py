from pydantic import BaseModel


class DetectionRequest(BaseModel):
    device_id: str
    soil_moisture: float
    temperature: float
    humidity: float


class DetectionResponse(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    anomaly_type: str | None = None
    severity: str | None = None
    detected_by: str = "isolation-forest"
    model_version: str = "1.0"
