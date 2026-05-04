from pydantic import BaseModel


class DetectionRequest(BaseModel):
    device_id: str
    soil_moisture: float
    temperature: float
    humidity: float


class DetectionResponse(BaseModel):
    is_anomaly: bool = False
    score: float = 0.0
