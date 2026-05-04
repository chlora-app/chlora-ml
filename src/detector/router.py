from fastapi import APIRouter, HTTPException

from src.detector import service
from src.detector.schemas import DetectionRequest, DetectionResponse

router = APIRouter()


@router.post("/detect")
async def detect_anomaly(request: DetectionRequest) -> DetectionResponse:
    try:
        return service.detect(request)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
