from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

class HealthCheck(BaseModel):
    status: str

@router.get("/health", response_model=HealthCheck)
def health_check():
    return {"status": "ok"}