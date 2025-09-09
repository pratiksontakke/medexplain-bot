from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any

class ExplainReportResponseData(BaseModel):
    explanation: str
    confidence_score: Optional[float]
    sources_used: List[str]
    disclaimer: str
    session_id: str

class ExplainReportResponseMetadata(BaseModel):
    processing_time_ms: int
    workflow_stage: str
    optimization_attempts: int

class ExplainReportResponse(BaseModel):
    success: bool
    data: Optional[ExplainReportResponseData] = None
    error: Optional[Dict[str, str]] = None