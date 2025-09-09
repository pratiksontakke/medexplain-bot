# medexplain-bot/app/schemas/session.py

from pydantic import BaseModel
from typing import List, Optional
import uuid
from datetime import datetime
from .document import DocumentChunk

class SessionBase(BaseModel):
    original_filename: Optional[str] = None
    processing_status: str = "processing"

class SessionCreate(SessionBase):
    session_id: uuid.UUID
    original_filename: str

class Session(SessionBase):
    session_id: uuid.UUID
    total_chunks: int
    created_at: datetime
    expires_at: datetime

    class Config:
        orm_mode = True # Allows Pydantic to read data from ORM models

class SessionResponse(BaseModel):
    success: bool
    data: Optional[Session] = None
    error: Optional[str] = None

class SessionDocumentsResponse(BaseModel):
    success: bool
    session_id: uuid.UUID
    document_count: int
    documents: List[DocumentChunk]