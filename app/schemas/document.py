from pydantic import BaseModel, ConfigDict 
import uuid
from typing import List

class DocumentChunkBase(BaseModel):
    chunk_text: str
    chunk_order: int

class DocumentChunkCreate(DocumentChunkBase):
    session_id: uuid.UUID
    embedding: List[float]

class DocumentChunk(DocumentChunkBase):
    id: int
    session_id: uuid.UUID

    model_config = ConfigDict(from_attributes=True)
