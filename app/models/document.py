from sqlalchemy import Column, Integer, String, Text, DateTime, UUID as UUID_Type, JSON
from pgvector.sqlalchemy import Vector
import datetime
from app.utils.database import Base
import uuid

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(UUID_Type(as_uuid=True), nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(768))
    chunk_order = Column(Integer, nullable=False)
    metadata_ = Column(JSON)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)