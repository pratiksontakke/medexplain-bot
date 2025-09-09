from sqlalchemy import Column, Integer, String, DateTime, UUID as UUID_Type
import datetime
from app.utils.database import Base
import uuid

class ProcessingSession(Base):
    __tablename__ = "processing_sessions"

    session_id = Column(UUID_Type(as_uuid=True), primary_key=True, default=uuid.uuid4)
    original_filename = Column(String(255))
    processing_status = Column(String(50), default="processing")
    total_chunks = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime, default=lambda: datetime.datetime.utcnow() + datetime.timedelta(hours=1))