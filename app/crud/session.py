# medexplain-bot/app/crud/session.py

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from . import document as crud_document
from app.models.session import ProcessingSession
from app.models.document import DocumentChunk
from app.schemas.session import SessionCreate
import uuid
from typing import Optional, List

async def get_session(db: AsyncSession, session_id: uuid.UUID) -> Optional[ProcessingSession]:
    """
    Retrieve a session by its UUID.
    """
    result = await db.execute(select(ProcessingSession).where(ProcessingSession.session_id == session_id))
    return result.scalars().first()

async def create_session(db: AsyncSession, session: SessionCreate) -> ProcessingSession:
    """
    Create a new processing session in the database.
    """
    db_session = ProcessingSession(**session.dict())
    db.add(db_session)
    await db.commit()
    await db.refresh(db_session)
    return db_session

async def delete_session(db: AsyncSession, session_id: uuid.UUID) -> bool:
    """
    Delete a session and all its associated document chunks.
    """
    session = await get_session(db, session_id)
    if not session:
        return False
    
    # First, delete associated document chunks
    await db.execute(
        DocumentChunk.__table__.delete().where(DocumentChunk.session_id == session_id)
    )
    
    # Then, delete the session itself
    await db.delete(session)
    await db.commit()
    return True

async def get_session_documents(db: AsyncSession, session_id: uuid.UUID) -> List[DocumentChunk]:
    """
    Retrieve all document chunks associated with a specific session.
    """
    result = await db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.session_id == session_id)
        .order_by(DocumentChunk.chunk_order)
    )
    return result.scalars().all()
    