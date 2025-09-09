# medexplain-bot/app/routers/sessions.py

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from app.crud import session as crud_session
from app.schemas.session import SessionResponse, SessionDocumentsResponse
from app.schemas.common import Message
from app.dependencies import get_database
import uuid

router = APIRouter()

@router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session_info(session_id: uuid.UUID, db: AsyncSession = Depends(get_database)):
    """
    Get detailed information about a specific processing session.
    """
    db_session = await crud_session.get_session(db, session_id=session_id)
    if db_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return SessionResponse(success=True, data=db_session)

@router.delete("/session/{session_id}", response_model=Message)
async def delete_session_data(session_id: uuid.UUID, db: AsyncSession = Depends(get_database)):
    """
    Delete a session and all its associated data, including document chunks
    and embeddings. This is useful for data cleanup and privacy.
    """
    deleted = await crud_session.delete_session(db, session_id=session_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return Message(detail="Session and all associated data deleted successfully")

@router.get("/session/{session_id}/documents", response_model=SessionDocumentsResponse)
async def get_documents_for_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_database)):
    """
    Retrieve all the processed document chunks for a given session.
    Useful for debugging the OCR and chunking process.
    """
    # First, check if the session exists
    session_exists = await crud_session.get_session(db, session_id=session_id)
    if not session_exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
        
    documents = await crud_session.get_session_documents(db, session_id=session_id)
    return SessionDocumentsResponse(
        success=True,
        session_id=session_id,
        document_count=len(documents),
        documents=documents
    )