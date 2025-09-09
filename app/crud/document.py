from sqlalchemy.ext.asyncio import AsyncSession
from app.models.document import DocumentChunk
from app.schemas.document import DocumentChunkCreate

async def create_document_chunk(db: AsyncSession, chunk: DocumentChunkCreate):
    db_chunk = DocumentChunk(**chunk.dict())
    db.add(db_chunk)
    await db.commit()
    await db.refresh(db_chunk)
    return db_chunk