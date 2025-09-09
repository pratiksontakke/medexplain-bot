# medexplain-bot/app/crud/vector.py

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.models.document import DocumentChunk
from app.external_services.gemini_service import gemini_service
import uuid
from typing import List, Dict, Any

async def vector_similarity_search(db: AsyncSession, query: str, session_id: uuid.UUID, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search in PostgreSQL using the pgvector extension.
    This function finds the most relevant document chunks for a given query.
    
    Args:
        db: The async database session.
        query: The user's question or search query.
        session_id: The ID of the current session to search within.
        top_k: The number of top results to return.
        
    Returns:
        A list of dictionaries, where each dictionary contains the chunk text
        and its relevance score (distance).
    """
    # 1. Generate the embedding for the user's query
    query_embedding = await gemini_service.embeddings_model.aembed_query(query)

    # 2. Construct the SQL query using SQLAlchemy
    # The `<->` operator calculates the cosine distance in pgvector.
    # A lower distance means higher similarity.
    stmt = (
        select(
            DocumentChunk.chunk_text,
            DocumentChunk.chunk_order,
            DocumentChunk.embedding.l2_distance(query_embedding).label("distance")
        )
        .where(DocumentChunk.session_id == session_id)
        .order_by("distance")
        .limit(top_k)
    )

    # 3. Execute the query
    result = await db.execute(stmt)
    docs = result.all()

    # 4. Format the results
    return [
        {
            "text": doc.chunk_text,
            "order": doc.chunk_order,
            "score": doc.distance
        } for doc in docs
    ]