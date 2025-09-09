# medexplain-bot/app/dependencies.py

from app.utils.database import AsyncSessionLocal
from app.external_services.langsmith_service import LangSmithService

# Database Dependency
async def get_database():
    """
    Dependency that provides an async database session.
    Ensures the session is always closed after the request.
    """
    async with AsyncSessionLocal() as session:
        yield session

# LangSmith Service Dependency
def get_langsmith_client() -> LangSmithService:
    """
    Dependency that provides a LangSmith service client instance.
    """
    return LangSmithService()