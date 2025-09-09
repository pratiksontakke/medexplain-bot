# medexplain-bot/app/main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import medical_reports, health, sessions
from dotenv import load_dotenv
import logging
from contextlib import asynccontextmanager

# --- IMPORTS FOR DATABASE SETUP ---
from app.utils.database import engine, Base
# You MUST import your models here so SQLAlchemy's Base knows about them
from app.models import document, session 
# --- END IMPORTS ---

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- THE LIFESPAN CONTEXT MANAGER ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # This block runs ON STARTUP
    logger.info("Application startup...")
    
    async with engine.begin() as conn:
        # checkfirst=True prevents it from trying to create existing tables
        await conn.run_sync(Base.metadata.create_all, checkfirst=True)
        logger.info("Database tables checked/created.")
    
    yield # The application is now running
    
    # This block runs ON SHUTDOWN
    logger.info("Application shutdown...")


# --- INITIALIZE THE APP WITH THE LIFESPAN ---
app = FastAPI(
    title="MedExplain Bot API",
    description="AI-powered medical report simplification service",
    version="1.0.0",
    lifespan=lifespan # This is the key part
)

# --- MIDDLEWARE AND ROUTERS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(medical_reports.router, prefix="/api/v1", tags=["Medical Reports"])
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(sessions.router, prefix="/api/v1", tags=["Sessions"])

# NOTE: The old @app.on_event("startup") and @app.on_event("shutdown")
# decorators have been removed as they are replaced by the lifespan manager.