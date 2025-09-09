# MedExplain Bot - Technical Architecture & Project Structure PRD

**Document Version:** 4.0  
**Status:** Final  
**Author:** Technical Product Manager  
**Date:** September 8, 2025  
**Architecture:** LangGraph + FastAPI + OpenAI + PostgreSQL

---

## 1. Project Structure Overview

### 1.1 Complete Project Architecture

```
medexplain-bot/
├── my_agent/                    # LangGraph Agent Core
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── tools.py            # OCR, embeddings, vector search tools
│   │   ├── nodes.py            # Graph node implementations
│   │   └── state.py            # Graph state management
│   ├── __init__.py
│   └── agent.py                # Main graph construction
├── app/                        # FastAPI Application
│   ├── __init__.py
│   ├── main.py                 # FastAPI application initialization
│   ├── dependencies.py         # Shared dependencies
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── medical_reports.py  # Medical report processing endpoints
│   │   ├── health.py          # Health check endpoints
│   │   └── sessions.py        # Session management endpoints
│   ├── crud/
│   │   ├── __init__.py
│   │   ├── document.py        # Document chunk operations
│   │   ├── session.py         # Session operations
│   │   └── vector.py          # Vector database operations
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── medical_report.py  # Request/response schemas
│   │   ├── session.py         # Session schemas
│   │   └── common.py          # Shared schemas
│   ├── models/
│   │   ├── __init__.py
│   │   ├── document.py        # Document database models
│   │   └── session.py         # Session database models
│   ├── external_services/
│   │   ├── __init__.py
│   │   ├── openai_service.py  # OpenAI API integration
│   │   ├── ocr_service.py     # OCR processing service
│   │   └── langsmith_service.py # LangSmith integration
│   └── utils/
│       ├── __init__.py
│       ├── database.py        # Database utilities
│       ├── security.py        # Security utilities
│       └── validation.py      # Input validation
├── tests/
│   ├── __init__.py
│   ├── test_main.py
│   ├── test_medical_reports.py
│   ├── test_agents.py         # LangGraph agent tests
│   └── test_integration.py    # End-to-end integration tests
├── .env                       # Environment variables
├── requirements.txt           # Python dependencies
├── langgraph.json            # LangGraph configuration
├── .gitignore
├── docker-compose.yml        # PostgreSQL + pgvector setup
├── alembic.ini              # Database migrations
├── alembic/                 # Migration scripts
└── README.md
```

---

## 2. LangGraph Agent Architecture

### 2.1 Core Agent Structure (`my_agent/`)

#### **State Definition (`my_agent/utils/state.py`)**

```python
from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import MessagesState

class MedExplainState(MessagesState):
    """
    Comprehensive state for medical report explanation workflow
    """
    # Input data
    uploaded_image: Optional[bytes]
    user_question: str
    session_id: str
    
    # Processing stages
    extracted_text: Optional[str]
    document_chunks: List[str]
    embeddings_created: bool
    
    # Retrieval results
    retrieved_chunks: List[Dict[str, Any]]
    relevance_scores: List[float]
    retrieval_grade: str  # "relevant" | "irrelevant"
    
    # Query optimization
    original_question: str
    optimized_question: Optional[str]
    optimization_attempts: int
    max_optimization_attempts: int
    
    # Generation results
    explanation: Optional[str]
    confidence_score: Optional[float]
    sources_used: List[str]
    
    # Workflow control
    workflow_stage: str  # "processing" | "retrieving" | "generating" | "complete"
    error_state: Optional[str]
    should_retry: bool
```

#### **Graph Tools (`my_agent/utils/tools.py`)**

**Tool Categories:**
1. **OCR Tools**: Image preprocessing and text extraction
2. **Embedding Tools**: OpenAI embedding generation and management
3. **Vector Search Tools**: PostgreSQL pgvector operations
4. **Validation Tools**: Content safety and medical relevance checking

```python
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
import pytesseract
from PIL import Image
import psycopg2
from pgvector.psycopg2 import register_vector

@tool
def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extract text from medical report image using OCR
    
    Args:
        image_bytes: Raw image data
        
    Returns:
        Extracted text content
    """

@tool
def create_embeddings(text_chunks: List[str]) -> List[List[float]]:
    """
    Generate OpenAI embeddings for text chunks
    
    Args:
        text_chunks: List of document chunks
        
    Returns:
        List of embedding vectors
    """

@tool
def vector_similarity_search(query: str, session_id: str, top_k: int = 5) -> List[Dict]:
    """
    Perform similarity search in PostgreSQL vector database
    
    Args:
        query: Search query
        session_id: Current session identifier
        top_k: Number of results to return
        
    Returns:
        List of relevant document chunks with metadata
    """

@tool
def validate_medical_content(text: str) -> bool:
    """
    Validate that content appears to be medical in nature
    
    Args:
        text: Content to validate
        
    Returns:
        Boolean indicating if content is medical
    """
```

#### **Graph Nodes (`my_agent/utils/nodes.py`)**

**Node Implementation Strategy:**

```python
from my_agent.utils.state import MedExplainState
from my_agent.utils.tools import (
    extract_text_from_image, 
    create_embeddings, 
    vector_similarity_search,
    validate_medical_content
)

def ocr_processing_node(state: MedExplainState) -> MedExplainState:
    """
    Node 1: Extract text from uploaded medical report
    
    Process:
    1. Validate image format and quality
    2. Apply OCR preprocessing (contrast, denoising)
    3. Extract text using Pytesseract
    4. Validate extracted content is medical
    
    Updates state: extracted_text, workflow_stage
    """

def document_embedding_node(state: MedExplainState) -> MedExplainState:
    """
    Node 2: Create document chunks and embeddings
    
    Process:
    1. Split extracted text into semantic chunks
    2. Generate OpenAI embeddings for each chunk
    3. Store chunks and embeddings in PostgreSQL
    4. Mark embeddings as created
    
    Updates state: document_chunks, embeddings_created
    """

def retrieval_node(state: MedExplainState) -> MedExplainState:
    """
    Node 3: Retrieve relevant document chunks
    
    Process:
    1. Generate embedding for user question
    2. Perform vector similarity search
    3. Retrieve top-k relevant chunks
    4. Calculate relevance scores
    
    Updates state: retrieved_chunks, relevance_scores
    """

def relevance_grading_node(state: MedExplainState) -> MedExplainState:
    """
    Node 4: Grade retrieved chunks for relevance
    
    Process:
    1. Use GPT-4 to evaluate chunk relevance
    2. Apply structured output parsing
    3. Determine if retrieval is sufficient
    4. Set retry flag if needed
    
    Updates state: retrieval_grade, should_retry
    """

def query_optimization_node(state: MedExplainState) -> MedExplainState:
    """
    Node 5: Optimize query for better retrieval
    
    Process:
    1. Analyze why current query failed
    2. Use GPT-4 to reformulate question
    3. Incorporate medical terminology
    4. Track optimization attempts
    
    Updates state: optimized_question, optimization_attempts
    """

def answer_generation_node(state: MedExplainState) -> MedExplainState:
    """
    Node 6: Generate patient-friendly explanation
    
    Process:
    1. Construct context from relevant chunks
    2. Apply medical translation prompt
    3. Generate explanation with GPT-4
    4. Add safety disclaimers
    5. Calculate confidence score
    
    Updates state: explanation, confidence_score, sources_used
    """
```

#### **Main Agent (`my_agent/agent.py`)**

**Graph Construction Logic:**

```python
from langgraph.graph import StateGraph, END
from my_agent.utils.state import MedExplainState
from my_agent.utils.nodes import (
    ocr_processing_node,
    document_embedding_node,
    retrieval_node,
    relevance_grading_node,
    query_optimization_node,
    answer_generation_node
)

def create_medexplain_graph():
    """
    Construct the main MedExplain workflow graph
    
    Graph Flow:
    1. OCR Processing → Document Embedding
    2. Document Embedding → Retrieval
    3. Retrieval → Relevance Grading
    4. Relevance Grading → [Answer Generation | Query Optimization]
    5. Query Optimization → Retrieval (loop)
    6. Answer Generation → END
    """
    
    # Initialize the state graph
    workflow = StateGraph(MedExplainState)
    
    # Add nodes
    workflow.add_node("ocr_processing", ocr_processing_node)
    workflow.add_node("document_embedding", document_embedding_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("relevance_grading", relevance_grading_node)
    workflow.add_node("query_optimization", query_optimization_node)
    workflow.add_node("answer_generation", answer_generation_node)
    
    # Define the workflow edges
    workflow.set_entry_point("ocr_processing")
    
    workflow.add_edge("ocr_processing", "document_embedding")
    workflow.add_edge("document_embedding", "retrieval")
    workflow.add_edge("retrieval", "relevance_grading")
    
    # Conditional routing after relevance grading
    workflow.add_conditional_edges(
        "relevance_grading",
        decide_next_step,
        {
            "generate": "answer_generation",
            "optimize": "query_optimization",
            "end": END
        }
    )
    
    # Loop back from query optimization to retrieval
    workflow.add_edge("query_optimization", "retrieval")
    workflow.add_edge("answer_generation", END)
    
    return workflow.compile()

def decide_next_step(state: MedExplainState) -> str:
    """
    Routing logic for the workflow
    
    Returns:
        "generate": If retrieved chunks are relevant
        "optimize": If chunks are irrelevant and can retry
        "end": If max optimization attempts reached
    """
    if state.retrieval_grade == "relevant":
        return "generate"
    elif state.optimization_attempts < state.max_optimization_attempts:
        return "optimize"
    else:
        return "end"
```

---

## 3. FastAPI Application Architecture

### 3.1 Application Structure (`app/`)

#### **Main Application (`app/main.py`)**

```python
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from app.routers import medical_reports, health, sessions
from app.dependencies import get_database, get_langsmith_client
from app.utils.database import init_db
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MedExplain Bot API",
    description="AI-powered medical report simplification service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Security middleware
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://medexplain.com"],  # Configure for production
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Include routers
app.include_router(medical_reports.router, prefix="/api/v1", tags=["medical-reports"])
app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(sessions.router, prefix="/api/v1", tags=["sessions"])

@app.on_event("startup")
async def startup_event():
    """Initialize database and services on startup"""
    await init_db()
    logger.info("MedExplain Bot API started successfully")

@app.on_event("shutdown") 
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("MedExplain Bot API shutting down")
```

#### **Medical Reports Router (`app/routers/medical_reports.py`)**

**Primary API Endpoints:**

```python
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from app.schemas.medical_report import ExplainReportRequest, ExplainReportResponse
from app.crud.session import create_session, get_session
from app.external_services.langsmith_service import trace_request
from my_agent.agent import create_medexplain_graph
import uuid

router = APIRouter()

# Initialize the LangGraph agent
medexplain_graph = create_medexplain_graph()

@router.post("/explain-report", response_model=ExplainReportResponse)
async def explain_medical_report(
    file: UploadFile = File(..., description="Medical report image (.png, .jpg, .jpeg)"),
    question: str = Form(..., max_length=500, description="Patient question about the report"),
    session_id: str = Form(default_factory=lambda: str(uuid.uuid4())),
    db = Depends(get_database)
):
    """
    Main endpoint for medical report explanation
    
    Process Flow:
    1. Validate uploaded file and question
    2. Create or retrieve session
    3. Initialize LangGraph state
    4. Execute graph workflow
    5. Return explanation with metadata
    """
    
    # Input validation
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read image data
    image_data = await file.read()
    
    # Initialize graph state
    initial_state = {
        "uploaded_image": image_data,
        "user_question": question,
        "session_id": session_id,
        "original_question": question,
        "optimization_attempts": 0,
        "max_optimization_attempts": 3,
        "workflow_stage": "processing",
        "embeddings_created": False,
        "should_retry": False
    }
    
    # Execute graph with LangSmith tracing
    with trace_request(session_id, "explain_report"):
        result = await medexplain_graph.ainvoke(initial_state)
    
    # Format response
    return ExplainReportResponse(
        success=True,
        data={
            "explanation": result.get("explanation", ""),
            "confidence_score": result.get("confidence_score", 0.0),
            "sources_used": result.get("sources_used", []),
            "disclaimer": "This explanation is based solely on your uploaded report...",
            "session_id": session_id
        },
        metadata={
            "processing_time_ms": result.get("processing_time", 0),
            "workflow_stage": result.get("workflow_stage", "complete"),
            "optimization_attempts": result.get("optimization_attempts", 0)
        }
    )

@router.post("/session/{session_id}/follow-up")
async def follow_up_question(
    session_id: str,
    question: str = Form(..., max_length=500),
    db = Depends(get_database)
):
    """
    Follow-up questions using existing session data
    
    Benefits:
    - Reuses existing document chunks and embeddings
    - Faster response times
    - Maintains context
    """
```

#### **Session Management (`app/routers/sessions.py`)**

```python
from fastapi import APIRouter, Depends, HTTPException
from app.crud.session import get_session, delete_session, get_session_documents
from app.schemas.session import SessionResponse, SessionDocumentsResponse

router = APIRouter()

@router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session_info(session_id: str, db = Depends(get_database)):
    """Get session information and processing status"""

@router.delete("/session/{session_id}")
async def delete_session_data(session_id: str, db = Depends(get_database)):
    """Manually delete session data (cleanup)"""

@router.get("/session/{session_id}/documents", response_model=SessionDocumentsResponse)
async def get_session_documents(session_id: str, db = Depends(get_database)):
    """Retrieve document chunks for debugging purposes"""
```

### 3.2 Data Models & Schemas

#### **Database Models (`app/models/`)**

**Document Model (`app/models/document.py`):**
```python
from sqlalchemy import Column, Integer, String, Text, DateTime, UUID
from sqlalchemy.ext.declarative import declarative_base
from pgvector.sqlalchemy import Vector
import datetime

Base = declarative_base()

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True)
    session_id = Column(UUID, nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(1536))  # OpenAI ada-002 dimension
    chunk_order = Column(Integer, nullable=False)
    metadata = Column(JSON)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class ProcessingSession(Base):
    __tablename__ = "processing_sessions"
    
    session_id = Column(UUID, primary_key=True)
    original_filename = Column(String(255))
    processing_status = Column(String(50), default="processing")
    total_chunks = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime, default=lambda: datetime.datetime.utcnow() + datetime.timedelta(hours=1))
```

#### **API Schemas (`app/schemas/medical_report.py`):**
```python
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime

class ExplainReportRequest(BaseModel):
    question: str = Field(..., max_length=500, description="Patient question about the report")
    session_id: Optional[str] = Field(None, description="Optional session ID for follow-up questions")

class ExplainReportResponse(BaseModel):
    success: bool
    data: Dict[str, Any] = Field(..., example={
        "explanation": "Your chest X-ray shows normal lung fields...",
        "confidence_score": 0.85,
        "sources_used": ["chunk_1", "chunk_2"],
        "disclaimer": "This explanation is based solely on your report...",
        "session_id": "uuid-string"
    })
    metadata: Dict[str, Any] = Field(..., example={
        "processing_time_ms": 3500,
        "workflow_stage": "complete",
        "optimization_attempts": 1
    })
    error: Optional[Dict[str, str]] = None

    @validator('data')
    def validate_explanation_present(cls, v):
        if not v.get('explanation'):
            raise ValueError('explanation must be present in successful responses')
        return v
```

---

## 4. External Services Integration

### 4.1 OpenAI Service (`app/external_services/openai_service.py`)

**Service Architecture:**
```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
import openai
import asyncio
from typing import List, Dict

class OpenAIService:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-2024-04-09",
            temperature=0.1,
            max_tokens=1000,
            timeout=30
        )
        
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            timeout=30
        )
    
    async def generate_explanation(self, context: str, question: str) -> Dict[str, Any]:
        """Generate patient-friendly explanation using GPT-4"""
        
    async def grade_document_relevance(self, documents: List[str], question: str) -> str:
        """Grade retrieved documents for relevance"""
        
    async def optimize_query(self, original_query: str, failed_context: str) -> str:
        """Reformulate query for better retrieval results"""
```

### 4.2 LangSmith Integration (`app/external_services/langsmith_service.py`)

**Observability Setup:**
```python
from langsmith import Client, traceable
from contextlib import contextmanager
import os

class LangSmithService:
    def __init__(self):
        self.client = Client(
            api_key=os.getenv("LANGSMITH_API_KEY"),
            api_url=os.getenv("LANGSMITH_API_URL", "https://api.smith.langchain.com")
        )
    
    @contextmanager
    def trace_request(self, session_id: str, operation: str):
        """Context manager for tracing LangGraph executions"""
        
    def log_user_feedback(self, session_id: str, rating: int, comments: str = ""):
        """Log user feedback for continuous improvement"""
```

---

## 5. Configuration & Environment

### 5.1 Environment Configuration (`.env`)

```bash
# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-key
OPENAI_MODEL=gpt-4-turbo-2024-04-09
OPENAI_EMBEDDING_MODEL=text-embedding-ada-002

# PostgreSQL + pgvector Configuration
DATABASE_URL=postgresql://user:password@localhost:5432/medexplain
POSTGRES_USER=medexplain_user
POSTGRES_PASSWORD=secure_password
POSTGRES_DB=medexplain_db

# LangSmith Configuration
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=medexplain-production
LANGSMITH_TRACING=true

# Application Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG_MODE=false
LOG_LEVEL=INFO

# Security Configuration
SECRET_KEY=your-secret-key-here
ALLOWED_HOSTS=medexplain.com,localhost
SESSION_TIMEOUT_HOURS=1
```

### 5.2 LangGraph Configuration (`langgraph.json`)

```json
{
  "dependencies": [
    "langchain",
    "langchain-openai", 
    "langchain-community",
    "langgraph",
    "langsmith"
  ],
  "graphs": {
    "medexplain_agent": {
      "path": "my_agent.agent",
      "class": "create_medexplain_graph"
    }
  },
  "env": ".env",
  "python_version": "3.11"
}
```

---

## 6. Testing Strategy

### 6.1 Test Structure (`tests/`)

**Agent Testing (`tests/test_agents.py`):**
```python
import pytest
from my_agent.agent import create_medexplain_graph
from my_agent.utils.state import MedExplainState

@pytest.fixture
def sample_medical_state():
    return {
        "uploaded_image": b"fake_image_data",
        "user_question": "What does this X-ray show?",
        "session_id": "test-session-123",
        # ... other state fields
    }

def test_complete_workflow(sample_medical_state):
    """Test end-to-end graph execution"""
    
def test_retrieval_grading_node():
    """Test document relevance grading"""
    
def test_query_optimization_loop():
    """Test query reformulation and retry logic"""
```

**Integration Testing (`tests/test_integration.py`):**
```python
def test_api_to_agent_integration():
    """Test FastAPI → LangGraph integration"""
    
def test_database_vector_operations():
    """Test PostgreSQL pgvector operations"""
    
def test_openai_service_integration():
    """Test OpenAI API integration"""
```

---

## 7. Deployment & Infrastructure

### 7.1 Docker Configuration (`docker-compose.yml`)

```yaml
version: '3.8'
services:
  postgres:
    image: pgvector/pgvector:pg15
    environment:
      POSTGRES_DB: medexplain_db
      POSTGRES_USER: medexplain_user  
      POSTGRES_PASSWORD: secure_password
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://medexplain_user:secure_password@postgres:5432/medexplain_db
    depends_on:
      - postgres
    volumes:
      - ./app:/app
      - ./my_agent:/my_agent

volumes:
  postgres_data:
```

### 7.2 Production Considerations

**Scalability:**
- Horizontal scaling of FastAPI instances
- PostgreSQL read replicas for vector search
- OpenAI API rate limiting and cost optimization

**Monitoring:**
- LangSmith for AI workflow observability  
- Database performance monitoring
- API response time and error rate tracking

**Security:**
- Environment-specific configuration
- API key rotation procedures
- Data retention and cleanup policies

---

This comprehensive PRD provides a complete technical blueprint for implementing MedExplain Bot using the specified LangGraph agent structure integrated with a production-ready FastAPI application architecture.