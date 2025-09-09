from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import StateGraph, END, MessagesState

class MedExplainState(TypedDict):
    """
    Comprehensive state for medical report explanation workflow
    """
    # Input data
    uploaded_image: bytes
    user_question: str
    session_id: str

    # Processing stages
    extracted_text: Optional[str]
    document_chunks: List[str]
    embeddings_created: bool

    # Retrieval results
    retrieved_chunks: List[Dict[str, Any]]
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
    error_state: Optional[str]