from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession # <-- NEW: Import AsyncSession
from app.schemas.medical_report import ExplainReportResponse, ExplainReportResponseData, ExplainReportResponseMetadata
from my_agent.agent import create_medexplain_graph
import uuid
import time

# --- NEW: Import dependencies and CRUD functions ---
from app.dependencies import get_database
from app.crud import session as crud_session
from app.schemas.session import SessionCreate
# --- END NEW IMPORTS ---


router = APIRouter()

# Initialize the LangGraph agent once
medexplain_graph = create_medexplain_graph()

@router.post("/explain-report", response_model=ExplainReportResponse)
async def explain_medical_report(
    db: AsyncSession = Depends(get_database), # <-- NEW: Add database dependency
    file: UploadFile = File(...),
    question: str = Form(...),
):
    """
    Main endpoint for medical report explanation.
    """
    start_time = time.time()
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File must be an image.")
    
    image_data = await file.read()
    session_id = uuid.uuid4() # <-- NEW: Generate a UUID object, not a string yet
    
    # --- NEW: Create the session record in the database ---
    session_data = SessionCreate(
        session_id=session_id,
        original_filename=file.filename
    )
    await crud_session.create_session(db, session_data)
    # --- END NEW SECTION ---
    
    initial_state = {
        "uploaded_image": image_data,
        "user_question": question,
        "session_id": str(session_id), # <-- Now convert UUID to string for the agent
        "original_question": question,
        "optimization_attempts": 0,
        "max_optimization_attempts": 2,
        "embeddings_created": False,
    }
    
    try:
        final_state = await medexplain_graph.ainvoke(initial_state)
    except Exception as e:
        print(f"Graph execution error: {e}")
        return ExplainReportResponse(
            success=False,
            error={"code": "GRAPH_EXECUTION_ERROR", "message": str(e)}
        )
        
    processing_time_ms = int((time.time() - start_time) * 1000)

    if final_state.get("error_state") or not final_state.get("explanation"):
        return ExplainReportResponse(
            success=False,
            error={"code": "PROCESSING_FAILED", "message": final_state.get("error_state", "Failed to generate an explanation.")}
        )

    # In the final response, ensure the session_id is a string
    final_session_id = str(session_id)

    return ExplainReportResponse(
        success=True,
        data=ExplainReportResponseData(
            explanation=final_state.get("explanation", ""),
            confidence_score=final_state.get("confidence_score", 0.85),
            sources_used=final_state.get("sources_used", []),
            disclaimer="This explanation is based solely on your uploaded report...",
            session_id=final_session_id
        ),
        metadata=ExplainReportResponseMetadata(
            processing_time_ms=processing_time_ms,
            workflow_stage="complete",
            optimization_attempts=final_state.get("optimization_attempts", 0)
        )
    )