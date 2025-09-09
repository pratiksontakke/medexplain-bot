from langgraph.graph import StateGraph, END
from .utils.state import MedExplainState
from .utils.nodes import (
    ocr_processing_node,
    document_embedding_node,
    retrieval_node,
    relevance_grading_node,
    query_optimization_node,
    answer_generation_node,
)

def decide_next_step(state: MedExplainState) -> str:
    """Routing logic for the workflow."""
    if state.get("error_state"):
        print(f"--- Error State Reached: {state['error_state']} ---")
        return "end"
        
    if state["retrieval_grade"] == "relevant":
        return "generate"
    elif state["optimization_attempts"] < state["max_optimization_attempts"]:
        return "optimize"
    else:
        print("--- Max Optimizations Reached ---")
        return "end"

def create_medexplain_graph():
    """Constructs the main MedExplain workflow graph."""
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

    # Conditional routing
    workflow.add_conditional_edges(
        "relevance_grading",
        decide_next_step,
        {
            "generate": "answer_generation",
            "optimize": "query_optimization",
            "end": END,
        },
    )

    workflow.add_edge("query_optimization", "retrieval")
    workflow.add_edge("answer_generation", END)
    
    return workflow.compile()