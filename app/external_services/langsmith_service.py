# medexplain-bot/app/external_services/langsmith_service.py

import os
from langsmith import Client, traceable
from contextlib import contextmanager
from typing import Optional

class LangSmithService:
    """
    A service to interact with LangSmith for tracing and feedback.
    """
    def __init__(self):
        # The client is automatically configured via environment variables:
        # LANGCHAIN_TRACING_V2, LANGCHAIN_ENDPOINT, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT
        self.client = Client()

    @contextmanager
    def trace_request(self, run_name: str, run_type: str = "chain", project_name: Optional[str] = None):
        """
        A context manager to wrap a block of code in a LangSmith trace.
        
        Usage:
            langsmith = LangSmithService()
            with langsmith.trace_request("explain_report_v1"):
                # your LangGraph invocation here
        """
        # This is a simplified placeholder. In practice, LangGraph's native
        # integration with LangSmith (enabled by env vars) is often sufficient.
        # The @traceable decorator is the more common pattern.
        # For this PRD, we'll assume the environment variables handle tracing.
        # This class is more useful for custom logging.
        try:
            yield
        except Exception as e:
            # You could add custom error logging to LangSmith here if needed
            print(f"Tracing context caught an exception: {e}")
            raise

    def log_user_feedback(self, run_id: str, score: int, comment: Optional[str] = None):
        """
        Logs user feedback (e.g., thumbs up/down) to a specific LangSmith run.

        Args:
            run_id: The ID of the LangSmith run to which feedback should be attached.
            score: A numerical score (e.g., 1 for good, 0 for bad).
            comment: Optional user-provided text feedback.
        """
        try:
            self.client.create_feedback(
                run_id=run_id,
                key="user_rating", # A key for this feedback type
                score=score,
                comment=comment,
            )
            print(f"Feedback logged for run {run_id}.")
        except Exception as e:
            print(f"Failed to log LangSmith feedback: {e}")

# Note: For LangGraph, simply setting the environment variables is the primary
# way to enable tracing. The `@traceable` decorator can be used on any
# function if you want to create more granular spans within a trace.