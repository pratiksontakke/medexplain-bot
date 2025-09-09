from langchain_core.tools import tool
from app.external_services.ocr_service import ocr_service # Import the service

from app.external_services.gemini_service import gemini_service
from typing import List, Dict
import pytesseract
from PIL import Image
import io

@tool
def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extract text from medical report image using OCR.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(image)
        if not text.strip():
            raise ValueError("OCR failed to extract any text from the image.")
        return text
    except Exception as e:
        print(f"Error in OCR: {e}")
        return ""

@tool
def create_embeddings(text_chunks: List[str]) -> List[List[float]]:
    """
    Generate OpenAI embeddings for text chunks.
    """
    return gemini_service.embeddings_model.embed_documents(text_chunks)

@tool
def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extract text from medical report image using the OCR service.
    """
    text = ocr_service.extract_text(image_bytes)
    if not text.strip():
        raise ValueError("OCR failed to extract any text from the image.")
    return text
# Note: Vector search is implemented in a CRUD file for better separation of concerns.
# We will call it from the node directly.