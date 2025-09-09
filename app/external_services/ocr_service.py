# medexplain-bot/app/external_services/ocr_service.py

import pytesseract
from PIL import Image
import io

class OCRService:
    """
    A dedicated service for handling Optical Character Recognition (OCR).
    """
    def extract_text(self, image_bytes: bytes) -> str:
        """
        Extracts text from an image provided as bytes.

        Args:
            image_bytes: The raw bytes of the image file.

        Returns:
            The extracted text as a string, or an empty string if OCR fails.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))
            # You can add image preprocessing steps here (e.g., grayscale, contrast)
            # image = image.convert('L')
            text = pytesseract.image_to_string(image, lang='eng')
            return text
        except Exception as e:
            # In a real application, you would log this error
            print(f"An error occurred during OCR processing: {e}")
            return ""

# Create a singleton instance for easy import
ocr_service = OCRService()