# app/external_services/gemini_service.py

import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

class GeminiService:
    def __init__(self):
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")

        # Initialize the Chat Model (LLM)
        # gemini-1.5-pro-latest is a powerful multimodal model comparable to GPT-4 Turbo
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-pro-latest", # Using a specific version is often better
            google_api_key=google_api_key,
            temperature=0.1,
            # Gemini works best when the system message is converted to a human-like instruction
            convert_system_message_to_human=True 
        )
        
        # Initialize the Embeddings Model
        # text-embedding-004 is Google's newest and most powerful embedding model
        self.embeddings_model = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=google_api_key
        )

# Create a singleton instance for easy import across the application
gemini_service = GeminiService()