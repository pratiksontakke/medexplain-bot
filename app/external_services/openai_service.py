import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

class OpenAIService:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4-turbo",
            temperature=0.1,
            max_tokens=1000,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.embeddings_model = OpenAIEmbeddings(
            model="text-embedding-3-small", # Cheaper and performant
            api_key=os.getenv("OPENAI_API_KEY")
        )

openai_service = OpenAIService()