# medexplain-bot/app/schemas/common.py

from pydantic import BaseModel

class Message(BaseModel):
    """
    A standard message response schema.
    """
    detail: str