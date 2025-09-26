from pydantic import BaseModel
from datetime import datetime
from typing import List, Dict, Any

# ---- Models ----
class ChatMessage(BaseModel):
    message: str
    timestamp: datetime = None
    
class ChatResponse(BaseModel):
    response: str
    timestamp: datetime
    status: str = "success"

class ChatHistory(BaseModel):
    messages: List[Dict[str, Any]]