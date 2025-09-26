from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from agent_azure import chat_with_agent, reset_conversation, multimodel_rag
from project.extractor import extract_pdf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from views import ChatMessage, ChatResponse
from typing import List, Dict, Any
import uvicorn
from datetime import datetime
import json
import shutil
from pathlib import Path
import os

app = FastAPI(title="Multimodal RAG Chat API", version="1.0.0")

# Serve static files (HTML, CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")
UPLOAD_DIR = "pdf"

# ---- In-memory storage (use database in production) ----
chat_sessions: Dict[str, List[Dict[str, Any]]] = {}

# ---- API Endpoints ----
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main chat interface"""
    with open("static/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(message: ChatMessage):
    """Handle chat messages"""
    try:
        # Get agent response
        agent_response = chat_with_agent(message.message)
        
        # Create response
        response = ChatResponse(
            response=agent_response,
            timestamp=datetime.now()
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload-pdf/")
def upload_pdf(file: UploadFile = File(...)):
    # Check if uploaded file is a PDF
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    # Save file to the local directory
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pdf_path = Path(file_path)
    pdf_name = Path(pdf_path).stem
    output_dir = f"extracted_content/{pdf_name}"

    extract_pdf(pdf_path, output_dir)

    text_data, images_data = multimodel_rag.load_data(output_dir)
    multimodel_rag.vectorize_data(text_data, images_data)

    return JSONResponse(
        content={
            "filename": file.filename,
            "message": "PDF uploaded successfully",
            "path": file_path,
        }
    )

@app.post("/api/reset")
async def reset_chat():
    """Reset the conversation"""
    try:
        reset_conversation()
        return {"status": "success", "message": "Conversation reset successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now()}

@app.get("/api/agent-info")
async def get_agent_info():
    """Get information about the agent"""
    return {
        "agent_type": "Multimodal RAG Agent",
        "capabilities": [
            "Text processing",
            "Knowledge base querying",
            "Multi-modal understanding",
            "Conversation memory"
        ],
        "status": "active"
    }

# ---- WebSocket for real-time chat (optional) ----
from fastapi import WebSocket, WebSocketDisconnect
from typing import List

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

manager = ConnectionManager()

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            
            # Parse the message
            try:
                message_data = json.loads(data)
                user_message = message_data.get("message", "")
            except json.JSONDecodeError:
                user_message = data
            
            # Get agent response
            agent_response = chat_with_agent(user_message)
            
            # Send response back
            response_data = {
                "type": "agent_response",
                "message": agent_response,
                "timestamp": datetime.now().isoformat()
            }
            
            await manager.send_personal_message(
                json.dumps(response_data), 
                websocket
            )
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)

if __name__ == "__main__":
    # Create static directory if it doesn't exist
    import os
    os.makedirs("static", exist_ok=True)
    
    # Run the server
    uvicorn.run(
        "main:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True,
        log_level="info"
    )