from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os
import json
from dotenv import load_dotenv
from ollama import Client

# Load environment variables
load_dotenv()

# Available Ollama Cloud models (API names without -cloud suffix)
AVAILABLE_MODELS = [
    "gpt-oss:20b",
    "gpt-oss:120b", 
    "deepseek-v3.1:671b",
    "qwen3-coder:480b"
]

class ChatRequest(BaseModel):
    prompt: str
    model: str = "gpt-oss:120b"
    api_key: str

class ChatResponse(BaseModel):
    response: str
    model: str
    status: str

class ConnectionTestRequest(BaseModel):
    api_key: str

class ConnectionTestResponse(BaseModel):
    connected: bool
    message: str

class ModelsResponse(BaseModel):
    models: List[str]

class OllamaCloudClient:
    """Handle Ollama Cloud API interactions"""
    
    def __init__(self, api_key: str):
        self.client = Client(
            host="https://ollama.com",
            headers={'Authorization': api_key}
        )
    
    def chat_complete(self, model: str, prompt: str) -> str:
        """Get complete chat response from Ollama Cloud"""
        try:
            messages = [{"role": "user", "content": prompt}]
            response_parts = []
            for part in self.client.chat(model, messages=messages, stream=True):
                response_parts.append(part['message']['content'])
            return ''.join(response_parts)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error communicating with Ollama Cloud: {str(e)}")
    
    def test_connection(self) -> bool:
        """Test if the API key and connection work"""
        try:
            messages = [{"role": "user", "content": "Hi"}]
            response = list(self.client.chat("gpt-oss:120b", messages=messages, stream=True))
            return len(response) > 0
        except Exception:
            return False

# FastAPI app
app = FastAPI(
    title="Ollama Cloud API",
    description="Simple FastAPI interface for Ollama Cloud models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Ollama Cloud FastAPI",
        "version": "1.0.0",
        "endpoints": [
            "GET /models - List available models",
            "POST /test-connection - Test API key connection",
            "POST /chat - Chat with AI model"
        ],
        "usage": {
            "models": "Choose from: " + ", ".join(AVAILABLE_MODELS),
            "api_key": "Get from https://ollama.com/settings/keys",
            "prompt": "Write your message in the 'prompt' field",
            "model_selection": "Choose model from available models list"
        }
    }

@app.get("/models", response_model=ModelsResponse)
async def get_available_models():
    """Get list of available Ollama Cloud models"""
    return ModelsResponse(models=AVAILABLE_MODELS)

@app.post("/test-connection", response_model=ConnectionTestResponse)
async def test_connection(request: ConnectionTestRequest):
    """Test connection to Ollama Cloud with provided API key"""
    try:
        client = OllamaCloudClient(request.api_key)
        is_connected = client.test_connection()
        
        if is_connected:
            return ConnectionTestResponse(
                connected=True,
                message="Successfully connected to Ollama Cloud"
            )
        else:
            return ConnectionTestResponse(
                connected=False,
                message="Failed to connect to Ollama Cloud"
            )
    except Exception as e:
        return ConnectionTestResponse(
            connected=False,
            message=f"Connection error: {str(e)}"
        )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with Ollama Cloud model
    
    Helper guide:
    - api_key: Your Ollama Cloud API key (get from https://ollama.com/settings/keys)
    - prompt: Write your message/question here
    - model: Choose from available models (see /models endpoint)
    """
    if request.model not in AVAILABLE_MODELS:
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{request.model}' not available. Available models: {AVAILABLE_MODELS}"
        )
    
    if not request.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty"
        )
    
    try:
        client = OllamaCloudClient(request.api_key)
        
        # Get complete response
        response = client.chat_complete(request.model, request.prompt)
        
        return ChatResponse(
            response=response,
            model=request.model,
            status="success"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": "2025-09-22"}

if __name__ == "__main__":
    import uvicorn
    
    # Get port from environment or default to 8000
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"Starting Ollama Cloud FastAPI server on {host}:{port}")
    print(f"API documentation available at: http://{host}:{port}/docs")
    print(f"Available models: {', '.join(AVAILABLE_MODELS)}")
    print("\nHelper guide:")
    print("- GET /models - See available models")
    print("- POST /test-connection - Test your API key")
    print("- POST /chat - Chat with AI (include api_key, prompt, model)")
    
    uvicorn.run(
        "fastapi_app:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )