# Ollama Cloud configuration
import os
from typing import List

class Config:
    """Configuration class for Ollama Cloud Streamlit app"""
    
    # Available cloud models (API names)
    AVAILABLE_MODELS: List[str] = [
        "gpt-oss:20b",
        "gpt-oss:120b", 
        "deepseek-v3.1:671b",
        "qwen3-coder:480b"
    ]
    
    # Model descriptions
    MODEL_DESCRIPTIONS = {
        "gpt-oss:20b": "GPT-OSS 20B - Balanced performance model suitable for general tasks",
        "gpt-oss:120b": "GPT-OSS 120B - High performance model with excellent reasoning capabilities",
        "deepseek-v3.1:671b": "DeepSeek V3.1 671B - Advanced reasoning model with state-of-the-art performance",
        "qwen3-coder:480b": "Qwen3 Coder 480B - Specialized coding model optimized for programming tasks"
    }
    
    # Ollama Cloud settings
    OLLAMA_HOST = "https://ollama.com"
    DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-oss:120b")
    
    # Streamlit settings
    STREAMLIT_PORT = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    STREAMLIT_ADDRESS = os.getenv("STREAMLIT_SERVER_ADDRESS", "localhost")
    
    # Chat settings
    MAX_MESSAGES_HISTORY = 50  # Maximum number of messages to keep in history
    STREAMING_ENABLED = True
    
    @classmethod
    def get_model_description(cls, model: str) -> str:
        """Get description for a specific model"""
        return cls.MODEL_DESCRIPTIONS.get(model, "Advanced cloud model")
    
    @classmethod
    def is_valid_model(cls, model: str) -> bool:
        """Check if a model is valid"""
        return model in cls.AVAILABLE_MODELS