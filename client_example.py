import requests
import json

class OllamaCloudAPI:
    """Client class to interact with the FastAPI Ollama Cloud service"""
    
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = None):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
    
    def test_connection(self, api_key: str = None) -> dict:
        """Test connection to Ollama Cloud"""
        key = api_key or self.api_key
        if not key:
            raise ValueError("API key is required")
        
        response = self.session.post(
            f"{self.base_url}/test-connection",
            json={"api_key": key}
        )
        response.raise_for_status()
        return response.json()
    
    def get_models(self) -> list:
        """Get available models"""
        response = self.session.get(f"{self.base_url}/models")
        response.raise_for_status()
        return response.json()["models"]
    
    def chat_complete(self, messages: list, model: str = "gpt-oss:120b", api_key: str = None) -> str:
        """Get complete chat response (non-streaming)"""
        key = api_key or self.api_key
        if not key:
            raise ValueError("API key is required")
        
        # Format messages properly
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                formatted_messages.append(msg)
            else:
                # Assume it's a string and treat as user message
                formatted_messages.append({"role": "user", "content": str(msg)})
        
        response = self.session.post(
            f"{self.base_url}/chat",
            json={
                "model": model,
                "messages": formatted_messages,
                "api_key": key,
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json()["response"]
    
    def chat_stream(self, messages: list, model: str = "gpt-oss:120b", api_key: str = None):
        """Get streaming chat response"""
        key = api_key or self.api_key
        if not key:
            raise ValueError("API key is required")
        
        # Format messages properly
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                formatted_messages.append(msg)
            else:
                # Assume it's a string and treat as user message
                formatted_messages.append({"role": "user", "content": str(msg)})
        
        response = self.session.post(
            f"{self.base_url}/chat/stream",
            json={
                "model": model,
                "messages": formatted_messages,
                "api_key": key,
                "stream": True
            },
            stream=True
        )
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    data = json.loads(line[6:])
                    content = data.get('content', '')
                    if content == '[DONE]':
                        break
                    yield content

# Example usage functions
def example_usage():
    """Example of how to use the API client"""
    
    # Initialize client
    client = OllamaCloudAPI(
        base_url="http://localhost:8000",
        api_key="your_api_key_here"  # Replace with your actual API key
    )
    
    # Test connection
    print("Testing connection...")
    try:
        result = client.test_connection()
        print(f"Connection: {result}")
    except Exception as e:
        print(f"Connection failed: {e}")
        return
    
    # Get available models
    print("\nAvailable models:")
    try:
        models = client.get_models()
        for model in models:
            print(f"  - {model}")
    except Exception as e:
        print(f"Failed to get models: {e}")
    
    # Chat complete (non-streaming)
    print("\nChat complete example:")
    try:
        messages = [
            {"role": "user", "content": "What is Python?"}
        ]
        response = client.chat_complete(messages, model="gpt-oss:120b")
        print(f"Response: {response}")
    except Exception as e:
        print(f"Chat failed: {e}")
    
    # Chat streaming
    print("\nChat streaming example:")
    try:
        messages = [
            {"role": "user", "content": "Tell me a short story about AI"}
        ]
        print("Streaming response: ", end="")
        for chunk in client.chat_stream(messages, model="gpt-oss:120b"):
            print(chunk, end="", flush=True)
        print()  # New line after streaming
    except Exception as e:
        print(f"Streaming failed: {e}")

if __name__ == "__main__":
    example_usage()