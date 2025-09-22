# Ollama Cloud Chat

A simple and powerful chat interface for Ollama Cloud models. Chat with advanced AI models without needing powerful local hardware.

## Features

- 🤖 **Multiple AI Models**: Access to GPT-OSS, DeepSeek, and Qwen models
- 💬 **Streamlit Frontend**: Beautiful web interface for easy chatting
- 🚀 **FastAPI Backend**: REST API for programmatic access
- 🔧 **Easy Setup**: Simple installation and configuration
- 🔒 **Secure**: Environment-based API key management

## Quick Start

### 1. Clone and Install

```bash
git clone <your-repo-url>
cd Ollama-Cloud-FastAPI
pip install -r requirements.txt
```

### 2. Get API Key

1. Visit [ollama.com](https://ollama.com)
2. Sign up for an account
3. Get your API key from [settings/keys](https://ollama.com/settings/keys)

### 3. Configure

```bash
cp .env.example .env
# Edit .env and add your API key
OLLAMA_API_KEY=your_api_key_here
```

## Usage

### Streamlit Web App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser and start chatting!

### FastAPI Server

```bash
uvicorn fastapi_app:app --reload
```

## Available Models

- `gpt-oss:20b` - Balanced performance model
- `gpt-oss:120b` - High performance model
- `deepseek-v3.1:671b` - Advanced reasoning model
- `qwen3-coder:480b` - Coding specialized model

## Project Structure

```
ollama-cloud/
├── app.py              # Streamlit web interface
├── fastapi_app.py      # FastAPI REST API
├── client_example.py   # Python API client
├── config.py          # Configuration settings
├── requirements.txt   # Python dependencies
├── .env              # Environment variables (not in git)
├── .gitignore        # Git ignore rules
└── README.md         # This file
```

## Configuration

### Environment Variables

- `OLLAMA_API_KEY` - Your Ollama Cloud API key (required)
- `DEFAULT_MODEL` - Default model to use (optional)
- `PORT` - FastAPI server port (default: 8000)
- `HOST` - FastAPI server host (default: 0.0.0.0)

## Development

### Running Tests

```bash
# Test connection
python -c "from fastapi_app import OllamaCloudClient; client = OllamaCloudClient('your_key'); print(client.test_connection())"
```

### Adding New Models

Update the `AVAILABLE_MODELS` list in both `app.py` and `fastapi_app.py`.

## Support

- [Ollama Cloud Documentation](https://docs.ollama.com/cloud)
- [Streamlit Documentation](https://docs.streamlit.io)
- [FastAPI Documentation](https://fastapi.tiangolo.com)
