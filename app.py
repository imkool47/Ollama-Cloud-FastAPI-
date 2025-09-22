import streamlit as st
import os
from dotenv import load_dotenv
from ollama import Client
from typing import List, Dict, Any
import time

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Ollama Cloud Chat",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Available Ollama Cloud models (API names without -cloud suffix)
AVAILABLE_MODELS = [
    "gpt-oss:20b",
    "gpt-oss:120b", 
    "deepseek-v3.1:671b",
    "qwen3-coder:480b"
]

# Display names for the UI (with -cloud suffix for clarity)
MODEL_DISPLAY_NAMES = {
    "gpt-oss:20b": "gpt-oss:20b-cloud",
    "gpt-oss:120b": "gpt-oss:120b-cloud",
    "deepseek-v3.1:671b": "deepseek-v3.1:671b-cloud",
    "qwen3-coder:480b": "qwen3-coder:480b-cloud"
}

class OllamaCloudClient:
    """Handle Ollama Cloud API interactions"""
    
    def __init__(self, api_key: str):
        self.client = Client(
            host="https://ollama.com",
            headers={'Authorization': api_key}
        )
    
    def chat_stream(self, model: str, messages: List[Dict[str, str]]):
        """Stream chat response from Ollama Cloud"""
        try:
            for part in self.client.chat(model, messages=messages, stream=True):
                yield part['message']['content']
        except Exception as e:
            st.error(f"Error communicating with Ollama Cloud: {str(e)}")
            return
    
    def test_connection(self) -> bool:
        """Test if the API key and connection work"""
        try:
            # Try a simple chat request with a known model
            messages = [{"role": "user", "content": "Hi"}]
            response = list(self.client.chat("gpt-oss:120b", messages=messages, stream=True))
            return len(response) > 0
        except Exception as e:
            st.error(f"Connection test failed: {str(e)}")
            return False

def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_key" not in st.session_state:
        st.session_state.api_key = os.getenv("OLLAMA_API_KEY", "")
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = AVAILABLE_MODELS[1]  # Default to gpt-oss:120b

def sidebar_configuration():
    """Configure sidebar with API key input and model selection"""
    with st.sidebar:
        st.title("Ollama Cloud Configuration")
        
        # API Key input
        st.subheader("API Key")
        api_key_input = st.text_input(
            "Enter your Ollama Cloud API Key:",
            value=st.session_state.api_key,
            type="password",
            help="Get your API key from https://ollama.com/settings/keys"
        )
        
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input
        
        # Model selection
        st.subheader("Model Selection")
        
        # Create display options for the selectbox
        display_options = [MODEL_DISPLAY_NAMES[model] for model in AVAILABLE_MODELS]
        current_display = MODEL_DISPLAY_NAMES[st.session_state.selected_model]
        
        selected_display = st.selectbox(
            "Choose an Ollama Cloud model:",
            display_options,
            index=display_options.index(current_display),
            help="Select which cloud model to use for generation"
        )
        
        # Convert back to API model name
        selected_model = next(
            model for model, display in MODEL_DISPLAY_NAMES.items() 
            if display == selected_display
        )
        
        if selected_model != st.session_state.selected_model:
            st.session_state.selected_model = selected_model
        
        # Model information
        st.subheader("Model Information")
        model_info = {
            "gpt-oss:20b": "GPT-OSS 20B - Balanced performance model",
            "gpt-oss:120b": "GPT-OSS 120B - High performance model",
            "deepseek-v3.1:671b": "DeepSeek V3.1 671B - Advanced reasoning model",
            "qwen3-coder:480b": "Qwen3 Coder 480B - Specialized coding model"
        }
        st.info(model_info.get(selected_model, "Advanced cloud model"))
        
        # Connection status
        st.subheader("Connection Status")
        if st.session_state.api_key:
            if st.button("Test Connection"):
                with st.spinner("Testing connection..."):
                    client = OllamaCloudClient(st.session_state.api_key)
                    if client.test_connection():
                        st.success("Connected to Ollama Cloud!")
                    else:
                        st.error("Connection failed")
        else:
            st.warning("API key required")
        
        # Clear chat button
        st.subheader("Chat Controls")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

def main_chat_interface():
    """Main chat interface"""
    st.title("Ollama Cloud Chat")
    # st.markdown("Chat with powerful cloud models using Ollama's cloud service")
    
    # Check if API key is provided
    if not st.session_state.api_key:
        st.warning("Please enter your Ollama Cloud API key in the sidebar to start chatting.")
        st.info("You can get your API key from: https://ollama.com/settings/keys")
        return
    
    # Display current model
    st.info(f"Currently using: **{MODEL_DISPLAY_NAMES[st.session_state.selected_model]}**")
    
    # Chat messages container
    chat_container = st.container()
    
    # Display chat history
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("What would you like to know?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            try:
                client = OllamaCloudClient(st.session_state.api_key)
                
                # Prepare messages for API
                api_messages = [
                    {"role": msg["role"], "content": msg["content"]} 
                    for msg in st.session_state.messages
                ]
                
                # Stream the response
                response_placeholder = st.empty()
                full_response = ""
                
                with st.spinner("Generating response..."):
                    for chunk in client.chat_stream(st.session_state.selected_model, api_messages):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                
                # Final response without cursor
                response_placeholder.markdown(full_response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.info("Please check your API key and try again.")

def main():
    """Main application function"""
    initialize_session_state()
    
    # Create two columns: sidebar and main content
    sidebar_configuration()
    main_chat_interface()
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Chat with AI - Powered by Ollama Cloud</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()