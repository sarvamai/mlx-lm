import streamlit as st
from openai import OpenAI
import pypdf
import os

# Set page configuration
st.set_page_config(
    page_title="Sarvam MoE PDF Chat",
    page_icon="📄",
    layout="wide"
)

# Initialize OpenAI client pointing to local MLX server
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="mlx"
)

# Constants
MODEL_NAME = "sarvam_moe_sft-dwq"

def extract_text_from_pdf(file):
    try:
        pdf_reader = pypdf.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def main():
    st.title("📄 Talk to your Document with Sarvam MoE")
    
    # Sidebar for configuration and file upload
    with st.sidebar:
        st.header("Configuration")
        st.info("Ensure your MLX server is running:\n`python -m mlx_lm.server --model path/to/sarvam_moe`")
        
        uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
        
        if st.button("Clear Chat / Change Thread"):
            st.session_state.messages = []
            st.session_state.context = None
            st.session_state.summary_done = False
            st.rerun()

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "context" not in st.session_state:
        st.session_state.context = None
    if "summary_done" not in st.session_state:
        st.session_state.summary_done = False

    # Handle file upload
    if uploaded_file:
        if st.session_state.context is None:
            with st.spinner("Extracting text from PDF..."):
                text = extract_text_from_pdf(uploaded_file)
                if text:
                    st.session_state.context = text
                    
                    # Generate initial summary
                    if not st.session_state.summary_done:
                        prompt = f"Here is a document:\n\n{text[:10000]}...\n\n(Truncated if too long)\n\nPlease provide a concise summary of this document."
                        
                        st.session_state.messages.append({"role": "user", "content": "Please summarize this document."})
                        
                        with st.chat_message("assistant"):
                            message_placeholder = st.empty()
                            full_response = ""
                            
                            # Create a temporary messages list for the API call including context
                            messages = [
                                {"role": "system", "content": "You are a helpful assistant. Answer questions based on the provided document context."},
                                {"role": "user", "content": prompt}
                            ]
                            
                            try:
                                stream = client.chat.completions.create(
                                    model=MODEL_NAME,
                                    messages=messages,
                                    stream=True,
                                    max_tokens=500
                                )
                                
                                for chunk in stream:
                                    if chunk.choices[0].delta.content:
                                        full_response += chunk.choices[0].delta.content
                                        message_placeholder.markdown(full_response + "▌")
                                message_placeholder.markdown(full_response)
                                
                                st.session_state.messages.append({"role": "assistant", "content": full_response})
                                st.session_state.summary_done = True
                                
                            except Exception as e:
                                st.error(f"Error generating summary: {e}")

    # Display chat messages
    for message in st.session_state.messages:
        # Skip the implicit user summary request to make the UI cleaner, or show it. 
        # For this design, let's show all messages.
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question about the document..."):
        if st.session_state.context:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                full_response = ""
                
                # Construct messages with context
                # We prepend the context to the system message or first user message
                messages = [
                    {"role": "system", "content": f"You are a helpful assistant. Use the following document context to answer the user's questions:\n\n{st.session_state.context[:20000]}"}, # Limit context to avoid overflow if needed, or rely on model capacity
                ]
                
                # Add history (excluding the very first summary request if we want strictly clean context, but keeping it is fine too)
                # To keep it simple, we just append recent history
                for m in st.session_state.messages[-10:]: # Keep last 10 messages for context window management
                     messages.append({"role": m["role"], "content": m["content"]})

                try:
                    stream = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        stream=True
                    )
                    
                    for chunk in stream:
                        if chunk.choices[0].delta.content:
                            full_response += chunk.choices[0].delta.content
                            message_placeholder.markdown(full_response + "▌")
                    message_placeholder.markdown(full_response)
                    
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Please upload a PDF first to start chatting.")

if __name__ == "__main__":
    main()
