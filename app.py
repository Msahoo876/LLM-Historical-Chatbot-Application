import streamlit as st
import os
from rag import RAGPipeline
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Historical RAG Chatbot", page_icon="📜", layout="centered")

st.title("🏛️ Historical RAG Chatbot")
st.markdown("""
Welcome to the internal Historical RAG Chatbot.
This system leverages **Retrieval-Augmented Generation (RAG)** using **Pinecone** for vector search and **OpenAI** for generation.
""")

# Check for API Keys before proceeding
openai_key = os.environ.get("OPENAI_API_KEY")
pinecone_key = os.environ.get("PINECONE_API_KEY")
pinecone_index = os.environ.get("PINECONE_INDEX_NAME")

if not openai_key or not pinecone_key or not pinecone_index:
    st.error("Missing API Keys! Please ensure `OPENAI_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX_NAME` are set in your `.env` file.")
    st.stop()

@st.cache_resource
def get_rag_pipeline():
    return RAGPipeline()

try:
    rag_pipeline = get_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize RAG pipeline. Error: {e}")
    st.stop()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about history..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        with st.spinner("Searching ancient scrolls..."):
            response = rag_pipeline.query(prompt)
            st.markdown(response)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})
