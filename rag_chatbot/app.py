import streamlit as st
import os
from rag_pipeline import RAGOrchestrator

st.set_page_config(page_title="Standalone Offline RAG", page_icon="📴", layout="wide")

st.title("📴 Standalone Historical RAG Chatbot")
st.markdown("""
Welcome to the production-grade, fully **offline** Historical Chatbot.
This system uses **FAISS** for local retrieval, **Sentence-Transformers** for local embeddings, and **Ollama** for local inference. 
**Zero external or cloud APIs are used.**
""")

@st.cache_resource
def get_rag_orchestrator():
    return RAGOrchestrator()

# Initialize the RAG system
rag_orchestrator = get_rag_orchestrator()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Page layout: Chat Interface | Retrieved Context Explorer
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat Interface")
    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask a question based on your ingested documents..."):
        # Display user message in chat
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Fetch answer
        with st.spinner("Searching local FAISS index & running local LLM..."):
            response_data = rag_orchestrator.generate_answer(prompt)
            answer = response_data["answer"]
            context_list = response_data.get("context", [])
            
        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(answer)
            
        # Update session states
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.latest_context = context_list

with col2:
    st.subheader("Retrieved Context")
    st.info("The local LLM generates its answers based strictly on these retrieved chunks to eliminate hallucination.")
    if "latest_context" in st.session_state and st.session_state.latest_context:
        for i, ctx in enumerate(st.session_state.latest_context):
            st.markdown(f"**Chunk {i+1}**")
            st.caption(ctx)
            st.markdown("---")
    else:
        st.write("No context retrieved yet. Send a message to see the retrieval in action.")
