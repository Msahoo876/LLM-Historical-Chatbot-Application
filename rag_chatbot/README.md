# Fully Standalone Historical RAG Chatbot

This project is a **production-grade, 100% local, offline Retrieval-Augmented Generation (RAG) system**. It ensures absolute data privacy and requires zero external or cloud APIs.

## Architecture

```text
User Query
   │
   ▼
[Local Embedding: sentence-transformers] ──► Query Vector
   │
   ▼
[FAISS Vector Database] ◄─── (Ingested Document Chunks)
   │
   ▼
[Top-K Retrieved Context]
   │
   ▼
[Strict Prompt Template (Anti-hallucination)]
   │
   ▼
[Local LLM: Ollama (Mistral/LLaMA3)]
   │
   ▼
Final Answer
```

### Components Used:
- **Language**: Python
- **LLM**: Local Mistral or LLaMA3 via Ollama
- **Embeddings**: `all-MiniLM-L6-v2` (Sentence Transformers)
- **Vector DB**: FAISS (Facebook AI Similarity Search)
- **Frameworks**: LangChain & Streamlit

### How Hallucinations are Reduced:
This system drastically minimizes hallucinations via a highly constrained system prompt (`prompt_templates.py`). The LLM is explicitly instructed to:
- Rely **ONLY** on the retrieved chunks.
- Reply strictly with **"I don't know"** if the provided context lacks the answer.
- Block any outside knowledge injections.

---

## Setup & Run Instructions

### 1. Install Dependencies
Ensure you have Python 3.9+ installed.
```bash
pip install -r requirements.txt
```

### 2. Install & Run Ollama (Local LLM)
1. Download Ollama from [ollama.com](https://ollama.com/).
2. Start the Ollama server locally.
3. Pull the required model (we use `llama3` as default in `config.py`):
```bash
ollama run llama3
```
*(Alternatively, you can pull and use `mistral` by editing `OLLAMA_MODEL` in `config.py`)*

### 3. Data Ingestion & FAISS Index Building
Place your text files in `data/` (a sample is provided). Run:
```bash
python ingest.py
```
*This will chunk the text, compute local embeddings using sentence-transformers, and save the FAISS vector database to your disk.*

### 4. Start the Application
```bash
streamlit run app.py
```

### Example Queries (based on provided sample data):
- "What rivers did the civilisation flourish along?"
- "What were the populations of Mohenjo-daro and Harappa?"
- "Who was the ruler of Rome during this time?" *(Expected answer: "I don't know")*
