# 📜 LLM-Based Historical Chatbot (Dual-Architecture RAG System)

Welcome to the **Historical Chatbot RAG System**! This repository demonstrates a production-grade implementation of Retrieval-Augmented Generation (RAG) aimed at providing factually accurate, hallucination-free answers to historical questions based on ingested documents.

This project was built to comprehensively showcase modern LLM engineering by providing **two distinct architectures** side-by-side in one repository:
1. **Cloud Native (Enterprise Stack)**: Utilizes OpenAI APIs and Pinecone (Managed Vector DB).
2. **100% Offline / Air-gapped (Privacy First)**: Utilizes open-source LLMs via Ollama, FAISS for local vector search, and HuggingFace Sentence-Transformers.

---

## 🔥 Key Portfolio Highlights
- Developed scalable pipelines for document ingestion, recursive overlap chunking, embeddings generation, and vector-store persisting.
- Mastered multiple Vector Databases (**Pinecone** for cloud scaling and **FAISS** for local CPU acceleration).
- **Zero-Hallucination Prompt Engineering**: Engineered strict system prompts binding generation strictly to retrieved contexts. The AI responds *"I don't know"* if the answer is missing from the data.
- Built a front-end conversational UI using **Streamlit** that visualizes the exact Top-K semantic chunks retrieved from the database to prove factual grounding.

---

## 🏛️ Architecture 1: The Cloud-Native Version (Root Directory)
This version represents a standard modern enterprise stack using managed infrastructure.

- **LLM**: GPT-4o-mini (OpenAI API)
- **Embeddings**: `text-embedding-3-small`
- **Vector Database**: Pinecone 
- **Frameworks**: LangChain, Streamlit

### 🚀 How to Run the Cloud Version

1. **Clone and Install Dependencies**:
   Navigate to the root directory where this `README.md` is located.
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   OPENAI_API_KEY=sk-your-openai-key
   PINECONE_API_KEY=pcsk_your-pinecone-key
   PINECONE_INDEX_NAME=your-index-name
   ```
   *(Ensure your Pinecone index has a dimension of 1536 to match OpenAI embeddings).*

3. **Ingest Documents into Pinecone**:
   Place your unstructured historical `.txt` files in the `data/` directory.
   ```bash
   python ingest.py
   ```
   *This reads the files, chunks them, embeds them, and upserts the vectors to your Pinecone index.*

4. **Start the Chatbot UI**:
   ```bash
   streamlit run app.py
   ```

---

## 📴 Architecture 2: The 100% Offline Version (`/rag_chatbot` Directory)
This version demonstrates absolute data privacy. It drops all external APIs and runs massive open-source models completely on your local hardware.

- **LLM**: Llama 3 or Mistral (Served locally via Ollama REST API)
- **Embeddings**: `all-MiniLM-L6-v2` (Sentence-Transformers)
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Frameworks**: LangChain, HuggingFace, Streamlit

### 🚀 How to Run the Offline Version

1. **Start your local LLM Server**:
   Download and install [Ollama](https://ollama.com/), then pull a model in your terminal:
   ```bash
   ollama run llama3
   ```
   *(Keep this terminal open/running in the background).*

2. **Navigate to the Offline Project and Install**:
   ```bash
   cd rag_chatbot
   pip install -r requirements.txt
   ```

3. **Ingest Documents Locally to FAISS**:
   Place your `.txt` files in `rag_chatbot/data/`.
   ```bash
   python ingest.py
   ```
   *You will see it download the `all-MiniLM-L6-v2` weights and create a local `/faiss_index` directory containing your binary vector database!*

4. **Start the Offline Chatbot UI**:
   ```bash
   streamlit run app.py
   ```

---

## 🧪 How to Test for Hallucinations
Because this system was strictly tuned against hallucinations, you should test it with the following:
1. **Chit-Chat**: Say *"Hi"*. The bot will reply *"I don't know"*, proving it refuses to use outside training data to have a conversation.
2. **Fact Retrieval**: Ask a direct fact found in the sample text (e.g., *"What rivers did the Indus civilisation flourish along?"*). The bot will extract the fact and Streamlit will display the raw Chunk context used to generate the answer on the right-side panel.

## 🛠️ Skills Demonstrated
**Python • Large Language Models (LLM) • Retrieval-Augmented Generation (RAG) • Vector Databases (Pinecone, FAISS) • OpenAI API • HuggingFace • Data Engineering • Prompt Engineering**
