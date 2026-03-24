import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")

# Local Embedding Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Local LLM Configuration (Ollama)
OLLAMA_API_URL = "http://localhost:11434/api/generate"
# You can change this to "mistral" if you prefer
OLLAMA_MODEL = "llama3"
LLM_TEMPERATURE = 0.1

# Document Chunking Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Semantic Retrieval Configuration
TOP_K = 3
