import os
from langchain_community.vectorstores import FAISS
import config
from utils import get_logger
from embedding import LocalEmbedder

logger = get_logger(__name__)

class VectorStoreManager:
    def __init__(self, embedder: LocalEmbedder):
        self.embedder = embedder.get_embeddings()
        self.index_path = config.FAISS_INDEX_PATH
        
    def create_vector_store(self, chunks):
        logger.info(f"Creating FAISS vector store with {len(chunks)} chunks.")
        vector_store = FAISS.from_documents(chunks, self.embedder)
        logger.info(f"Saving vector store locally to {self.index_path}")
        vector_store.save_local(self.index_path)
        return vector_store
        
    def load_vector_store(self):
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}. Please run ingest.py first.")
        logger.info(f"Loading local FAISS vector store from {self.index_path}")
        return FAISS.load_local(self.index_path, self.embedder, allow_dangerous_deserialization=True)
