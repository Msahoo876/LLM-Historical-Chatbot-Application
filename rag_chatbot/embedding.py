from langchain_huggingface import HuggingFaceEmbeddings
import config
from utils import get_logger

logger = get_logger(__name__)

class LocalEmbedder:
    def __init__(self):
        logger.info(f"Initializing local embeddings model: {config.EMBEDDING_MODEL_NAME}")
        # This downloads and runs the embedding model completely locally
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        
    def get_embeddings(self):
        return self.embeddings
