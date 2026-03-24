import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config
from utils import get_logger
from embedding import LocalEmbedder
from vector_store import VectorStoreManager

logger = get_logger(__name__)

def run_ingestion():
    logger.info("Starting local ingestion pipeline...")
    
    if not os.path.exists(config.DATA_DIR):
        os.makedirs(config.DATA_DIR)
        logger.error(f"Data directory created at {config.DATA_DIR}, but it is empty. Add text files and re-run.")
        return

    # Load documents
    logger.info(f"Loading documents from {config.DATA_DIR}")
    loader = DirectoryLoader(config.DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    if not documents:
        logger.error("No text documents found in data directory.")
        return
        
    logger.info(f"Loaded {len(documents)} document(s).")
    
    # Split documents with chunks and overlap to preserve context mapping
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Split documents into {len(chunks)} chunks.")
    
    # Initialize Local Embedder and FAISS Vector Store Manager
    embedder = LocalEmbedder()
    vs_manager = VectorStoreManager(embedder)
    
    # Batch create and persist index
    vs_manager.create_vector_store(chunks)
    
    logger.info("FAISS Indexing pipeline completed successfully.")

if __name__ == "__main__":
    run_ingestion()
