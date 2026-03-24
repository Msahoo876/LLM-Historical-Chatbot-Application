import config
from utils import get_logger
from embedding import LocalEmbedder
from vector_store import VectorStoreManager
from llm import LocalOllamaLLM
from prompt_templates import RAG_PROMPT_TEMPLATE

logger = get_logger(__name__)

class RAGOrchestrator:
    def __init__(self):
        logger.info("Initializing RAG Orchestrator...")
        self.embedder = LocalEmbedder()
        self.vs_manager = VectorStoreManager(self.embedder)
        
        try:
            self.vector_store = self.vs_manager.load_vector_store()
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": config.TOP_K}
            )
            logger.info("Local FAISS vector store loaded successfully.")
        except FileNotFoundError as e:
            logger.error(str(e))
            self.retriever = None
            
        self.llm = LocalOllamaLLM()
        
    def generate_answer(self, query: str) -> dict:
        """
        Full offline RAG execution pipeline:
        Query -> Retrieve Top K Chunks -> Construct Context -> Query Local LLM
        """
        if not self.retriever:
            return {
                "answer": "Error: Local FAISS index not found. Please run `python ingest.py` first.",
                "context": []
            }
            
        logger.info(f"Retrieving context for query: {query}")
        retrieved_docs = self.retriever.invoke(query)
        
        if not retrieved_docs:
            logger.info("No relevant context found in FAISS index.")
            return {
                "answer": "I don't know",
                "context": []
            }
            
        context_texts = [doc.page_content for doc in retrieved_docs]
        context_str = "\n\n---\n\n".join(context_texts)
        
        logger.info("Constructing prompt with context and calling local LLM...")
        final_prompt = RAG_PROMPT_TEMPLATE.format(context=context_str, question=query)
        
        answer = self.llm.generate(final_prompt)
        
        return {
            "answer": answer,
            "context": context_texts
        }
