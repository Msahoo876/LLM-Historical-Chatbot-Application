import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from prompt_templates import historical_chatbot_prompt

load_dotenv()

class RAGPipeline:
    def __init__(self):
        # Initialize Embeddings
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Connect to Pinecone Vector Store
        self.index_name = os.environ.get("PINECONE_INDEX_NAME")
        if not self.index_name:
            raise ValueError("PINECONE_INDEX_NAME environment variable not set")

        self.vectorstore = PineconeVectorStore(
            index_name=self.index_name, 
            embedding=self.embeddings
        )
        
        # Initialize the Retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # Top 3 most relevant chunks
        )
        
        # Initialize LLM with strict parameters to reduce hallucinations
        self.llm = ChatOpenAI(
            model_name="gpt-4o-mini", 
            temperature=0.1 # Low temperature for factual accuracy
        )
        
        # Build the Prompt Engineering Pipeline
        self.rag_chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | historical_chatbot_prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str) -> str:
        """Runs the semantic search pipeline and generates context-aware answer."""
        try:
            return self.rag_chain.invoke(question)
        except Exception as e:
            return f"An error occurred during retrieval/generation: {str(e)}"
