import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

load_dotenv()

def ingest_docs():
    # 1. Document Ingestion
    print("Loading documents from data directory...")
    # Using simple text loader for testing
    loader = DirectoryLoader('./data', glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    if not documents:
        print("No documents found in ./data directory.")
        return
    
    # 2. Chunking
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    
    # 3. Embedding and Pinecone Upload
    print("Initialize Pinecone and Embeddings...")
    pinecone_api_key = os.environ.get("PINECONE_API_KEY")
    index_name = os.environ.get("PINECONE_INDEX_NAME")
    
    if not pinecone_api_key or not index_name:
        print("Error: PINECONE_API_KEY and PINECONE_INDEX_NAME must be set in .env")
        return

    pc = Pinecone(api_key=pinecone_api_key)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    print(f"Uploading vectors to Pinecone index: {index_name}...")
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=index_name
    )
    print("Ingestion completed successfully!")

if __name__ == "__main__":
    ingest_docs()
