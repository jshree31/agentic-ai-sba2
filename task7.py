from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  

SAMPLE_DOCUMENT = """
LangChain is a framework for developing applications powered by language models.
It provides tools for prompt management, chains, agents, and memory.
LangChain integrates with many LLM providers including OpenAI, Anthropic, and Cohere.
The framework also supports vector stores, document loaders, and output parsers.
RAG (Retrieval-Augmented Generation) is a technique that enhances LLM responses
by fetching relevant documents from a knowledge base at query time.
pgvector is a PostgreSQL extension that enables efficient storage and similarity
search of high-dimensional vector embeddings directly inside a relational database.
LangSmith is an observability platform for LangChain applications that provides
tracing, evaluation, and debugging of LLM pipelines.
"""


def batch_embed_with_chunks(text: str, chunk_size: int, overlap: int) -> dict:
    """Splits text into chunks, embeds them, and returns metadata."""
    
    # 1. Create splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    
    # 2. Split text into chunks
    chunks = splitter.split_text(text)
    
    # 3. Initialize embeddings model
    embeddings = OpenAIEmbeddings()  # requires OPENAI_API_KEY
    
    # 4. Embed all chunks (batch call)
    vectors = embeddings.embed_documents(chunks)
    
    # 5. Get embedding dimension
    embedding_dim = len(vectors[0]) if vectors else 0
    
    return {
        "num_chunks": len(chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "embedding_dim": embedding_dim,
        "chunks": chunks
    }


if __name__ == "__main__":
    result = batch_embed_with_chunks(
        SAMPLE_DOCUMENT,
        chunk_size=200,
        overlap=40
    )

    print("Num chunks:", result["num_chunks"])
    print("Embedding dim:", result["embedding_dim"])
    print("First chunk:\n", result["chunks"][0])