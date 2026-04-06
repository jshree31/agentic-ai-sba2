from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import PGVector
import os
from dotenv import load_dotenv
import psycopg
from psycopg import postgres

load_dotenv()  # Load environment variables from .env file

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  

RAG_DOCUMENTS = [
    "LangChain v0.2 introduced LangChain Expression Language (LCEL) for composing chains.",
    "pgvector is a PostgreSQL extension supporting L2, inner product, and cosine distance.",
    "LangSmith provides tracing for every LLM call including token counts and latency.",
    "RAG stands for Retrieval-Augmented Generation and improves factual accuracy of LLMs.",
    "OpenAI's text-embedding-3-small produces 1536-dimensional embedding vectors.",
    "LangChain agents use a ReAct loop: Thought → Action → Observation → Answer.",
]

def basic_rag_pipeline(documents: list, question: str) -> str:
    """Indexes documents and answers the question using RAG."""
    
    # 1. Convert strings → Documents
    docs = [Document(page_content=doc) for doc in documents]
    
    # 2. Initialize embeddings
    embeddings = OpenAIEmbeddings()
    
    # 3. PGVector setup ( change connection string if needed)
    CONNECTION_STRING = "postgresql+psycopg://postgres:Pass%40123@localhost:5432/hr_rag_db"
    
    vectorstore = PGVector.from_documents(
        documents=docs,
        embedding=embeddings,
        connection_string=CONNECTION_STRING,
        collection_name="rag_collection"
    )
    
    # 4. Create retriever (top 3)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 5. Format documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # 6. Prompt
    prompt = ChatPromptTemplate.from_template(
        "Answer using only this context:\n{context}\n\nQuestion: {question}"
    )
    
    # 7. LLM
    llm = ChatOpenAI(model="gpt-4o-mini")
    
    # 8. LCEL Chain
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # 9. Invoke chain
    return chain.invoke(question)


#  Test Run
if __name__ == "__main__":
    answer = basic_rag_pipeline(
        RAG_DOCUMENTS,
        "What is RAG?"
    )
    print(answer)