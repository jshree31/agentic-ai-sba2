from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import PGVector
import os
from dotenv import load_dotenv
import psycopg
from psycopg import postgres

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  

def rag_with_sources(documents: list, question: str) -> dict:
    """Returns the answer AND the source documents used."""
    
    # 1. Convert to Document objects
    docs = [Document(page_content=doc) for doc in documents]
    
    # 2. Embeddings
    embeddings = OpenAIEmbeddings()
    
    # 3. Connection string (encode password if needed!)
    CONNECTION_STRING = "postgresql+psycopg://postgres:Pass%40123@localhost:5432/hr_rag_db"
    
    # 4. Vector store
    vectorstore = PGVector.from_documents(
        documents=docs,
        embedding=embeddings,
        connection_string=CONNECTION_STRING,
        collection_name="rag_collection_sources"
    )
    
    # 5. Retriever with scores
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    #  Get documents WITH scores (important)
    retrieved_docs = vectorstore.similarity_search_with_score(question, k=3)
    
    # 6. Format context
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    context_docs = [doc for doc, score in retrieved_docs]
    context_text = format_docs(context_docs)
    
    # 7. Prompt
    prompt = ChatPromptTemplate.from_template(
        "Answer using only this context:\n{context}\n\nQuestion: {question}"
    )
    
    # 8. LLM
    llm = ChatOpenAI(model="gpt-4o-mini")
    
    # 9. Chain
    chain = prompt | llm | StrOutputParser()
    
    # 10. Generate answer
    answer = chain.invoke({
        "context": context_text,
        "question": question
    })
    
    # 11. Prepare sources
    sources = [
        {
            "content": doc.page_content,
            "score": float(score)
        }
        for doc, score in retrieved_docs
    ]
    
    return {
        "answer": answer,
        "sources": sources
    }