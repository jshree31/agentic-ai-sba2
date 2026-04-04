"""
TASK 16: Conversational RAG
------------------------------
Build a RAG pipeline that is aware of conversation history.

Requirements:
  - Use create_history_aware_retriever to rephrase follow-up
    questions into standalone queries.
  - Use create_retrieval_chain + create_stuff_documents_chain
    to answer with context.
  - Run a 2-turn conversation:
      Turn 1: "What is LangChain?"
      Turn 2: "What version introduced LCEL?"  ← follow-up
  - Return both answers as a list: [answer1, answer2]

HINT:
  from langchain.chains import create_history_aware_retriever
  from langchain.chains import create_retrieval_chain
  from langchain.chains.combine_documents import create_stuff_documents_chain
  from langchain_core.messages import HumanMessage, AIMessage

  contextualize_prompt — asks the LLM to rephrase the question
                         given history.
  qa_prompt           — answers based on context + history.
"""
"""
TASK 16: Conversational RAG
------------------------------
Build a RAG pipeline that is aware of conversation history.
"""

from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

RAG_DOCUMENTS = [
    "LangChain v0.2 introduced LangChain Expression Language (LCEL) for composing chains.",
    "pgvector is a PostgreSQL extension supporting L2, inner product, and cosine distance.",
    "LangSmith provides tracing for every LLM call including token counts and latency.",
    "RAG stands for Retrieval-Augmented Generation and improves factual accuracy of LLMs.",
    "OpenAI's text-embedding-3-small produces 1536-dimensional embedding vectors.",
    "LangChain agents use a ReAct loop: Thought → Action → Observation → Answer.",
]


def conversational_rag(documents: list) -> list:

    llm = ChatOpenAI(model="gpt-4o-mini")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Create vector store and retriever
    vectorstore = FAISS.from_texts(documents, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # 1. Contextualize prompt for history-aware retriever
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "Given a chat history and the latest user question "
         "which might reference context in the chat history, "
         "formulate a standalone question which can be understood "
         "without the chat history. Do NOT answer the question, "
         "just reformulate it if needed and otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # 2. QA Prompt
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a helpful assistant. Answer the question using only the provided context. "
         "Take into account the conversation history when relevant. "
         "If the answer is not in the context, say you don't know.\n\n"
         "{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # 3. Create chains
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    rag_chain = create_retrieval_chain(
        history_aware_retriever, 
        question_answer_chain
    )

    # Run 2-turn conversation
    chat_history = []

    # Turn 1
    question_1 = "What is LangChain?"
    result_1 = rag_chain.invoke({
        "input": question_1,
        "chat_history": chat_history
    })
    answer_1 = result_1["answer"]

    # Update history
    chat_history.extend([
        HumanMessage(content=question_1),
        AIMessage(content=answer_1)
    ])

    # Turn 2 (follow-up question)
    question_2 = "What version introduced LCEL?"
    result_2 = rag_chain.invoke({
        "input": question_2,
        "chat_history": chat_history
    })
    answer_2 = result_2["answer"]

    return [answer_1, answer_2]


if __name__ == "__main__":
    conv_answers = conversational_rag(RAG_DOCUMENTS)
    
    print("  Turn 1:", conv_answers[0])
    print("\n  Turn 2:", conv_answers[1])