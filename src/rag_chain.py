"""
RAG (Retrieval-Augmented Generation) chain using Gemini Pro and FAISS retrieval.
"""
import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


SYSTEM_PROMPT = """You are a helpful assistant that answers questions based only on the provided context from the user's documents. If the context does not contain relevant information, say so clearly. Do not invent facts. When you use information from the context, you may cite the source file when helpful."""

USER_PROMPT = """Context from the documents:
{context}

Question: {question}

Answer based on the context above:"""


def get_llm(
    model_name: str = "gemini-1.5-pro",
    temperature: float = 0.2,
    api_key: Optional[str] = None,
) -> ChatGoogleGenerativeAI:
    """Create Gemini chat model."""
    key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("GOOGLE_API_KEY must be set in environment or passed as api_key.")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=key,
        convert_system_message_to_human=True,
    )


def build_rag_chain(vector_store: FAISS, llm: Optional[ChatGoogleGenerativeAI] = None):
    """Build a RAG chain: retrieve from FAISS, then generate with Gemini."""
    if llm is None:
        llm = get_llm()

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    def format_docs(docs):
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def query_rag(
    chain,
    question: str,
    chat_history: Optional[List] = None,
) -> str:
    """Run a single question through the RAG chain. chat_history is optional for future multi-turn."""
    return chain.invoke(question)
