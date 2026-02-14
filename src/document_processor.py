"""
PDF document loading, chunking, and FAISS vector store creation.
"""
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_pdfs_from_paths(pdf_paths: List[str]) -> List[Document]:
    """Load text from multiple PDF files."""
    all_docs: List[Document] = []
    for path in pdf_paths:
        path = path.strip()
        if not path or not os.path.isfile(path):
            continue
        if not path.lower().endswith(".pdf"):
            continue
        loader = PyPDFLoader(path)
        docs = loader.load()
        # Tag source for retrieval display
        for d in docs:
            d.metadata["source_file"] = os.path.basename(path)
        all_docs.extend(docs)
    return all_docs


def load_pdfs_from_uploaded_files(uploaded_files) -> List[Document]:
    """Load text from Streamlit uploaded file objects; writes to temp files for PyPDFLoader."""
    all_docs: List[Document] = []
    for uf in uploaded_files:
        if uf is None or not uf.name.lower().endswith(".pdf"):
            continue
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for d in docs:
                d.metadata["source_file"] = uf.name
            all_docs.extend(docs)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return all_docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split documents into overlapping chunks for embedding."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_faiss_index(
    documents: List[Document],
    embedding_model: Optional[GoogleGenerativeAIEmbeddings] = None,
    index_dir: Optional[str] = None,
) -> FAISS:
    """Build a FAISS vector store from documents. Optionally persist to disk."""
    if not documents:
        raise ValueError("No documents to index.")
    if embedding_model is None:
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001"
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )
    vector_store = FAISS.from_documents(documents, embedding_model)
    if index_dir:
        Path(index_dir).mkdir(parents=True, exist_ok=True)
        vector_store.save_local(index_dir)
    return vector_store


def load_faiss_index(
    index_dir: str,
    embedding_model: Optional[GoogleGenerativeAIEmbeddings] = None,
) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    if embedding_model is None:
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001"
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )
    return FAISS.load_local(
        index_dir,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
