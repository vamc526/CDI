"""
Conversational Document Intelligence — Streamlit UI.
Upload PDFs, build FAISS index, and chat with your documents using Gemini Pro.
"""
import os
import sys

import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from src.document_processor import (
    load_pdfs_from_uploaded_files,
    chunk_documents,
    build_faiss_index,
    load_faiss_index,
)
from src.rag_chain import build_rag_chain, get_llm

FAISS_INDEX_DIR = os.path.join(os.path.dirname(__file__), "faiss_index")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def check_api_key():
    if not os.environ.get("GOOGLE_API_KEY"):
        st.error(
            "**GOOGLE_API_KEY** is not set. Add it to a `.env` file or set the environment variable. "
            "Get a key from [Google AI Studio](https://makersuite.google.com/app/apikey)."
        )
        st.stop()


def main():
    st.set_page_config(
        page_title="Conversational Document Intelligence",
        page_icon="📄",
        layout="centered",
    )
    st.title("📄 Conversational Document Intelligence")
    st.caption("Upload PDFs → FAISS embeddings → Ask questions with Gemini Pro")

    check_api_key()

    # Session state
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar: PDF upload and index
    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Select one or more PDFs to index.",
        )

        if st.button("Build / Update index", type="primary") and uploaded_files:
            with st.spinner("Loading PDFs and building FAISS index..."):
                try:
                    docs = load_pdfs_from_uploaded_files(uploaded_files)
                    if not docs:
                        st.warning("No text could be extracted from the uploaded PDFs.")
                    else:
                        chunks = chunk_documents(docs, CHUNK_SIZE, CHUNK_OVERLAP)
                        st.session_state.vector_store = build_faiss_index(
                            chunks, index_dir=FAISS_INDEX_DIR
                        )
                        st.session_state.rag_chain = build_rag_chain(
                            st.session_state.vector_store
                        )
                        st.success(f"Indexed {len(chunks)} chunks from {len(docs)} pages.")
                except Exception as e:
                    st.error(f"Error building index: {e}")

        # Option to load existing index
        if os.path.isdir(FAISS_INDEX_DIR) and st.session_state.vector_store is None:
            if st.button("Load existing index"):
                try:
                    st.session_state.vector_store = load_faiss_index(FAISS_INDEX_DIR)
                    st.session_state.rag_chain = build_rag_chain(
                        st.session_state.vector_store
                    )
                    st.success("Loaded existing FAISS index.")
                except Exception as e:
                    st.error(f"Error loading index: {e}")

        if st.session_state.rag_chain is not None:
            st.info("Index ready. Ask questions in the chat below.")

    # Chat area
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        if st.session_state.rag_chain is None:
            st.warning("Upload PDFs and build the index first (see sidebar).")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.rag_chain.invoke(prompt)
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"Error: {e}"}
                    )


if __name__ == "__main__":
    main()
