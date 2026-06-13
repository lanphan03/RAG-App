from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, COLLECTION_NAME
from embeddings import get_embeddings
from vectorstore import reset_vectorstore, set_vectorstore


def ingest_document(file_path: str):
    reset_vectorstore()

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No text could be extracted from this PDF.")

    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    set_vectorstore(vectorstore)
    print(f"Ingested {len(chunks)} chunks from {file_path}")
    return vectorstore
