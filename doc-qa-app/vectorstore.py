import threading

import chromadb
from langchain_community.vectorstores import Chroma

from config import CHROMA_DIR, COLLECTION_NAME
from embeddings import get_embeddings

_lock = threading.Lock()
_vectorstore = None


def _clear_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except (ValueError, chromadb.errors.NotFoundError):
        pass


def reset_vectorstore():
    global _vectorstore
    with _lock:
        _vectorstore = None
        _clear_collection()


def set_vectorstore(vectorstore: Chroma):
    global _vectorstore
    with _lock:
        _vectorstore = vectorstore


def get_vectorstore() -> Chroma:
    global _vectorstore
    with _lock:
        if _vectorstore is None:
            _vectorstore = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=get_embeddings(),
                collection_name=COLLECTION_NAME,
            )
        return _vectorstore
