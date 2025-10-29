# rag/search_adapters.py
from typing import Any, Dict, Optional

class VectorShim:
    """
    Thin adapter to normalize your vector store to `.search(text, top_k, filters)`.
    Replace the body with your real call (FAISS + metadata filter logic).
    """
    def __init__(self, vs: Any):
        self.vs = vs

    def search(self, text: str, top_k: int, filters: Optional[Dict[str, Any]] = None):
        # Example expected output: list of hits, each hit exposing .metadata or dict["metadata"]
        # Implement your filter handling (owner=status= etc.) inside your store search if needed.
        return self.vs.search(text=text, top_k=top_k, filters=filters)


class BM25Shim:
    """
    Thin adapter to normalize your BM25 index to `.search(text, top_k, filters)`.
    """
    def __init__(self, bm25_idx: Any):
        self.idx = bm25_idx

    def search(self, text: str, top_k: int, filters: Optional[Dict[str, Any]] = None):
        return self.idx.search(text=text, top_k=top_k, filters=filters)
