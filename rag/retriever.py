# rag/retriever.py
import os, json
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from openai import OpenAI

from rag.config import SETTINGS

INDEX_DIR = SETTINGS.index_dir
TOP_K = getattr(SETTINGS, "top_k", 6)
RRF_K = getattr(SETTINGS, "rrf_k", 60)
MMR_LAMBDA = getattr(SETTINGS, "mmr_lambda", 0.4)

def _load_faiss() -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    ix_path = os.path.join(INDEX_DIR, "faiss.index")
    meta_path = os.path.join(INDEX_DIR, "meta.json")
    if not (os.path.exists(ix_path) and os.path.exists(meta_path)):
        raise SystemExit("Index not built. Run: python -m rag.ingest --clean")
    index = faiss.read_index(ix_path)
    meta = json.load(open(meta_path, encoding="utf-8"))
    return index, meta

def _load_bm25() -> BM25Okapi:
    bm_path = os.path.join(INDEX_DIR, "bm25.json")
    if not os.path.exists(bm_path):
        raise SystemExit("BM25 not found. Re-run ingest.")
    bm = json.load(open(bm_path, encoding="utf-8"))

    # support both new ("corpus") and old ("bm25_corpus") keys
    corpus_tokens = bm.get("corpus") or bm.get("bm25_corpus")
    if not corpus_tokens:
        raise SystemExit("BM25 file missing 'corpus' tokens.")

    # Rebuild BM25 from tokens (robust across versions)
    return BM25Okapi(corpus_tokens)

def _embed_query(text: str) -> np.ndarray:
    client = OpenAI(api_key=SETTINGS.api_key, base_url=SETTINGS.base_url or None)
    r = client.embeddings.create(model=SETTINGS.embed_model_api, input=[text or ""])
    v = np.array(r.data[0].embedding, dtype="float32")
    n = np.linalg.norm(v) + 1e-12
    return (v / n).astype("float32")

def _rrf(ranked_lists: List[List[int]], k: int = 60) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores

def _mmr_select(cands: List[int], doc_vecs: np.ndarray, q_vec: np.ndarray, lam: float, top_k: int) -> List[int]:
    # Greedy MMR to diversify FAISS top candidates if we have their vectors.
    chosen: List[int] = []
    remaining = set(cands)
    # Precompute similarities
    sims = {}
    for i in cands:
        sims[i] = float(np.dot(doc_vecs[i], q_vec))

    while remaining and len(chosen) < top_k:
        best_i, best_score = None, -1e9
        for i in list(remaining):
            diversity = 0.0
            if chosen:
                # max similarity to already chosen
                diversity = max(float(np.dot(doc_vecs[i], doc_vecs[j])) for j in chosen)
            score = lam * sims[i] - (1 - lam) * diversity
            if score > best_score:
                best_i, best_score = i, score
        remaining.remove(best_i)
        chosen.append(best_i)
    return chosen

class HybridRetriever:
    """
    Hybrid retrieval:
      - FAISS (IP over normalized vectors) for semantic
      - BM25 for lexical
      - RRF fuse → then optional MMR diversify
    Returns: {"contexts": [{"text": ...}, ...]}
    """
    def __init__(self):
        self.index, self.meta = _load_faiss()
        self.bm25 = _load_bm25()
        # Keep a matrix of doc vectors in RAM for MMR (optional). If huge, skip.
        # We read vectors back from FAISS; for IndexFlatIP they are not directly accessible,
        # so we’ll re-embed meta texts once at init if small corpus (10 docs → trivial).
        texts = [m["text"] for m in self.meta]
        self._doc_mat = self._embed_docs(texts)

    def _embed_docs(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, SETTINGS.embed_dim), dtype="float32")
        client = OpenAI(api_key=SETTINGS.api_key, base_url=SETTINGS.base_url or None)
        B = 64
        vecs = []
        for i in range(0, len(texts), B):
            batch = texts[i:i+B]
            r = client.embeddings.create(model=SETTINGS.embed_model_api, input=batch)
            arr = np.array([d.embedding for d in r.data], dtype="float32")
            # normalize
            arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
            vecs.append(arr)
        return np.vstack(vecs).astype("float32")

    def retrieve(self, query: str) -> Dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"contexts": []}

        # FAISS semantic
        q_vec = _embed_query(q).reshape(1, -1)
        # be generous on initial pool, then MMR diversify
        pool = max(TOP_K * 5, 20)
        D, I = self.index.search(q_vec, min(pool, len(self.meta)))
        faiss_ranking = [int(i) for i in I[0]]

        # BM25 lexical
        bm_scores = self.bm25.get_scores(q.lower().split())
        bm_ranking = list(np.argsort(-np.array(bm_scores)))  # highest first

        # RRF fusion
        # convert both lists to uniform list[int]
        fused = _rrf([faiss_ranking, bm_ranking], k=RRF_K)
        # take top N ids by fused score
        fused_sorted = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        fused_ids = [doc_id for doc_id, _ in fused_sorted[:max(TOP_K * 5, 20)]]

        # MMR diversify down to TOP_K using precomputed doc vectors
        if self._doc_mat.shape[0] == len(self.meta) and self._doc_mat.size > 0:
            mmr_ids = _mmr_select(fused_ids, self._doc_mat, q_vec[0], MMR_LAMBDA, TOP_K)
        else:
            mmr_ids = fused_ids[:TOP_K]

        # Final contexts
        contexts = [{"text": self.meta[i]["text"]} for i in mmr_ids]
        return {"contexts": contexts}
