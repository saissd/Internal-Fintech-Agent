# rag/ingest.py
import os, json, uuid, argparse, shutil
from typing import List, Dict
import numpy as np
import faiss
import docx2txt
from rank_bm25 import BM25Okapi
from openai import OpenAI

from rag.config import SETTINGS
from rag.utils import split_projects_strict, dedupe_keep_longer, count_tokens

IDX_DIR = SETTINGS.index_dir
os.makedirs(IDX_DIR, exist_ok=True)

def _read_source_text(path: str) -> str:
    p = (path or "").strip()
    if not p:
        return ""
    if p.lower().endswith(".docx"):
        return docx2txt.process(p) or ""
    # allow plain .txt fallbacks if needed
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""

def _embed_texts_api(client: OpenAI, texts: List[str]) -> np.ndarray:
    """Calls NVIDIA NIM (OpenAI-compatible) embeddings; returns L2-normalized float32 matrix."""
    if not texts:
        return np.zeros((0, SETTINGS.embed_dim), dtype="float32")
    B = 64
    vecs: List[np.ndarray] = []
    for i in range(0, len(texts), B):
        batch = texts[i:i+B]
        resp = client.embeddings.create(model=SETTINGS.embed_model_api, input=batch)
        arr = np.array([d.embedding for d in resp.data], dtype="float32")
        vecs.append(arr)
    X = np.vstack(vecs)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X / norms).astype("float32")

def _build_bm25(chunks: List[str]) -> Dict:
    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return {"corpus": tokenized, "idf": bm25.idf, "avg_idf": bm25.average_idf}

def _save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def _clean_index_dir():
    if os.path.exists(IDX_DIR):
        shutil.rmtree(IDX_DIR)
    os.makedirs(IDX_DIR, exist_ok=True)

def run(clean: bool = False):
    if clean:
        print("🧹 Cleared ./index")
        _clean_index_dir()

    # 1) Read full document
    full_text = _read_source_text(SETTINGS.doc_path)
    if not full_text.strip():
        raise SystemExit(f"Empty document at {SETTINGS.doc_path}")

    # 2) Persist full document for verifier (always!)
    full_doc_path = os.path.join(IDX_DIR, "full_doc.txt")
    with open(full_doc_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    # 3) Project-level splitting (exactly one chunk per project)
    projects = split_projects_strict(full_text)
    # keep for safety (should already be clean)
    projects = [p.strip() for p in projects if p.strip()]
    # optional de-dup
    projects = dedupe_keep_longer(projects)

    # 4) Prepare metadata
    meta = [{"id": str(uuid.uuid4()), "text": c} for c in projects]

    # 5) Embeddings + FAISS
    client = OpenAI(api_key=SETTINGS.api_key, base_url=SETTINGS.base_url or None)
    X = _embed_texts_api(client, [m["text"] for m in meta])
    if X.shape[1] != SETTINGS.embed_dim:
        raise SystemExit(f"Embedding dim mismatch. Got {X.shape[1]}, expected {SETTINGS.embed_dim}. Check EMBED_DIM in .env.")
    index = faiss.IndexFlatIP(SETTINGS.embed_dim)
    index.add(X)
    faiss.write_index(index, os.path.join(IDX_DIR, "faiss.index"))

    # 6) BM25 (for hybrid retrieval)
    bm = _build_bm25([m["text"] for m in meta])
    _save_json({"corpus": bm["corpus"], "idf": bm["idf"], "avg_idf": bm["avg_idf"]}, os.path.join(IDX_DIR, "bm25.json"))

    # 7) Save meta (chunks)
    _save_json(meta, os.path.join(IDX_DIR, "meta.json"))

    print(f"📚 Ingested {len(meta)} project chunks successfully.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="Delete and rebuild ./index")
    args = ap.parse_args()
    run(clean=args.clean)
