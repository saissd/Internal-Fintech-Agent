import os
from dataclasses import dataclass

# Load .env if present
try:
    from dotenv import load_dotenv, find_dotenv
    p = find_dotenv()
    if p:
        load_dotenv(p, override=False)
except Exception:
    pass

@dataclass
class Settings:
    api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    base_url: str = (os.getenv("OPENAI_BASE_URL", "") or "").strip() or None

    gen_model: str = os.getenv("GEN_MODEL", "mistralai/mixtral-8x7b-instruct").strip()
    embed_model_api: str = os.getenv("EMBED_MODEL_API", "nvidia/nv-embed-v1").strip()
    embed_dim: int = int(os.getenv("EMBED_DIM", "4096"))

    doc_path: str = os.getenv("DOC_PATH", "./data/Fintech_intake.docx").strip()
    index_dir: str = os.getenv("INDEX_DIR", "./index").strip()

    top_k: int = int(os.getenv("TOP_K", "6"))
    bm25_k: int = int(os.getenv("BM25_K", "100"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    mmr_lambda: float = float(os.getenv("MMR_LAMBDA", "0.4"))
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "3000"))

    def validate(self):
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is empty. Check your .env or shell env.")

SETTINGS = Settings()
SETTINGS.validate()
