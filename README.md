# Internal-Fintech-Agent-NVIDIA (ChatGPT-style RAG)

**Source of truth:** `data/Fintech_intake.docx`  
**Architecture:** Query Analyzer → Hybrid Retriever (FAISS+BM25) → Grounded Answerer  
**Embeddings:** NVIDIA `nvidia/nv-embed-v1` via API (no downloads)  
**LLM:** `mistralai/mixtral-8x7b-instruct` via NVIDIA NIM (OpenAI-compatible)  
**UI:** Flask chat with citations/contexts

## 1) Windows Setup (Python 3.11.9)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set:
```
OPENAI_API_KEY=<your_nvidia_api_key>
```

Place your DOCX at:
```
data/Fintech_intake.docx
```

## 2) Build index (uses NVIDIA Embedding API)
```powershell
python -m rag.ingest
```

## 3) Run chat UI
```powershell
python -m app.server
# open http://127.0.0.1:8008
```

## 4) Validation Report (Section II)
```powershell
python scripts/validate.py > validation_output.txt
```
Include `validation_output.txt` in your submission.

## 5) Architectural Overview (1 page)
- **LLM:** `mistralai/mixtral-8x7b-instruct` (OpenAI-compatible endpoint at `https://integrate.api.nvidia.com/v1`).
- **Embeddings:** `nvidia/nv-embed-v1` (4096-d) via API (no local download).
- **Chunking:** Structure-aware split then semantic chunks (~350 tokens), capped to avoid context overflow.
- **Vector DB:** FAISS (cosine via IP on normalized vectors) + BM25; RRF-style fusion for robust recall.
- **Answering:** Grounded Answerer uses only retrieved contexts; excludes irrelevant fields; shows contexts inline.
- **Conversation:** Short-term memory buffer supports follow-ups.

## 6) Notes
- This project **does not** download models; all model calls are remote via NVIDIA NIM.
- You may switch the LLM in `.env` by changing `GEN_MODEL`.

## 7) Troubleshooting
- If you see 401 errors, verify `OPENAI_API_KEY` and that your NVIDIA account has credits.
- If FAISS errors on dim mismatch, confirm `EMBED_DIM` is `4096` to match `nv-embed-v1`.
- Re-run `python -m rag.ingest` whenever you change embeddings or the document.
