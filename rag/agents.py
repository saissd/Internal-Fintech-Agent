# rag/agents.py — retrieval → draft → strict verifier (quote-only) → final
import os, json, re
from typing import Any, Dict, List, Optional
from openai import OpenAI

from rag.config import SETTINGS
from rag.retriever import HybridRetriever
from rag.memory import ConversationMemory
from rag.utils import count_tokens

NOT_FOUND = "Not found in document."

# =========================
# 1) SYSTEM PROMPTS
# =========================

GROUNDED_SYS = """
You are a Grounded Answerer for a Fintech RAG agent.
Use ONLY the provided contexts. Do NOT invent.

Rules:
- Be precise and minimal. If asked for names, return only names. If asked for a value proposition, return only that text.
- If the contexts do not contain the requested fact, answer exactly: "Not found in document."
- Use project names exactly as written.
- No prefaces like "Based on the document".
"""

VERIFIER_SYS = """
You are a Verifier. Your job is to check a DRAFT answer against the provided TEXT (contexts, and possibly the full document).

STRICT RULES:
1) You must quote ONLY from the provided TEXT. If a claimed fact is not explicitly present in TEXT, you must mark it as missing.
2) If the DRAFT is correct and fully supported, return it as-is (but keep it minimal).
3) If the DRAFT is partly wrong or incomplete, correct it using ONLY evidence from TEXT.
4) If the requested information is not present in TEXT, output exactly: "Not found in document."

Return JSON:
{
  "final_answer": "<minimal corrected answer or 'Not found in document.'>",
  "evidence": ["<short quotes proving key facts>", "..."]
}
Do not add extra commentary.
"""

# =========================
# 2) ORCHESTRATOR
# =========================

class Orchestrator:
    def __init__(self):
        self.client = OpenAI(api_key=SETTINGS.api_key, base_url=SETTINGS.base_url or None)
        self.retriever = HybridRetriever()
        self.memory = ConversationMemory(max_turns=12)

        # Load full doc (optional for verifier)
        self.full_doc: Optional[str] = None
        full_doc_path = os.path.join(SETTINGS.index_dir, "full_doc.txt")
        if os.path.exists(full_doc_path):
            try:
                with open(full_doc_path, "r", encoding="utf-8") as f:
                    self.full_doc = f.read()
            except Exception:
                self.full_doc = None

    # ---------- generic chat helper ----------
    def _chat(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 600) -> str:
        r = self.client.chat.completions.create(
            model=SETTINGS.gen_model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (r.choices[0].message.content or "").strip()

    # ---------- draft answer strictly from contexts ----------
    def _draft(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        blocks = [c.get("text", "") for c in contexts if isinstance(c, dict) and c.get("text")]
        if not blocks:
            return NOT_FOUND
        ctx_text = "\n\n".join(blocks)
        user = f"Question:\n{query}\n\nContexts:\n{ctx_text}"
        ans = self._chat(GROUNDED_SYS, user, temperature=0.0, max_tokens=700)
        return ans if ans else NOT_FOUND

    # ---------- strict verifier: quote-only from provided text ----------
    def _verify(self, question: str, draft: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Compose TEXT: top-K chunk text + (optionally) full document if it fits
        pieces = [c.get("text", "") for c in contexts if isinstance(c, dict)]
        ctx_text = "\n\n".join(pieces)

        # Try to include full doc if token budget allows (light check)
        text_for_verifier = ctx_text
        if self.full_doc:
            # Don't blow up context: simple cap using token count
            if count_tokens(ctx_text) < 6000 and count_tokens(self.full_doc) < 12000:
                text_for_verifier = ctx_text + "\n\n----- FULL DOCUMENT BELOW -----\n\n" + self.full_doc

        payload = {
            "question": question,
            "draft": draft,
            "TEXT": text_for_verifier
        }
        user = json.dumps(payload, ensure_ascii=False)

        raw = self._chat(VERIFIER_SYS, user, temperature=0.0, max_tokens=700)
        # strip fences then parse JSON
        s = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I).strip()
        s = re.sub(r"\s*```$", "", s).strip()
        try:
            obj = json.loads(s)
        except Exception:
            # fallback: if the model just replied with the phrase
            if raw.strip() == NOT_FOUND:
                return {"final_answer": NOT_FOUND, "evidence": []}
            # last resort: return draft
            return {"final_answer": draft, "evidence": []}

        final_answer = str(obj.get("final_answer", "")).strip()
        evidence = obj.get("evidence", [])
        # sanity checks
        if not final_answer:
            final_answer = NOT_FOUND
        if final_answer != NOT_FOUND:
            # ensure minimalism (no long prefaces)
            final_answer = re.sub(r"^\s*(Based on|From the|According to)\b.*?:\s*", "", final_answer, flags=re.I)
        if not isinstance(evidence, list):
            evidence = []
        return {"final_answer": final_answer, "evidence": evidence}

    def chat(self, query: str) -> Dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"answer": "Please enter a question.", "contexts": [], "suggestions": []}

        self.memory.add("user", q)

        # 1) Retrieve (hybrid)
        bundle = self.retriever.retrieve(q)
        contexts = bundle.get("contexts", [])[:SETTINGS.top_k if hasattr(SETTINGS, "top_k") else 6]

        # 2) Draft strictly from contexts
        draft = self._draft(q, contexts)

        # 3) Verify against contexts (+ optional full doc). Fail-closed if not supported.
        verified = self._verify(q, draft, contexts)
        final_answer = verified.get("final_answer") or NOT_FOUND

        # 4) Return minimal payload (you can surface evidence in UI if you like)
        self.memory.add("assistant", final_answer)
        return {
            "answer": final_answer,
            "contexts": contexts,
            "evidence": verified.get("evidence", [])[:5],  # optional: show in UI
            "suggestions": []
        }
