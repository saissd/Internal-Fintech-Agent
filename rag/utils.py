# rag/utils.py
import re
from typing import List, Dict

# ---------- Token utils (optional; used by ingest) ----------
try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text or ""))
except Exception:
    def count_tokens(text: str) -> int:
        return max(1, len((text or "").split()))

# ---------- Normalization ----------
def norm(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s+", " ", s.strip())
    return s.lower()

def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

# ---------- Project block splitting (used by ingest/scripts) ----------
def split_projects_strict(text: str) -> List[str]:
    """
    Split the intake doc into blocks starting with '<number>. <Title>'.
    Keeps each project self-contained to avoid cross-bleed.
    """
    lines = (text or "").splitlines()
    idxs = []
    rx = re.compile(r"^\s*\d+\.\s+.+")
    for i, ln in enumerate(lines):
        if rx.match(ln.strip()):
            idxs.append(i)
    if not idxs:
        return [text.strip()] if (text or "").strip() else []
    idxs.append(len(lines))
    blocks = []
    for a, b in zip(idxs[:-1], idxs[1:]):
        blk = "\n".join(lines[a:b]).strip()
        if blk:
            blocks.append(blk)
    return blocks

def dedupe_keep_longer(chunks: List[str]) -> List[str]:
    """
    Deduplicate by normalized text (collapse whitespace, lowercase),
    keep the longer version if duplicates exist.
    """
    best: Dict[str, str] = {}
    for c in chunks:
        key = re.sub(r"\s+", " ", (c or "").strip().lower())
        prev = best.get(key)
        if prev is None or len(c) > len(prev):
            best[key] = c
    return list(best.values())

# ---------- Field regexes (robust to small variations) ----------
FIELD_RX = {
    "status": re.compile(r"^\s*status\s*:\s*(.+)$", re.I),
    "owner": re.compile(r"^\s*(product\s*owner|owner)\s*:\s*(.+)$", re.I),
    "reason": re.compile(r"^\s*(reason|reason\s*for\s*halt)\s*:\s*(.+)$", re.I),
    "value":  re.compile(r"^\s*value(\s*|-)?proposition\s*:\s*(.+)$", re.I),
}
HEADER_RX = re.compile(r"^\s*\d+\.\s+(.+?)\s*$")

def parse_project_block(text: str) -> Dict[str, str]:
    """Parse one project block into fields: name, status, owner, reason, value."""
    out = {"name": "", "status": "", "owner": "", "reason": "", "value": ""}
    lines = [l.rstrip() for l in (text or "").splitlines() if l.strip()]

    # header / name (first few lines)
    for ln in lines[:4]:
        m = HEADER_RX.match(ln.strip())
        if m:
            out["name"] = _clean(m.group(1).strip().strip('"'))
            break

    # fields
    for ln in lines:
        if not out["status"]:
            m = FIELD_RX["status"].match(ln);  out["status"] = _clean(m.group(1)) if m else out["status"]
        if not out["owner"]:
            m = FIELD_RX["owner"].match(ln);   out["owner"]  = _clean(m.group(2)) if m else out["owner"]
        if not out["reason"]:
            m = FIELD_RX["reason"].match(ln);  out["reason"] = _clean(m.group(2)) if m else out["reason"]
        if not out["value"]:
            m = FIELD_RX["value"].match(ln);   out["value"]  = _clean(m.group(2)) if m else out["value"]

    return out
