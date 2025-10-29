# rag/intent_orchestrator.py
"""
Universal intent router for project Q&A — not just owners.

Capabilities:
1) People/Teams: "projects by king", "tasks for neha", "what did platform team ship"
2) Status: "completed projects", "in progress by king", "halted since July"
3) Time: "updated last week", "between Aug 1 and Sept 15", "in October 2025"
4) Keywords: "show projects about compliance reporting"
5) Counts: "how many completed by king"
6) Details: "open compliance reporting automator"
7) Mixed filters (owner + status + time + keywords)

Integrate:
- from rag.intent_orchestrator import orchestrate, Stores, VectorShim, BM25Shim, Project
- payload = orchestrate(query, stores)
- If payload is None, fall back to your generic RAG.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import datetime as _dt
import re
from rapidfuzz import process, fuzz

# Optional deps; safe if missing
try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
except Exception:
    _NLP = None

try:
    import dateparser
except Exception:
    dateparser = None

# ---------- Data contracts ----------
@dataclass
class Project:
    id: str
    title: str
    owners: List[str]
    status: str
    description: str
    url: Optional[str] = None
    updated_at: Optional[str] = None  # ISO "YYYY-MM-DD"

@dataclass
class Stores:
    projects: List[Project]
    vector_search: Any      # .search(text, top_k, filters)
    bm25_search: Any        # .search(text, top_k, filters)

# ---------- Utils ----------
_NORMALIZE = re.compile(r"[^a-z0-9]+")

STATUSES = {
    "done": "done",
    "completed": "done",
    "complete": "done",
    "finished": "done",
    "in progress": "in_progress",
    "active": "in_progress",
    "ongoing": "in_progress",
    "halted": "halted",
    "paused": "halted",
    "on hold": "halted",
    "planned": "planned",
    "backlog": "planned",
}

MONTHS = {m.lower(): i for i, m in enumerate([
    "", "January","February","March","April","May","June",
    "July","August","September","October","November","December"
])}

def norm(s: str) -> str:
    return _NORMALIZE.sub(" ", (s or "").strip().lower()).strip()

# ---------- Registry & fuzzy match ----------
def build_owner_registry(projects: List[Project]) -> Dict[str, str]:
    reg: Dict[str, str] = {}
    for p in projects:
        for owner in (p.owners or []):
            key = norm(owner)
            if not key:
                continue
            reg[key] = owner
            for token in key.split():
                if len(token) >= 3:
                    reg.setdefault(token, owner)
    return reg

def resolve_owner(mention: str, registry: Dict[str, str]) -> Optional[str]:
    if not mention or not registry:
        return None
    m = norm(mention)
    match, score, _ = process.extractOne(m, list(registry.keys()), scorer=fuzz.WRatio)
    return registry[match] if score >= 80 else None

# ---------- Slot extraction ----------
def extract_person(q: str) -> Optional[str]:
    if _NLP is not None:
        doc = _NLP(q)
        ents = [e.text for e in doc.ents if e.label_ in {"PERSON", "ORG"}]
        if ents:
            return ents[0]
    m = re.search(r"\bby\s+([A-Z][\w\-']+(?:\s+[A-Z][\w\-']+)*)", q)
    if m: return m.group(1)
    m = re.search(r"\bfor\s+([A-Z][\w\-']+(?:\s+[A-Z][\w\-']+)*)", q)
    if m: return m.group(1)
    m = re.search(r"\b([A-Za-z][\w\-']+)\s+projects?\b", q)
    if m: return m.group(1)
    return None

def extract_status(q: str) -> Optional[str]:
    qn = norm(q)
    for k, v in STATUSES.items():
        if k in qn:
            return v
    return None

def _parse_datephrase(s: str) -> Optional[_dt.date]:
    if not s:
        return None
    if dateparser:
        d = dateparser.parse(s)
        if d:
            return d.date()
    m = re.match(r"(20\d{2})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, da = map(int, m.groups())
        return _dt.date(y, mo, da)
    return None

def extract_daterange(q: str) -> Tuple[Optional[str], Optional[str]]:
    qn = q.lower()
    m = re.search(r"between\s+([^\n]+?)\s+and\s+([^\n]+)$", qn)
    if m:
        a, b = m.group(1), m.group(2)
        da, db = _parse_datephrase(a), _parse_datephrase(b)
        return (da.isoformat() if da else None, db.isoformat() if db else None)
    if "last week" in qn:
        today = _dt.date.today(); start = today - _dt.timedelta(days=7)
        return (start.isoformat(), today.isoformat())
    if "last month" in qn:
        today = _dt.date.today()
        start = today.replace(day=1) - _dt.timedelta(days=1)
        start = start.replace(day=1)
        return (start.isoformat(), today.isoformat())
    m = re.search(r"since\s+([\w\s,\-]+)$", qn)
    if m:
        d = _parse_datephrase(m.group(1))
        return (d.isoformat() if d else None, None)
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2})", qn)
    if m:
        mo, y = MONTHS[m.group(1)], int(m.group(2))
        start = _dt.date(y, mo, 1)
        end = _dt.date(y+1, 1, 1) if mo == 12 else _dt.date(y, mo+1, 1)
        return (start.isoformat(), end.isoformat())
    return (None, None)

def extract_keywords(q: str) -> List[str]:
    qn = norm(q)
    stop = {"show","list","give","me","the","a","an","of","all","any","please","projects","project","tasks","about","for","by","from","with"}
    toks = [t for t in qn.split() if t not in stop and len(t) > 2]
    return toks[:6]

# ---------- Intent detection ----------
def detect_intent(q: str) -> str:
    qn = norm(q)
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", qn):
        return "count_projects"
    if re.search(r"\b(open|details|summary)\b", qn) and re.search(r"\bproject\b|\bportfolio\b|\bcompliance\b", qn):
        return "project_details"
    if re.search(r"\bby\b|\bfor\b|\bowned by\b|\bled by\b", qn) or re.search(r"\b\w+\s+projects\b", qn):
        return "projects_by_filters"
    if any(k in qn for k in ["completed","in progress","halted","planned","last week","last month","since","between"]):
        return "projects_by_filters"
    return "keyword_search"

# ---------- Core orchestrator ----------
def orchestrate(query: str, stores: Stores, top_k: int = 10) -> Optional[Dict[str, Any]]:
    intent = detect_intent(query)
    registry = build_owner_registry(stores.projects)
    mention = extract_person(query)
    owner = resolve_owner(mention or "", registry)
    status = extract_status(query)
    date_from, date_to = extract_daterange(query)
    keywords = extract_keywords(query)

    if intent == "count_projects":
        return handle_count(stores, owner=owner, status=status, date_from=date_from, date_to=date_to, keywords=keywords)
    if intent == "project_details":
        return handle_details(stores, query)
    if intent == "projects_by_filters":
        return handle_list(stores, owner=owner, status=status, date_from=date_from, date_to=date_to, keywords=keywords, top_k=top_k)
    if intent == "keyword_search":
        return handle_list(stores, owner=None, status=None, date_from=None, date_to=None, keywords=keywords, top_k=top_k)
    return None

# ---------- Handlers ----------
def _build_filters(owner: Optional[str], status: Optional[str], date_from: Optional[str], date_to: Optional[str]) -> Dict[str, Any]:
    flt: Dict[str, Any] = {}
    if owner: flt["owner"] = owner
    if status: flt["status"] = status
    if date_from or date_to: flt["updated_at"] = {"from": date_from, "to": date_to}
    return flt

def _search_hybrid(stores: Stores, text: str, top_k: int, filters: Dict[str, Any]):
    vhits = stores.vector_search.search(text, top_k=top_k, filters=filters)
    thits = stores.bm25_search.search(text, top_k=top_k, filters=filters)
    return vhits, thits

def handle_list(
    stores: Stores,
    owner: Optional[str],
    status: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
    keywords: List[str],
    top_k: int = 10
) -> Dict[str, Any]:
    filters = _build_filters(owner, status, date_from, date_to)
    query_text = " ".join(keywords) or "project list"
    vhits, thits = _search_hybrid(stores, query_text, top_k=top_k, filters=filters)

    seen = set(); items: List[Dict[str, Any]] = []
    def add(hit):
        meta = getattr(hit, "metadata", {}) or hit.get("metadata", {})
        pid = meta.get("project_id")
        if pid and pid not in seen:
            seen.add(pid)
            items.append({
                "id": pid,
                "title": meta.get("project_title", pid),
                "owners": meta.get("owners") or ([meta.get("owner")] if meta.get("owner") else []),
                "status": meta.get("status", "unknown"),
                "updated_at": meta.get("updated_at"),
                "url": meta.get("url"),
                "description": (meta.get("summary") or meta.get("text") or "")[:400],
            })

    for h in vhits: add(h)
    for h in thits:
        if len(items) >= top_k: break
        add(h)

    if not items:
        for p in stores.projects:
            if owner and not any(norm(o) == norm(owner) for o in p.owners): continue
            if status and STATUSES.get(p.status, p.status) != status: continue
            items.append(p.__dict__)

    return {"type": "project_list", "filters": {"owner": owner, "status": status, "date_from": date_from, "date_to": date_to, "keywords": keywords}, "count": len(items), "projects": items}

def handle_count(stores: Stores, owner: Optional[str], status: Optional[str], date_from: Optional[str], date_to: Optional[str], keywords: List[str]) -> Dict[str, Any]:
    listing = handle_list(stores, owner, status, date_from, date_to, keywords, top_k=1000)
    return {"type": "count", "filters": listing["filters"], "count": listing["count"], "note": "count derived from filtered listing"}

def handle_details(stores: Stores, query: str) -> Dict[str, Any]:
    titles = [p.title for p in stores.projects if p.title]
    if titles:
        match, score, _ = process.extractOne(query, titles, scorer=fuzz.WRatio)
        if score >= 80:
            p = next(p for p in stores.projects if p.title == match)
            return {"type": "project_details", "project": p.__dict__}
    vh, th = _search_hybrid(stores, query, top_k=1, filters={})
    hit = (vh + th)[0] if (vh or th) else None
    if hit:
        meta = getattr(hit, "metadata", {}) or hit.get("metadata", {})
        return {
            "type": "project_details",
            "project": {
                "id": meta.get("project_id"),
                "title": meta.get("project_title"),
                "owners": meta.get("owners") or ([meta.get("owner")] if meta.get("owner") else []),
                "status": meta.get("status"),
                "updated_at": meta.get("updated_at"),
                "url": meta.get("url"),
                "description": meta.get("summary") or meta.get("text") or "",
            }
        }
    return {"type": "not_found", "message": "Couldn't find a matching project."}

# ---------- Example shims ----------
class BM25Shim:
    def __init__(self, idx): self.idx = idx
    def search(self, text: str, top_k: int, filters: Optional[Dict[str, Any]] = None):
        return self.idx.search(text, top_k=top_k, filters=filters)

class VectorShim:
    def __init__(self, vs): self.vs = vs
    def search(self, text: str, top_k: int, filters: Optional[Dict[str, Any]] = None):
        return self.vs.search(text, top_k=top_k, filters=filters)
