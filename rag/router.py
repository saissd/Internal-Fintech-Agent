# rag/router.py
from typing import Dict, List, Optional
import re

# ----- status synonyms (extensible) -----
STATUS_SYNONYMS = {
    "Halted": ["halt", "halted", "pause", "paused", "stopp", "stopped"],
    "Completed": ["complete", "completed", "done", "finished"],
    "In Progress": ["in progress", "ongoing", "underway", "working on"],
}

def _want_statuses(q: str) -> List[str]:
    ql = (q or "").lower()
    wanted: List[str] = []
    for label, kws in STATUS_SYNONYMS.items():
        if any(k in ql for k in kws):
            wanted.append(label)
    # dedupe keep order
    out, seen = [], set()
    for w in wanted:
        if w not in seen:
            seen.add(w); out.append(w)
    return out

def _extract_owner(q: str) -> Optional[str]:
    # matches "owned by X", "owner is X", "owner of X: <name>"
    m = re.search(r"(owned by|owner\s+(?:is|of)?)\s+(.+)", (q or ""), re.IGNORECASE)
    if m:
        name = m.group(2).strip().strip("?!.:")
        return name
    # quoted owner names
    m2 = re.search(r"['\"]([^'\"]{3,})['\"]", (q or ""))
    return m2.group(1).strip() if m2 else None

def route(query: str) -> Dict:
    ql = (query or "").lower()
    statuses = _want_statuses(query)
    owner = _extract_owner(query)

    # categorization: flexible wording (any "group" + "status")
    if ("group" in ql and "status" in ql) or any(w in ql for w in ["categorize", "category", "grouped by status", "separately"]):
        return {"intent": "status_categorize"}

    # counts (without specific owner)
    if ("how many" in ql or "count" in ql) and not owner:
        return {"intent": "summary_count", "status_values": statuses}

    # owners for a status subset (e.g., "owners for in-progress projects")
    if "owner" in ql and statuses and not owner:
        return {"intent": "owners_for_status", "status_values": statuses}

    # projects by specific owner (optionally filtered by status)
    if owner:
        return {"intent": "projects_by_owner", "owner": owner, "status_values": statuses}

    # plain status subset (e.g., "give me halted projects")
    if statuses:
        return {"intent": "status_subset", "status_values": statuses}

    # default: free text -> RAG
    return {"intent": "free_text"}
