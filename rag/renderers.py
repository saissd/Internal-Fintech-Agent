# rag/renderers.py
from typing import Dict, Any, List

def render_project_list(payload: Dict[str, Any]) -> str:
    owner = payload.get("filters", {}).get("owner")
    status = payload.get("filters", {}).get("status")
    date_from = payload.get("filters", {}).get("date_from")
    date_to = payload.get("filters", {}).get("date_to")
    head = "Projects"
    parts = []
    if owner: parts.append(f"for {owner}")
    if status: parts.append(f"status={status}")
    if date_from or date_to: parts.append(f"updated between {date_from or '...'} and {date_to or '...'}")
    if parts: head += " " + " ".join(parts)
    projects: List[Dict[str, Any]] = payload.get("projects", [])
    if not projects:
        return f"{head}: 0 found."
    lines = [f"{head}: {len(projects)} found"]
    for p in projects:
        line = f"• {p.get('title') or p.get('id')} — status: {p.get('status','unknown')}"
        if p.get("updated_at"): line += f" (updated: {p['updated_at']})"
        if p.get("url"): line += f"\n  {p['url']}"
        if p.get("description"): line += f"\n  {p['description'][:140]}…"
        lines.append(line)
    return "\n".join(lines)

def render_count(payload: Dict[str, Any]) -> str:
    return f"Matching projects: {payload.get('count', 0)}"

def render_details(payload: Dict[str, Any]) -> str:
    p = payload.get("project", {})
    if not p: return "No project matched."
    out = [f"{p.get('title') or p.get('id')} — status: {p.get('status','unknown')}"]
    if p.get("updated_at"): out.append(f"Updated: {p['updated_at']}")
    if p.get("owners"): out.append(f"Owners: {', '.join(p['owners'])}")
    if p.get("url"): out.append(p["url"])
    if p.get("description"): out.append(p["description"])
    return "\n".join(out)
