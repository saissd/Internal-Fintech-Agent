# rag/parse.py
import re
from typing import List, Dict

HEADER_RX = re.compile(r"^\s*(\d+)\.\s+(.+?)\s*$", re.I)
FIELDS = {
    "status": re.compile(r"^\s*Status:\s*(.+)$", re.I),
    "reason": re.compile(r"^\s*Reason(?:\s*for\s*halt)?:\s*(.+)$", re.I),
    "owner":  re.compile(r"^\s*Product\s*Owner:\s*(.+)$", re.I),
    "team":   re.compile(r"^\s*Team\s*Members:\s*(.+)$", re.I),
    "business_objective": re.compile(r"^\s*Business\s*Objective:\s*(.+)$", re.I),
    "value_proposition":  re.compile(r"^\s*Value\s*Proposition:\s*(.+)$", re.I),
    "description": re.compile(r"^\s*Description:\s*(.+)$", re.I),
}

def parse_projects(blocks: List[str]) -> List[Dict[str, str]]:
    projects: List[Dict[str, str]] = []
    for block in blocks:
        lines = (block or "").splitlines()
        if not lines:
            continue
        # title
        m = HEADER_RX.match(lines[0].strip())
        if not m:
            continue
        name = m.group(2).strip().strip('"')
        rec: Dict[str, str] = {"name": name}
        # fields
        for ln in lines[1:]:
            for key, rx in FIELDS.items():
                mm = rx.match(ln)
                if mm:
                    rec[key] = mm.group(1).strip()
        if rec.get("status"):
            projects.append(rec)
    return projects
