# scripts/check_chunks.py
import os, sys, re, json, argparse
from typing import List, Dict, Any

# add project root to sys.path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag.config import SETTINGS
from rag.utils import split_projects_strict

def _read_doc_text(path: str) -> str:
    p = (path or "").lower()
    if p.endswith(".docx"):
        import docx2txt
        return docx2txt.process(path) or ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

NAME_RX    = re.compile(r"(?mi)^\s*\d+\.\s*(.+?)\s*$")
STATUS_RX  = re.compile(r"(?mi)^\s*Status:\s*(.+?)\s*$")
OWNER_RX   = re.compile(r"(?mi)^\s*Product\s*Owner:\s*(.+?)\s*$")
REASON_RX  = re.compile(r"(?mi)^\s*(?:Reason|Reason for Halt):\s*(.+?)\s*$")
VALPROP_RX = re.compile(r"(?mi)^\s*Value\s*Proposition:\s*(.+?)\s*$")

def _fields_from_text(t: str) -> Dict[str, str]:
    def g(rx):
        m = rx.search(t); 
        return m.group(1).strip() if m else ""
    return dict(
        name=g(NAME_RX),
        status=g(STATUS_RX),
        owner=g(OWNER_RX),
        reason=g(REASON_RX),
        value_prop=g(VALPROP_RX),
    )

def _print_report(blocks: List[str], title: str):
    print(f"=== {title} ===")
    print(f"Total blocks: {len(blocks)}\n")

    names = []
    missing = {"name":0,"status":0,"owner":0,"reason":0,"value_prop":0}
    status_counts = {}

    for i, b in enumerate(blocks, 1):
        f = _fields_from_text(b)
        nm = f["name"] or f"[NO TITLE #{i}]"
        names.append(nm)
        for k in missing:
            if not f[k]:
                missing[k] += 1
        s = f["status"] or "NONE"
        status_counts[s] = status_counts.get(s, 0) + 1

    print("Project names:")
    for n in names:
        print("-", n)
    print("\nField coverage (missing counts):")
    for k,v in missing.items():
        print(f"- {k}: {v} missing")

    print("\nStatus distribution:")
    for s,cnt in sorted(status_counts.items(), key=lambda x: x[0]):
        print(f"- {s}: {cnt}")
    print("\nGoal: Total blocks = 10; name/status/owner present for most; "
          "reason present for only the 2 halted projects; value_prop present for all.")

def check_doc():
    text = _read_doc_text(SETTINGS.doc_path)
    if not text.strip():
        raise SystemExit(f"ERROR: cannot read {SETTINGS.doc_path}")
    blocks = split_projects_strict(text)
    _print_report(blocks, f"From DOC ({SETTINGS.doc_path})")

def check_index():
    meta_path = os.path.join(SETTINGS.index_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit(f"ERROR: {meta_path} not found. Run: python -m rag.ingest --clean")
    meta = json.load(open(meta_path, encoding="utf-8"))
    blocks = [m["text"] for m in meta]
    _print_report(blocks, f"From INDEX ({meta_path})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", action="store_true", help="Inspect raw DOC chunking (pre-ingest)")
    ap.add_argument("--index", action="store_true", help="Inspect existing index/meta.json (post-ingest)")
    args = ap.parse_args()

    if not (args.doc or args.index):
        print("Usage:\n  python -m scripts.check_chunks --doc\n  python -m scripts.check_chunks --index")
        raise SystemExit(0)

    if args.doc:   check_doc()
    if args.index: check_index()
