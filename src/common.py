import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DOCS_FILE = OUTPUT_DIR / "documents.json"


def natural_key(name):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def load_doc_ids(index=None):
    if DOCS_FILE.exists():
        with open(DOCS_FILE, encoding="utf-8") as f:
            return json.load(f)
    docs = {d for postings in index.values() for d in postings}
    return sorted(docs, key=natural_key)
