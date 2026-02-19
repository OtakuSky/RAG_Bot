"""
Load legal contract documents from the configured data directory.
Returns raw text and filename for each document for downstream chunking.
"""

from pathlib import Path
from typing import List, Tuple

# Config is loaded from RAG_BOT root when run.py adds it to sys.path
try:
    from config import DATA_DIR
except ImportError:
    _base = Path(__file__).resolve().parent.parent
    DATA_DIR = _base / "data"


def load_documents() -> List[Tuple[str, str]]:
    """
    Load all .txt files from the configured DATA_DIR.

    Returns:
        List of (raw_text, filename) tuples. filename is the stem (e.g. 'nda_acme_vendor')
        or full name (e.g. 'nda_acme_vendor.txt') for citation; we use stem for cleaner refs.
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    results: List[Tuple[str, str]] = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        # Use stem for document_id (no .txt) for cleaner citations
        doc_id = path.stem
        results.append((text, doc_id))
    return results
