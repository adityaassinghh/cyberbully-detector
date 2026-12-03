"""Paths and small shared helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SAMPLE_DATA = DATA_DIR / "sample_chats.csv"
FEEDBACK_CSV = DATA_DIR / "feedback.csv"
DB_PATH = DATA_DIR / "moderation.db"  # override with env var CB_DB

BASELINE_PATH = MODELS_DIR / "baseline.joblib"
TRANSFORMER_DIR = MODELS_DIR / "transformer"


def force_utf8_stdout() -> None:
    """Windows consoles often default to cp1252 and crash on emoji / Devanagari."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
