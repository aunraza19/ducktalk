"""Helpers for scoring generated SQL against the hand-checked gold queries (used by tests and scripts/)."""
import ast
import datetime
import decimal
import re
from collections import Counter
from pathlib import Path

from . import config

GOLD_SOURCE = config.ROOT / "scripts" / "01_data_train_eval_kaggle.py"


def load_handwritten(path: Path = GOLD_SOURCE) -> list[tuple[str, str]]:
    """The 38 hand-written (question, gold SQL) pairs, read from the training script without running it."""
    items = []
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HANDWRITTEN" for t in node.targets):
            items += ast.literal_eval(node.value)
        elif isinstance(node, ast.AugAssign) and getattr(node.target, "id", "") == "HANDWRITTEN":
            items += ast.literal_eval(node.value)
    return items


def language_of(question: str) -> str:
    """'ur' for Roman-Urdu questions, else 'en' (same rule the evaluation used)."""
    return "ur" if re.search(r"\b(ka|ki|ke|mein|kitn|kis|kin|hai|se)\b", question.lower()) else "en"


def _norm(v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float, decimal.Decimal)):
        return round(float(v), 2)
    if isinstance(v, (datetime.date, datetime.datetime)):
        return v.isoformat()[:10]
    return str(v).strip()


def same_rows(gold: list, predicted: list) -> bool:
    """Execution accuracy: same rows, order-insensitive, numbers rounded to 2 decimals."""
    return Counter(tuple(_norm(v) for v in r) for r in gold) == Counter(tuple(_norm(v) for v in r) for r in predicted)
