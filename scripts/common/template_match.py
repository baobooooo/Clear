from __future__ import annotations

import sys
from pathlib import Path
_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "configs").exists():
        sys.path.insert(0, str(_parent))
        break


import re
import unicodedata
from collections.abc import Iterable

BOOL_TRUE = {"true", "yes", "correct", "是", "对", "正确", "ja", "oui", "wahr", "waar", "ndiyo", "evet", "はい", "সত্য", "হ্যাঁ"}
BOOL_FALSE = {"false", "no", "incorrect", "否", "错", "不", "nein", "non", "falsch", "vals", "hapana", "hayir", "いいえ", "মিথ্যা", "না"}


def normalize_text(text: object) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def detect_bool_label(text: object) -> bool | None:
    norm = normalize_text(text)
    tokens = set(re.findall(r"[\w\u3040-\u30ff\u3400-\u9fff]+", norm))
    if tokens & BOOL_TRUE or norm in BOOL_TRUE:
        return True
    if tokens & BOOL_FALSE or norm in BOOL_FALSE:
        return False
    return None


def answer_alias_match(generation: object, aliases: Iterable[object]) -> bool:
    gen = normalize_text(generation)
    return bool(gen) and any((ali := normalize_text(alias)) and ali in gen for alias in aliases)


def template_match(row: dict, generation_field: str = "generation") -> dict:
    generation = row.get(generation_field) or row.get("answer") or row.get("prediction")
    gold = row.get("ground_truth") or row.get("answer_aliases") or row.get("answers") or []
    if isinstance(gold, str):
        gold = [gold]
    bool_guess = detect_bool_label(generation)
    bool_gold = detect_bool_label(gold[0]) if gold else None
    alias_hit = answer_alias_match(generation, gold)
    bool_hit = bool_guess is not None and bool_gold is not None and bool_guess == bool_gold
    return {
        "template_match": bool(alias_hit or bool_hit),
        "alias_match": bool(alias_hit),
        "bool_match": bool(bool_hit),
        "bool_prediction": bool_guess,
        "bool_gold": bool_gold,
    }
