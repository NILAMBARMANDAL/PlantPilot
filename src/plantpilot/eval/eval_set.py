"""Load the hand-labelled evaluation set."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalItem:
    id: str
    question: str
    route: str
    answerable: bool
    relevant_doc_ids: list[str]
    gold_answer_keywords: list[str]


def load_eval_set(path: str | Path) -> list[EvalItem]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [EvalItem(**item) for item in data]
