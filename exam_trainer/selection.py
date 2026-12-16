"""Question selection and summary statistics."""
from __future__ import annotations

import random
from typing import Any

from .questions import Question


def pick_next_question(
    questions: list[Question],
    progress: dict[str, Any],
    current_id: str | None = None,
    rng: random.Random | random = random,
) -> Question:
    """Pick a question: unseen first, then failed/weak, then passed ones for review.

    Never repeats the current question unless it is the only candidate.
    """
    if not questions:
        raise ValueError("question bank is empty")
    records = progress.get("questions", {}) if isinstance(progress, dict) else {}

    unseen: list[Question] = []
    weak: list[Question] = []
    passed: list[Question] = []
    for question in questions:
        record = records.get(question.id)
        attempts = int(record.get("attempts", 0)) if isinstance(record, dict) else 0
        if attempts <= 0:
            unseen.append(question)
        elif isinstance(record, dict) and record.get("passed") is True:
            passed.append(question)
        else:
            weak.append(question)

    for pool in (unseen, weak, passed):
        candidates = [question for question in pool if question.id != current_id]
        if candidates:
            return rng.choice(candidates)
    # Only the current question is left in the last non-empty pool.
    for pool in (unseen, weak, passed):
        if pool:
            return pool[0]
    return rng.choice(questions)


def compute_stats(questions: list[Question], progress: dict[str, Any]) -> dict[str, Any]:
    records = progress.get("questions", {}) if isinstance(progress, dict) else {}
    attempted = 0
    passed = 0
    weak: list[dict[str, Any]] = []
    for question in questions:
        record = records.get(question.id)
        if not isinstance(record, dict) or int(record.get("attempts", 0)) <= 0:
            continue
        attempted += 1
        if record.get("passed") is True:
            passed += 1
        else:
            weak.append(
                {
                    "id": question.id,
                    "number": question.number,
                    "question": question.question,
                    "best_score": int(record.get("best_score", 0)),
                    "attempts": int(record.get("attempts", 1)),
                }
            )
    weak.sort(key=lambda item: (item["best_score"], -item["attempts"], item["number"]))
    return {
        "total": len(questions),
        "attempted": attempted,
        "passed": passed,
        "weak": weak,
    }
