"""Per-device progress state stored in the browser via the Streamlit component."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

from .constants import MAX_SCORE, PASS_SCORE
from .i18n import DEFAULT_LANG, normalize_lang

PROGRESS_VERSION = 1


def new_progress(lang: str = DEFAULT_LANG) -> dict[str, Any]:
    return {
        "version": PROGRESS_VERSION,
        # Interface + AI feedback language, persisted per device with progress.
        "lang": normalize_lang(lang),
        "questions": {},
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _score(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 0 <= value <= MAX_SCORE:
        return value
    if isinstance(value, float) and value.is_integer() and 0 <= value <= MAX_SCORE:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        if 0 <= parsed <= MAX_SCORE:
            return parsed
    return None


def normalize_progress(raw: Any, valid_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Return a clean progress dict from untrusted localStorage data.

    Unknown/corrupt records are dropped rather than crashing the app.
    """
    progress = new_progress()
    if not isinstance(raw, dict):
        return progress

    # Unknown or missing language falls back to the default (English).
    progress["lang"] = normalize_lang(raw.get("lang"))

    allowed = set(valid_ids) if valid_ids is not None else None
    records = raw.get("questions")
    if isinstance(records, dict):
        for qid, record in records.items():
            if not isinstance(qid, str) or not isinstance(record, dict):
                continue
            if allowed is not None and qid not in allowed:
                continue
            attempts = _nonneg_int(record.get("attempts"))
            if attempts is None or attempts == 0:
                continue
            best = _score(record.get("best_score"))
            last = _score(record.get("last_score"))
            if best is None:
                best = 0
            if last is None:
                last = best
            clean: dict[str, Any] = {
                "attempts": attempts,
                "best_score": best,
                "last_score": last,
                # The passing status is derived from the best score, never trusted blindly.
                "passed": best >= PASS_SCORE,
            }
            attempted_at = record.get("last_attempt_at")
            if isinstance(attempted_at, str) and attempted_at.strip():
                clean["last_attempt_at"] = attempted_at.strip()[:40]
            progress["questions"][qid] = clean

    usage = raw.get("usage")
    if isinstance(usage, dict):
        for key in ("input_tokens", "output_tokens", "calls"):
            parsed = _nonneg_int(usage.get(key))
            if parsed is not None:
                progress["usage"][key] = parsed

    return progress


def record_attempt(
    progress: dict[str, Any],
    question_id: str,
    score: int,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict[str, Any]:
    """Record one successfully evaluated attempt. Mutates and returns `progress`."""
    if not 0 <= score <= MAX_SCORE:
        raise ValueError(f"score must be in 0..{MAX_SCORE}, got {score!r}")
    questions = progress.setdefault("questions", {})
    record = questions.get(question_id)
    if not isinstance(record, dict):
        record = {"attempts": 0, "best_score": 0, "last_score": 0, "passed": False}
    attempts = int(record.get("attempts", 0)) + 1
    best = max(int(record.get("best_score", 0)), score)
    record.update(
        {
            "attempts": attempts,
            "best_score": best,
            "last_score": score,
            "passed": best >= PASS_SCORE,
            "last_attempt_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    questions[question_id] = record
    usage = progress.setdefault("usage", {"input_tokens": 0, "output_tokens": 0, "calls": 0})
    usage["input_tokens"] = int(usage.get("input_tokens", 0)) + max(0, int(input_tokens))
    usage["output_tokens"] = int(usage.get("output_tokens", 0)) + max(0, int(output_tokens))
    usage["calls"] = int(usage.get("calls", 0)) + 1
    return progress


def attempts_total(progress: dict[str, Any]) -> int:
    records = progress.get("questions", {})
    return sum(int(record.get("attempts", 0)) for record in records.values() if isinstance(record, dict))
