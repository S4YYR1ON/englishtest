"""Question bank loading and validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"

_REQUIRED_FIELDS = (
    "id",
    "subject",
    "section",
    "question",
    "reference_answer",
    "book_context",
    "keywords",
)


@dataclass(frozen=True)
class Question:
    id: str
    subject: str
    section: str
    question: str
    reference_answer: str
    book_context: str
    keywords: tuple[str, ...]

    @property
    def number(self) -> int:
        """Human-readable number, e.g. eng-07 -> 7."""
        return int(self.id.rsplit("-", 1)[-1])


def load_questions(path: str | Path = DEFAULT_QUESTIONS_PATH) -> list[Question]:
    """Load and validate data/questions.json.

    Raises ValueError with a precise message if the bank is malformed; the app
    shows that message instead of silently losing questions.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Не найден файл базы вопросов: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Файл базы вопросов повреждён: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise ValueError("База вопросов должна быть непустым JSON-массивом.")

    questions: list[Question] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Вопрос №{index}: ожидался объект.")
        missing = [field for field in _REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(f"Вопрос №{index}: нет полей {', '.join(missing)}.")
        for field in _REQUIRED_FIELDS:
            if field == "keywords":
                continue
            value = item[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Вопрос №{index}: поле {field} должно быть непустой строкой.")
        qid = item["id"].strip()
        if qid in seen_ids:
            raise ValueError(f"Повторяющийся id вопроса: {qid}")
        seen_ids.add(qid)
        keywords = item["keywords"]
        if (
            not isinstance(keywords, list)
            or not keywords
            or any(not isinstance(point, str) or not point.strip() for point in keywords)
        ):
            raise ValueError(f"Вопрос №{index}: keywords должен быть непустым списком строк.")
        try:
            number = int(qid.rsplit("-", 1)[-1])
        except ValueError as exc:
            raise ValueError(f"Вопрос №{index}: id должен иметь вид eng-01, получено {qid!r}.") from exc
        if number <= 0:
            raise ValueError(f"Вопрос №{index}: номер в id должен быть положительным.")
        questions.append(
            Question(
                id=qid,
                subject=item["subject"].strip(),
                section=item["section"].strip(),
                question=item["question"].strip(),
                reference_answer=item["reference_answer"].strip(),
                book_context=item["book_context"].strip(),
                keywords=tuple(point.strip() for point in keywords),
            )
        )
    return questions
