from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from exam_trainer.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    Settings,
    load_dotenv_file,
    load_settings,
)
from exam_trainer.constants import PASS_SCORE
from exam_trainer.progress import (
    attempts_total,
    new_progress,
    normalize_progress,
    record_attempt,
)
from exam_trainer.questions import Question, load_questions
from exam_trainer.selection import compute_stats, pick_next_question

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def questions() -> list[Question]:
    return load_questions(ROOT / "data" / "questions.json")


def test_question_bank_has_32_unique_questions(questions: list[Question]) -> None:
    assert len(questions) == 32
    ids = [q.id for q in questions]
    assert ids == [f"eng-{i:02d}" for i in range(1, 33)]
    assert len(set(ids)) == 32
    assert all(q.subject == "English" for q in questions)
    assert [q.section for q in questions].count("Science") == 13
    assert [q.section for q in questions].count("Physics") == 19
    # The teacher's list contains the same "when is it a theory" question twice.
    theory = [q for q in questions if "When is an idea or hypothesis called a theory" in q.question]
    assert len(theory) == 1
    for q in questions:
        assert q.question and q.reference_answer and q.book_context
        assert len(q.keywords) >= 1
        assert all(isinstance(k, str) and k.strip() for k in q.keywords)


def test_data_file_has_expected_structure() -> None:
    raw = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list) and len(raw) == 32
    required = {
        "id",
        "subject",
        "section",
        "question",
        "reference_answer",
        "book_context",
        "keywords",
    }
    assert all(required <= set(item) for item in raw)


def test_load_questions_rejects_broken_bank(tmp_path: Path) -> None:
    bad = tmp_path / "questions.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(bad)


def test_main_branches_answer_covers_all_six_branches(questions: list[Question]) -> None:
    q22 = next(q for q in questions if q.id == "eng-22")
    for branch in (
        "classical mechanics",
        "electrodynamics",
        "optics",
        "thermodynamics",
        "relativity",
        "quantum mechanics",
    ):
        assert branch in q22.reference_answer.lower()
    assert len(q22.keywords) >= 6


def test_pick_prefers_unseen_then_weak_then_passed(questions: list[Question]) -> None:
    rng = random.Random(7)
    progress = new_progress()
    picked: list[Question] = []
    previous: str | None = None
    for _ in range(32):
        question = pick_next_question(questions, progress, current_id=previous, rng=rng)
        picked.append(question)
        previous = question.id
        record_attempt(progress, question.id, 3)
    assert len({q.id for q in picked}) == 32  # every unseen question gets a turn

    progress = new_progress()
    for q in questions:
        record_attempt(progress, q.id, 3 if q.id != "eng-05" else 1)
    # All attempted: the weak question must be chosen even when a passed one was current.
    for _ in range(10):
        assert pick_next_question(questions, progress, current_id="eng-01", rng=rng).id == "eng-05"

    # An unseen question takes priority over weak ones.
    progress["questions"].pop("eng-10")
    for _ in range(5):
        assert pick_next_question(questions, progress, rng=rng).id == "eng-10"


def test_pick_avoids_repeating_current_unless_forced(questions: list[Question]) -> None:
    rng = random.Random(1)
    progress = new_progress()
    for _ in range(20):
        q = pick_next_question(questions, progress, current_id="eng-03", rng=rng)
        assert q.id != "eng-03"
    only = [questions[2]]
    assert pick_next_question(only, progress, current_id="eng-03").id == "eng-03"


def test_all_passed_reviews_passed_questions(questions: list[Question]) -> None:
    progress = new_progress()
    for q in questions:
        record_attempt(progress, q.id, 2)
    q = pick_next_question(questions, progress, current_id="eng-01", rng=random.Random(2))
    assert q.id != "eng-01"


def test_compute_stats_counts_and_sorts_weak() -> None:
    questions = [
        Question(f"eng-{i:02d}", "English", "Science", f"q{i}", "ref", "ctx", ("k",))
        for i in range(1, 5)
    ]
    progress = new_progress()
    record_attempt(progress, "eng-01", 3)
    record_attempt(progress, "eng-02", 1)
    record_attempt(progress, "eng-02", 1)
    record_attempt(progress, "eng-03", 0)
    stats = compute_stats(questions, progress)
    assert stats["total"] == 4
    assert stats["attempted"] == 3
    assert stats["passed"] == 1
    assert [w["id"] for w in stats["weak"]] == ["eng-03", "eng-02"]  # lower score first
    assert stats["weak"][1]["attempts"] == 2


def test_record_attempt_tracks_best_and_usage() -> None:
    progress = new_progress()
    record_attempt(progress, "eng-01", 1, input_tokens=100, output_tokens=20)
    assert progress["questions"]["eng-01"]["passed"] is False
    record_attempt(progress, "eng-01", 2, input_tokens=110, output_tokens=30)
    record = progress["questions"]["eng-01"]
    assert record["attempts"] == 2
    assert record["best_score"] == 2 == PASS_SCORE
    assert record["last_score"] == 2
    assert record["passed"] is True
    record_attempt(progress, "eng-01", 1, input_tokens=120, output_tokens=25)
    assert progress["questions"]["eng-01"]["best_score"] == 2
    assert progress["questions"]["eng-01"]["last_score"] == 1
    assert progress["questions"]["eng-01"]["passed"] is True
    assert progress["usage"] == {"input_tokens": 330, "output_tokens": 75, "calls": 3}
    assert attempts_total(progress) == 3


def test_normalize_progress_handles_garbage() -> None:
    ids = {"eng-01", "eng-02"}
    assert normalize_progress(None, ids) == new_progress()
    assert normalize_progress("oops", ids) == new_progress()

    raw = {
        "version": 1,
        "questions": {
            "eng-01": {"attempts": 2, "best_score": 3, "last_score": 1, "passed": False},
            "eng-02": {"attempts": 1, "best_score": 1, "passed": True},  # inconsistent
            "eng-99": {"attempts": 4, "best_score": 3, "passed": True},  # unknown id
            "bad": {"attempts": 0, "best_score": 3, "passed": True},
        },
        "usage": {"input_tokens": "50", "output_tokens": -5, "calls": 2},
    }
    clean = normalize_progress(raw, ids)
    assert set(clean["questions"]) == {"eng-01", "eng-02"}
    assert clean["questions"]["eng-01"]["passed"] is True
    assert clean["questions"]["eng-02"]["passed"] is False
    assert clean["usage"]["input_tokens"] == 50
    assert clean["usage"]["output_tokens"] == 0
    assert clean["usage"]["calls"] == 2


def test_config_defaults_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = load_settings(secrets={}, environ={})
    assert defaults.llm_base_url == DEFAULT_BASE_URL
    assert defaults.llm_model == DEFAULT_MODEL
    assert defaults.llm_configured is False
    # Thinking is off by default and no reasoning effort is sent without opting in.
    assert defaults.llm_thinking == "disabled"
    assert defaults.reasoning_effort == ""
    assert defaults.max_tokens == 1024

    env = {
        "LLM_API_KEY": "env-key",
        "LLM_MODEL": "env-model",
        "LLM_MAX_TOKENS": "777",
        "LLM_THINKING": "default",
        "LLM_REASONING_EFFORT": "high",
        "APP_PASSWORD": "env-password",
    }
    settings = load_settings(secrets={"LLM_API_KEY": "secret-key", "LLM_MODEL": "secret-model"}, environ=env)
    assert settings.llm_api_key == "secret-key"  # Streamlit Secrets win over env
    assert settings.llm_model == "secret-model"
    assert settings.max_tokens == 777
    assert settings.llm_thinking == "default"
    assert settings.reasoning_effort == "high"
    assert settings.app_password == "env-password"

    bad = load_settings(
        secrets={},
        environ={
            "LLM_MAX_TOKENS": "nope",
            "LLM_TEMPERATURE": "99",
            "LLM_THINKING": "banana",
            "LLM_REASONING_EFFORT": "banana",
        },
    )
    assert bad.max_tokens == 1024
    assert bad.temperature == 1.0
    assert bad.llm_thinking == "disabled"
    assert bad.reasoning_effort == ""

    hidden = load_settings(secrets={"LLM_THINKING": "off"}, environ={})
    assert hidden.llm_thinking == "disabled"

    legacy = load_settings(secrets={}, environ={"OPENCODE_GO_API_KEY": "go-key"})
    assert legacy.llm_configured is True


def test_dotenv_loader_does_not_override_existing_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nexport LLM_MODEL="from-file"\nAPP_PASSWORD=\'secret\'\nEMPTY=\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_PASSWORD", "already-set")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    load_dotenv_file(env_file)
    import os

    assert os.environ["LLM_MODEL"] == "from-file"
    assert os.environ["APP_PASSWORD"] == "already-set"


def test_settings_dataclass_defaults() -> None:
    s = Settings()
    assert s.llm_configured is False
    assert s.llm_base_url == DEFAULT_BASE_URL
    assert s.llm_thinking == "disabled"
    assert s.reasoning_effort == ""
    assert s.max_tokens == 1024
