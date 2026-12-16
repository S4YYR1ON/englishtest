"""Streamlit entrypoint for the English exam trainer.

Flow: password gate -> load device progress from localStorage -> show a question
(unseen / weak / passed) -> grade the answer with one compact LLM call -> show
feedback, missing points and a follow-up question -> save progress in the browser.
"""
from __future__ import annotations

import hmac
import html
import uuid
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from exam_trainer.config import Settings, load_dotenv_file, load_settings
from exam_trainer.constants import MAX_ANSWER_CHARS, MIN_ANSWER_CHARS
from exam_trainer.highlight import highlight_text
from exam_trainer.llm import Evaluation, LLMError, evaluate_answer
from exam_trainer.progress import (
    attempts_total,
    new_progress,
    normalize_progress,
    record_attempt,
)
from exam_trainer.questions import Question, load_questions
from exam_trainer.selection import compute_stats, pick_next_question
from exam_trainer.storage_bridge import progress_store

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "data" / "questions.json"
ENV_PATH = ROOT / ".env"

CSS = """
<style>
  :root {
    --bg: #0b0e14;
    --panel: #111722;
    --panel-2: #0f141d;
    --line: rgba(148, 163, 184, 0.16);
    --text: #e8eef7;
    --muted: #8a99ad;
    --accent: #7da2ff;
    --good: #34d399;
    --bad: #fb7185;
    --warn: #fbbf24;
  }

  .stApp {
    background:
      radial-gradient(900px 420px at 50% -10%, rgba(125, 162, 255, 0.15), transparent 65%),
      var(--bg);
  }

  [data-testid="stHeader"] {
    background: transparent;
  }

  .block-container {
    max-width: 760px;
    padding-top: 2.4rem;
    padding-bottom: 4.5rem;
  }

  .hero {
    margin: 0 0 1.15rem 0;
  }

  .hero-kicker {
    color: var(--accent);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }

  .hero-title {
    color: #f5f8fc;
    font-size: 2.05rem;
    font-weight: 750;
    line-height: 1.1;
    letter-spacing: -0.03em;
    margin-top: 0.35rem;
  }

  .hero-sub {
    color: var(--muted);
    font-size: 0.95rem;
    line-height: 1.45;
    margin-top: 0.45rem;
  }

  .login-caption {
    color: var(--muted);
    font-size: 0.92rem;
    line-height: 1.5;
    margin-bottom: 0.3rem;
  }

  .q-meta {
    color: var(--accent);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
  }

  .q-text {
    color: #f2f6fb;
    font-size: 1.32rem;
    font-weight: 650;
    letter-spacing: -0.01em;
    line-height: 1.38;
  }

  .result-top {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 0.65rem;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  .badge-pass {
    background: rgba(52, 211, 153, 0.13);
    color: var(--good);
    border: 1px solid rgba(52, 211, 153, 0.32);
  }

  .badge-fail {
    background: rgba(251, 113, 133, 0.11);
    color: var(--bad);
    border: 1px solid rgba(251, 113, 133, 0.30);
  }

  .result-score {
    color: var(--muted);
    font-size: 0.9rem;
    font-weight: 600;
  }

  .result-feedback {
    color: var(--text);
    font-size: 1rem;
    line-height: 1.55;
    white-space: pre-wrap;
  }

  .own-answer {
    margin-top: 0.85rem;
    padding: 0.75rem 0.85rem;
    background: rgba(148, 163, 184, 0.055);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 0.65rem;
  }

  .own-answer-label {
    color: var(--muted);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
  }

  .own-answer-text {
    color: #dfe8f7;
    font-size: 0.98rem;
    line-height: 1.55;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }

  .own-answer-text mark.kw-hit {
    background: rgba(52, 211, 153, 0.16);
    color: #86efac;
    padding: 0.04em 0.2em;
    border-radius: 0.28rem;
  }

  .ai-add-box {
    margin-top: 0.9rem;
    padding: 0.78rem 0.9rem;
    background: rgba(251, 191, 36, 0.065);
    border: 1px solid rgba(251, 191, 36, 0.24);
    border-radius: 0.65rem;
  }

  .ai-add-label {
    color: var(--warn);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.28rem;
  }

  .ai-add-text {
    color: #efe6cf;
    font-size: 0.98rem;
    line-height: 1.55;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }

  .section-label {
    color: var(--muted);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 0.9rem;
    margin-bottom: 0.35rem;
  }

  .missing-list {
    color: var(--text);
    margin: 0.15rem 0 0 0;
    padding-left: 1.15rem;
    line-height: 1.55;
  }

  .missing-list li {
    margin-bottom: 0.2rem;
  }

  .hint-box {
    margin-top: 0.95rem;
    padding: 0.78rem 0.9rem;
    background: rgba(125, 162, 255, 0.08);
    border: 1px solid rgba(125, 162, 255, 0.24);
    border-radius: 0.65rem;
  }

  .hint-label {
    color: var(--accent);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
  }

  .hint-text {
    color: #dfe8f7;
    font-size: 0.98rem;
    line-height: 1.5;
  }

  .usage-line {
    color: #6f7e92;
    font-size: 0.76rem;
    margin-top: 0.75rem;
  }

  .loading-line {
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 1rem;
  }

  .weak-q {
    color: var(--muted);
    font-size: 0.86rem;
    line-height: 1.35;
  }

  .setup-card {
    color: var(--text);
    font-size: 0.94rem;
    line-height: 1.55;
  }

  div[data-testid="stForm"] {
    background: rgba(17, 23, 34, 0.55);
    border-color: var(--line);
    border-radius: 0.85rem;
  }

  div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--line);
    background: rgba(17, 23, 34, 0.62);
    border-radius: 0.85rem;
  }

  .stButton > button, .stFormSubmitButton > button {
    border-radius: 0.65rem;
    font-weight: 600;
  }

  .stTextArea textarea {
    background: #0d131d;
    color: var(--text);
    border-color: rgba(148, 163, 184, 0.22);
    border-radius: 0.65rem;
    line-height: 1.5;
  }

  .stTextArea textarea:focus {
    border-color: rgba(125, 162, 255, 0.7);
    box-shadow: 0 0 0 2px rgba(125, 162, 255, 0.15);
  }

  .stProgress > div > div > div > div {
    background: linear-gradient(90deg, #5f86ff, #9bb8ff);
  }

  @media (max-width: 640px) {
    .block-container {
      padding-top: 1.5rem;
      padding-left: 1rem;
      padding-right: 1rem;
    }
    .hero-title {
      font-size: 1.75rem;
    }
    .q-text {
      font-size: 1.18rem;
    }
  }
</style>
"""

HEADER_HTML = """
<div class="hero">
  <div class="hero-kicker">English · 1 semester</div>
  <div class="hero-title">Тренажёр к зачёту</div>
  <div class="hero-sub">Science &amp; Physics · отвечай своими словами, ИИ проверит смысл</div>
</div>
"""


def _read_secrets() -> dict[str, object]:
    """Read st.secrets defensively: local runs may have no secrets.toml at all."""
    try:
        return {key: st.secrets[key] for key in st.secrets.keys()}
    except Exception:
        return {}


def _load_questions_once() -> list[Question]:
    if "questions" not in st.session_state:
        st.session_state.questions = load_questions(QUESTIONS_PATH)
    return st.session_state.questions


def _render_login(settings: Settings) -> None:
    st.markdown(HEADER_HTML, unsafe_allow_html=True)
    st.markdown(
        '<div class="login-caption">Личный тренажёр. Введи пароль, чтобы продолжить.</div>',
        unsafe_allow_html=True,
    )
    with st.form("login_form", border=True):
        st.text_input(
            "Пароль",
            type="password",
            key="login_password",
            placeholder="Пароль",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Войти", type="primary", width="stretch")
    if submitted:
        candidate = str(st.session_state.get("login_password") or "")
        if hmac.compare_digest(candidate.encode("utf-8"), settings.app_password.encode("utf-8")):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Неверный пароль.")


def _render_setup_needed() -> None:
    st.markdown(HEADER_HTML, unsafe_allow_html=True)
    st.error("LLM пока не настроен, поэтому проверка ответов недоступна.")
    st.markdown(
        '<div class="setup-card">'
        "Добавь ключ в <b>Streamlit Secrets</b> (на хостинге) или в файл <b>.env</b> в папке проекта "
        "(локально). Минимальный набор:"
        "</div>",
        unsafe_allow_html=True,
    )
    st.code(
        'LLM_API_KEY = "твой_ключ"\n'
        'LLM_BASE_URL = "https://opencode.ai/inference/go/openai/v1"\n'
        'LLM_MODEL = "deepseek-v4.1-flash"\n'
        'APP_PASSWORD = "пароль_для_входа"',
        language="toml",
    )
    st.caption("Ключ хранится только на сервере и не попадает в браузер.")


def _sync_progress() -> None:
    """Persist progress to browser localStorage when a save is pending."""
    pending = st.session_state.get("pending_save")
    if not pending:
        return
    result = progress_store(
        action="save",
        nonce=pending,
        payload=st.session_state.progress,
        key="progress_save",
    )
    if (
        isinstance(result, dict)
        and result.get("action") == "save"
        and result.get("nonce") == pending
    ):
        st.session_state.pending_save = None
        if not result.get("ok", False):
            st.session_state.storage_available = False


def _render_result(
    question: Question,
    evaluation: Evaluation,
    student_answer: str,
    *,
    addition_revealed: bool,
    on_reveal: Callable[[], None] | None = None,
    reveal_key: str | None = None,
) -> None:
    with st.container(border=True):
        if evaluation.passed:
            badge = '<span class="badge badge-pass">Зачёт</span>'
        else:
            badge = '<span class="badge badge-fail">Не зачёт</span>'
        st.markdown(
            f'<div class="result-top">{badge}'
            f'<span class="result-score">{evaluation.score} / 3</span></div>'
            f'<div class="result-feedback">{html.escape(evaluation.feedback)}</div>',
            unsafe_allow_html=True,
        )

        # The student's own text, with exact quotes highlighted in green. It is
        # never rewritten by the model; unknown quotes are simply not highlighted.
        if student_answer:
            marked = highlight_text(student_answer, evaluation.highlights)
            st.markdown(
                '<div class="own-answer">'
                '<div class="own-answer-label">Твой ответ</div>'
                f'<div class="own-answer-text">{marked}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        if evaluation.missing_points:
            label = "Что можно дополнить" if evaluation.passed else "Что не засчитано"
            items = "".join(
                f"<li>{html.escape(point)}</li>" for point in evaluation.missing_points
            )
            st.markdown(
                f'<div class="section-label">{label}</div>'
                f'<ul class="missing-list">{items}</ul>',
                unsafe_allow_html=True,
            )

        if not evaluation.passed and evaluation.follow_up_question:
            st.markdown(
                '<div class="hint-box">'
                '<div class="hint-label">Наводящий вопрос</div>'
                f'<div class="hint-text">{html.escape(evaluation.follow_up_question)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        # For a passed answer the addition is shown immediately. For a failed one
        # it stays behind a button so the follow-up hint is tried first.
        if evaluation.added_text:
            if addition_revealed:
                st.markdown(
                    '<div class="ai-add-box">'
                    '<div class="ai-add-label">Дополнение ИИ</div>'
                    f'<div class="ai-add-text">{html.escape(evaluation.added_text)}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            elif on_reveal is not None and reveal_key:
                st.button(
                    "Показать, что добавить",
                    key=reveal_key,
                    type="secondary",
                    width="stretch",
                    on_click=on_reveal,
                )

        with st.expander("Показать эталонный ответ"):
            st.write(question.reference_answer)
        st.markdown(
            f'<div class="usage-line">Токены: {evaluation.usage.input_tokens} на входе · '
            f"{evaluation.usage.output_tokens} на выходе</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Тренажёр к зачёту · English",
        page_icon="🧠",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    load_dotenv_file(ENV_PATH)
    settings = load_settings(secrets=_read_secrets())

    try:
        questions = _load_questions_once()
    except ValueError as exc:
        st.markdown(HEADER_HTML, unsafe_allow_html=True)
        st.error(f"Не удалось загрузить базу вопросов: {exc}")
        st.stop()

    if settings.app_password and not st.session_state.get("authenticated", False):
        _render_login(settings)
        return

    if not settings.llm_configured:
        _render_setup_needed()
        return

    by_id = {question.id: question for question in questions}
    valid_ids = set(by_id)

    if "progress" not in st.session_state:
        st.session_state.progress = new_progress()

    # One invisible load handshake with localStorage. Until the browser answers,
    # show only the header so the first frame cannot overwrite saved progress.
    if not st.session_state.get("progress_loaded", False):
        nonce = st.session_state.get("load_nonce")
        if not nonce:
            nonce = uuid.uuid4().hex
            st.session_state.load_nonce = nonce
        loaded = progress_store(action="load", nonce=nonce, key="progress_load")
        if (
            isinstance(loaded, dict)
            and loaded.get("action") == "load"
            and loaded.get("nonce") == nonce
        ):
            st.session_state.progress = normalize_progress(loaded.get("data"), valid_ids)
            st.session_state.storage_available = bool(loaded.get("ok", False))
            st.session_state.progress_loaded = True
        else:
            st.markdown(HEADER_HTML, unsafe_allow_html=True)
            st.markdown('<div class="loading-line">Загружаю прогресс…</div>', unsafe_allow_html=True)
            st.stop()

    progress = st.session_state.progress
    stats = compute_stats(questions, progress)
    weak_count = len(stats["weak"])

    def _advance_question(previous_id: str | None) -> None:
        next_question = pick_next_question(
            st.session_state.questions,
            st.session_state.progress,
            current_id=previous_id,
        )
        st.session_state.current_id = next_question.id
        st.session_state.epoch = int(st.session_state.get("epoch", 0)) + 1
        st.session_state.last_result = None
        st.session_state.last_result_qid = None
        st.session_state.last_answer = None
        st.session_state.last_result_nonce = None
        st.session_state.show_addition_for = None
        st.session_state.last_check = None
        st.session_state.notice = None

    if st.session_state.get("current_id") not in by_id:
        _advance_question(None)

    current_question = by_id[st.session_state.current_id]
    epoch = int(st.session_state.get("epoch", 0))
    if epoch <= 0:
        st.session_state.epoch = 1
        epoch = 1

    last_result: Evaluation | None = st.session_state.get("last_result")
    if last_result is not None and st.session_state.get("last_result_qid") != current_question.id:
        last_result = None
        st.session_state.last_result = None
        st.session_state.last_answer = None
        st.session_state.show_addition_for = None

    # ---- callbacks (run before the rerun, so the page renders one consistent state) ----

    def _handle_submit(question_id: str, attempt_epoch: int, area_key: str) -> None:
        question = by_id.get(question_id)
        if question is None:
            return
        answer = str(st.session_state.get(area_key) or "").strip()
        normalized = " ".join(answer.casefold().split())

        if len(answer) < MIN_ANSWER_CHARS:
            st.session_state.notice = (
                "warning",
                "Слишком короткий ответ. Напиши хотя бы одно законченное предложение.",
            )
            return
        if len(answer) > MAX_ANSWER_CHARS:
            st.session_state.notice = (
                "warning",
                f"Ответ длиннее {MAX_ANSWER_CHARS} символов — сократи его.",
            )
            return

        last_check = st.session_state.get("last_check")
        if (
            isinstance(last_check, dict)
            and last_check.get("qid") == question.id
            and last_check.get("epoch") == attempt_epoch
            and last_check.get("norm") == normalized
        ):
            st.session_state.notice = (
                "warning",
                "Этот ответ уже проверен. Измени формулировку или нажми «Другой вопрос».",
            )
            return

        try:
            evaluation = evaluate_answer(question, answer, settings)
        except LLMError as exc:
            st.session_state.notice = ("error", str(exc))
            return

        st.session_state.progress = record_attempt(
            st.session_state.progress,
            question.id,
            evaluation.score,
            evaluation.usage.input_tokens,
            evaluation.usage.output_tokens,
        )
        st.session_state.last_result = evaluation
        st.session_state.last_result_qid = question.id
        st.session_state.last_answer = answer
        st.session_state.last_result_nonce = uuid.uuid4().hex
        st.session_state.show_addition_for = None
        st.session_state.last_check = {
            "qid": question.id,
            "epoch": attempt_epoch,
            "norm": normalized,
        }
        st.session_state.notice = None
        st.session_state.pending_save = uuid.uuid4().hex

    def _reveal_addition() -> None:
        nonce = st.session_state.get("last_result_nonce")
        if nonce:
            st.session_state.show_addition_for = nonce

    def _go_to_next_question() -> None:
        _advance_question(st.session_state.get("current_id"))

    def _reset_progress() -> None:
        st.session_state.progress = new_progress()
        st.session_state.pending_save = uuid.uuid4().hex
        st.session_state.reset_confirm = False
        _advance_question(None)

    # ---- render ----

    st.markdown(HEADER_HTML, unsafe_allow_html=True)
    if not st.session_state.get("storage_available", True):
        st.warning(
            "Браузер не дал сохранить прогресс. Проверяй ответы можно, но после перезагрузки "
            "страницы статистика сбросится."
        )

    st.progress(
        stats["passed"] / stats["total"] if stats["total"] else 0.0,
        text=f"Сдано {stats['passed']} из {stats['total']}",
    )
    progress_note = f"Слабых тем: {weak_count}"
    if weak_count == 0 and stats["passed"] == stats["total"]:
        progress_note += " · все вопросы сданы"
    st.caption(progress_note)

    with st.container(border=True):
        st.markdown(
            f'<div class="q-meta">{html.escape(current_question.section)} · вопрос '
            f"{current_question.number:02d} / {len(questions)}</div>"
            f'<div class="q-text">{html.escape(current_question.question)}</div>',
            unsafe_allow_html=True,
        )

    if last_result is not None:
        student_answer = str(st.session_state.get("last_answer") or "")
        result_nonce = st.session_state.get("last_result_nonce")
        addition_revealed = bool(
            last_result.passed
            or (
                result_nonce
                and st.session_state.get("show_addition_for") == result_nonce
            )
        )
        reveal_key = (
            f"reveal_{current_question.id}_{epoch}_{result_nonce or 'result'}"
            if last_result.added_text and not last_result.passed
            else None
        )
        _render_result(
            current_question,
            last_result,
            student_answer,
            addition_revealed=addition_revealed,
            on_reveal=_reveal_addition if reveal_key else None,
            reveal_key=reveal_key,
        )

    if last_result is not None and last_result.passed:
        st.button(
            "Следующий вопрос →",
            key=f"next_{current_question.id}_{epoch}",
            type="primary",
            width="stretch",
            on_click=_go_to_next_question,
        )
    else:
        area_key = f"answer_{current_question.id}_{epoch}"
        failed_before = last_result is not None and not last_result.passed
        with st.form(key=f"form_{current_question.id}_{epoch}", clear_on_submit=False, border=True):
            st.text_area(
                "Твой ответ",
                key=area_key,
                height=175,
                max_chars=MAX_ANSWER_CHARS,
                placeholder="Напиши ответ своими словами. Лучше по-английски; главное — передать смысл.",
            )
            submitted = st.form_submit_button(
                "Проверить ещё раз" if failed_before else "Проверить ответ",
                key=f"submit_{current_question.id}_{epoch}",
                type="primary",
                width="stretch",
                on_click=_handle_submit,
                args=(current_question.id, epoch, area_key),
            )
            # `submitted` is intentionally not used for branching: the callback above
            # updates state before the rerun, so feedback is rendered on the next frame.
            _ = submitted

        notice = st.session_state.get("notice")
        if isinstance(notice, tuple) and len(notice) == 2:
            kind, text = notice
            if kind == "error":
                st.error(text)
            elif kind == "warning":
                st.warning(text)
            else:
                st.info(text)

        if failed_before:
            st.button(
                "Другой вопрос",
                key=f"other_{current_question.id}_{epoch}",
                type="secondary",
                width="stretch",
                on_click=_go_to_next_question,
            )

    with st.expander("Статистика"):
        used = progress.get("usage", {}) if isinstance(progress, dict) else {}
        st.markdown(
            f"Сдано **{stats['passed']}** из **{stats['total']}**. "
            f"Попыток: **{attempts_total(progress)}**. Слабых тем: **{weak_count}**."
        )
        if stats["weak"]:
            st.markdown('<div class="section-label">Слабые темы</div>', unsafe_allow_html=True)
            for item in stats["weak"]:
                short = item["question"]
                if len(short) > 165:
                    short = short[:162].rstrip() + "…"
                st.markdown(
                    f"**Вопрос {item['number']:02d}** · лучший результат "
                    f"{item['best_score']}/3 · попыток: {item['attempts']}  \n"
                    f'<span class="weak-q">{html.escape(short)}</span>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Слабых тем нет: всё, что уже проверялось, сдано.")
        st.markdown(
            '<div class="section-label">Расход токенов</div>'
            f'<div class="usage-line">Проверок: {int(used.get("calls", 0))} · '
            f'вход: {int(used.get("input_tokens", 0))} · '
            f'выход: {int(used.get("output_tokens", 0))}</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.checkbox("Точно сбросить прогресс?", key="reset_confirm")
        st.button(
            "Сбросить прогресс",
            key="reset_button",
            disabled=not st.session_state.get("reset_confirm", False),
            on_click=_reset_progress,
            width="stretch",
        )

    _sync_progress()


if __name__ == "__main__":
    main()
