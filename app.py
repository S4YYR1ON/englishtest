"""Streamlit entrypoint for the English exam trainer.

Flow: load saved progress + language -> password gate -> show a question
(unseen / weak / passed) -> grade the answer with one compact LLM call -> show
bilingual feedback, highlighted own answer, missing points, follow-up question
and AI addition -> save progress in the browser.

The RU/EN switch changes every interface label and all AI-written feedback
(including an already displayed result) in place, without reloading the page and
without losing the current question, typed answer or stats. Questions and
reference answers stay in English because they are the exam material itself.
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
from exam_trainer.i18n import (
    DEFAULT_LANG,
    SUPPORTED_LANGS,
    normalize_lang,
    text,
)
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
BUILD = "2026-12-17"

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
    padding-top: 1.4rem;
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
    letter-spacing: 0.18em;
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
    box-shadow: 0 0 0 2px rgba(125, 162, 255, 0.22);
  }

  .stProgress > div > div > div > div {
    background: linear-gradient(90deg, #5f86ff, #9bb8ff);
  }

  .st-key-lang_toggle {
    margin-bottom: -0.35rem;
  }

  /* Make the letters inside RU/EN non-targets: every click/tap lands on the
     real button element, so the switch works on the whole button area. */
  .st-key-lang_toggle button,
  [data-testid="stButtonGroup"] button {
    cursor: pointer;
    touch-action: manipulation;
  }

  .st-key-lang_toggle button *,
  [data-testid="stButtonGroup"] button * {
    pointer-events: none !important;
  }

  @media (max-width: 640px) {
    .block-container {
      padding-top: 1rem;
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

SHIELD_JS = """
<script>
(function () {
  // Some browsers/extensions leave clickable nodes on top of the RU/EN letters
  // even though the segment itself is a button. Catch any trusted click inside
  // the language switch and drive the underlying Streamlit radio button directly.
  if (window.__examTrainerLangClickFix) return;
  window.__examTrainerLangClickFix = true;

  function findRoot() {
    return document.querySelector('.st-key-lang_toggle')
      || document.querySelector('[data-testid="stButtonGroup"]');
  }

  function findSegment(root, x, y) {
    var buttons = root.querySelectorAll('button[role="radio"]');
    for (var i = 0; i < buttons.length; i++) {
      var rect = buttons[i].getBoundingClientRect();
      if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) {
        return buttons[i];
      }
    }
    return null;
  }

  document.addEventListener('click', function (event) {
    if (!event.isTrusted) return;
    var root = findRoot();
    if (!root) return;
    var rootRect = root.getBoundingClientRect();
    if (event.clientX < rootRect.left || event.clientX > rootRect.right ||
        event.clientY < rootRect.top || event.clientY > rootRect.bottom) return;
    var segment = findSegment(root, event.clientX, event.clientY);
    if (!segment || event.target === segment) return;
    // A child node or a foreign overlay intercepted the press: bypass it and
    // click the real segment button (the next event is untrusted and not caught).
    event.preventDefault();
    event.stopPropagation();
    event.stopImmediatePropagation();
    segment.click();
  }, true);
})();
</script>
"""


def _header_html(lang: str) -> str:
    return (
        '<div class="hero">'
        f'<div class="hero-kicker">{html.escape(text(lang, "meta_kicker"))}</div>'
        f'<div class="hero-title">{html.escape(text(lang, "hero_title"))}</div>'
        f'<div class="hero-sub">{html.escape(text(lang, "hero_sub"))}</div>'
        "</div>"
    )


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


def _render_login(settings: Settings, lang: str) -> None:
    st.markdown(_header_html(lang), unsafe_allow_html=True)
    st.markdown(
        f'<div class="login-caption">{html.escape(text(lang, "login_caption"))}</div>',
        unsafe_allow_html=True,
    )
    with st.form("login_form", border=True):
        st.text_input(
            text(lang, "password_label"),
            type="password",
            key="login_password",
            placeholder=text(lang, "password_placeholder"),
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            text(lang, "login_button"), type="primary", width="stretch"
        )
    if submitted:
        candidate = str(st.session_state.get("login_password") or "")
        if hmac.compare_digest(candidate.encode("utf-8"), settings.app_password.encode("utf-8")):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error(text(lang, "login_wrong"))


def _render_setup_needed(lang: str) -> None:
    st.markdown(_header_html(lang), unsafe_allow_html=True)
    st.error(text(lang, "setup_error"))
    st.markdown(
        f'<div class="setup-card">{text(lang, "setup_html")}</div>',
        unsafe_allow_html=True,
    )
    st.code(
        'LLM_API_KEY = "твой_ключ"\n'
        'LLM_BASE_URL = "https://opencode.ai/inference/go/openai/v1"\n'
        'LLM_MODEL = "deepseek-v4.1-flash"\n'
        'APP_PASSWORD = "пароль_для_входа"',
        language="toml",
    )
    st.caption(text(lang, "setup_caption"))


def _sync_progress() -> None:
    """Persist progress + language to browser localStorage when a save is pending."""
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
    lang: str,
    addition_revealed: bool,
    on_reveal: Callable[[], None] | None = None,
    reveal_key: str | None = None,
) -> None:
    feedback = evaluation.feedback.for_lang(lang)
    missing_points = evaluation.missing_points.for_lang(lang)
    follow_up = evaluation.follow_up_question.for_lang(lang)
    added_text = evaluation.added_text.for_lang(lang)

    with st.container(border=True):
        if evaluation.passed:
            badge = f'<span class="badge badge-pass">{html.escape(text(lang, "badge_pass"))}</span>'
        else:
            badge = f'<span class="badge badge-fail">{html.escape(text(lang, "badge_fail"))}</span>'
        st.markdown(
            f'<div class="result-top">{badge}'
            f'<span class="result-score">{evaluation.score} / 3</span></div>'
            f'<div class="result-feedback">{html.escape(feedback)}</div>',
            unsafe_allow_html=True,
        )

        # The student's own text, with exact quotes highlighted in green. It is
        # never rewritten by the model; unknown quotes are simply not highlighted.
        if student_answer:
            marked = highlight_text(student_answer, evaluation.highlights)
            st.markdown(
                '<div class="own-answer">'
                f'<div class="own-answer-label">{html.escape(text(lang, "own_answer"))}</div>'
                f'<div class="own-answer-text">{marked}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        if missing_points:
            label_key = "missing_label_pass" if evaluation.passed else "missing_label_fail"
            items = "".join(f"<li>{html.escape(point)}</li>" for point in missing_points)
            st.markdown(
                f'<div class="section-label">{html.escape(text(lang, label_key))}</div>'
                f'<ul class="missing-list">{items}</ul>',
                unsafe_allow_html=True,
            )

        if not evaluation.passed and follow_up:
            st.markdown(
                '<div class="hint-box">'
                f'<div class="hint-label">{html.escape(text(lang, "followup_label"))}</div>'
                f'<div class="hint-text">{html.escape(follow_up)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        # For a passed answer the addition is shown immediately. For a failed one
        # it stays behind a button so the follow-up hint is tried first.
        if added_text:
            if addition_revealed:
                st.markdown(
                    '<div class="ai-add-box">'
                    f'<div class="ai-add-label">{html.escape(text(lang, "ai_add_label"))}</div>'
                    f'<div class="ai-add-text">{html.escape(added_text)}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            elif on_reveal is not None and reveal_key:
                st.button(
                    text(lang, "reveal_add_button"),
                    key=reveal_key,
                    type="secondary",
                    width="stretch",
                    on_click=on_reveal,
                )

        with st.expander(text(lang, "reference_expander")):
            st.write(question.reference_answer)
        st.markdown(
            f'<div class="usage-line">{html.escape(text(lang, "tokens_line", input=evaluation.usage.input_tokens, output=evaluation.usage.output_tokens))}</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="English Exam Trainer",
        page_icon="🧠",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    load_dotenv_file(ENV_PATH)
    settings = load_settings(secrets=_read_secrets())

    # ---- load saved progress and language before auth so the login form is localized ----
    if "progress" not in st.session_state:
        st.session_state.progress = new_progress()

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
            progress = normalize_progress(loaded.get("data"))
            st.session_state.progress = progress
            st.session_state.storage_available = bool(loaded.get("ok", False))
            st.session_state.progress_loaded = True
            st.session_state.lang = normalize_lang(progress.get("lang", DEFAULT_LANG))
        else:
            # The saved language is not known until localStorage answers, so this
            # one-line loading state is intentionally bilingual.
            st.markdown(
                '<div class="loading-line">Loading… / Загрузка…</div>',
                unsafe_allow_html=True,
            )
            st.stop()

    progress = st.session_state.progress
    lang = normalize_lang(st.session_state.get("lang", progress.get("lang", DEFAULT_LANG)))
    st.session_state.lang = lang

    if settings.app_password and not st.session_state.get("authenticated", False):
        _render_login(settings, lang)
        return

    if not settings.llm_configured:
        _render_setup_needed(lang)
        return

    try:
        questions = _load_questions_once()
    except ValueError as exc:
        st.markdown(_header_html(lang), unsafe_allow_html=True)
        st.error(text(lang, "questions_load_error", error=str(exc)))
        st.stop()

    by_id = {question.id: question for question in questions}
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
        submit_lang = normalize_lang(st.session_state.get("lang", DEFAULT_LANG))
        answer = str(st.session_state.get(area_key) or "").strip()
        normalized = " ".join(answer.casefold().split())

        if len(answer) < MIN_ANSWER_CHARS:
            st.session_state.notice = ("warning", text(submit_lang, "notice_too_short"))
            return
        if len(answer) > MAX_ANSWER_CHARS:
            st.session_state.notice = (
                "warning",
                text(submit_lang, "notice_too_long", limit=MAX_ANSWER_CHARS),
            )
            return

        last_check = st.session_state.get("last_check")
        if (
            isinstance(last_check, dict)
            and last_check.get("qid") == question.id
            and last_check.get("epoch") == attempt_epoch
            and last_check.get("norm") == normalized
        ):
            st.session_state.notice = ("warning", text(submit_lang, "notice_duplicate"))
            return

        try:
            evaluation = evaluate_answer(question, answer, settings, language=submit_lang)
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
        current_lang = normalize_lang(st.session_state.get("lang", DEFAULT_LANG))
        # Keep the chosen interface language when the stats are reset.
        st.session_state.progress = new_progress(lang=current_lang)
        st.session_state.pending_save = uuid.uuid4().hex
        st.session_state.reset_confirm = False
        _advance_question(None)

    def _on_language_change() -> None:
        raw = str(st.session_state.get("lang_toggle") or "").strip().lower()
        if raw not in SUPPORTED_LANGS:
            return
        chosen = raw
        previous = normalize_lang(st.session_state.get("lang", DEFAULT_LANG))
        st.session_state.progress["lang"] = chosen
        st.session_state.lang = chosen
        # Transient validation/error messages are not bilingual; clear them so a
        # stale-language notice does not sit next to the switched interface.
        st.session_state.notice = None
        if chosen != previous:
            st.session_state.pending_save = uuid.uuid4().hex

    # ---- render ----

    # The original segmented switch above the header on the right. CSS makes the
    # text inside each segment click-through, so the real button receives clicks
    # anywhere in the segment (including directly on the letters RU/EN). The
    # st.html shield below adds a JS fallback for foreign overlays/extensions.
    with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        st.segmented_control(
            text(lang, "lang_label"),
            options=["RU", "EN"],
            default=lang.upper(),
            required=True,
            key="lang_toggle",
            label_visibility="collapsed",
            on_change=_on_language_change,
        )

    # st.html is not iframed; the script only adds this idempotent click fallback.
    st.html(SHIELD_JS, unsafe_allow_javascript=True)

    st.markdown(_header_html(lang), unsafe_allow_html=True)
    if not st.session_state.get("storage_available", True):
        st.warning(text(lang, "storage_warning"))

    st.progress(
        stats["passed"] / stats["total"] if stats["total"] else 0.0,
        text=text(lang, "progress_label", passed=stats["passed"], total=stats["total"]),
    )
    progress_note = text(lang, "weak_topics_count", count=weak_count)
    if weak_count == 0 and stats["passed"] == stats["total"]:
        progress_note += text(lang, "all_passed_suffix")
    st.caption(progress_note)

    with st.container(border=True):
        meta = text(
            lang,
            "q_meta",
            section=current_question.section,
            number=current_question.number,
            total=len(questions),
        )
        st.markdown(
            f'<div class="q-meta">{html.escape(meta)}</div>'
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
            if last_result.added_text.for_lang(lang) and not last_result.passed
            else None
        )
        _render_result(
            current_question,
            last_result,
            student_answer,
            lang=lang,
            addition_revealed=addition_revealed,
            on_reveal=_reveal_addition if reveal_key else None,
            reveal_key=reveal_key,
        )

    if last_result is not None and last_result.passed:
        st.button(
            text(lang, "next_question_button"),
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
                text(lang, "answer_label"),
                key=area_key,
                height=175,
                max_chars=MAX_ANSWER_CHARS,
                placeholder=text(lang, "answer_placeholder"),
            )
            submitted = st.form_submit_button(
                text(lang, "check_again_button" if failed_before else "check_answer_button"),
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
            kind, notice_text = notice
            if kind == "error":
                st.error(notice_text)
            elif kind == "warning":
                st.warning(notice_text)
            else:
                st.info(notice_text)

        if failed_before:
            st.button(
                text(lang, "other_question_button"),
                key=f"other_{current_question.id}_{epoch}",
                type="secondary",
                width="stretch",
                on_click=_go_to_next_question,
            )

    with st.expander(text(lang, "stats_expander")):
        used = progress.get("usage", {}) if isinstance(progress, dict) else {}
        st.markdown(
            text(
                lang,
                "stats_summary",
                passed=stats["passed"],
                total=stats["total"],
                attempts=attempts_total(progress),
                weak=weak_count,
            )
        )
        if stats["weak"]:
            st.markdown(
                f'<div class="section-label">{html.escape(text(lang, "weak_topics_section"))}</div>',
                unsafe_allow_html=True,
            )
            for item in stats["weak"]:
                short = item["question"]
                if len(short) > 165:
                    short = short[:162].rstrip() + "…"
                st.markdown(
                    text(
                        lang,
                        "weak_item",
                        number=item["number"],
                        best=item["best_score"],
                        attempts=item["attempts"],
                    )
                    + f'<span class="weak-q">{html.escape(short)}</span>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption(text(lang, "no_weak_topics"))
        st.markdown(
            f'<div class="section-label">{html.escape(text(lang, "token_usage_section"))}</div>'
            f'<div class="usage-line">{html.escape(text(lang, "token_usage_line", calls=int(used.get("calls", 0)), input=int(used.get("input_tokens", 0)), output=int(used.get("output_tokens", 0))))}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"build {BUILD}")
        st.divider()
        st.checkbox(text(lang, "reset_confirm"), key="reset_confirm")
        st.button(
            text(lang, "reset_button"),
            key="reset_button",
            disabled=not st.session_state.get("reset_confirm", False),
            on_click=_reset_progress,
            width="stretch",
        )

    _sync_progress()


if __name__ == "__main__":
    main()
