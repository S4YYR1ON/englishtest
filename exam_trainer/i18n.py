"""Interface strings and language helpers.

The interface and all AI-written feedback are bilingual. Exam material itself
(questions and reference answers) stays in English in both modes.
"""
from __future__ import annotations

DEFAULT_LANG = "en"
SUPPORTED_LANGS = ("en", "ru")


def normalize_lang(value: object) -> str:
    code = str(value or "").strip().lower()
    return code if code in SUPPORTED_LANGS else DEFAULT_LANG


STRING_KEYS = (
    "meta_kicker",
    "hero_title",
    "hero_sub",
    "login_caption",
    "password_label",
    "password_placeholder",
    "login_button",
    "login_wrong",
    "setup_error",
    "setup_html",
    "setup_caption",
    "storage_warning",
    "progress_label",
    "weak_topics_count",
    "all_passed_suffix",
    "q_meta",
    "badge_pass",
    "badge_fail",
    "own_answer",
    "missing_label_pass",
    "missing_label_fail",
    "followup_label",
    "ai_add_label",
    "reveal_add_button",
    "reference_expander",
    "tokens_line",
    "next_question_button",
    "other_question_button",
    "check_answer_button",
    "check_again_button",
    "answer_label",
    "answer_placeholder",
    "notice_too_short",
    "notice_too_long",
    "notice_duplicate",
    "stats_expander",
    "stats_summary",
    "weak_topics_section",
    "no_weak_topics",
    "weak_item",
    "token_usage_section",
    "token_usage_line",
    "reset_confirm",
    "reset_button",
    "questions_load_error",
    "lang_label",
    "fallback_followup",
    "err_llm_not_configured",
    "err_timeout",
    "err_connection",
    "err_401",
    "err_403",
    "err_404",
    "err_429",
    "err_5xx",
    "err_http_generic",
    "err_bad_json_body",
    "err_unexpected_format",
    "err_no_choices",
    "err_empty_length",
    "err_empty_response",
    "err_truncated",
    "err_bad_model_json",
    "err_detail_none",
)

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "meta_kicker": "ENGLISH · 1 SEMESTER",
        "hero_title": "Exam Trainer",
        "hero_sub": "Science & Physics · answer in your own words, AI checks the meaning",
        "login_caption": "Personal trainer. Enter the password to continue.",
        "password_label": "Password",
        "password_placeholder": "Password",
        "login_button": "Sign in",
        "login_wrong": "Wrong password.",
        "setup_error": "The LLM is not configured yet, so answer checking is unavailable.",
        "setup_html": (
            "Add the key to <b>Streamlit Secrets</b> (hosted) or to the <b>.env</b> file "
            "in the project folder (locally). Minimum set:"
        ),
        "setup_caption": "The key is stored only on the server and never reaches the browser.",
        "storage_warning": (
            "The browser did not allow saving progress. You can still check answers, "
            "but the stats will reset after the page is reloaded."
        ),
        "progress_label": "Passed {passed} of {total}",
        "weak_topics_count": "Weak topics: {count}",
        "all_passed_suffix": " · all questions passed",
        "q_meta": "{section} · question {number:02d} / {total}",
        "badge_pass": "Passed",
        "badge_fail": "Not passed",
        "own_answer": "Your answer",
        "missing_label_pass": "Could be added",
        "missing_label_fail": "Missing points",
        "followup_label": "Follow-up question",
        "ai_add_label": "AI addition",
        "reveal_add_button": "Show what to add",
        "reference_expander": "Show reference answer",
        "tokens_line": "Tokens: {input} in · {output} out",
        "next_question_button": "Next question →",
        "other_question_button": "Another question",
        "check_answer_button": "Check answer",
        "check_again_button": "Check again",
        "answer_label": "Your answer",
        "answer_placeholder": "Write your answer in your own words. Focus on the meaning, not exact wording.",
        "notice_too_short": "The answer is too short. Write at least one complete sentence.",
        "notice_too_long": "The answer is longer than {limit} characters — shorten it.",
        "notice_duplicate": "This answer has already been checked. Change the wording or press 'Another question'.",
        "stats_expander": "Statistics",
        "stats_summary": (
            "Passed **{passed}** of **{total}**. Attempts: **{attempts}**. "
            "Weak topics: **{weak}**."
        ),
        "weak_topics_section": "Weak topics",
        "no_weak_topics": "No weak topics: everything checked so far has passed.",
        "weak_item": (
            "**Question {number:02d}** · best score {best}/3 · attempts: {attempts}  \n"
        ),
        "token_usage_section": "Token usage",
        "token_usage_line": "Checks: {calls} · input: {input} · output: {output}",
        "reset_confirm": "Really reset progress?",
        "reset_button": "Reset progress",
        "questions_load_error": "Could not load the question bank: {error}",
        "lang_label": "Language",
        "fallback_followup": "Which key point from the reference answer have you not covered yet?",
        "err_llm_not_configured": (
            "The LLM is not configured: add LLM_API_KEY to Streamlit Secrets (hosted) "
            "or to the .env file (locally)."
        ),
        "err_timeout": "The LLM did not respond in time. Try again.",
        "err_connection": "Could not connect to the LLM. Check the internet and LLM_BASE_URL.",
        "err_401": "The LLM rejected the key (HTTP 401). Check LLM_API_KEY in Secrets or .env.",
        "err_403": (
            "Access to the model is denied (HTTP 403). Check that the key is active, "
            "the model is available on your plan, and requests are allowed by the provider's rules."
        ),
        "err_404": "Endpoint or model not found (HTTP 404). Check LLM_BASE_URL and LLM_MODEL.",
        "err_429": "The rate limit has been reached (HTTP 429). Try again later.",
        "err_5xx": "The LLM provider is temporarily unavailable (HTTP {code}). Try again.",
        "err_http_generic": "LLM request failed (HTTP {code}): {detail}",
        "err_bad_json_body": "The LLM returned an HTTP body that is not valid JSON.",
        "err_unexpected_format": "The LLM returned an unexpected response format.",
        "err_no_choices": "The LLM returned a response without choices.",
        "err_empty_length": (
            "The model did not finish its JSON answer: the token limit was reached. "
            "Try again; if it repeats, increase LLM_MAX_TOKENS."
        ),
        "err_empty_response": "The LLM returned an empty answer. Try again.",
        "err_truncated": "The model's answer was cut off by the token limit (LLM_MAX_TOKENS). Increase the limit.",
        "err_bad_model_json": "The LLM returned an answer in the wrong format. Try checking again.",
        "err_detail_none": "no details",
    },
    "ru": {
        "meta_kicker": "АНГЛИЙСКИЙ · 1 СЕМЕСТР",
        "hero_title": "Тренажёр к зачёту",
        "hero_sub": "Science & Physics · отвечай своими словами, ИИ проверит смысл",
        "login_caption": "Личный тренажёр. Введи пароль, чтобы продолжить.",
        "password_label": "Пароль",
        "password_placeholder": "Пароль",
        "login_button": "Войти",
        "login_wrong": "Неверный пароль.",
        "setup_error": "LLM пока не настроен, поэтому проверка ответов недоступна.",
        "setup_html": (
            "Добавь ключ в <b>Streamlit Secrets</b> (на хостинге) или в файл <b>.env</b> "
            "в папке проекта (локально). Минимальный набор:"
        ),
        "setup_caption": "Ключ хранится только на сервере и не попадает в браузер.",
        "storage_warning": (
            "Браузер не дал сохранить прогресс. Проверяй ответы можно, но после перезагрузки "
            "страницы статистика сбросится."
        ),
        "progress_label": "Сдано {passed} из {total}",
        "weak_topics_count": "Слабых тем: {count}",
        "all_passed_suffix": " · все вопросы сданы",
        "q_meta": "{section} · вопрос {number:02d} / {total}",
        "badge_pass": "Зачёт",
        "badge_fail": "Не зачёт",
        "own_answer": "Твой ответ",
        "missing_label_pass": "Что можно дополнить",
        "missing_label_fail": "Что не засчитано",
        "followup_label": "Наводящий вопрос",
        "ai_add_label": "Дополнение ИИ",
        "reveal_add_button": "Показать, что добавить",
        "reference_expander": "Показать эталонный ответ",
        "tokens_line": "Токены: {input} на входе · {output} на выходе",
        "next_question_button": "Следующий вопрос →",
        "other_question_button": "Другой вопрос",
        "check_answer_button": "Проверить ответ",
        "check_again_button": "Проверить ещё раз",
        "answer_label": "Твой ответ",
        "answer_placeholder": "Напиши ответ своими словами. Лучше по-английски; главное — передать смысл.",
        "notice_too_short": "Слишком короткий ответ. Напиши хотя бы одно законченное предложение.",
        "notice_too_long": "Ответ длиннее {limit} символов — сократи его.",
        "notice_duplicate": "Этот ответ уже проверен. Измени формулировку или нажми «Другой вопрос».",
        "stats_expander": "Статистика",
        "stats_summary": (
            "Сдано **{passed}** из **{total}**. Попыток: **{attempts}**. "
            "Слабых тем: **{weak}**."
        ),
        "weak_topics_section": "Слабые темы",
        "no_weak_topics": "Слабых тем нет: всё, что уже проверялось, сдано.",
        "weak_item": (
            "**Вопрос {number:02d}** · лучший результат {best}/3 · попыток: {attempts}  \n"
        ),
        "token_usage_section": "Расход токенов",
        "token_usage_line": "Проверок: {calls} · вход: {input} · выход: {output}",
        "reset_confirm": "Точно сбросить прогресс?",
        "reset_button": "Сбросить прогресс",
        "questions_load_error": "Не удалось загрузить базу вопросов: {error}",
        "lang_label": "Язык",
        "fallback_followup": "Какой ключевой пункт из эталона ты ещё не раскрыл(а)?",
        "err_llm_not_configured": (
            "LLM не настроен: добавь LLM_API_KEY в Streamlit Secrets (на хостинге) "
            "или в файл .env (локально)."
        ),
        "err_timeout": "LLM не ответил вовремя. Попробуй ещё раз.",
        "err_connection": "Не удалось подключиться к LLM. Проверь интернет и LLM_BASE_URL.",
        "err_401": "LLM отклонил ключ (HTTP 401). Проверь LLM_API_KEY в Secrets или .env.",
        "err_403": (
            "Доступ к модели запрещён (HTTP 403). Проверь, что ключ активен, "
            "модель доступна на твоём тарифе и запросы разрешены правилами провайдера."
        ),
        "err_404": "Эндпоинт или модель не найдены (HTTP 404). Проверь LLM_BASE_URL и LLM_MODEL.",
        "err_429": "Лимит запросов исчерпан (HTTP 429). Попробуй позже.",
        "err_5xx": "LLM-провайдер временно недоступен (HTTP {code}). Попробуй ещё раз.",
        "err_http_generic": "Ошибка запроса к LLM (HTTP {code}): {detail}",
        "err_bad_json_body": "LLM вернул ответ не в формате JSON (HTTP-тело не разобрано).",
        "err_unexpected_format": "LLM вернул неожиданный формат ответа.",
        "err_no_choices": "LLM вернул ответ без choices.",
        "err_empty_length": (
            "Модель не успела вернуть JSON: исчерпан лимит токенов. "
            "Попробуй ещё раз; если повторится — увеличь LLM_MAX_TOKENS."
        ),
        "err_empty_response": "LLM вернул пустой ответ. Попробуй ещё раз.",
        "err_truncated": "Ответ модели обрезан лимитом токенов (LLM_MAX_TOKENS). Увеличь лимит.",
        "err_bad_model_json": "LLM вернул ответ не по формату. Попробуй проверить ещё раз.",
        "err_detail_none": "без подробностей",
    },
}

# Both tables must expose exactly the same keys.
for _lang in SUPPORTED_LANGS:
    assert set(_STRINGS[_lang]) == set(STRING_KEYS), f"i18n keys mismatch for {_lang}"


def text(lang: str, key: str, **kwargs: object) -> str:
    """Return the localized string for `key`, formatting placeholders if given."""
    table = _STRINGS[normalize_lang(lang)]
    try:
        template = table[key]
    except KeyError as exc:
        raise KeyError(f"Unknown i18n key: {key}") from exc
    return template.format(**kwargs) if kwargs else template


def all_strings(lang: str) -> dict[str, str]:
    """Read-only copy of one language table (used by tests)."""
    return dict(_STRINGS[normalize_lang(lang)])
