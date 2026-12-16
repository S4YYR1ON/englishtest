"""OpenAI-compatible grader call: one compact request, one strict-JSON result."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Settings
from .constants import MAX_SCORE, PASS_SCORE
from .i18n import DEFAULT_LANG, normalize_lang, text
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .questions import Question

USER_AGENT = "exam-trainer/1.0"


class LLMError(Exception):
    """An error that can be shown to the student (never contains the API key)."""


class EvaluationParseError(LLMError):
    """The model returned something that is not a valid evaluation object."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class LocalizedText:
    """The same feedback text in English and Russian (both generated up front)."""

    en: str
    ru: str

    def for_lang(self, lang: str) -> str:
        return self.en if normalize_lang(lang) == "en" else self.ru


@dataclass(frozen=True)
class LocalizedList:
    en: tuple[str, ...]
    ru: tuple[str, ...]

    def for_lang(self, lang: str) -> tuple[str, ...]:
        return self.en if normalize_lang(lang) == "en" else self.ru


@dataclass(frozen=True)
class Evaluation:
    score: int
    passed: bool
    feedback: LocalizedText
    missing_points: LocalizedList
    follow_up_question: LocalizedText
    # Exact short quotes from the student's own answer that convey key points.
    highlights: tuple[str, ...] = ()
    # Localized continuation covering the missing/distorted points.
    added_text: LocalizedText = field(default_factory=lambda: LocalizedText("", ""))
    usage: Usage = field(default_factory=Usage)


def _extract_json_object(content: str) -> dict[str, Any]:
    text = content.strip().lstrip("\ufeff")
    if not text:
        raise EvaluationParseError("пустой ответ модели")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                candidate, _ = decoder.raw_decode(text[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                data = candidate
                break
        if data is None:
            raise EvaluationParseError("в ответе нет корректного JSON-объекта")
    if not isinstance(data, dict):
        raise EvaluationParseError("ожидался JSON-объект")
    return data


def _parse_score(value: Any) -> int:
    if isinstance(value, bool):
        raise EvaluationParseError("score не должен быть boolean")
    if isinstance(value, int) and 0 <= value <= MAX_SCORE:
        return value
    if isinstance(value, float) and value.is_integer() and 0 <= value <= MAX_SCORE:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        if 0 <= parsed <= MAX_SCORE:
            return parsed
    raise EvaluationParseError("score должен быть целым числом от 0 до 3")


def _clean_items(raw: Any, field_name: str, max_items: int) -> list[str]:
    if raw is None:
        raw = []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise EvaluationParseError(f"{field_name} должен быть массивом строк")
    cleaned: list[str] = []
    for item in raw:
        point = " ".join(item.strip().split())
        if point and point not in cleaned:
            cleaned.append(point)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _parse_localized_text(value: Any, field_name: str, *, allow_empty: bool) -> LocalizedText:
    if isinstance(value, str):
        cleaned = " ".join(value.strip().split())
        if not allow_empty and not cleaned:
            raise EvaluationParseError(f"{field_name} отсутствует или пуст")
        # Backward-compatible fallback for single-language output: use it for both.
        return LocalizedText(en=cleaned, ru=cleaned)
    if not isinstance(value, dict):
        raise EvaluationParseError(f"{field_name} должен быть объектом с ключами en и ru")
    parsed: dict[str, str] = {}
    for code in ("en", "ru"):
        if code not in value:
            raise EvaluationParseError(f"{field_name} должен содержать ключ {code}")
        raw = value.get(code)
        if raw is None:
            raw = ""
        if not isinstance(raw, str):
            raise EvaluationParseError(f"{field_name}.{code} должен быть строкой")
        cleaned = " ".join(raw.strip().split())
        if not allow_empty and not cleaned:
            raise EvaluationParseError(f"{field_name}.{code} отсутствует или пуст")
        parsed[code] = cleaned
    return LocalizedText(en=parsed["en"], ru=parsed["ru"])


def _parse_localized_list(value: Any, field_name: str, max_items: int) -> LocalizedList:
    if value is None or isinstance(value, (list, str)):
        items = tuple(_clean_items(value, field_name, max_items))
        # Backward-compatible fallback for single-language output: use it for both.
        return LocalizedList(en=items, ru=items)
    if not isinstance(value, dict):
        raise EvaluationParseError(f"{field_name} должен быть объектом с ключами en и ru")
    parsed: dict[str, list[str]] = {}
    for code in ("en", "ru"):
        if code not in value:
            raise EvaluationParseError(f"{field_name} должен содержать ключ {code}")
        parsed[code] = _clean_items(value.get(code), f"{field_name}.{code}", max_items)
    return LocalizedList(en=tuple(parsed["en"]), ru=tuple(parsed["ru"]))


def parse_evaluation(content: str, usage: Usage | None = None) -> Evaluation:
    """Validate and normalise the model's JSON. `passed` is derived from `score`."""
    data = _extract_json_object(content)

    score = _parse_score(data.get("score"))
    feedback = _parse_localized_text(data.get("feedback"), "feedback", allow_empty=False)
    missing = _parse_localized_list(data.get("missing_points", []), "missing_points", 5)
    follow_up = _parse_localized_text(
        data.get("follow_up_question", ""), "follow_up_question", allow_empty=True
    )

    raw_highlights = data.get("highlights", [])
    if raw_highlights is None:
        raw_highlights = []
    if isinstance(raw_highlights, str):
        raw_highlights = [raw_highlights]
    if not isinstance(raw_highlights, list) or any(
        not isinstance(item, str) for item in raw_highlights
    ):
        raise EvaluationParseError("highlights должен быть массивом строк")
    highlights: list[str] = []
    seen_phrases: set[str] = set()
    for item in raw_highlights:
        phrase = " ".join(item.strip().split())
        key = phrase.casefold()
        if phrase and key not in seen_phrases:
            seen_phrases.add(key)
            highlights.append(phrase)
        if len(highlights) >= 6:
            break

    added = _parse_localized_text(data.get("added_text", ""), "added_text", allow_empty=True)

    passed = score >= PASS_SCORE
    if passed:
        follow_up = LocalizedText("", "")
        if not (missing.en or missing.ru):
            # Nothing to add to a complete answer; do not show a redundant block.
            added = LocalizedText("", "")
    elif not follow_up.en or not follow_up.ru:
        follow_up = LocalizedText(
            follow_up.en or text("en", "fallback_followup"),
            follow_up.ru or text("ru", "fallback_followup"),
        )

    return Evaluation(
        score=score,
        passed=passed,
        feedback=feedback,
        missing_points=missing,
        follow_up_question=follow_up,
        highlights=tuple(highlights),
        added_text=added,
        usage=usage or Usage(),
    )


def _chat_completions_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _error_detail(response: requests.Response, lang: str) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    message: Any = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("type")
        elif isinstance(error, str):
            message = error
        if message is None:
            message = body.get("message") or body.get("detail")
    if not isinstance(message, str) or not message.strip():
        message = response.text or ""
    return " ".join(message.split())[:300] or text(lang, "err_detail_none")


def _http_error(response: requests.Response, lang: str) -> LLMError:
    code = response.status_code
    if code == 401:
        return LLMError(text(lang, "err_401"))
    if code == 403:
        return LLMError(text(lang, "err_403"))
    if code == 404:
        return LLMError(text(lang, "err_404"))
    if code == 429:
        return LLMError(text(lang, "err_429"))
    if 500 <= code < 600:
        return LLMError(text(lang, "err_5xx", code=code))
    detail = _error_detail(response, lang)
    return LLMError(text(lang, "err_http_generic", code=code, detail=detail))


def _extract_usage(data: dict[str, Any]) -> Usage:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return Usage()
    def as_int(value: Any) -> int:
        if isinstance(value, bool):
            return 0
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
    return Usage(input_tokens=as_int(input_tokens), output_tokens=as_int(output_tokens))


def _build_headers(settings: Settings) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    if "opencode.ai" in settings.llm_base_url.lower():
        # Recommended by OpenCode for Go inference clients.
        headers["x-opencode-session"] = settings.llm_session_id
    return headers


def _content_as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def evaluate_answer(
    question: Question,
    student_answer: str,
    settings: Settings,
    *,
    language: str = DEFAULT_LANG,
    session: requests.Session | None = None,
) -> Evaluation:
    """Call the LLM once and return a validated Evaluation.

    Request layout: static system prompt + one user message with question,
    reference answer, key points and the current answer. No chat history.
    By default thinking is disabled: DeepSeek V4.1 Flash reasons by default and
    those hidden tokens count toward max_tokens, which can starve the JSON answer.
    `language` only selects the language of user-facing error messages; the model
    itself always returns feedback in both English and Russian.
    """
    lang = normalize_lang(language)
    if not settings.llm_configured:
        raise LLMError(text(lang, "err_llm_not_configured"))

    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, student_answer)},
        ],
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if settings.llm_thinking == "disabled":
        # DeepSeek/OpenCode toggle: no hidden reasoning tokens before the JSON.
        payload["thinking"] = {"type": "disabled"}
    if settings.reasoning_effort:
        payload["reasoning_effort"] = settings.reasoning_effort

    headers = _build_headers(settings)

    url = _chat_completions_url(settings.llm_base_url)
    poster = session.post if session is not None else requests.post

    # Some OpenAI-compatible providers reject optional parameters. A 400/422 on
    # those parameters is retried without them (failed requests cost no tokens).
    optional_fields = ("thinking", "reasoning_effort", "response_format")
    response: requests.Response | None = None
    while True:
        try:
            response = poster(url, headers=headers, json=payload, timeout=settings.timeout_s)
        except requests.Timeout as exc:
            raise LLMError(text(lang, "err_timeout")) from exc
        except requests.RequestException as exc:
            raise LLMError(text(lang, "err_connection")) from exc
        if response.status_code in (400, 422):
            dropped = False
            for field_name in optional_fields:
                if field_name in payload:
                    payload.pop(field_name, None)
                    dropped = True
                    break
            if dropped:
                continue
        break

    assert response is not None  # the loop runs at least once
    if response.status_code != 200:
        raise _http_error(response, lang)

    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(text(lang, "err_bad_json_body")) from exc
    if not isinstance(data, dict):
        raise LLMError(text(lang, "err_unexpected_format"))

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMError(text(lang, "err_no_choices"))
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        message = {}
    content = _content_as_text(message.get("content")).strip()
    finish_reason = choice.get("finish_reason")
    usage = _extract_usage(data)

    if not content:
        if finish_reason == "length":
            raise LLMError(text(lang, "err_empty_length"))
        raise LLMError(text(lang, "err_empty_response"))

    try:
        return parse_evaluation(content, usage=usage)
    except EvaluationParseError as exc:
        if finish_reason == "length":
            raise LLMError(text(lang, "err_truncated")) from exc
        raise LLMError(text(lang, "err_bad_model_json")) from exc
