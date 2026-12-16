"""OpenAI-compatible grader call: one compact request, one strict-JSON result."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Settings
from .constants import MAX_SCORE, PASS_SCORE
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
class Evaluation:
    score: int
    passed: bool
    feedback: str
    missing_points: tuple[str, ...]
    follow_up_question: str
    # Exact short quotes from the student's own answer that convey key points.
    highlights: tuple[str, ...] = ()
    # Natural English continuation covering the missing/distorted points.
    added_text: str = ""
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


def parse_evaluation(content: str, usage: Usage | None = None) -> Evaluation:
    """Validate and normalise the model's JSON. `passed` is derived from `score`."""
    data = _extract_json_object(content)

    score = _parse_score(data.get("score"))

    feedback = data.get("feedback")
    if not isinstance(feedback, str) or not feedback.strip():
        raise EvaluationParseError("feedback отсутствует или пуст")
    feedback = " ".join(feedback.strip().split())

    raw_missing = data.get("missing_points", [])
    if raw_missing is None:
        raw_missing = []
    if isinstance(raw_missing, str):
        raw_missing = [raw_missing]
    if not isinstance(raw_missing, list) or any(not isinstance(item, str) for item in raw_missing):
        raise EvaluationParseError("missing_points должен быть массивом строк")
    missing: list[str] = []
    for item in raw_missing:
        point = " ".join(item.strip().split())
        if point and point not in missing:
            missing.append(point)
        if len(missing) >= 5:
            break

    raw_follow = data.get("follow_up_question", "")
    if raw_follow is None:
        raw_follow = ""
    if not isinstance(raw_follow, str):
        raise EvaluationParseError("follow_up_question должен быть строкой")
    follow_up = " ".join(raw_follow.strip().split())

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

    raw_added = data.get("added_text", "")
    if raw_added is None:
        raw_added = ""
    if not isinstance(raw_added, str):
        raise EvaluationParseError("added_text должен быть строкой")
    added_text = " ".join(raw_added.strip().split())

    passed = score >= PASS_SCORE
    if passed:
        follow_up = ""
        if not missing:
            # Nothing to add to a complete answer; do not show a redundant block.
            added_text = ""
    elif not follow_up:
        follow_up = "Which key point from the reference answer have you not covered yet?"

    return Evaluation(
        score=score,
        passed=passed,
        feedback=feedback,
        missing_points=tuple(missing),
        follow_up_question=follow_up,
        highlights=tuple(highlights),
        added_text=added_text,
        usage=usage or Usage(),
    )


def _chat_completions_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _error_detail(response: requests.Response) -> str:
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
    return " ".join(message.split())[:300] or "без подробностей"


def _http_error(response: requests.Response) -> LLMError:
    code = response.status_code
    if code == 401:
        return LLMError("LLM отклонил ключ (HTTP 401). Проверь LLM_API_KEY в Secrets или .env.")
    if code == 403:
        return LLMError(
            "Доступ к модели запрещён (HTTP 403). Проверь, что ключ активен, "
            "модель доступна на твоём тарифе и запросы разрешены правилами провайдера."
        )
    if code == 404:
        return LLMError(
            "Эндпоинт или модель не найдены (HTTP 404). Проверь LLM_BASE_URL и LLM_MODEL."
        )
    if code == 429:
        return LLMError("Лимит запросов исчерпан (HTTP 429). Попробуй позже.")
    if 500 <= code < 600:
        return LLMError(f"LLM-провайдер временно недоступен (HTTP {code}). Попробуй ещё раз.")
    detail = _error_detail(response)
    return LLMError(f"Ошибка запроса к LLM (HTTP {code}): {detail}")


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
    session: requests.Session | None = None,
) -> Evaluation:
    """Call the LLM once and return a validated Evaluation.

    Request layout: static system prompt + one user message with question,
    reference answer, key points and the current answer. No chat history.
    By default thinking is disabled: DeepSeek V4.1 Flash reasons by default and
    those hidden tokens count toward max_tokens, which can starve the JSON answer.
    """
    if not settings.llm_configured:
        raise LLMError(
            "LLM не настроен: добавь LLM_API_KEY в Streamlit Secrets (на хостинге) "
            "или в файл .env (локально)."
        )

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
            raise LLMError("LLM не ответил вовремя. Попробуй ещё раз.") from exc
        except requests.RequestException as exc:
            raise LLMError(
                "Не удалось подключиться к LLM. Проверь интернет и LLM_BASE_URL."
            ) from exc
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
        raise _http_error(response)

    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError("LLM вернул ответ не в формате JSON (HTTP-тело не разобрано).") from exc
    if not isinstance(data, dict):
        raise LLMError("LLM вернул неожиданный формат ответа.")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMError("LLM вернул ответ без choices.")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        message = {}
    content = _content_as_text(message.get("content")).strip()
    finish_reason = choice.get("finish_reason")
    usage = _extract_usage(data)

    if not content:
        if finish_reason == "length":
            raise LLMError(
                "Модель не успела вернуть JSON: исчерпан лимит токенов. "
                "Попробуй ещё раз; если повторится — увеличь LLM_MAX_TOKENS."
            )
        raise LLMError("LLM вернул пустой ответ. Попробуй ещё раз.")

    try:
        return parse_evaluation(content, usage=usage)
    except EvaluationParseError as exc:
        if finish_reason == "length":
            raise LLMError(
                "Ответ модели обрезан лимитом токенов (LLM_MAX_TOKENS). Увеличь лимит."
            ) from exc
        raise LLMError(
            "LLM вернул ответ не по формату. Попробуй проверить ещё раз."
        ) from exc
