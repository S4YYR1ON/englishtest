"""Configuration loading from Streamlit secrets / environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
# DeepSeek V4.1 Flash thinks by default; reasoning tokens are billed as output and
# count toward the output limit. Grading a short answer does not need thinking, so
# it is disabled by default to keep responses short, fast and cheap.
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_THINKING = "disabled"
DEFAULT_REASONING_EFFORT = ""
DEFAULT_SESSION_ID = "exam-trainer"


@dataclass(frozen=True)
class Settings:
    llm_api_key: str = ""
    llm_base_url: str = DEFAULT_BASE_URL
    llm_model: str = DEFAULT_MODEL
    app_password: str = ""
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    timeout_s: float = DEFAULT_TIMEOUT_S
    # "disabled" sends the DeepSeek thinking toggle; "default" leaves the provider default.
    llm_thinking: str = DEFAULT_THINKING
    # Optional, only useful when thinking is left enabled: low / high / max.
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    llm_session_id: str = DEFAULT_SESSION_ID

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip())


def load_dotenv_file(path: str | Path) -> None:
    """Load simple KEY=VALUE pairs from a local .env file (no extra dependency).

    Existing environment variables are never overwritten. On Streamlit Cloud
    this file normally does not exist; values come from st.secrets instead.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _optional(secrets: Mapping[str, Any] | None, name: str) -> str | None:
    if secrets is not None:
        try:
            if name in secrets and secrets[name] is not None and str(secrets[name]).strip() != "":
                return str(secrets[name]).strip()
        except Exception:
            pass
    return None


def load_settings(
    secrets: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    env = os.environ if environ is None else environ

    def get(name: str, default: str = "") -> str:
        from_secret = _optional(secrets, name)
        if from_secret is not None:
            return from_secret
        value = env.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
        return default

    api_key = get("LLM_API_KEY") or get("OPENCODE_GO_API_KEY")
    base_url = get("LLM_BASE_URL", DEFAULT_BASE_URL)
    model = get("LLM_MODEL", DEFAULT_MODEL)
    password = get("APP_PASSWORD", "")

    try:
        max_tokens = int(get("LLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
    except ValueError:
        max_tokens = DEFAULT_MAX_TOKENS
    max_tokens = min(max(max_tokens, 64), 8000)

    try:
        temperature = float(get("LLM_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
    except ValueError:
        temperature = DEFAULT_TEMPERATURE
    temperature = min(max(temperature, 0.0), 1.0)

    try:
        timeout_s = float(get("LLM_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
    except ValueError:
        timeout_s = DEFAULT_TIMEOUT_S
    timeout_s = min(max(timeout_s, 5.0), 180.0)

    reasoning = get("LLM_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).lower()
    if reasoning not in ("low", "high", "max"):
        reasoning = ""

    thinking_raw = get("LLM_THINKING", DEFAULT_THINKING).lower()
    llm_thinking = "default" if thinking_raw in ("default", "enabled", "on", "true", "1") else "disabled"

    return Settings(
        llm_api_key=api_key.strip(),
        llm_base_url=base_url.rstrip("/"),
        llm_model=model,
        app_password=password,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout_s=timeout_s,
        llm_thinking=llm_thinking,
        reasoning_effort=reasoning,
        llm_session_id=get("LLM_SESSION_ID", DEFAULT_SESSION_ID),
    )
