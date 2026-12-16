"""Safe highlighting of key phrases inside the student's own answer."""
from __future__ import annotations

import html
import re
from typing import Iterable


def highlight_text(text: str, phrases: Iterable[str]) -> str:
    """Return HTML-escaped `text` with exact occurrences of `phrases` wrapped in <mark>.

    Matching is case-insensitive, allows any whitespace between quoted words, and
    never rewrites the original text. Phrases that do not occur in `text` are
    ignored. All original characters (and their HTML) are escaped.
    """
    if not text:
        return ""

    unique: list[str] = []
    seen: set[str] = set()
    for raw in phrases or ():
        if not isinstance(raw, str):
            continue
        phrase = " ".join(raw.split())
        if not phrase or not any(char.isalnum() for char in phrase):
            continue
        key = phrase.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(phrase)

    if not unique:
        return html.escape(text)

    # Longest phrases win when two alternatives start at the same position.
    unique.sort(key=lambda phrase: (-len(phrase), phrase.casefold()))
    pattern = "|".join(
        r"\s+".join(re.escape(word) for word in phrase.split()) for phrase in unique
    )
    regex = re.compile(pattern, re.IGNORECASE)

    parts: list[str] = []
    cursor = 0
    for match in regex.finditer(text):
        if match.start() == match.end():
            continue
        parts.append(html.escape(text[cursor : match.start()]))
        parts.append(f'<mark class="kw-hit">{html.escape(match.group(0))}</mark>')
        cursor = match.end()
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)
