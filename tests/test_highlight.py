from __future__ import annotations

from exam_trainer.highlight import highlight_text


def _mark(text: str) -> str:
    return f'<mark class="kw-hit">{text}</mark>'


def test_highlights_exact_phrases_case_insensitively() -> None:
    text = "Science observes the world and tests ideas."
    result = highlight_text(text, ["observes the world", "tests ideas"])
    assert result == f"Science {_mark('observes the world')} and {_mark('tests ideas')}."


def test_highlight_keeps_original_text_and_whitespace() -> None:
    text = "Science OBSERVES\nthe   world."
    result = highlight_text(text, ["observes the world"])
    assert result == f"Science {_mark('OBSERVES\nthe   world')}."
    # Removing the mark tags must give back the untouched original text.
    assert result.replace('<mark class="kw-hit">', "").replace("</mark>", "") == text


def test_unknown_or_empty_phrases_do_not_change_text() -> None:
    text = "A <plain> & simple answer."
    escaped = "A &lt;plain&gt; &amp; simple answer."
    assert highlight_text(text, ["not in the answer"]) == escaped
    assert highlight_text(text, []) == escaped
    assert highlight_text(text, ["", "   ", "...", None, 5]) == escaped  # type: ignore[list-item]
    assert highlight_text("", ["anything"]) == ""


def test_html_is_always_escaped_inside_and_outside_marks() -> None:
    text = "<script>alert('x')</script> observes the world & tests ideas"
    result = highlight_text(text, ["observes the world"])
    assert "<script>" not in result
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in result
    assert _mark("observes the world") in result
    assert "&amp; tests ideas" in result


def test_longest_phrase_wins_at_the_same_position() -> None:
    text = "A hypothesis predicts how the world works."
    result = highlight_text(text, ["predicts how", "predicts how the world works"])
    assert result == f"A hypothesis {_mark('predicts how the world works')}."
    assert result.count("<mark") == 1


def test_regex_special_characters_are_literal() -> None:
    text = "It studies C++ (basic) and a & b."
    result = highlight_text(text, ["c++ (basic)", "a & b", "c++?"])
    assert result == f"It studies {_mark('C++ (basic)')} and {_mark('a &amp; b')}."


def test_duplicate_phrases_highlight_once() -> None:
    text = "Science observes the world."
    result = highlight_text(text, ["observes the world", "OBSERVES THE WORLD"])
    assert result == f"Science {_mark('observes the world')}."
    assert result.count("<mark") == 1


def test_phrase_matches_inside_longer_word_is_literal_substring() -> None:
    # The model is instructed to return real phrases; matching stays literal and
    # case-insensitive, without trying to be clever about word boundaries.
    result = highlight_text("A theory is supported by evidence.", ["theory"])
    assert result == f"A {_mark('theory')} is supported by evidence."
