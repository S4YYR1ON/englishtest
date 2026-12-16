"""Thin Python wrapper around the tiny localStorage bridge component."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent.parent / "components" / "progress_store"
_progress_component = components.declare_component("progress_store", path=str(_COMPONENT_DIR))


def progress_store(
    *,
    action: str,
    nonce: str,
    payload: Any = None,
    key: str,
    default: Any = None,
) -> Any:
    """Render the invisible bridge and return its last value for this widget key.

    action="load"  -> returns {"action","nonce","ok","data","error"}
    action="save"  -> writes payload to localStorage and returns an ack object
    """
    return _progress_component(
        action=action,
        nonce=nonce,
        payload=payload,
        key=key,
        default=default,
    )
