"""Unified pause markers: ``[pause:N]`` (seconds) and ``[ngắt=N]`` / ``[pause=N]`` (ms)."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import List, Tuple, Union

MAX_PAUSE_S = 10.0
MIN_PAUSE_MS = 80
MAX_PAUSE_MS = 10000
DEFAULT_NGAT_MS = 380

_PAUSE_RE = re.compile(
    r"\[\s*pause\s*:\s*([+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*(?:(?:s|giây)\s*)?\]",
    re.IGNORECASE,
)
_ANY_PAUSE_RE = re.compile(
    r"\[\s*pause\s*:\s*(?P<sec>[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*(?:(?:s|giây)\s*)?\]"
    r"|\[\s*(?:ngắt|ngat|pause)\s*(?:=\s*(?P<ms>[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*(?:ms\s*)?)?\]",
    re.IGNORECASE | re.UNICODE,
)

Part = Tuple[str, Union[str, float]]


class PauseError(ValueError):
    pass


def split_pauses(text: str) -> List[Part]:
    """Split into ``("text", str)`` and ``("pause", seconds)`` parts, in order.

    Supports both ``[pause:N]`` (seconds, raising ``PauseError`` outside ``0 < N <= 10``)
    and ``[ngắt=N]`` / ``[ngat=N]`` / ``[ngắt]`` / ``[pause=N]`` (milliseconds, defaulted
    to 380 ms when ``=`` is omitted and clamped to ``80..10000`` ms).
    Emotion tags (``[emo:...]``, ``[/emo]``, ``[trầm]``, etc.) and ``[voice=...]`` tags
    are preserved untouched in ``("text", ...)`` parts.
    """
    text = unicodedata.normalize("NFC", text or "")
    parts: List[Part] = []
    pos = 0
    for m in _ANY_PAUSE_RE.finditer(text):
        sec_str = m.group("sec")
        if sec_str is not None:
            value = float(sec_str.replace(",", "."))
            if not math.isfinite(value) or not (0 < value <= MAX_PAUSE_S):
                raise PauseError(f"[pause:{sec_str}] phải lớn hơn 0 và không quá {MAX_PAUSE_S:g} giây")
        else:
            ms_str = m.group("ms")
            if ms_str is None:
                clamped_ms = DEFAULT_NGAT_MS
            else:
                raw_ms = float(ms_str.replace(",", "."))
                if not math.isfinite(raw_ms):
                    raise PauseError(f"pause ms không hợp lệ: {ms_str!r}")
                if raw_ms < 0:
                    raise PauseError(f"pause ms phải >= 0, nhận {ms_str!r}")
                if raw_ms >= MAX_PAUSE_MS:
                    clamped_ms = MAX_PAUSE_MS
                else:
                    clamped_ms = max(MIN_PAUSE_MS, int(round(raw_ms)))
            value = round(clamped_ms / 1000.0, 3)

        chunk = text[pos : m.start()]
        if chunk.strip():
            parts.append(("text", chunk))
        parts.append(("pause", value))
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        parts.append(("text", tail))
    return parts


def find_pause_tags(text: str) -> List[str]:
    """Return all raw pause tags (normalized to NFC) found in ``text``."""
    text = unicodedata.normalize("NFC", text or "")
    return [m.group(0) for m in _ANY_PAUSE_RE.finditer(text)]


def strip_pauses(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"[ \t]{2,}", " ", _ANY_PAUSE_RE.sub(" ", text)).strip()
