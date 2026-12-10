"""Role lines (``Tên vai: lời``) mapped to ``[voice=...]`` tags through a cast."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

_PUNCT = set(".,;:!?\"'()[]{}<>/|@#$%^&*=+~`-_") | {chr(92)}
_ROLE_LINE = re.compile(r"^\s*([^\s:\n](?:[^:\n]{0,58}[^\s:\n])?)\s*:\s*(.*)$")


def normalize_cast(cast: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Return a copy of ``cast`` with NFC-normalized role keys and string voice values."""
    if not cast:
        return {}
    norm: Dict[str, str] = {}
    for k, v in cast.items():
        nk = unicodedata.normalize("NFC", k) if isinstance(k, str) else k
        nv = unicodedata.normalize("NFC", v) if isinstance(v, str) else v
        if nk not in norm or k == nk:
            norm[nk] = nv
    return norm


def _role_of(line: str) -> Optional[Tuple[str, str]]:
    m = _ROLE_LINE.match(line)
    if not m:
        return None
    name = unicodedata.normalize("NFC", m.group(1).strip())
    rest = m.group(2)
    words = name.split()
    if not (1 <= len(words) <= 4) or any(ch in _PUNCT for ch in name):
        return None
    if name.lower() in ("http", "https"):
        return None
    return name, rest


def parse_roles(text: str) -> List[str]:
    """Role names in order of first appearance (NFC-normalized)."""
    text = unicodedata.normalize("NFC", text or "")
    roles: List[str] = []
    for line in text.splitlines():
        r = _role_of(line)
        if r and r[0] not in roles:
            roles.append(r[0])
    return roles


def apply_cast(text: str, cast: Dict[str, str]) -> str:
    """Rewrite role lines to ``[voice=cast[role]] lời``.

    Lines without a role prefix continue the previous role (before any role, text is untouched).
    Raises ``KeyError(missing_roles)`` listing roles absent from ``cast``.
    """
    text = unicodedata.normalize("NFC", text or "")
    norm_cast = normalize_cast(cast)
    roles = parse_roles(text)
    missing = [r for r in roles if r not in norm_cast]
    if missing:
        raise KeyError(missing)
    out: List[str] = []
    current: Optional[str] = None
    for line in text.splitlines():
        r = _role_of(line)
        if r:
            current = r[0]
            out.append(f"[voice={norm_cast[current]}] {r[1]}".rstrip())
        elif line.strip() == "":
            out.append(line)
        elif current is not None:
            out.append(f"[voice={norm_cast[current]}] {line.strip()}")
        else:
            out.append(line)
    return "\n".join(out)
