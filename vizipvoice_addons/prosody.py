"""Pure Vietnamese prosody engine: genre presets, 6 core emotions, unified tag parser, and acoustic scoring.

Zero runtime dependencies beyond Python stdlib + NumPy (no torch, no scipy, no GPL/AGPL deps).
All emotion presets strictly preserve ``pitch_steps = 0.0`` (no pitch-shift on prompt or output).
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

PRESETS: Tuple[str, ...] = ("story", "youtube", "podcast", "news", "manual")
EMOTIONS: Tuple[str, ...] = ("ke", "tram", "nhan", "hoi", "nhanh", "nhe")
DEFAULT_INTENSITY: float = 0.7

_CANDIDATE_TAG_SPLIT_RE = re.compile(r"(\[[^\[\]\n]+\])")
_EMO_CLOSE_RE = re.compile(r"^\[\s*/\s*emo\s*\]$", flags=re.IGNORECASE)
_EMO_OPEN_RE = re.compile(
    r"^\[\s*emo\s*:([^:\]]+)(?::\s*([+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*)?\]$",
    flags=re.IGNORECASE,
)
_EMO_ANY_RE = re.compile(r"^\[\s*emo\s*:[^\]]*\]$", flags=re.IGNORECASE)
_PAUSE_COLON_RE = re.compile(
    r"^\[\s*pause\s*:\s*([+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*(?:(?:s|giây)\s*)?\]$",
    flags=re.IGNORECASE | re.UNICODE,
)
_PAUSE_EQ_RE = re.compile(
    r"^\[\s*(?:ngắt|ngat|pause)\s*(?:=\s*([+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+))\s*(?:ms\s*)?)?\]$",
    flags=re.IGNORECASE | re.UNICODE,
)
_VOICE_TAG_RE = re.compile(
    r"^\[\s*(?:voice|giọng|giong)\s*=([^\[\]]+)\]$",
    flags=re.IGNORECASE | re.UNICODE,
)
_SHORT_TAG_RE = re.compile(r"^\[([^\[\]:=/]+)\]$")
_SENTENCE_SPLIT_PATTERN = re.compile(r"[^.!?…？。！]+(?:[.!?…？。！]+|$)", re.S)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", (s or "").strip())


def _strip_diacritics(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    out = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return out.replace("đ", "d").replace("Đ", "D")


def _clamp_intensity(val: Optional[float], default: float = DEFAULT_INTENSITY) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def _count_words(s: str) -> int:
    return len(re.findall(r"\w+", s, flags=re.UNICODE))


@dataclass(frozen=True)
class EQProfile:
    warm_db: float = 0.0
    presence_db: float = 0.0
    air_cut_db: float = 0.0

    @property
    def is_flat(self) -> bool:
        return (
            abs(self.warm_db) < 1e-3
            and abs(self.presence_db) < 1e-3
            and abs(self.air_cut_db) < 1e-3
        )

    def __iter__(self):
        yield self.warm_db
        yield self.presence_db
        yield self.air_cut_db


@dataclass(frozen=True)
class StyleSpec:
    key: str
    pitch_steps: float = 0.0
    speed_mult: float = 1.0
    guidance_scale: float = 1.0
    gain_db: float = 0.0
    pause_before_ms: int = 0
    pause_after_ms: int = 200
    eq_warm_db: float = 0.0
    eq_presence_db: float = 0.0
    eq_air_cut_db: float = 0.0

    @property
    def name(self) -> str:
        return self.key

    @property
    def eq_profile(self) -> EQProfile:
        return EQProfile(
            warm_db=self.eq_warm_db,
            presence_db=self.eq_presence_db,
            air_cut_db=self.eq_air_cut_db,
        )


# Full-intensity (1.0) targets; linear interpolation from "ke" at default intensity=0.7
# yields the calibrated R2 targets under manual/story (tram ~0.92x, nhan ~0.94x/+1.5dB/210ms,
# hoi ~424ms, nhanh ~1.21x manual / ~1.20x story /+0.8dB/141ms, nhe ~0.85x manual / ~0.84x story /-2.45dB).
# pitch_steps is strictly 0.0 everywhere.
STYLE_SPECS: Dict[str, StyleSpec] = {
    "ke": StyleSpec(
        key="ke",
        pitch_steps=0.0,
        speed_mult=1.00,
        guidance_scale=1.00,
        gain_db=0.00,
        pause_before_ms=0,
        pause_after_ms=200,
        eq_warm_db=0.0,
        eq_presence_db=0.0,
        eq_air_cut_db=0.0,
    ),
    "tram": StyleSpec(
        key="tram",
        pitch_steps=0.0,
        speed_mult=0.89,
        guidance_scale=1.00,
        gain_db=-0.60,
        pause_before_ms=240,
        pause_after_ms=460,
        eq_warm_db=2.5,
        eq_presence_db=-1.0,
        eq_air_cut_db=1.5,
    ),
    "nhan": StyleSpec(
        key="nhan",
        pitch_steps=0.0,
        speed_mult=0.91,
        guidance_scale=1.00,
        gain_db=2.10,
        pause_before_ms=300,
        pause_after_ms=420,
        eq_warm_db=0.5,
        eq_presence_db=2.8,
        eq_air_cut_db=0.0,
    ),
    "hoi": StyleSpec(
        key="hoi",
        pitch_steps=0.0,
        speed_mult=0.96,
        guidance_scale=1.00,
        gain_db=0.40,
        pause_before_ms=160,
        pause_after_ms=520,
        eq_warm_db=0.0,
        eq_presence_db=1.2,
        eq_air_cut_db=0.0,
    ),
    "nhanh": StyleSpec(
        key="nhanh",
        pitch_steps=0.0,
        speed_mult=1.30,
        guidance_scale=1.00,
        gain_db=1.15,
        pause_before_ms=0,
        pause_after_ms=115,
        eq_warm_db=-0.5,
        eq_presence_db=1.5,
        eq_air_cut_db=0.0,
    ),
    "nhe": StyleSpec(
        key="nhe",
        pitch_steps=0.0,
        speed_mult=0.78,
        guidance_scale=1.00,
        gain_db=-3.50,
        pause_before_ms=220,
        pause_after_ms=480,
        eq_warm_db=1.5,
        eq_presence_db=-2.0,
        eq_air_cut_db=3.5,
    ),
}

STYLE_ALIASES: Dict[str, str] = {
    "auto": "auto",
    # ke
    "ke": "ke",
    "kể": "ke",
    "ke_chuyen": "ke",
    "kể_chuyện": "ke",
    "story": "ke",
    "neutral": "ke",
    "default": "ke",
    "mac_dinh": "ke",
    "mặc_định": "ke",
    "binh_thuong": "ke",
    "bình_thường": "ke",
    # tram
    "tram": "tram",
    "trầm": "tram",
    "am": "tram",
    "ấm": "tram",
    "am_ap": "tram",
    "ấm_áp": "tram",
    "tram_lang": "tram",
    "trầm_lắng": "tram",
    "chiem_nghiem": "tram",
    "chiêm_nghiệm": "tram",
    "tam_su": "tram",
    "tâm_sự": "tram",
    "calm": "tram",
    "warm": "tram",
    "deep": "tram",
    "contemplative": "tram",
    # nhan
    "nhan": "nhan",
    "nhấn": "nhan",
    "nhan_manh": "nhan",
    "nhấn_mạnh": "nhan",
    "cao_trao": "nhan",
    "cao_trào": "nhan",
    "ket_luan": "nhan",
    "kết_luận": "nhan",
    "chot": "nhan",
    "chốt": "nhan",
    "emphasis": "nhan",
    "dramatic": "nhan",
    "climax": "nhan",
    # hoi
    "hoi": "hoi",
    "hỏi": "hoi",
    "nghi_van": "hoi",
    "nghi_vấn": "hoi",
    "tu_tu": "hoi",
    "tu_từ": "hoi",
    "cau_hoi_tu_tu": "hoi",
    "câu_hỏi_tu_từ": "hoi",
    "question": "hoi",
    "rhetorical": "hoi",
    # nhanh
    "nhanh": "nhanh",
    "hao_hung": "nhanh",
    "hào_hứng": "nhanh",
    "soi_noi": "nhanh",
    "sôi_nổi": "nhanh",
    "fast": "nhanh",
    "brisk": "nhanh",
    "excited": "nhanh",
    "energetic": "nhanh",
    "tin_tuc": "nhanh",
    "tin_tức": "nhanh",
    "hook": "nhanh",
    # nhe
    "nhe": "nhe",
    "nhẹ": "nhe",
    "nhe_nhang": "nhe",
    "nhẹ_nhàng": "nhe",
    "thi_tham": "nhe",
    "thì_thầm": "nhe",
    "thu_thi": "nhe",
    "thủ_thỉ": "nhe",
    "buon": "nhe",
    "buồn": "nhe",
    "diu": "nhe",
    "dịu": "nhe",
    "soft": "nhe",
    "sad": "nhe",
    "whisper": "nhe",
    "gentle": "nhe",
}

_ASCII_STYLE_ALIASES: Dict[str, str] = {
    _strip_diacritics(k): v for k, v in STYLE_ALIASES.items()
}


@dataclass(frozen=True)
class PresetProfile:
    key: str
    auto_detect: bool
    speed_scale: float
    pause_scale: float
    intensity_mult: float
    auto_emotions: Tuple[str, ...]


PRESET_PROFILES: Dict[str, PresetProfile] = {
    "story": PresetProfile(
        key="story",
        auto_detect=True,
        speed_scale=0.99,
        pause_scale=1.10,
        intensity_mult=1.00,
        auto_emotions=("hoi", "nhan", "tram", "nhe"),
    ),
    "youtube": PresetProfile(
        key="youtube",
        auto_detect=True,
        speed_scale=1.03,
        pause_scale=0.88,
        intensity_mult=1.05,
        auto_emotions=("hoi", "nhan", "nhanh", "tram"),
    ),
    "podcast": PresetProfile(
        key="podcast",
        auto_detect=True,
        speed_scale=0.96,
        pause_scale=1.15,
        intensity_mult=0.95,
        auto_emotions=("hoi", "tram", "nhe", "nhan"),
    ),
    "news": PresetProfile(
        key="news",
        auto_detect=True,
        speed_scale=1.04,
        pause_scale=0.82,
        intensity_mult=0.85,
        auto_emotions=("hoi", "nhan", "nhanh"),
    ),
    "manual": PresetProfile(
        key="manual",
        auto_detect=False,
        speed_scale=1.00,
        pause_scale=1.00,
        intensity_mult=1.00,
        auto_emotions=(),
    ),
}

_PRESET_ALIASES: Dict[str, str] = {
    "auto": "story",
    "story": "story",
    "ke_chuyen": "story",
    "sach_noi": "story",
    "audiobook": "story",
    "youtube": "youtube",
    "yt": "youtube",
    "review": "youtube",
    "kien_thuc": "youtube",
    "podcast": "podcast",
    "tam_su": "podcast",
    "news": "news",
    "tin_tuc": "news",
    "giai_thich": "news",
    "explainer": "news",
    "manual": "manual",
    "thu_cong": "manual",
}


def normalize_preset_name(preset: Optional[str], strict: bool = False) -> str:
    if preset is None or not str(preset).strip():
        return "story"
    key = _strip_diacritics(_nfc(str(preset))).lower()
    key = re.sub(r"[-\s]+", "_", key)
    mapped = _PRESET_ALIASES.get(key)
    if mapped in PRESET_PROFILES:
        return mapped
    if strict:
        raise ValueError(f"preset không hợp lệ: {preset!r} (chọn một trong {PRESETS})")
    return "story"


def normalize_emotion_name(tag: Optional[str]) -> Optional[str]:
    if not tag:
        return None
    key = _nfc(str(tag)).lower()
    key = re.sub(r"[-\s]+", "_", key)
    if not key:
        return None
    val = STYLE_ALIASES.get(key)
    if val is None and key != "từ_từ":
        val = _ASCII_STYLE_ALIASES.get(_strip_diacritics(key))
    if val in STYLE_SPECS:
        return val
    return None


def normalize_style_name(style: Optional[str]) -> str:
    if not style:
        return "auto"
    key = _nfc(str(style)).lower()
    key = re.sub(r"[-\s]+", "_", key)
    if key == "auto":
        return "auto"
    emo = normalize_emotion_name(key)
    return emo if emo is not None else "auto"


@dataclass
class ProsodyClause:
    text: str
    style: str
    intensity: float = DEFAULT_INTENSITY
    speed_mult: float = 1.0
    gain_db: float = 0.0
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    guidance_scale: float = 1.0
    eq_profile: EQProfile = field(default_factory=EQProfile)
    paragraph_idx: int = 0
    clause_idx: int = 0


def resolve_clause_params(
    style: str,
    intensity: float = DEFAULT_INTENSITY,
    preset: str = "story",
) -> StyleSpec:
    """Compute effective clause parameters by linearly interpolating from ``ke`` and scaling by preset."""
    preset_key = normalize_preset_name(preset)
    p_prof = PRESET_PROFILES[preset_key]
    emo = style if style in STYLE_SPECS else "ke"
    base = STYLE_SPECS["ke"]
    target = STYLE_SPECS[emo]
    t = _clamp_intensity(intensity)
    eff_t = 0.0 if emo == "ke" else min(1.0, max(0.0, t * p_prof.intensity_mult))

    def _lerp(a: float, b: float) -> float:
        return a + eff_t * (b - a)

    speed_mult = round(_lerp(base.speed_mult, target.speed_mult) * p_prof.speed_scale, 4)
    guidance_scale = round(_lerp(base.guidance_scale, target.guidance_scale), 4)
    gain_db = round(_lerp(base.gain_db, target.gain_db), 3)
    pause_before_ms = int(round(_lerp(base.pause_before_ms, target.pause_before_ms) * p_prof.pause_scale))
    pause_after_ms = int(round(_lerp(base.pause_after_ms, target.pause_after_ms) * p_prof.pause_scale))
    eq_warm_db = round(_lerp(base.eq_warm_db, target.eq_warm_db), 3)
    eq_presence_db = round(_lerp(base.eq_presence_db, target.eq_presence_db), 3)
    eq_air_cut_db = round(_lerp(base.eq_air_cut_db, target.eq_air_cut_db), 3)

    return StyleSpec(
        key=emo,
        pitch_steps=0.0,
        speed_mult=speed_mult,
        guidance_scale=guidance_scale,
        gain_db=gain_db,
        pause_before_ms=pause_before_ms,
        pause_after_ms=pause_after_ms,
        eq_warm_db=eq_warm_db,
        eq_presence_db=eq_presence_db,
        eq_air_cut_db=eq_air_cut_db,
    )


# General Vietnamese discourse & rhetoric markers (zero domain-specific hardcoding)
_EMPHASIS_MARKERS: Tuple[str, ...] = (
    "điều quan trọng nhất",
    "quan trọng nhất",
    "điểm mấu chốt",
    "đó chính là",
    "chính vì vậy",
    "tuy nhiên",
    "nhưng thực tế",
    "thực chất",
    "ngược lại",
    "trái lại",
    "đặc biệt là",
    "hơn thế nữa",
    "không chỉ vậy",
    "đáng chú ý",
    "bí quyết",
    "chìa khóa",
    "tóm lại",
    "kết luận lại",
    "nói cách khác",
    "sự thật là",
    "bất ngờ thay",
)
_CONTEMPLATIVE_MARKERS: Tuple[str, ...] = (
    "ngẫm lại",
    "nghĩ kỹ mà xem",
    "nhiều năm sau",
    "ngày xưa",
    "thuở ấy",
    "hồi đó",
    "trong ký ức",
    "có những lúc",
    "đôi khi",
    "lặng lẽ",
    "cuối cùng thì",
    "dần dần",
    "thời gian trôi",
    "tâm sự",
)
_RHETORICAL_QUESTION_OPENERS: Tuple[str, ...] = (
    "phải chăng",
    "có phải",
    "có bao giờ",
    "bạn có biết",
    "liệu rằng",
    "ai mà biết",
    "vì sao",
    "tại sao",
)
_BRISK_MARKERS: Tuple[str, ...] = (
    "chào mừng các bạn",
    "ngay bây giờ",
    "đầu tiên",
    "thứ nhất",
    "thứ hai",
    "thứ ba",
    "tiếp theo",
    "tin mới",
    "cập nhật",
    "điểm tin",
    "nóng nhất",
    "bất ngờ là",
)
_SOFT_MARKERS: Tuple[str, ...] = (
    "khẽ",
    "nhẹ nhàng",
    "thì thầm",
    "thủ thỉ",
    "êm đềm",
    "buồn thay",
    "ngậm ngùi",
    "xót xa",
    "bình yên",
    "ngủ ngon",
)


def _detect_auto_style(raw_clause: str, preset: str = "story", clause_idx: int = 0) -> str:
    preset_key = normalize_preset_name(preset)
    p_prof = PRESET_PROFILES[preset_key]
    if not p_prof.auto_detect:
        return "ke"

    allowed = set(p_prof.auto_emotions)
    s_clean = _nfc(raw_clause)
    s_low = s_clean.lower()

    if "hoi" in allowed and (
        s_clean.endswith("?")
        or any(s_low.startswith(m) or f" {m} " in s_low for m in _RHETORICAL_QUESTION_OPENERS)
    ):
        return "hoi"
    if "nhan" in allowed and (
        s_clean.endswith("!") or any(m in s_low for m in _EMPHASIS_MARKERS)
    ):
        return "nhan"
    if "tram" in allowed and (
        s_clean.endswith("...")
        or s_clean.endswith("…")
        or any(m in s_low for m in _CONTEMPLATIVE_MARKERS)
    ):
        return "tram"
    if "nhe" in allowed and any(m in s_low for m in _SOFT_MARKERS):
        return "nhe"
    if "nhanh" in allowed and (
        any(m in s_low for m in _BRISK_MARKERS)
        or (preset_key == "youtube" and clause_idx == 0 and _count_words(s_clean) <= 22)
    ):
        return "nhanh"
    return "ke"


def _classify_tag(
    token: str, default_intensity: float = DEFAULT_INTENSITY
) -> Optional[Tuple[str, object, Optional[float]]]:
    """Classify a candidate ``[...]`` token; returns ``None`` for literal text brackets like ``[1]``."""
    tok = _nfc(token)
    if _EMO_CLOSE_RE.match(tok):
        return ("emo_close", None, None)

    m_open = _EMO_OPEN_RE.match(tok)
    if m_open:
        raw_name = m_open.group(1)
        raw_int = m_open.group(2)
        emo = normalize_emotion_name(raw_name)
        if emo is not None:
            val = (
                _clamp_intensity(float(raw_int.replace(",", ".")), default_intensity)
                if raw_int is not None
                else _clamp_intensity(default_intensity)
            )
            return ("emo_open", emo, val)
        return ("unknown_control", None, None)

    if _EMO_ANY_RE.match(tok):
        return ("unknown_control", None, None)

    m_pcolon = _PAUSE_COLON_RE.match(tok)
    if m_pcolon:
        sec = float(m_pcolon.group(1).replace(",", "."))
        if not math.isfinite(sec) or not (0.0 < sec <= 10.0):
            return ("unknown_control", None, None)
        ms = min(max(int(round(sec * 1000.0)), 80), 10000)
        return ("pause_ms", ms, None)

    m_peq = _PAUSE_EQ_RE.match(tok)
    if m_peq:
        raw_ms = m_peq.group(1)
        if raw_ms is None:
            ms_val = 380
        else:
            raw_f = float(raw_ms.replace(",", "."))
            if not math.isfinite(raw_f) or raw_f < 0:
                return ("unknown_control", None, None)
            ms_val = 10000 if raw_f >= 10000.0 else int(round(raw_f))
        ms = min(max(ms_val, 80), 10000)
        return ("pause_ms", ms, None)

    if _VOICE_TAG_RE.match(tok):
        return ("voice_skip", None, None)

    m_short = _SHORT_TAG_RE.match(tok)
    if m_short:
        emo = normalize_emotion_name(m_short.group(1))
        if emo is not None:
            return ("emo_short", emo, _clamp_intensity(default_intensity))

    return None


def _apply_stack_action(
    emo_stack: List[Tuple[str, str, float]],
    kind: str,
    val: object,
    int_val: Optional[float],
) -> None:
    if kind == "emo_open" and isinstance(val, str):
        emo_stack.append(("scoped", val, _clamp_intensity(int_val)))
    elif kind == "emo_short" and isinstance(val, str):
        entry = ("short", val, _clamp_intensity(int_val))
        if emo_stack and emo_stack[-1][0] == "short":
            emo_stack[-1] = entry
        else:
            emo_stack.append(entry)
    elif kind == "emo_close":
        if not emo_stack:
            return
        for idx in range(len(emo_stack) - 1, -1, -1):
            if emo_stack[idx][0] == "scoped":
                del emo_stack[idx:]
                return
        emo_stack.pop()


def strip_tags(text: str) -> str:
    """Remove all recognized emotion, pause, and voice control tags while preserving literal text."""
    parts = _CANDIDATE_TAG_SPLIT_RE.split(text or "")
    out: List[str] = []
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("[") and tok.endswith("]") and _classify_tag(tok) is not None:
            out.append(" ")
        else:
            out.append(tok)
    joined = "".join(out)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    return joined.strip()


def has_speakable_text(text: str) -> bool:
    """Return True when ``text`` contains at least one word/digit character outside control tags."""
    return bool(re.search(r"[^\W_]", strip_tags(text), flags=re.UNICODE))


def extract_open_emotion_state(
    text: str,
    initial_style: Optional[str] = None,
    initial_intensity: float = DEFAULT_INTENSITY,
) -> Tuple[Optional[str], float]:
    """Walk control tags in ``text`` and return the resulting active ``(style, intensity)``."""
    base_int = _clamp_intensity(initial_intensity)
    emo_stack: List[Tuple[str, str, float]] = []
    init_emo = normalize_emotion_name(initial_style) if initial_style else None
    if init_emo is not None:
        emo_stack.append(("short", init_emo, base_int))

    for tok in _CANDIDATE_TAG_SPLIT_RE.split(text or ""):
        if not tok or not (tok.startswith("[") and tok.endswith("]")):
            continue
        classified = _classify_tag(tok, default_intensity=base_int)
        if classified is None:
            continue
        kind, val, int_val = classified
        _apply_stack_action(emo_stack, kind, val, int_val)

    if emo_stack:
        _, style, intensity = emo_stack[-1]
        return style, intensity
    return None, base_int


def prepend_emotion_state(
    text: str,
    style: Optional[str],
    intensity: float = DEFAULT_INTENSITY,
) -> str:
    """Prepend ``[emo:style:intensity]`` so a split chunk inherits an open emotion state."""
    emo = normalize_emotion_name(style) if style else None
    if emo is None:
        return text
    val = _clamp_intensity(intensity)
    return f"[emo:{emo}:{val:.2f}] {text}"


def extract_open_emotion_stack(
    text: str,
    initial_stack: Optional[List[Tuple[str, str, float]]] = None,
    default_intensity: float = DEFAULT_INTENSITY,
) -> List[Tuple[str, str, float]]:
    """Walk control tags in ``text`` and return the resulting open emotion stack."""
    base_int = _clamp_intensity(default_intensity)
    emo_stack: List[Tuple[str, str, float]] = []
    for item in initial_stack or ():
        if len(item) != 3:
            continue
        scope_kind, raw_style, raw_int = item
        emo = normalize_emotion_name(raw_style)
        if emo is None:
            continue
        kind_norm = "scoped" if scope_kind == "scoped" else "short"
        emo_stack.append((kind_norm, emo, _clamp_intensity(raw_int, base_int)))

    for tok in _CANDIDATE_TAG_SPLIT_RE.split(text or ""):
        if not tok or not (tok.startswith("[") and tok.endswith("]")):
            continue
        classified = _classify_tag(tok, default_intensity=base_int)
        if classified is None:
            continue
        kind, val, int_val = classified
        _apply_stack_action(emo_stack, kind, val, int_val)

    return emo_stack


def prepend_emotion_stack(
    text: str,
    stack: Optional[List[Tuple[str, str, float]]],
) -> str:
    """Prepend open emotion tags from ``stack`` so split chunks preserve nested scope."""
    if not stack:
        return text
    prefixes: List[str] = []
    for item in stack:
        if len(item) != 3:
            continue
        scope_kind, raw_style, raw_int = item
        emo = normalize_emotion_name(raw_style)
        if emo is None:
            continue
        if scope_kind == "short":
            prefixes.append(f"[{emo}]")
        else:
            prefixes.append(f"[emo:{emo}:{_clamp_intensity(raw_int):.2f}]")
    if not prefixes:
        return text
    return f"{' '.join(prefixes)} {text}"


def _default_normalizer(text: str) -> str:
    return _nfc(text).replace("...", "…").replace("—", ", ").replace("–", ", ")


def _default_sentence_splitter(text: str) -> List[str]:
    return [m.group(0).strip() for m in _SENTENCE_SPLIT_PATTERN.finditer(text) if m.group(0).strip()]


def _ensure_clause_punctuation(
    text: str,
    style: str,
    raw_ended_with: str = "",
    explicit_style: bool = False,
    preset: str = "story",
) -> str:
    t = text.strip()
    if not t:
        return t
    if raw_ended_with in ("...", "…"):
        return re.sub(r"[.!?,;:…]+$", "", t).strip() + "…"
    if raw_ended_with == "?" or (style == "hoi" and explicit_style):
        return re.sub(r"[.!?,;:…]+$", "", t).strip() + "?"
    if raw_ended_with == "!" or (style == "nhan" and explicit_style):
        t = re.sub(r"[.,;:]+$", "", t).strip()
        if not t.endswith(("!", "?")):
            t += "!"
        return t
    if t[-1] not in {";", ":", ",", ".", "!", "?", "…", "；", "：", "，", "。", "！", "？"}:
        t += "."
    return t


def parse_expressive_script(
    text: str,
    default_style: Optional[str] = "auto",
    preset: Optional[str] = "story",
    intensity: float = DEFAULT_INTENSITY,
    normalizer: Optional[Callable[[str], str]] = None,
    sentence_splitter: Optional[Callable[[str], List[str]]] = None,
    chunker_fn: Optional[Callable[[List[str]], List[str]]] = None,
    chunker_mode: Optional[str] = None,
) -> List[ProsodyClause]:
    """Parse inline emotion/pause tags and assign clause-level Vietnamese prosody."""
    preset_key = normalize_preset_name(preset)
    base_mode = normalize_style_name(default_style)
    base_intensity = _clamp_intensity(intensity)
    raw_text = _nfc(text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\r?\n", raw_text) if p.strip()]
    if not paragraphs:
        return []

    norm_fn = normalizer or _default_normalizer
    split_fn = sentence_splitter or _default_sentence_splitter
    active_chunker = chunker_fn
    if active_chunker is None and (chunker_mode or "").strip().lower() == "v2":
        from vizipvoice_addons import chunker as _chunker

        active_chunker = _chunker.chunk_sentences

    # Persistent emotion stack across paragraphs so unclosed tags stay active across breaks
    emo_stack: List[Tuple[str, str, float]] = []
    # Tuple: (raw_clause, explicit_style, explicit_intensity, extra_pause_ms, para_idx, is_para_start)
    raw_items: List[Tuple[str, Optional[str], float, int, int, bool]] = []

    def _current_style_state() -> Tuple[Optional[str], float]:
        if emo_stack:
            return emo_stack[-1][1], emo_stack[-1][2]
        if base_mode != "auto":
            return base_mode, base_intensity
        return None, base_intensity

    pending_pause_ms: int = 0
    for p_idx, para in enumerate(paragraphs):
        tokens = _CANDIDATE_TAG_SPLIT_RE.split(para)
        if raw_items:
            pending_pause_ms = max(pending_pause_ms, 480)
        first_in_para = True
        text_buf: List[str] = []

        def _flush_text_buf() -> None:
            nonlocal pending_pause_ms, first_in_para
            if not text_buf:
                return
            combined_txt = " ".join(part.strip() for part in text_buf if part and part.strip()).strip()
            text_buf.clear()
            if not combined_txt:
                return
            norm_tok = norm_fn(combined_txt)
            sents = split_fn(norm_tok)
            if active_chunker is not None and sents:
                sents = active_chunker(sents)
            cur_style, cur_int = _current_style_state()
            for s in sents:
                s_clean = s.strip()
                if not s_clean or not re.search(r"[^\W_]", s_clean, flags=re.UNICODE):
                    continue
                raw_items.append(
                    (s_clean, cur_style, cur_int, pending_pause_ms, p_idx, first_in_para)
                )
                pending_pause_ms = 0
                first_in_para = False

        for tok in tokens:
            if not tok or not tok.strip():
                continue
            if tok.startswith("[") and tok.endswith("]"):
                classified = _classify_tag(tok, default_intensity=base_intensity)
                if classified is not None:
                    kind, val, int_val = classified
                    if kind in ("unknown_control", "voice_skip"):
                        continue
                    _flush_text_buf()
                    if kind == "pause_ms" and isinstance(val, int):
                        pending_pause_ms = min(pending_pause_ms + val, 10000)
                    else:
                        _apply_stack_action(emo_stack, kind, val, int_val)
                    continue
            text_buf.append(tok)

        _flush_text_buf()

    if not raw_items:
        return []

    # Resolve effective style per raw item first so distinct auto-detected emotions (?, !, ...)
    # are never accidentally merged across < 6 word boundaries.
    resolved_items: List[Tuple[str, str, bool, float, int, int, bool]] = []
    for idx, (c_txt, exp_style, exp_int, c_pause, p_idx, is_para_start) in enumerate(raw_items):
        has_explicit = bool(exp_style and exp_style != "auto")
        chosen_style = exp_style if has_explicit else _detect_auto_style(c_txt, preset=preset_key, clause_idx=idx)
        clause_intensity = exp_int if has_explicit else base_intensity
        resolved_items.append(
            (c_txt, chosen_style, has_explicit, clause_intensity, c_pause, p_idx, is_para_start)
        )

    # Merge short (< 6 words) clauses only with neighbors sharing exact resolved style/intensity/paragraph and no pause
    merged_items: List[Tuple[str, str, bool, float, int, int, bool]] = []
    for item in resolved_items:
        c_txt, c_style, c_exp, c_int, c_pause, c_pidx, c_pstart = item
        if (
            merged_items
            and _count_words(c_txt) < 6
            and merged_items[-1][1] == c_style
            and abs(merged_items[-1][3] - c_int) < 1e-4
            and merged_items[-1][5] == c_pidx
            and c_pause == 0
        ):
            prev_txt, prev_style, prev_exp, prev_int, prev_pause, prev_pidx, prev_pstart = merged_items[-1]
            merged_items[-1] = (
                f"{prev_txt} {c_txt}",
                prev_style,
                prev_exp or c_exp,
                prev_int,
                prev_pause,
                prev_pidx,
                prev_pstart,
            )
        else:
            merged_items.append(item)

    if (
        len(merged_items) > 1
        and _count_words(merged_items[0][0]) < 6
        and merged_items[0][1] == merged_items[1][1]
        and abs(merged_items[0][3] - merged_items[1][3]) < 1e-4
        and merged_items[0][5] == merged_items[1][5]
        and merged_items[1][4] == 0
    ):
        first_txt, first_style, first_exp, first_int, first_pause, first_pidx, first_pstart = merged_items.pop(0)
        sec_txt, sec_style, sec_exp, sec_int, sec_pause, sec_pidx, _ = merged_items[0]
        merged_items[0] = (
            f"{first_txt} {sec_txt}",
            sec_style,
            first_exp or sec_exp,
            sec_int,
            first_pause + sec_pause,
            sec_pidx,
            first_pstart,
        )

    clauses: List[ProsodyClause] = []
    for idx, (c_txt, chosen_style, has_explicit, clause_intensity, extra_pause, p_idx, is_para_start) in enumerate(merged_items):
        spec = resolve_clause_params(chosen_style, intensity=clause_intensity, preset=preset_key)

        raw_tail = "..." if c_txt.endswith("...") else ("…" if c_txt.endswith("…") else c_txt[-1:])
        norm_c = _ensure_clause_punctuation(
            c_txt,
            chosen_style,
            raw_ended_with=raw_tail,
            explicit_style=has_explicit,
            preset=preset_key,
        )
        if not norm_c.strip():
            continue

        pause_before = 0
        if clauses:
            if extra_pause > 0:
                clauses[-1].pause_after_ms = min(extra_pause, 10000)
            elif not is_para_start and spec.pause_before_ms > 0:
                clauses[-1].pause_after_ms = max(clauses[-1].pause_after_ms, spec.pause_before_ms)
        elif extra_pause > 0:
            pause_before = min(extra_pause, 10000)

        clauses.append(
            ProsodyClause(
                text=norm_c,
                style=chosen_style,
                intensity=round(clause_intensity, 4),
                speed_mult=spec.speed_mult,
                gain_db=spec.gain_db,
                pause_before_ms=pause_before,
                pause_after_ms=spec.pause_after_ms,
                guidance_scale=spec.guidance_scale,
                eq_profile=spec.eq_profile,
                paragraph_idx=p_idx,
                clause_idx=len(clauses),
            )
        )
    return clauses


def _to_mono_float32(wav) -> np.ndarray:
    if hasattr(wav, "detach"):
        arr = wav.detach().float().cpu().numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] <= arr.shape[1] else arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return arr.reshape(-1)


def _vectorized_yin_f0(frames: np.ndarray, sr: int, f0_min: float = 60.0, f0_max: float = 400.0) -> np.ndarray:
    """Vectorized FFT-YIN across active frames ``(M, N)``; returns F0 Hz per frame (0.0 if unvoiced)."""
    m, n = frames.shape
    if m == 0 or n < 16:
        return np.zeros(0, dtype=np.float64)

    tau_min = max(int(sr / f0_max), 2)
    tau_max = min(max(int(sr / f0_min), tau_min + 2), n // 2)
    w = n - tau_max
    if w < 16 or tau_max <= tau_min:
        return np.zeros(m, dtype=np.float64)

    x = frames.astype(np.float64, copy=False)
    x_w = x[:, :w]
    s0 = np.sum(x_w * x_w, axis=1, keepdims=True)  # (M, 1)

    cs = np.concatenate([np.zeros((m, 1), dtype=np.float64), np.cumsum(x * x, axis=1)], axis=1)
    taus = np.arange(0, tau_max + 1)
    s_tau = cs[:, taus + w] - cs[:, taus]  # (M, tau_max + 1)

    fft_len = 1 << (n + w - 1).bit_length()
    xf = np.fft.rfft(x_w, n=fft_len, axis=1)
    yf = np.fft.rfft(x, n=fft_len, axis=1)
    r = np.fft.irfft(np.conj(xf) * yf, n=fft_len, axis=1)[:, : tau_max + 1]

    diff = np.maximum(s0 + s_tau - 2.0 * r, 0.0)[:, 1:]  # lags 1..tau_max
    cumsum = np.cumsum(diff, axis=1)
    lag_grid = np.arange(1, tau_max + 1, dtype=np.float64)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cmnd = np.where(cumsum > 1e-12, diff * lag_grid / cumsum, 1.0)

    # Search range [tau_min, tau_max] -> indices [tau_min - 1 .. tau_max - 1]
    lo = tau_min - 1
    sub = cmnd[:, lo:]
    f0s = np.zeros(m, dtype=np.float64)
    thresh = 0.15
    for i in range(m):
        row = sub[i]
        below = np.flatnonzero(row < thresh)
        if below.size > 0:
            idx = int(below[0])
            while idx + 1 < row.size and row[idx + 1] < row[idx]:
                idx += 1
        else:
            idx = int(np.argmin(row))
            if row[idx] > 0.30:
                continue
        tau = float(lo + 1 + idx)
        g_idx = lo + idx
        if 0 < g_idx < cmnd.shape[1] - 1:
            y0, y1, y2 = cmnd[i, g_idx - 1], cmnd[i, g_idx], cmnd[i, g_idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                shift = 0.5 * (y0 - y2) / denom
                if abs(shift) <= 1.0:
                    tau += shift
        if tau > 0:
            f0 = sr / tau
            if f0_min <= f0 <= f0_max:
                f0s[i] = f0
    return f0s


def _bell(val: float, center: float, width: float) -> float:
    return float(np.exp(-0.5 * ((val - center) / max(width, 1e-6)) ** 2))


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + np.exp(-x_c)))


def compute_prosody_score(
    wav,
    sr: int,
    target_style: str,
    intensity: float = DEFAULT_INTENSITY,
) -> float:
    """Compute a pure-NumPy acoustic prosody score in ``[0.0, 1.0]`` for Best-of-N reranking."""
    arr = _to_mono_float32(wav)
    if sr <= 0 or arr.size < max(int(0.08 * sr), 32):
        return 0.0
    if not np.all(np.isfinite(arr)):
        return 0.0
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return 0.0

    style = normalize_emotion_name(target_style) or "ke"
    t = _clamp_intensity(intensity)

    frame_len = max(int(round(0.050 * sr)), 64)
    hop = max(int(round(0.010 * sr)), 1)
    if arr.size < frame_len:
        pad = np.zeros(frame_len - arr.size, dtype=np.float32)
        arr_f = np.concatenate([arr, pad])
    else:
        arr_f = arr

    frames = np.lib.stride_tricks.sliding_window_view(arr_f, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active_mask = rms > max(float(rms.max()) * 0.10, 1e-4)
    active_count = int(np.sum(active_mask))
    if active_count < 3:
        return 0.05

    active_fraction = float(active_count) / float(len(rms))
    act_rms = rms[active_mask]
    mean_rms = float(np.mean(act_rms))
    rms_db = 20.0 * np.log10(act_rms + 1e-9)
    rms_std_db = float(np.std(rms_db))

    # Spectral balance across active frames
    act_frames = frames[active_mask]
    if len(act_frames) > 400:
        step = max(len(act_frames) // 400, 1)
        yin_frames = act_frames[::step]
    else:
        yin_frames = act_frames

    win = np.hanning(frame_len)[None, :]
    spec = np.fft.rfft(yin_frames * win, axis=1)
    power = np.mean(np.abs(spec) ** 2, axis=0)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    e_low = float(np.sum(power[(freqs >= 100.0) & (freqs < 400.0)])) + 1e-12
    e_pres = float(np.sum(power[(freqs >= 1500.0) & (freqs <= 4500.0)])) + 1e-12
    e_air = float(np.sum(power[(freqs > 4500.0) & (freqs <= min(10000.0, 0.48 * sr))])) + 1e-12
    e_tot = float(np.sum(power[freqs >= 60.0])) + 1e-12
    brightness_db = 10.0 * np.log10(e_pres / e_low)
    air_ratio_db = 10.0 * np.log10(e_air / e_tot)

    # Syllable-rate proxy from smoothed 10ms RMS envelope
    kernel = np.hanning(7)
    kernel /= kernel.sum()
    env = np.convolve(rms, kernel, mode="same")
    thresh = 0.25 * float(env.max())
    min_gap = max(int(round(0.08 / 0.010)), 2)
    peaks = 0
    last_pk = -min_gap
    for i in range(1, len(env) - 1):
        if env[i] > thresh and env[i] >= env[i - 1] and env[i] > env[i + 1] and (i - last_pk) >= min_gap:
            peaks += 1
            last_pk = i
    active_dur_s = max(active_count * (hop / float(sr)), 0.08)
    syllable_rate_hz = float(peaks) / active_dur_s

    # YIN F0 dynamics
    f0s = _vectorized_yin_f0(yin_frames, sr)
    voiced = f0s[f0s > 0.0]
    if voiced.size >= 4:
        f0_med = float(np.median(voiced))
        f0_st = 12.0 * np.log2(voiced / max(f0_med, 1.0))
        f0_iqr_st = float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25))
        if f0_st.size >= 8:
            tail = np.median(f0_st[-max(2, f0_st.size // 4) :])
            mid = np.median(f0_st[f0_st.size // 4 : (3 * f0_st.size) // 4])
            f0_end_slope_st = float(tail - mid)
        else:
            f0_end_slope_st = 0.0
        voiced_score = 1.0
    else:
        f0_iqr_st = 0.0
        f0_end_slope_st = 0.0
        voiced_score = 0.4

    clip_frac = float(np.mean(np.abs(arr) > 0.99))
    base_quality = 0.7 * voiced_score + 0.3 * _bell(active_fraction, 0.75, 0.35) - min(0.5, 5.0 * clip_frac)

    if style == "hoi":
        style_fit = (
            0.55 * _sigmoid((f0_end_slope_st - 0.8) * 1.4)
            + 0.25 * _bell(f0_iqr_st, 2.8, 2.2)
            + 0.20 * _sigmoid((brightness_db + 8.0) * 0.25)
        )
    elif style == "nhan":
        style_fit = (
            0.35 * _sigmoid((rms_std_db - 3.5) * 0.45)
            + 0.30 * _sigmoid((brightness_db + 6.0) * 0.25)
            + 0.20 * _sigmoid((f0_iqr_st - 1.8) * 0.7)
            + 0.15 * _sigmoid((mean_rms - 0.06) * 20.0)
        )
    elif style == "tram":
        style_fit = (
            0.35 * _sigmoid((-brightness_db - 2.0) * 0.22)
            + 0.25 * _bell(syllable_rate_hz, 3.4, 1.4)
            + 0.20 * _bell(f0_iqr_st, 1.6, 1.5)
            + 0.20 * _sigmoid((-f0_end_slope_st + 0.3) * 0.9)
        )
    elif style == "nhanh":
        style_fit = (
            0.45 * _sigmoid((syllable_rate_hz - 4.2) * 0.9)
            + 0.30 * _sigmoid((active_fraction - 0.65) * 4.0)
            + 0.25 * _sigmoid((brightness_db + 8.0) * 0.20)
        )
    elif style == "nhe":
        style_fit = (
            0.35 * _sigmoid((-air_ratio_db - 10.0) * 0.25)
            + 0.30 * _sigmoid((0.08 - mean_rms) * 25.0)
            + 0.20 * _bell(rms_std_db, 3.0, 2.5)
            + 0.15 * _sigmoid((-brightness_db - 3.0) * 0.22)
        )
    else:  # "ke"
        style_fit = (
            0.35 * _bell(f0_iqr_st, 2.2, 1.8)
            + 0.35 * _bell(syllable_rate_hz, 4.0, 1.8)
            + 0.30 * _bell(brightness_db, -6.0, 8.0)
        )

    w = 0.4 + 0.6 * t
    raw_score = (1.0 - w * 0.75) * max(0.0, base_quality) + (w * 0.75) * style_fit
    return float(max(0.0, min(1.0, raw_score)))
