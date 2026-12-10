#!/usr/bin/env python3
"""ViZipVoice — OpenAI-compatible Vietnamese Speech API Server (CUDA FP16).

Standalone OpenAI-compatible Speech API server on http://127.0.0.1:8001.
Provides:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/voices          (optional filters: gender, region, kind, q)
  - POST /v1/voices          (Multipart voice enrollment + ref.txt / ASR auto-transcription)
  - POST /v1/audio/speech    (OpenAI Speech API: pcm s16le streaming + wav/mp3/opus/flac,
                             8k/16k/24k/48k Hz, speed control, quality_check, [voice=...] runs)
  - POST /v1/audio/speech/timed  (same body + subtitle_format; JSON with base64 audio,
                             per-span segment times, srt/vtt)
  - GET  /v1/lexicon         (pronunciation lexicon entries)
  - PUT  /v1/lexicon         (replace pronunciation lexicon entries)
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import inspect
import io
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

# Enable CPU fallback for unsupported MPS ops before any torch work happens.
# Must be set before torch is imported/used on macOS (Apple Silicon).
if sys.platform == "darwin" or os.environ.get("VIZIPVOICE_DEVICE", "").strip().lower() == "mps":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import torch
import torchaudio
import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from starlette.routing import Route
from fastapi.responses import JSONResponse, Response, StreamingResponse
from lhotse.utils import fix_random_seed
from pydantic import BaseModel, BeforeValidator, Field, field_validator

import tqd_voicestudio
from tqd_voicestudio import config as tqd_config
from tqd_voicestudio import netsec
from tqd_voicestudio import jobs as tqd_jobs
from tqd_voicestudio import paths
from tqd_voicestudio import store as tqd_store

os.environ.setdefault("HF_HOME", str(paths.hf_cache()))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from zipvoice.vizipvoice import (
    ViZipVoiceTTS,
    apply_fade,
    normalize_vietnamese_text,
    split_text_into_sentences,
)
from zipvoice.utils.infer import (
    add_punctuation,
    batchify_tokens,
    chunk_tokens_punctuation,
    cross_fade_concat,
    load_prompt_wav,
    remove_silence,
    rms_norm,
)
import vizipvoice_addons
from vizipvoice_addons import asr as qc_asr
from vizipvoice_addons import chunker, importers, mixing, pauses, prosody, script_roles
from vizipvoice_addons import audio_formats, emotion_miner, lexicon, script_voices, subtitles, voice_meta
from vizipvoice_addons.asr import cer as qc_cer
from vizipvoice_addons.asr import normalize_for_compare
from vizipvoice_addons.prompt_prep import select_prompt_segment
from vizipvoice_addons.prosody import (
    EMOTIONS,
    PRESETS,
    STYLE_ALIASES,
    STYLE_SPECS,
    ProsodyClause,
    StyleSpec,
    normalize_style_name,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [vizipvoice-api] %(message)s",
)
log = logging.getLogger("vizipvoice.api")

MODEL_ID = "vizipvoice-v1"
NATIVE_SR = 24000
DEFAULT_OUTPUT_SR = 48000
SUPPORTED_RATES = (8000, 16000, 24000, 48000)
HEADROOM_CEILING = float(10.0 ** (-1.0 / 20.0))  # -1.0 dBFS (~0.8912509)


def trim_edge_silence_float32(
    wav: torch.Tensor,
    sampling_rate: int = NATIVE_SR,
    keep_silence_ms: int = 80,
    silence_threshold_db: float = -48.0,
) -> torch.Tensor:
    """Pure float32 edge-silence trimmer (avoids pydub int16 quantization & clipping)."""
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    total_samples = wav.shape[-1]
    frame_len = max(int(sampling_rate * 0.01), 1)
    if total_samples < frame_len * 2:
        return wav
    num_frames = total_samples // frame_len
    frames = wav[0, : num_frames * frame_len].reshape(num_frames, frame_len)
    rms = torch.sqrt(torch.mean(frames * frames, dim=1) + 1e-12)
    thresh = float(10.0 ** (silence_threshold_db / 20.0))
    active = torch.nonzero(rms > thresh, as_tuple=False).squeeze(-1)
    if active.numel() == 0:
        return wav
    keep_samples = int(sampling_rate * keep_silence_ms / 1000)
    start_sample = max(0, int(active[0].item()) * frame_len - keep_samples)
    end_sample = min(total_samples, (int(active[-1].item()) + 1) * frame_len + keep_samples)
    return wav[:, start_sample:end_sample]


def finalize_waveform_for_export(
    wav_1d: torch.Tensor,
    orig_sr: int,
    target_sr: int,
    ceiling: float = HEADROOM_CEILING,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Resample in float32, apply single whole-output -1 dBFS ceiling attenuation, and quantize to PCM16."""
    wav_f32 = wav_1d.detach().cpu().float().squeeze()
    pre_resample_peak = float(torch.max(torch.abs(wav_f32)).item()) if wav_f32.numel() else 0.0
    if orig_sr != target_sr:
        wav_f32 = torchaudio.functional.resample(wav_f32.unsqueeze(0), orig_sr, target_sr).squeeze(0)
    post_resample_peak = float(torch.max(torch.abs(wav_f32)).item()) if wav_f32.numel() else 0.0
    gain = min(1.0, ceiling / post_resample_peak) if post_resample_peak > 0.0 else 1.0
    scaled_f32 = (wav_f32 * gain).numpy().astype(np.float32)
    pcm_f64 = np.rint(scaled_f32 * 32767.0)
    saturated_samples = int(np.sum(np.abs(pcm_f64) >= 32767))
    pcm_i16 = np.clip(pcm_f64, -32768, 32767).astype("<i2")
    export_meta = {
        "pre_resample_peak": round(pre_resample_peak, 5),
        "post_resample_peak": round(post_resample_peak, 5),
        "applied_gain": round(float(gain), 5),
        "final_float_peak": round(float(np.max(np.abs(scaled_f32))) if len(scaled_f32) else 0.0, 5),
        "pcm16_saturated_samples": saturated_samples,
    }
    return scaled_f32, pcm_i16, export_meta

MODEL_DIR = paths.model_dir()
STUDIO_AUDIO_DIR = MODEL_DIR / "audio"
META_JSON_PATH = Path(vizipvoice_addons.__file__).resolve().parent / "data" / "studio_voices_meta.json"
LIBRARY_DIR = (
    Path(os.environ["VIZIPVOICE_LIBRARY_DIR"])
    if os.environ.get("VIZIPVOICE_LIBRARY_DIR")
    else None
)
CUSTOM_VOICES_DIR = paths.voices_dir()

MAX_STREAMS = int(os.environ.get("VIZIPVOICE_MAX_STREAMS", "4"))
_dev = os.environ.get("VIZIPVOICE_DEVICE", "auto").strip().lower()
if _dev == "auto":
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
else:
    DEVICE = _dev
if DEVICE == "mps":
    # Fallback for ops MPS does not implement; fp16 autocast stays off on MPS.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
USE_FP16 = DEVICE == "cuda" and os.environ.get("VIZIPVOICE_FP16", "1").strip() not in ("0", "false", "no")
NUM_STEP = int(os.environ.get("VIZIPVOICE_NUM_STEP", "16"))
CHUNKER_MODE = os.environ.get("TQD_CHUNKER", "legacy").strip().lower()
if CHUNKER_MODE not in {"legacy", "v2"}:
    raise ValueError(f"TQD_CHUNKER must be legacy|v2, got {CHUNKER_MODE}")
QUEUE_TIMEOUT = float(os.environ.get("VIZIPVOICE_QUEUE_TIMEOUT", "180.0"))
API_KEY = os.environ.get("VIZIPVOICE_API_KEY", "").strip()
PCM_CHUNK_SAMPLES = 4800  # 100 ms @ 48 kHz

ACRONYM_MAP = {
    r"\bVN-Index\b": "Vi En In Đếch",
    r"\bVN Index\b": "Vi En In Đếch",
    r"\bVNINDEX\b": "Vi En In Đếch",
    r"\bVN30\b": "Vi En Ba Mươi",
    r"\bFED\b": "Phét",
    r"\bFed\b": "Phét",
    r"\bGDP\b": "Gi Đi Pi",
    r"\bCPI\b": "Xi Pi Ai",
    r"\bFDI\b": "Ép Đi Ai",
    r"\bODA\b": "Ô Đê A",
    r"\bUSD\b": "U Ét Đê",
    r"\bETF\b": "I Ti Ép",
    r"\bP/E\b": "Pi trên I",
    r"\bROE\b": "Rờ Ô E",
    r"\bROA\b": "Rờ Ô A",
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def _has_speakable_text(s: str) -> bool:
    return bool(s and re.search(r"[^\W_]", s, flags=re.UNICODE))


_DECIMAL_TENS_PATTERN = re.compile(
    r"\bphẩy\s+(hai|ba|bốn|năm|sáu|bảy|tám|chín)\s+(năm|một|bốn)\b",
    flags=re.IGNORECASE,
)
_DECIMAL_UNIT_MAP = {"năm": "lăm", "một": "mốt", "bốn": "tư"}


def _fix_vietnamese_decimals(text: str) -> str:
    text = re.sub(r"\bphẩy\s+một\s+năm\b", "phẩy mười lăm", text, flags=re.IGNORECASE)
    return _DECIMAL_TENS_PATTERN.sub(
        lambda m: f"phẩy {m.group(1)} mươi {_DECIMAL_UNIT_MAP[m.group(2).lower()]}",
        text,
    )


def preprocess_youtube_vietnamese(text: str) -> str:
    """Normalize Vietnamese text and expand finance/macro acronyms for clean TTS reading."""
    out = nfc(text).replace("...", "…").replace("—", ", ").replace("–", ", ")
    out = lexicon.apply(out)
    for pattern, replacement in ACRONYM_MAP.items():
        out = re.sub(pattern, replacement, out)
    normed = normalize_vietnamese_text(out, enabled=True)
    return _fix_vietnamese_decimals(normed)


@dataclass
class PromptVariant:
    style: str
    prompt_features: torch.Tensor
    prompt_rms: float
    prompt_duration: float
    prompt_tokens_str: List[str]
    prompt_tokens: List[List[int]]
    source_stamp: Optional[tuple] = None


def _count_words(s: str) -> int:
    return len(re.findall(r"\w+", s, flags=re.UNICODE))


def parse_expressive_script(
    text: str,
    default_style: Optional[str] = "auto",
    preset: Optional[str] = "story",
    intensity: float = prosody.DEFAULT_INTENSITY,
) -> List[ProsodyClause]:
    """Parse inline emotion/pause tags BEFORE soe-vinorm and assign clause-level Vietnamese prosody."""
    return prosody.parse_expressive_script(
        text=text,
        default_style=default_style,
        preset=preset,
        intensity=intensity,
        normalizer=preprocess_youtube_vietnamese,
        sentence_splitter=split_text_into_sentences,
        chunker_fn=chunker.chunk_sentences if CHUNKER_MODE == "v2" else None,
        chunker_mode=CHUNKER_MODE,
    )


@dataclass
class VoiceEntry:
    name: str
    wav_path: Path
    prompt_text: str
    kind: Literal["preset", "custom"] = "preset"
    gender: Optional[str] = None
    region: Optional[str] = None
    style: Optional[str] = None
    median_f0_hz: Optional[float] = None
    transcript_source: Optional[str] = None
    voice_gen: Optional[str] = None
    featured: bool = False
    recommended_speed: float = 1.0
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    # Cached prompt tensors on GPU
    base_prompt_wav: Optional[torch.Tensor] = None
    prompt_features: Optional[torch.Tensor] = None
    prompt_rms: float = 0.1
    prompt_duration: float = 0.0
    prompt_tokens_str: Optional[List[str]] = None
    prompt_tokens: Optional[List[List[int]]] = None
    style_prompts: Dict[str, PromptVariant] = field(default_factory=dict)
    _deleted: bool = field(default=False, repr=False)


def _reject_bool(v: Any) -> Any:
    if isinstance(v, bool):
        raise ValueError("boolean value is not allowed for numeric parameter")
    return v


_NoBoolFloat = Annotated[float, BeforeValidator(_reject_bool)]
_NoBoolInt = Annotated[int, BeforeValidator(_reject_bool)]
MAX_SEED = 2**32 - 1


def _wrap_seed(seed: int) -> int:
    return int(seed) & MAX_SEED


class MusicSpec(BaseModel):
    id: str
    volume_db: _NoBoolFloat = Field(default=-20.0, ge=-120.0, le=24.0, allow_inf_nan=False)
    duck_db: _NoBoolFloat = Field(default=-12.0, ge=-120.0, le=0.0, allow_inf_nan=False)
    fade_s: _NoBoolFloat = Field(default=2.0, ge=0.0, le=30.0, allow_inf_nan=False)


class SpeechRequest(BaseModel):
    model: str = Field(default=MODEL_ID)
    input: str = Field(..., min_length=1, max_length=25000)
    voice: str = Field(default="Đinh-Quyết")
    response_format: Literal["pcm", "wav", "mp3", "opus", "flac"] = Field(default="pcm")
    sample_rate: int = Field(default=DEFAULT_OUTPUT_SR)
    speed: Optional[_NoBoolFloat] = Field(default=None, ge=0.5, le=2.0)
    style: Optional[str] = Field(default="auto")
    preset: Optional[Literal["story", "youtube", "podcast", "news", "manual"]] = Field(default=None)
    emotion: Optional[str] = Field(default=None)
    intensity: _NoBoolFloat = Field(default=0.7, ge=0.0, le=1.0)
    seed: Optional[_NoBoolInt] = Field(default=None, ge=0, le=MAX_SEED)
    expressive_takes: _NoBoolInt = Field(default=1, ge=1, le=4)
    quality_check: Optional[bool] = Field(default=None)
    cast: Optional[Dict[str, str]] = Field(default=None)
    normalize: bool = Field(default=False)
    trim_silence: bool = Field(default=False)
    music: Optional[MusicSpec] = Field(default=None)
    cache: bool = Field(default=True)

    @field_validator("emotion")
    @classmethod
    def _validate_emotion(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = nfc(str(v))
        if not cleaned:
            return None
        if cleaned.lower() == "auto":
            return "auto"
        norm = prosody.normalize_emotion_name(cleaned)
        if norm is None:
            raise ValueError(f"emotion không hợp lệ: {v!r} (chọn một trong {EMOTIONS})")
        return norm


class JobRequest(SpeechRequest):
    response_format: Literal["pcm", "wav", "mp3", "opus", "flac"] = Field(default="wav")
    webhook_url: Optional[str] = Field(default=None)
    subtitles: bool = Field(default=True)


class SegmentRerenderRequest(BaseModel):
    emotion: Optional[str] = Field(default=None)
    intensity: Optional[_NoBoolFloat] = Field(default=None, ge=0.0, le=1.0)
    speed: Optional[_NoBoolFloat] = Field(default=None, ge=0.5, le=2.0)
    seed: Optional[_NoBoolInt] = Field(default=None, ge=0, le=MAX_SEED)
    preset: Optional[Literal["story", "youtube", "podcast", "news", "manual"]] = Field(default=None)
    text: Optional[str] = Field(default=None, max_length=25000)
    expressive_takes: Optional[_NoBoolInt] = Field(default=None, ge=1, le=4)

    @field_validator("emotion")
    @classmethod
    def _validate_emotion(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = nfc(str(v))
        if not cleaned:
            return None
        norm = prosody.normalize_emotion_name(cleaned)
        if norm is None:
            raise ValueError(f"emotion không hợp lệ: {v!r} (chọn một trong {EMOTIONS})")
        return norm


class RolesBody(BaseModel):
    input: str


class RatingBody(BaseModel):
    history_id: Optional[str] = None
    job_id: Optional[str] = None
    segment_index: Optional[int] = None
    rating: Literal[1, -1]
    note: Optional[str] = None


class TimedSpeechRequest(SpeechRequest):
    subtitle_format: Optional[str] = Field(default="both")  # srt | vtt | both | none


class LexiconBody(BaseModel):
    entries: Dict[str, str] = Field(default_factory=dict)


def _apply_clause_post_eq(
    wav: torch.Tensor,
    sr: int,
    eq_profile: prosody.EQProfile,
) -> torch.Tensor:
    """Tone-preserving spectral shaping via LTI biquads (strictly zero pitch-shift)."""
    if eq_profile.is_flat or wav.numel() < 16:
        return wav
    orig_device = wav.device
    orig_dtype = wav.dtype
    w = wav.detach().to(device="cpu", dtype=torch.float32)
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if abs(eq_profile.warm_db) >= 0.05:
        w = torchaudio.functional.bass_biquad(
            w, sr, gain=float(eq_profile.warm_db), central_freq=200.0, Q=0.707
        )
    if abs(eq_profile.presence_db) >= 0.05:
        w = torchaudio.functional.equalizer_biquad(
            w, sr, center_freq=3000.0, gain=float(eq_profile.presence_db), Q=0.9
        )
    if abs(eq_profile.air_cut_db) >= 0.05:
        w = torchaudio.functional.treble_biquad(
            w, sr, gain=-abs(float(eq_profile.air_cut_db)), central_freq=4800.0, Q=0.707
        )
    if not torch.isfinite(w).all():
        return wav
    return w.to(device=orig_device, dtype=orig_dtype)


def _append_span_crossfade(
    combined: torch.Tensor,
    seg: torch.Tensor,
    fade_samples: int,
    prev_had_silence: bool,
) -> Tuple[torch.Tensor, int]:
    """Smoothly join consecutive spans using equal-power (speech->speech) or raised-cosine (after silence)."""
    if combined.shape[0] != seg.shape[0]:
        if combined.shape[0] == 1:
            combined = combined.expand(seg.shape[0], -1)
        elif seg.shape[0] == 1:
            seg = seg.expand(combined.shape[0], -1)
        else:
            combined = combined[:1]
            seg = seg[:1]

    fade_len = min(int(fade_samples), combined.shape[1] // 2, seg.shape[1] // 4)
    if fade_len <= 0:
        return torch.cat([combined, seg], dim=1), 0

    u = torch.linspace(0.0, 1.0, fade_len, dtype=combined.dtype, device=combined.device)
    if prev_had_silence:
        w_in = 0.5 * (1.0 - torch.cos(torch.pi * u))
        w_out = 1.0 - w_in
    else:
        w_out = torch.cos(0.5 * torch.pi * u)
        w_in = torch.sin(0.5 * torch.pi * u)

    overlap = combined[:, -fade_len:] * w_out + seg[:, :fade_len] * w_in
    return torch.cat([combined[:, :-fade_len], overlap, seg[:, fade_len:]], dim=1), fade_len


@dataclass
class _SynthSpan:
    text: str
    style: str
    intensity: float
    speed_mult: float
    gain_db: float
    guidance_scale: float
    eq_profile: prosody.EQProfile
    paragraph_idx: int
    pause_before_ms: int
    pause_after_ms: int


_EMOTION_IO_LOCK = threading.RLock()


def _is_transient_ntfs_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)


def _replace_with_retry(src: Path, dst: Path, attempts: int = 10) -> None:
    for attempt in range(attempts):
        try:
            src.replace(dst)
            return
        except OSError as exc:
            if attempt < attempts - 1 and _is_transient_ntfs_error(exc):
                time.sleep(0.005 * (attempt + 1))
                continue
            raise


def _unlink_with_retry(path: Path, missing_ok: bool = True, attempts: int = 10) -> None:
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=missing_ok)
            return
        except OSError as exc:
            if attempt < attempts - 1 and _is_transient_ntfs_error(exc):
                time.sleep(0.005 * (attempt + 1))
                continue
            raise


def _lexical_path_under_resolved_parent(p: Union[str, os.PathLike]) -> Path:
    raw = Path(os.path.abspath(str(p)))
    try:
        parent_resolved = raw.parent.resolve()
    except OSError:
        parent_resolved = raw.parent
    return Path(os.path.normpath(str(parent_resolved / raw.name)))


def _has_unsafe_path_component(val: str) -> bool:
    if not val or val in (".", ".."):
        return True
    if any(c in val for c in ("/", "\\")) or ".." in val:
        return True
    if any(ord(c) < 32 or ord(c) == 127 for c in val):
        return True
    return False


def _is_protected_voice_entry(entry: Any, fallback_name: str = "") -> bool:
    if getattr(entry, "kind", None) != "custom":
        return True
    entry_name = getattr(entry, "name", "") or fallback_name or ""
    if LIBRARY_DIR is not None and entry_name and (LIBRARY_DIR / entry_name).is_dir():
        return True
    wav_attr = getattr(entry, "wav_path", None)
    if LIBRARY_DIR is not None and wav_attr is not None:
        wav = _lexical_path_under_resolved_parent(wav_attr)
        if LIBRARY_DIR.resolve() in wav.parents:
            return True
    return False


def _assert_mutable_custom_voice(entry: Any) -> None:
    if getattr(entry, "kind", None) != "custom":
        raise PermissionError("không xóa được giọng studio có sẵn")
    entry_name = getattr(entry, "name", "") or ""
    if LIBRARY_DIR is not None and entry_name and (LIBRARY_DIR / entry_name).is_dir():
        raise PermissionError("giọng thuộc gói thư viện (chỉ đọc), không xóa được")
    wav_attr = getattr(entry, "wav_path", None)
    if wav_attr is not None:
        wav = _lexical_path_under_resolved_parent(wav_attr)
        if CUSTOM_VOICES_DIR.resolve() not in wav.parents:
            raise PermissionError("giọng thuộc gói thư viện (chỉ đọc), không xóa được")


def _cleanup_cross_case_voice_files(old_name: str, new_name: str) -> None:
    """Remove old-case base files and normalize emotion clip filenames before replacing with new_name."""
    old_name_nfc = nfc(old_name)
    new_name_nfc = nfc(new_name)
    if not old_name_nfc or not new_name_nfc or old_name == new_name:
        return
    for ext in (".wav", ".txt", ".json"):
        _unlink_with_retry(CUSTOM_VOICES_DIR / f"{old_name}{ext}", missing_ok=True)
        if old_name_nfc != old_name:
            _unlink_with_retry(CUSTOM_VOICES_DIR / f"{old_name_nfc}{ext}", missing_ok=True)
    if not CUSTOM_VOICES_DIR.is_dir():
        return
    old_name_cf = old_name_nfc.casefold()
    old_prefix_cf = f"{old_name_nfc}__".casefold()
    new_prefix = f"{new_name_nfc}__"
    for p in list(CUSTOM_VOICES_DIR.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".wav", ".txt", ".json"):
            continue
        p_nfc = unicodedata.normalize("NFC", p.name)
        p_stem_nfc = unicodedata.normalize("NFC", p.stem)
        if p_stem_nfc.casefold() == old_name_cf and p.name != f"{new_name_nfc}{p.suffix}":
            _unlink_with_retry(p, missing_ok=True)
            continue
        if not p_nfc.casefold().startswith(old_prefix_cf) or "__" not in p_nfc:
            continue
        if p.name.startswith(new_prefix):
            continue
        _, suffix_rest = p_nfc.split("__", 1)
        dst = CUSTOM_VOICES_DIR / f"{new_prefix}{suffix_rest}"
        tmp_ren = CUSTOM_VOICES_DIR / f".{new_prefix}{suffix_rest}.{uuid.uuid4().hex[:8]}.ren"
        _replace_with_retry(p, tmp_ren)
        _replace_with_retry(tmp_ren, dst)


def _find_existing_voice_collision(voices_map: Optional[Dict[str, Any]], name: str) -> Optional[str]:
    voices_dict = voices_map or {}
    name_nfc = nfc(name)
    cf = name_nfc.casefold()
    with _EMOTION_IO_LOCK:
        if name_nfc in voices_dict:
            return name_nfc
        if name in voices_dict:
            return name
        for existing in list(voices_dict):
            if isinstance(existing, str) and nfc(existing).casefold() == cf:
                return existing
        if CUSTOM_VOICES_DIR.is_dir():
            for wav_path in CUSTOM_VOICES_DIR.glob("*.wav"):
                stem = nfc(wav_path.stem)
                if stem and "__" not in stem and stem.casefold() == cf:
                    return stem
    return None


def _lookup_voice_ci(voices_map: Optional[Dict[str, Any]], target_name: str) -> Any:
    voices_dict = voices_map or {}
    if not target_name:
        return None
    t_nfc = nfc(target_name)
    t_cf = t_nfc.casefold()
    with _EMOTION_IO_LOCK:
        if target_name in voices_dict:
            return voices_dict[target_name]
        if t_nfc in voices_dict:
            return voices_dict[t_nfc]
        for k, v in list(voices_dict.items()):
            if isinstance(k, str) and nfc(k).casefold() == t_cf:
                return v
    return None


def _find_alias_collision(
    voices_map: Optional[Dict[str, Any]],
    alias_map: Optional[Dict[str, str]],
    name: str,
) -> Optional[Tuple[str, str, Any]]:
    name_cf = nfc(name).casefold()
    voices_dict = voices_map or {}
    with _EMOTION_IO_LOCK:
        for k, target_name in list((alias_map or {}).items()):
            if isinstance(k, str) and nfc(k).casefold() == name_cf:
                t_str = nfc(target_name) if isinstance(target_name, str) else ""
                return (k, t_str, _lookup_voice_ci(voices_dict, t_str))
        for entry in list(voices_dict.values()):
            for alias in (getattr(entry, "aliases", None) or ()):
                if isinstance(alias, str) and nfc(alias).casefold() == name_cf:
                    return (alias, nfc(getattr(entry, "name", "") or ""), entry)
    return None


def _protected_alias_keys(voices_map: Optional[Dict[str, Any]]) -> set:
    keys = set()
    with _EMOTION_IO_LOCK:
        for entry in list((voices_map or {}).values()):
            if _is_protected_voice_entry(entry):
                e_name = getattr(entry, "name", "") or ""
                if e_name:
                    keys.add(nfc(e_name).casefold())
                for alias in (getattr(entry, "aliases", None) or ()):
                    if isinstance(alias, str) and alias.strip():
                        keys.add(nfc(alias).casefold())
    return keys


def _validate_enrollment_target(
    voices_map: Optional[Dict[str, Any]],
    alias_map: Optional[Dict[str, str]],
    name: str,
    force: bool = False,
    strict_custom_dir: bool = True,
) -> Optional[str]:
    name_nfc = nfc(name)
    name_cf = name_nfc.casefold()
    alias_hit = _find_alias_collision(voices_map, alias_map, name_nfc)
    if alias_hit is not None:
        _, target_name, target_entry = alias_hit
        target_cf = nfc(target_name).casefold() if target_name else ""
        if target_cf != name_cf:
            if target_entry is None or _is_protected_voice_entry(target_entry, target_name):
                raise PermissionError("không thể tạo hoặc ghi đè bí danh của giọng studio/thư viện có sẵn")
            raise FileExistsError(
                f"voice {name_nfc!r} collides with alias of existing voice {target_name!r}"
            )

    existing = _find_existing_voice_collision(voices_map, name_nfc)
    if existing is not None:
        if not force:
            raise FileExistsError(f"voice {existing!r} already exists")
        prev_entry = (voices_map or {}).get(existing)
        if prev_entry is not None:
            if strict_custom_dir:
                _assert_mutable_custom_voice(prev_entry)
            elif _is_protected_voice_entry(prev_entry, existing):
                msg = (
                    "không xóa được giọng studio có sẵn"
                    if getattr(prev_entry, "kind", None) != "custom"
                    else "giọng thuộc gói thư viện (chỉ đọc), không xóa được"
                )
                raise PermissionError(msg)
        elif LIBRARY_DIR is not None and (LIBRARY_DIR / existing).is_dir():
            raise PermissionError("giọng thuộc gói thư viện (chỉ đọc), không xóa được")
        return existing

    if alias_hit is not None:
        _, target_name, target_entry = alias_hit
        if target_entry is not None:
            if not force:
                raise FileExistsError(f"voice {target_name!r} already exists")
            if strict_custom_dir:
                _assert_mutable_custom_voice(target_entry)
            elif _is_protected_voice_entry(target_entry, target_name):
                msg = (
                    "không xóa được giọng studio có sẵn"
                    if getattr(target_entry, "kind", None) != "custom"
                    else "giọng thuộc gói thư viện (chỉ đọc), không xóa được"
                )
                raise PermissionError(msg)
            return getattr(target_entry, "name", None) or target_name
        if LIBRARY_DIR is not None and target_name and (LIBRARY_DIR / target_name).is_dir():
            if not force:
                raise FileExistsError(f"voice {target_name!r} already exists")
            raise PermissionError("giọng thuộc gói thư viện (chỉ đọc), không xóa được")
    return None


def _validate_new_voice_name(raw_name: str) -> str:
    name = nfc(raw_name)
    if not name or not name.strip("."):
        raise ValueError("voice name must not be empty or dot-only")
    if (
        any(c in name for c in '/\\:*?"<>|[]')
        or ".." in name
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):
        raise ValueError("voice name must not contain path, control, or tag bracket characters")
    if "__" in name:
        raise ValueError("voice name must not contain '__'")
    return name


class ViZipVoiceEngine:
    def __init__(self, max_streams: int = MAX_STREAMS, queue_timeout: float = QUEUE_TIMEOUT) -> None:
        self.max_streams = max(1, int(max_streams))
        self.queue_timeout = queue_timeout
        self._gate = threading.BoundedSemaphore(self.max_streams)
        self._gpu_lock = threading.RLock()
        self._counter_lock = threading.Lock()
        self.active = 0
        self.waiting = 0

        self.voices: Dict[str, VoiceEntry] = {}
        self.alias_map: Dict[str, str] = {}
        self.default_voice = "Đinh-Quyết"

        t0 = time.perf_counter()
        self.tts = ViZipVoiceTTS(
            model_dir=MODEL_DIR,
            checkpoint_name="checkpoint-1860000.pt",
            device=DEVICE,
            use_fp16=USE_FP16,
            num_threads=4,
        )
        self._load_studio_voices()
        self._load_persisted_voices()
        # Pre-warm default voice prompt features + 1 short forward pass
        default_entry = self.resolve_voice(self.default_voice)
        self._ensure_cached_prompt(default_entry)
        _ = self.synthesize_tensor("Xin chào, giọng đọc tiếng Việt đã sẵn sàng.", default_entry, speed=1.0)
        log.info(
            "ViZipVoiceEngine ready in %.2fs | total voices=%d | aliases=%d | device=%s",
            time.perf_counter() - t0,
            len(self.voices),
            len(self.alias_map),
            self.tts.device,
        )

    def _load_studio_voices(self) -> None:
        meta_raw = {}
        if META_JSON_PATH.is_file():
            meta_raw = json.loads(META_JSON_PATH.read_text(encoding="utf-8"))
        self.default_voice = nfc(meta_raw.get("default_voice", "Đinh-Quyết"))
        voices_meta = meta_raw.get("voices", {})
        aliases_meta = meta_raw.get("aliases", {})

        # Map reverse aliases per canonical voice
        rev_aliases: Dict[str, List[str]] = {}
        for alias_name, target_name in aliases_meta.items():
            a_norm = nfc(alias_name)
            t_norm = nfc(target_name)
            self.alias_map[a_norm.casefold()] = t_norm
            rev_aliases.setdefault(t_norm, []).append(a_norm)

        for txt_path in sorted(STUDIO_AUDIO_DIR.glob("*.txt")):
            name = nfc(txt_path.stem)
            wav_path = txt_path.with_suffix(".wav")
            if not wav_path.is_file():
                wav_path = txt_path.with_suffix(".mp3")
            if not wav_path.is_file():
                continue
            prompt_text = nfc(txt_path.read_text(encoding="utf-8"))
            vmeta = voices_meta.get(name, {})
            entry = VoiceEntry(
                name=name,
                wav_path=wav_path,
                prompt_text=prompt_text,
                kind="preset",
                gender=vmeta.get("gender"),
                region=vmeta.get("region"),
                featured=bool(vmeta.get("featured", False)),
                recommended_speed=float(vmeta.get("recommended_speed", 1.0)),
                description=vmeta.get("description", f"Studio voice {name}"),
                aliases=rev_aliases.get(name, []),
            )
            self.voices[name] = entry
            self.alias_map[name.casefold()] = name


    def _compute_initial_custom_speed(self, wav_path: Path, prompt_text: str) -> float:
        try:
            info = sf.info(str(wav_path))
            dur_sec = max(float(info.frames) / float(max(info.samplerate, 1)), 0.5)
        except Exception:
            dur_sec = 5.0
        word_cnt = max(len(prompt_text.split()), 1)
        wps = word_cnt / dur_sec
        return round(min(max(3.8 / wps, 0.96), 1.15), 2) if wps < 3.4 else 0.98

    def _load_persisted_voices(self) -> None:
        """Auto-load all 17 VIVOS library voices and custom voices in voices/ on engine startup."""
        # 1. Scan voices/ directory first (24kHz normalized clips enrolled previously)
        if CUSTOM_VOICES_DIR.is_dir():
            for wav_path in sorted(CUSTOM_VOICES_DIR.glob("*.wav")):
                name = nfc(wav_path.stem)
                if (
                    not name
                    or "__" in name
                    or _lookup_voice_ci(self.voices, name) is not None
                    or _find_alias_collision(self.voices, self.alias_map, name) is not None
                ):
                    continue
                prompt_text = self._find_library_ref_text(name)
                if not prompt_text:
                    prompt_text = "Xin chào, đây là mẫu giọng nói tiếng Việt tự nhiên."
                is_vivos = LIBRARY_DIR is not None and (LIBRARY_DIR / name).is_dir()
                desc = f"VIVOS library voice ({name})" if is_vivos else f"Enrolled voice ({name})"
                rec_speed = self._compute_initial_custom_speed(wav_path, prompt_text)
                entry = VoiceEntry(
                    name=name,
                    wav_path=wav_path,
                    prompt_text=prompt_text,
                    kind="custom",
                    description=desc,
                    recommended_speed=rec_speed,
                )
                self._apply_voice_metadata(entry)
                self.voices[name] = entry
                self.alias_map[name.casefold()] = name

        # 2. Scan voice-share-vivos-17 library for any voice not yet in voices/
        if LIBRARY_DIR is not None and LIBRARY_DIR.is_dir():
            for sub in sorted(LIBRARY_DIR.iterdir()):
                if not sub.is_dir():
                    continue
                name = nfc(sub.name)
                if (
                    not name
                    or "__" in name
                    or _lookup_voice_ci(self.voices, name) is not None
                    or _find_alias_collision(self.voices, self.alias_map, name) is not None
                ):
                    continue
                wav_path = sub / "ref.wav"
                if not wav_path.is_file():
                    continue
                prompt_text = self._find_library_ref_text(name)
                if not prompt_text:
                    continue
                rec_speed = self._compute_initial_custom_speed(wav_path, prompt_text)
                entry = VoiceEntry(
                    name=name,
                    wav_path=wav_path,
                    prompt_text=prompt_text,
                    kind="custom",
                    description=f"VIVOS library voice ({name})",
                    recommended_speed=rec_speed,
                )
                self.voices[name] = entry
                self.alias_map[name.casefold()] = name
    @staticmethod
    def _apply_voice_metadata(entry: VoiceEntry) -> None:
        """Fill gender/region/description/style/f0 from sidecar JSON or the voice name."""
        sidecar = voice_meta.read_sidecar(CUSTOM_VOICES_DIR / f"{entry.name}.json")
        parsed = voice_meta.parse_voice_name(entry.name) or {}
        entry.gender = sidecar.get("gender") or parsed.get("gender")
        entry.region = sidecar.get("region") or parsed.get("region")
        entry.style = parsed.get("style")
        entry.voice_gen = str(sidecar["gen"]) if sidecar.get("gen") else None
        if sidecar.get("description"):
            entry.description = str(sidecar["description"])
        mf0 = sidecar.get("median_f0_hz")
        if isinstance(mf0, (int, float)):
            entry.median_f0_hz = float(mf0)

    def delete_voice(self, name: str) -> VoiceEntry:
        """Remove a user-enrolled voice (files in CUSTOM_VOICES_DIR). Presets and pack voices are refused."""
        entry = self.resolve_voice(name)
        gpu_lock = getattr(self, "_gpu_lock", nullcontext())
        with gpu_lock, _EMOTION_IO_LOCK:
            if getattr(entry, "_deleted", False) or entry.name not in self.voices:
                raise KeyError(name)
            _assert_mutable_custom_voice(entry)
            entry._deleted = True
            entry_nfc = nfc(entry.name)
            for ext in (".wav", ".txt", ".json"):
                _unlink_with_retry(CUSTOM_VOICES_DIR / f"{entry.name}{ext}", missing_ok=True)
                if entry_nfc != entry.name:
                    _unlink_with_retry(CUSTOM_VOICES_DIR / f"{entry_nfc}{ext}", missing_ok=True)
            if CUSTOM_VOICES_DIR.is_dir():
                entry_cf = entry_nfc.casefold()
                prefix_cf = f"{entry_nfc}__".casefold()
                for p in list(CUSTOM_VOICES_DIR.iterdir()):
                    if not p.is_file() or p.suffix.lower() not in (".wav", ".txt", ".json"):
                        continue
                    p_nfc = nfc(p.name)
                    p_stem_nfc = nfc(p.stem)
                    if p_nfc.casefold().startswith(prefix_cf) or p_stem_nfc.casefold() == entry_cf:
                        _unlink_with_retry(p, missing_ok=True)
            entry.prompt_features = None
            entry.prompt_tokens = None
            if isinstance(getattr(entry, "style_prompts", None), dict):
                entry.style_prompts.clear()
            self.voices.pop(entry.name, None)
            protected_keys = _protected_alias_keys(self.voices)
            for key in [
                k
                for k, v in self.alias_map.items()
                if (v == entry.name or (isinstance(v, str) and nfc(v) == entry_nfc))
                and nfc(k).casefold() not in protected_keys
            ]:
                self.alias_map.pop(key, None)
        return entry

    def resolve_voice(self, name: str) -> VoiceEntry:
        q = nfc(name)
        q_cf = q.casefold()
        with _EMOTION_IO_LOCK:
            voices_dict = getattr(self, "voices", {}) or {}
            alias_map = getattr(self, "alias_map", {}) or {}
            if q in voices_dict:
                return voices_dict[q]
            mapped = alias_map.get(q_cf)
            if not mapped:
                for k, v in list(alias_map.items()):
                    if isinstance(k, str) and nfc(k).casefold() == q_cf:
                        mapped = v
                        break
            if mapped:
                if mapped in voices_dict:
                    return voices_dict[mapped]
                found = _lookup_voice_ci(voices_dict, mapped)
                if found is not None:
                    return found
            found = _lookup_voice_ci(voices_dict, q)
            if found is not None:
                return found
        raise KeyError(name)

    def _list_voice_emotions(self, entry: VoiceEntry) -> List[str]:
        found = set()
        dirs: List[Path] = [CUSTOM_VOICES_DIR]
        if getattr(entry, "wav_path", None):
            wav_parent = Path(entry.wav_path).parent
            if wav_parent not in dirs:
                dirs.append(wav_parent)
        with _EMOTION_IO_LOCK:
            for d in dirs:
                if not d.is_dir():
                    continue
                for emo in EMOTIONS:
                    if (d / f"{entry.name}__{emo}.wav").is_file():
                        found.add(emo)
        return sorted(found)

    def list_voices(self) -> List[dict]:
        out = []
        # Featured presets first, then other presets, then custom enrolled voices
        with _EMOTION_IO_LOCK:
            sorted_entries = sorted(
                list(self.voices.values()),
                key=lambda e: (0 if e.kind == "preset" and e.featured else (1 if e.kind == "preset" else 2), e.name),
            )
            for e in sorted_entries:
                item = {
                    "id": e.name,
                    "name": e.name,
                    "description": e.description,
                    "gender": e.gender,
                    "region": e.region,
                    "featured": e.featured,
                    "aliases": e.aliases,
                    "kind": e.kind,
                    "recommended_speed": e.recommended_speed,
                    "emotions": self._list_voice_emotions(e),
                }
                if e.style:
                    item["style"] = e.style
                if e.median_f0_hz is not None:
                    item["median_f0_hz"] = e.median_f0_hz
                out.append(item)
        return out

    def _find_library_ref_text(self, name: str, include_custom: bool = True) -> str:
        """Auto-discover ref.txt from voice-share-vivos-17 or voices/ if caller didn't pass prompt_text.

        ``include_custom=False`` on re-enrollment: voices/<name>.txt is the transcript of the clip
        being replaced and must not be paired with the new audio.
        """
        candidates = [CUSTOM_VOICES_DIR / f"{name}.txt"] if include_custom else []
        if LIBRARY_DIR is not None:
            candidates.append(LIBRARY_DIR / name / "ref.txt")
        for c in candidates:
            if c.is_file():
                txt = nfc(c.read_text(encoding="utf-8"))
                if txt:
                    return txt
        return ""

    def enroll_voice(
        self,
        name: str,
        wav_bytes: bytes,
        prompt_text: str = "",
        description: str = "",
        force: bool = False,
        gender: Optional[str] = None,
        region: Optional[str] = None,
        auto_transcribe: bool = True,
    ) -> VoiceEntry:
        name = _validate_new_voice_name(name)
        with _EMOTION_IO_LOCK:
            _validate_enrollment_target(
                getattr(self, "voices", None),
                getattr(self, "alias_map", None),
                name,
                force=force,
            )

        CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        # Decode and save as 24kHz mono wav for fast loading. decode_audio also
        # enforces the 10-minute upload duration ceiling before any clipping.
        data, sr = audio_formats.decode_audio(wav_bytes)
        tensor = torch.from_numpy(data).unsqueeze(0)
        if sr != NATIVE_SR:
            tensor = torchaudio.functional.resample(tensor, sr, NATIVE_SR)

        # Transcript resolution order: user text -> library ref.txt -> ASR
        resolved_text = ""
        transcript_source = ""
        if prompt_text and prompt_text.strip():
            resolved_text = nfc(prompt_text)
            transcript_source = "user"
        else:
            lib_text = self._find_library_ref_text(name, include_custom=not force)
            if lib_text:
                resolved_text = lib_text
                transcript_source = "library"

        if not resolved_text:
            if not auto_transcribe or not qc_asr.is_available():
                raise ValueError(
                    "no transcript available: pass prompt_text (or ref_text), "
                    "or enable ASR auto-transcription"
                )
            # Long clip: crop the cleanest 5-10 s speech window first so both
            # the saved prompt and the ASR transcript describe the same segment.
            if tensor.shape[-1] > 10 * NATIVE_SR:
                s0, s1 = select_prompt_segment(
                    tensor.squeeze(0).numpy(), NATIVE_SR
                )
                if s1 > s0:
                    tensor = tensor[:, s0:s1]
            try:
                texts = qc_asr.transcribe(
                    [tensor.squeeze(0).numpy()], NATIVE_SR
                )
            except Exception as exc:
                raise ValueError(
                    f"ASR auto-transcription failed ({exc}); pass prompt_text"
                ) from exc
            resolved_text = nfc(texts[0]) if texts and texts[0].strip() else ""
            if not resolved_text:
                raise ValueError(
                    "ASR produced an empty transcript; pass prompt_text"
                )
            transcript_source = "asr"

        # Trim to 12s max so prompt stays fast
        max_samples = NATIVE_SR * 12
        if tensor.shape[-1] > max_samples:
            tensor = tensor[:, :max_samples]

        saved_wav = CUSTOM_VOICES_DIR / f"{name}.wav"
        saved_txt = CUSTOM_VOICES_DIR / f"{name}.txt"
        saved_json = CUSTOM_VOICES_DIR / f"{name}.json"

        dur_sec = max(float(tensor.shape[-1]) / float(NATIVE_SR), 0.5)
        gender_norm = voice_meta.normalize_gender(gender) or ((gender or "").strip() or None)
        region_norm = voice_meta.normalize_region(region) or ((region or "").strip() or None)
        try:
            median_f0 = voice_meta.estimate_median_f0(tensor, NATIVE_SR)
        except Exception:
            median_f0 = None
        generation = uuid.uuid4().hex
        sidecar_payload = {
            "gen": generation,
            "gender": gender_norm,
            "region": region_norm,
            "description": description,
            "transcript_source": transcript_source,
            "duration_s": round(dur_sec, 3),
            "median_f0_hz": round(median_f0, 1) if median_f0 else None,
            "created_at": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
        }
        word_cnt = max(len(resolved_text.split()), 1)
        wps = word_cnt / dur_sec
        rec_speed = round(min(max(3.8 / wps, 0.96), 1.32), 2) if wps < 3.4 else 0.98

        entry = VoiceEntry(
            name=name,
            wav_path=saved_wav,
            prompt_text=resolved_text,
            kind="custom",
            description=description or f"Enrolled voice ({name})",
            recommended_speed=rec_speed,
            gender=gender_norm,
            region=region_norm,
            style=(voice_meta.parse_voice_name(name) or {}).get("style"),
            median_f0_hz=median_f0,
            transcript_source=transcript_source,
            voice_gen=generation,
        )

        tmp_wav = saved_wav.with_name(f".{saved_wav.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_txt = saved_txt.with_name(f".{saved_txt.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_json = saved_json.with_name(f".{saved_json.name}.{uuid.uuid4().hex[:8]}.tmp")
        mono_out = np.ascontiguousarray(tensor.squeeze(0).cpu().numpy(), dtype=np.float32)
        gpu_lock = getattr(self, "_gpu_lock", nullcontext())
        try:
            sf.write(str(tmp_wav), mono_out, NATIVE_SR, format="WAV", subtype="PCM_16")
            tmp_txt.write_text(resolved_text, encoding="utf-8")
            tmp_json.write_text(
                json.dumps(sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with gpu_lock:
                with _EMOTION_IO_LOCK:
                    voices_map = getattr(self, "voices", None)
                    alias_map = getattr(self, "alias_map", None)
                    existing_locked = _validate_enrollment_target(
                        voices_map, alias_map, name, force=force
                    )
                    if existing_locked is not None and existing_locked != name:
                        if isinstance(voices_map, dict):
                            popped = voices_map.pop(existing_locked, None)
                            if popped is not None:
                                popped._deleted = True
                                popped.prompt_features = None
                                popped.prompt_tokens = None
                                if isinstance(getattr(popped, "style_prompts", None), dict):
                                    popped.style_prompts.clear()
                        if isinstance(alias_map, dict):
                            protected_keys = _protected_alias_keys(voices_map)
                            for k in [
                                k
                                for k, v in alias_map.items()
                                if (v == existing_locked or nfc(k).casefold() == nfc(existing_locked).casefold())
                                and nfc(k).casefold() not in protected_keys
                            ]:
                                alias_map.pop(k, None)
                        _cleanup_cross_case_voice_files(existing_locked, name)
                    _replace_with_retry(tmp_wav, saved_wav)
                    _replace_with_retry(tmp_txt, saved_txt)
                    _replace_with_retry(tmp_json, saved_json)
                    self.voices[name] = entry
                    if hasattr(self, "alias_map"):
                        self.alias_map[name.casefold()] = name
                self._ensure_cached_prompt(entry)
        finally:
            for tmp_p in (tmp_wav, tmp_txt, tmp_json):
                try:
                    _unlink_with_retry(tmp_p, missing_ok=True)
                except OSError:
                    pass
        return entry

    @torch.inference_mode()
    def _ensure_cached_prompt(self, entry: VoiceEntry) -> None:
        if getattr(entry, "_deleted", False):
            raise KeyError(entry.name)
        if entry.prompt_features is not None and entry.prompt_tokens is not None:
            return
        with self._gpu_lock:
            if getattr(entry, "_deleted", False):
                raise KeyError(entry.name)
            if entry.prompt_features is not None and entry.prompt_tokens is not None:
                return
            with _EMOTION_IO_LOCK:
                if getattr(entry, "_deleted", False) or not Path(entry.wav_path).is_file():
                    raise KeyError(entry.name)
                try:
                    pwav = load_prompt_wav(str(entry.wav_path), sampling_rate=NATIVE_SR)
                except (FileNotFoundError, OSError, RuntimeError) as exc:
                    if getattr(entry, "_deleted", False) or not Path(entry.wav_path).is_file():
                        raise KeyError(entry.name) from exc
                    raise
            pwav = remove_silence(pwav, NATIVE_SR, only_edge=False, trail_sil=200)
            pwav, prms = rms_norm(pwav, target_rms=0.1)
            pdur = float(pwav.shape[-1]) / float(NATIVE_SR)
            pfeat = self.tts.feature_extractor.extract(pwav, sampling_rate=NATIVE_SR).to(self.tts.device)
            pfeat = pfeat.unsqueeze(0) * 0.1  # feat_scale=0.1

            raw_ptext = nfc(entry.prompt_text or "")
            norm_raw = (
                normalize_vietnamese_text(raw_ptext, enabled=True).strip()
                if _has_speakable_text(raw_ptext)
                else ""
            )
            norm_ptext = add_punctuation(norm_raw) if norm_raw else "."
            ptok_str = self.tts.tokenizer.texts_to_tokens([norm_ptext])[0]
            ptok_ids = self.tts.tokenizer.tokens_to_token_ids([ptok_str])
            if not ptok_ids or not ptok_ids[0]:
                ptok_str = self.tts.tokenizer.texts_to_tokens(["."])[0]
                ptok_ids = self.tts.tokenizer.tokens_to_token_ids([ptok_str])

            entry.base_prompt_wav = pwav.float().cpu()
            entry.prompt_features = pfeat
            entry.prompt_rms = float(prms)
            entry.prompt_duration = pdur
            entry.prompt_tokens_str = ptok_str
            entry.prompt_tokens = ptok_ids
            with _EMOTION_IO_LOCK:
                base_stamp = self._style_source_stamp(entry, "ke")
                has_custom_ke = self._has_custom_emotion_wav(entry, "ke")
            base_variant = PromptVariant(
                style="ke",
                prompt_features=pfeat,
                prompt_rms=float(prms),
                prompt_duration=pdur,
                prompt_tokens_str=ptok_str,
                prompt_tokens=ptok_ids,
                source_stamp=base_stamp,
            )
            if not has_custom_ke:
                entry.style_prompts["ke"] = base_variant
            if entry.kind == "custom":
                prompt_tps = len(ptok_str) / max(pdur, 0.5)
                if prompt_tps < 14.5:
                    entry.recommended_speed = round(min(max(14.5 / max(prompt_tps, 1.0), 0.96), 1.15), 2)

    @staticmethod
    def _file_source_stamp(path: Optional[Path]) -> tuple:
        if path is None:
            return ("none",)
        with _EMOTION_IO_LOCK:
            try:
                st = path.stat()
            except OSError:
                return ("missing", str(path))
            digest = ""
            if st.st_size <= 16 * 1024 * 1024:
                try:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    digest = ""
            return ("file", str(path), st.st_mtime_ns, st.st_size, digest)

    def _find_custom_emotion_files(self, entry: VoiceEntry, emo: str) -> Tuple[Optional[Path], Optional[Path]]:
        dirs: List[Path] = [CUSTOM_VOICES_DIR]
        if getattr(entry, "wav_path", None):
            wp = Path(entry.wav_path).parent
            if wp not in dirs:
                dirs.append(wp)
        with _EMOTION_IO_LOCK:
            for d in dirs:
                w_path = d / f"{entry.name}__{emo}.wav"
                if w_path.is_file():
                    return w_path, d / f"{entry.name}__{emo}.txt"
        return None, None

    def _style_source_stamp(self, entry: VoiceEntry, style_key: str) -> tuple:
        with _EMOTION_IO_LOCK:
            custom_wav, custom_txt = self._find_custom_emotion_files(entry, style_key)
            if custom_wav is not None:
                return (
                    "custom",
                    style_key,
                    self._file_source_stamp(custom_wav),
                    self._file_source_stamp(custom_txt),
                    str(getattr(entry, "prompt_text", "") or ""),
                    getattr(entry, "voice_gen", None),
                )
            if style_key != "ke":
                return self._style_source_stamp(entry, "ke")
            base_wav = Path(entry.wav_path) if getattr(entry, "wav_path", None) else None
            return (
                "base_ke",
                str(base_wav or ""),
                self._file_source_stamp(base_wav),
                str(getattr(entry, "prompt_text", "") or ""),
                getattr(entry, "voice_gen", None),
            )

    def _has_custom_emotion_wav(self, entry: VoiceEntry, emo: str) -> bool:
        w_path, _ = self._find_custom_emotion_files(entry, emo)
        return w_path is not None

    @torch.inference_mode()
    def _ensure_cached_prompt_style(self, entry: VoiceEntry, style: str) -> PromptVariant:
        self._ensure_cached_prompt(entry)

        def _base_ke_variant() -> PromptVariant:
            return PromptVariant(
                style="ke",
                prompt_features=entry.prompt_features,
                prompt_rms=float(entry.prompt_rms),
                prompt_duration=float(entry.prompt_duration),
                prompt_tokens_str=entry.prompt_tokens_str or [],
                prompt_tokens=entry.prompt_tokens,
                source_stamp=self._style_source_stamp(entry, "ke"),
            )

        style_key = style if style in STYLE_SPECS else "ke"
        cur_stamp = self._style_source_stamp(entry, style_key)
        cached = entry.style_prompts.get(style_key)
        if isinstance(cached, PromptVariant) and getattr(cached, "source_stamp", None) == cur_stamp:
            return cached

        with self._gpu_lock:
            cur_stamp = self._style_source_stamp(entry, style_key)
            cached = entry.style_prompts.get(style_key)
            if isinstance(cached, PromptVariant) and getattr(cached, "source_stamp", None) == cur_stamp:
                return cached

            # 1. Check if a custom human emotion reference clip <voice>__<style>.wav exists on disk
            pwav = None
            emo_text = ""
            loaded_custom = False
            with _EMOTION_IO_LOCK:
                custom_emo_wav, custom_emo_txt = self._find_custom_emotion_files(entry, style_key)
                if custom_emo_wav is not None:
                    try:
                        pwav = load_prompt_wav(str(custom_emo_wav), sampling_rate=NATIVE_SR)
                        emo_text = (
                            nfc(custom_emo_txt.read_text(encoding="utf-8"))
                            if custom_emo_txt is not None and custom_emo_txt.is_file()
                            else ""
                        )
                        cur_stamp = self._style_source_stamp(entry, style_key)
                        loaded_custom = True
                    except (FileNotFoundError, OSError):
                        pwav = None
                        emo_text = ""
                        loaded_custom = False
                    except RuntimeError:
                        if not custom_emo_wav.is_file():
                            pwav = None
                            emo_text = ""
                            loaded_custom = False
                        else:
                            raise
            if loaded_custom and pwav is not None:
                pwav = remove_silence(pwav, NATIVE_SR, only_edge=False, trail_sil=200)
                pwav, prms = rms_norm(pwav, target_rms=0.1)
                pdur = float(pwav.shape[-1]) / float(NATIVE_SR)
                pfeat = self.tts.feature_extractor.extract(pwav, sampling_rate=NATIVE_SR).to(self.tts.device)
                pfeat = pfeat.unsqueeze(0) * 0.1

                def _tokenize_prompt_text(raw: str) -> Tuple[List[str], List[List[int]]]:
                    cleaned = nfc(raw or "")
                    if not _has_speakable_text(cleaned):
                        return [], [[]]
                    nr = normalize_vietnamese_text(cleaned, enabled=True).strip()
                    if not _has_speakable_text(nr):
                        nr = cleaned
                    np_txt = add_punctuation(nr) if nr else "."
                    t_str = self.tts.tokenizer.texts_to_tokens([np_txt])[0]
                    t_ids = self.tts.tokenizer.tokens_to_token_ids([t_str])
                    return t_str, t_ids

                ptok_str, ptok_ids = _tokenize_prompt_text(emo_text)
                if not ptok_ids or not ptok_ids[0]:
                    ptok_str, ptok_ids = _tokenize_prompt_text(entry.prompt_text or "")
                if not ptok_ids or not ptok_ids[0]:
                    variant = (
                        self._ensure_cached_prompt_style(entry, "ke")
                        if style_key != "ke"
                        else _base_ke_variant()
                    )
                    entry.style_prompts[style_key] = variant
                    return variant
                variant = PromptVariant(
                    style=style_key,
                    prompt_features=pfeat,
                    prompt_rms=float(prms),
                    prompt_duration=pdur,
                    prompt_tokens_str=ptok_str,
                    prompt_tokens=ptok_ids,
                    source_stamp=cur_stamp,
                )
                entry.style_prompts[style_key] = variant
                return variant

            # 2. Never pitch-shift base_prompt_wav: keep 100% locked speaker vocal tract & timbre
            if style_key == "ke":
                variant = _base_ke_variant()
            else:
                variant = self._ensure_cached_prompt_style(entry, "ke")
            entry.style_prompts[style_key] = variant
            return variant

    @torch.inference_mode()
    def _synthesize_sentence_cached(
        self,
        sentence: str,
        entry: VoiceEntry,
        num_step: int = NUM_STEP,
        guidance_scale: float = 1.0,
        speed: float = 1.0,
        t_shift: float = 0.5,
        target_rms: float = 0.1,
        feat_scale: float = 0.1,
        max_duration: float = 100.0,
        seed: int = 666,
        prompt: Optional[PromptVariant] = None,
    ) -> torch.Tensor:
        """Synthesize a sentence using cached GPU prompt features (skips disk & pydub prompt overhead)."""
        self._ensure_cached_prompt(entry)
        pv = prompt
        if pv is None:
            pv = entry.style_prompts.get("ke")
        if pv is None:
            pv = PromptVariant(
                style="ke",
                prompt_features=entry.prompt_features,
                prompt_rms=float(entry.prompt_rms),
                prompt_duration=float(entry.prompt_duration),
                prompt_tokens_str=entry.prompt_tokens_str or [],
                prompt_tokens=entry.prompt_tokens or [],
            )

        text = sentence.strip()
        tokens_str = self.tts.tokenizer.texts_to_tokens([text])[0]
        if not tokens_str:
            return torch.zeros((1, int(NATIVE_SR * 0.05)))

        prompt_tokens_str = pv.prompt_tokens_str
        prompt_duration = pv.prompt_duration
        token_duration = max(prompt_duration / max(len(prompt_tokens_str) * speed, 1e-4), 0.01)
        max_tokens = max(int((25.0 - prompt_duration) / token_duration), 20)
        chunked_tokens_str = chunk_tokens_punctuation(tokens_str, max_tokens=max_tokens)
        chunked_tokens = self.tts.tokenizer.tokens_to_token_ids(chunked_tokens_str)

        tokens_batches, chunked_index = batchify_tokens(
            chunked_tokens, max_duration, prompt_duration, token_duration
        )

        chunked_features = []
        with torch.autocast(
            device_type="cuda" if DEVICE == "cuda" else "cpu", dtype=torch.float16, enabled=self.tts.use_fp16
        ):
            fix_random_seed(_wrap_seed(seed))
            for batch_tokens in tokens_batches:
                batch_prompt_tokens = pv.prompt_tokens * len(batch_tokens)
                batch_prompt_features = pv.prompt_features.repeat(len(batch_tokens), 1, 1)
                batch_prompt_features_lens = torch.full(
                    (len(batch_tokens),), pv.prompt_features.size(1), device=self.tts.device
                )
                pred_features, pred_features_lens, _, _ = self.tts.model.sample(
                    tokens=batch_tokens,
                    prompt_tokens=batch_prompt_tokens,
                    prompt_features=batch_prompt_features,
                    prompt_features_lens=batch_prompt_features_lens,
                    speed=speed,
                    t_shift=t_shift,
                    duration="predict",
                    num_step=num_step,
                    guidance_scale=guidance_scale,
                )
                pred_features = pred_features.permute(0, 2, 1) / feat_scale
                chunked_features.append((pred_features, pred_features_lens))

        ref_rms = float(entry.prompt_rms) if entry.prompt_rms else float(pv.prompt_rms)
        chunked_wavs = []
        for pred_features, pred_features_lens in chunked_features:
            for i in range(pred_features.size(0)):
                wav = self.tts.vocoder.decode(
                    pred_features[i][None, :, : pred_features_lens[i]]
                ).squeeze(1)
                wav, _ = rms_norm(wav.cpu(), target_rms=target_rms)
                if ref_rms < target_rms:
                    wav = wav * ref_rms / target_rms
                chunked_wavs.append(wav)
        indexed = sorted(zip(chunked_index, chunked_wavs), key=lambda x: x[0])
        ordered_wavs = [w for _, w in indexed]
        final_wav = cross_fade_concat(ordered_wavs, fade_duration=0.08, sample_rate=NATIVE_SR)
        final_wav = trim_edge_silence_float32(final_wav, sampling_rate=NATIVE_SR, keep_silence_ms=60)
        return final_wav

    @staticmethod
    def _quality_check_enabled(quality_check: Optional[bool]) -> bool:
        if quality_check is not None:
            return bool(quality_check)
        return os.environ.get("VIZIPVOICE_QUALITY_CHECK", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    def _qc_take_cer(self, seg: torch.Tensor, span_text: str) -> Optional[float]:
        """CER of a synthesized span vs its (normalised) text via ASR, or None on ASR failure."""
        try:
            hyps = qc_asr.transcribe([seg.squeeze(0).numpy()], NATIVE_SR)
        except Exception as exc:
            logging.warning("QC ASR transcribe failed; skipping QC check: %s", exc)
            return None
        hyp = hyps[0] if hyps else ""
        ref_n = normalize_for_compare(
            span_text, normalizer=lambda t: normalize_vietnamese_text(t, enabled=True)
        )
        hyp_n = normalize_for_compare(
            hyp, normalizer=lambda t: normalize_vietnamese_text(t, enabled=True)
        )
        return qc_cer(ref_n, hyp_n)

    @torch.inference_mode()
    def synthesize_tensor(
        self,
        text: str,
        entry: VoiceEntry,
        speed: Optional[float] = None,
        style: Optional[str] = "auto",
        num_step: int = NUM_STEP,
        crossfade_ms: int = 75,
        silence_ms: int = 190,
        fade_in_ms: int = 20,
        fade_out_ms: int = 80,
        quality_check: Optional[bool] = None,
        segments_out: Optional[List[dict]] = None,
        qc_out: Optional[dict] = None,
        preset: Optional[str] = None,
        emotion: Optional[str] = None,
        intensity: float = prosody.DEFAULT_INTENSITY,
        seed: Optional[int] = None,
        expressive_takes: int = 1,
    ) -> torch.Tensor:
        """Synthesize full text at 24kHz with per-clause prosody, Emotion Bank prompts, and Best-of-N reranking."""
        base_speed = float(speed) if speed is not None else entry.recommended_speed
        effective_style = emotion.strip() if (emotion and emotion.strip()) else style
        clamped_intensity = max(0.0, min(float(intensity), 1.0))
        clauses = parse_expressive_script(
            text,
            default_style=effective_style,
            preset=preset,
            intensity=clamped_intensity,
        )
        if not clauses:
            raise ValueError("input produced no pronounceable clauses")

        crossfade_samples = int(NATIVE_SR * max(crossfade_ms, 0) / 1000)
        fade_in_samples = int(NATIVE_SR * max(fade_in_ms, 0) / 1000)
        fade_out_samples = int(NATIVE_SR * max(fade_out_ms, 0) / 1000)
        call_step = int(num_step)
        base_seed = 666 if seed is None else _wrap_seed(seed)
        takes_n = max(1, min(int(expressive_takes), 4))

        # Group consecutive clauses into spans ONLY when style, intensity/params, and paragraph match
        spans: List[_SynthSpan] = []
        for clause in clauses:
            if (
                spans
                and spans[-1].style == clause.style
                and abs(spans[-1].intensity - clause.intensity) < 1e-6
                and abs(spans[-1].speed_mult - clause.speed_mult) < 1e-6
                and abs(spans[-1].gain_db - clause.gain_db) < 1e-6
                and spans[-1].eq_profile == clause.eq_profile
                and spans[-1].paragraph_idx == clause.paragraph_idx
                and spans[-1].pause_after_ms <= 360
                and clause.pause_before_ms <= 0
                and (_count_words(spans[-1].text) + _count_words(clause.text) <= 60)
                and (len(spans[-1].text) + 1 + len(clause.text) <= 450)
            ):
                spans[-1].text = f"{spans[-1].text} {clause.text}"
                spans[-1].pause_after_ms = clause.pause_after_ms
            else:
                spans.append(
                    _SynthSpan(
                        text=clause.text,
                        style=clause.style,
                        intensity=clause.intensity,
                        speed_mult=clause.speed_mult,
                        gain_db=clause.gain_db,
                        guidance_scale=clause.guidance_scale,
                        eq_profile=clause.eq_profile,
                        paragraph_idx=clause.paragraph_idx,
                        pause_before_ms=clause.pause_before_ms,
                        pause_after_ms=clause.pause_after_ms,
                    )
                )

        qc_enabled = self._quality_check_enabled(quality_check)
        qc_active = False
        qc_max_cer = float(os.environ.get("VIZIPVOICE_QC_MAX_CER", "0.15"))
        qc_max_retries = int(os.environ.get("VIZIPVOICE_QC_MAX_RETRIES", "2"))
        if qc_enabled:
            qc_active = qc_asr.is_available()
            if not qc_active:
                log.warning(
                    "quality_check requested but ASR is unavailable; skipping QC gate"
                )

        combined: Optional[torch.Tensor] = None
        prev_post_sil = 0
        with self._gpu_lock:
            if getattr(entry, "_deleted", False) or (
                entry.kind == "custom" and (entry.name not in self.voices or not Path(entry.wav_path).is_file())
            ):
                raise KeyError(entry.name)
            if entry.kind == "custom":
                live_entry = self.voices.get(entry.name)
                if live_entry is not None and live_entry is not entry:
                    entry = live_entry
            self._ensure_cached_prompt(entry)
            for idx, span in enumerate(spans):
                span_speed = round(float(min(max(base_speed * span.speed_mult, 0.55), 1.85)), 4)
                span_cfg = float(span.guidance_scale)
                pv = self._ensure_cached_prompt_style(entry, span.style)

                if takes_n == 1 and not qc_active:
                    seg = self._synthesize_sentence_cached(
                        sentence=span.text,
                        entry=entry,
                        num_step=call_step,
                        guidance_scale=span_cfg,
                        speed=span_speed,
                        seed=base_seed,
                        prompt=pv,
                    )
                elif takes_n == 1 and qc_active:
                    seg = self._synthesize_sentence_cached(
                        sentence=span.text,
                        entry=entry,
                        num_step=call_step,
                        guidance_scale=span_cfg,
                        speed=span_speed,
                        seed=base_seed,
                        prompt=pv,
                    )
                    best_cer = self._qc_take_cer(seg, span.text)
                    if best_cer is not None:
                        tries = 0
                        next_seed = _wrap_seed(base_seed + 1)
                        while best_cer > qc_max_cer and tries < qc_max_retries:
                            cand = self._synthesize_sentence_cached(
                                sentence=span.text,
                                entry=entry,
                                num_step=call_step,
                                guidance_scale=span_cfg,
                                speed=span_speed,
                                seed=next_seed,
                                prompt=pv,
                            )
                            next_seed = _wrap_seed(next_seed + 1)
                            tries += 1
                            cand_cer = self._qc_take_cer(cand, span.text)
                            if cand_cer is None:
                                break
                            if cand_cer < best_cer:
                                seg, best_cer = cand, cand_cer
                        if qc_out is not None:
                            qc_out["ran"] = True
                            qc_out["max_cer"] = max(
                                float(qc_out.get("max_cer", 0.0)), round(best_cer, 4)
                            )
                            qc_out["retries"] = int(qc_out.get("retries", 0)) + tries
                else:
                    # Opt-in Best-of-N reranking across deterministic seeds
                    span_qc_active = qc_active
                    cands: List[Tuple[torch.Tensor, float, float]] = []
                    for t_idx in range(takes_n):
                        cand = self._synthesize_sentence_cached(
                            sentence=span.text,
                            entry=entry,
                            num_step=call_step,
                            guidance_scale=span_cfg,
                            speed=span_speed,
                            seed=_wrap_seed(base_seed + t_idx),
                            prompt=pv,
                        )
                        p_score = float(
                            prosody.compute_prosody_score(
                                cand.squeeze(0).numpy(), NATIVE_SR, span.style, span.intensity
                            )
                        )
                        if span_qc_active:
                            c_cer = self._qc_take_cer(cand, span.text)
                            if c_cer is None:
                                span_qc_active = False
                                c_cer = 0.0
                        else:
                            c_cer = 0.0
                        cands.append((cand, p_score, c_cer))

                    extra_tries = 0
                    if span_qc_active:
                        intelligible = [c for c in cands if c[2] <= qc_max_cer]
                        if intelligible:
                            seg, _best_p, chosen_cer = max(
                                intelligible, key=lambda x: x[1] - 1.5 * x[2]
                            )
                        else:
                            next_seed = _wrap_seed(base_seed + takes_n)
                            while extra_tries < qc_max_retries:
                                cand = self._synthesize_sentence_cached(
                                    sentence=span.text,
                                    entry=entry,
                                    num_step=call_step,
                                    guidance_scale=span_cfg,
                                    speed=span_speed,
                                    seed=next_seed,
                                    prompt=pv,
                                )
                                next_seed = _wrap_seed(next_seed + 1)
                                extra_tries += 1
                                p_score = float(
                                    prosody.compute_prosody_score(
                                        cand.squeeze(0).numpy(), NATIVE_SR, span.style, span.intensity
                                    )
                                )
                                c_cer = self._qc_take_cer(cand, span.text)
                                if c_cer is None:
                                    span_qc_active = False
                                    break
                                cands.append((cand, p_score, c_cer))
                                if c_cer <= qc_max_cer:
                                    break
                            if span_qc_active:
                                intelligible = [c for c in cands if c[2] <= qc_max_cer]
                                if intelligible:
                                    seg, _best_p, chosen_cer = max(
                                        intelligible, key=lambda x: x[1] - 1.5 * x[2]
                                    )
                                else:
                                    seg, _best_p, chosen_cer = min(
                                        cands, key=lambda x: (x[2], -x[1])
                                    )
                            else:
                                seg, _best_p, _ = max(cands, key=lambda x: x[1])
                        if span_qc_active and qc_out is not None:
                            qc_out["ran"] = True
                            qc_out["max_cer"] = max(
                                float(qc_out.get("max_cer", 0.0)), round(chosen_cer, 4)
                            )
                            qc_out["retries"] = int(qc_out.get("retries", 0)) + extra_tries
                    else:
                        seg, _best_p, _ = max(cands, key=lambda x: x[1])

                # Apply tone-preserving post-EQ (zero pitch-shift) and relative gain before -16 LUFS
                seg = _apply_clause_post_eq(seg, NATIVE_SR, span.eq_profile)
                if abs(span.gain_db) >= 0.05:
                    seg = seg * float(10.0 ** (span.gain_db / 20.0))

                if idx == 0 and span.pause_before_ms > 0:
                    lead_samples = int(NATIVE_SR * span.pause_before_ms / 1000)
                    if lead_samples > 0:
                        combined = torch.zeros(seg.shape[0], lead_samples, dtype=seg.dtype)
                        prev_post_sil = lead_samples

                speech_samples = seg.shape[-1]
                post_sil_samples = 0
                if idx < len(spans) - 1:
                    raw_pause = max(span.pause_after_ms, spans[idx + 1].pause_before_ms)
                    post_ms = raw_pause if raw_pause > 0 else silence_ms
                    post_sil_samples = int(NATIVE_SR * max(post_ms, 0) / 1000)
                    if post_sil_samples > 0:
                        taper = min(240, seg.shape[-1] // 4)
                        if taper > 4:
                            ramp = 0.5 * (
                                1.0
                                + torch.cos(
                                    torch.linspace(0.0, torch.pi, taper, dtype=seg.dtype, device=seg.device)
                                )
                            )
                            seg = seg.clone()
                            seg[:, -taper:] = seg[:, -taper:] * ramp
                        sil = torch.zeros(seg.shape[0], post_sil_samples, dtype=seg.dtype)
                        seg = torch.cat([seg, sil], dim=1)

                if combined is None:
                    seg_start = 0
                    combined = seg
                else:
                    prev_len = combined.shape[1]
                    combined, fade_len = _append_span_crossfade(
                        combined, seg, crossfade_samples, prev_had_silence=prev_post_sil > 0
                    )
                    seg_start = prev_len - fade_len
                prev_post_sil = post_sil_samples

                if segments_out is not None:
                    segments_out.append(
                        {
                            "start": round(seg_start / NATIVE_SR, 3),
                            "end": round((seg_start + speech_samples) / NATIVE_SR, 3),
                            "text": span.text,
                        }
                    )
        if combined is None:
            return torch.zeros((1, int(NATIVE_SR * 0.1)))
        combined = apply_fade(combined, fade_in_samples=fade_in_samples, fade_out_samples=fade_out_samples)
        return combined.cpu()

    def acquire(self) -> None:
        with self._counter_lock:
            if self.waiting >= self.max_streams * 16:
                raise HTTPException(429, "server busy: queue full", headers={"Retry-After": "2"})
            self.waiting += 1
        ok = self._gate.acquire(timeout=self.queue_timeout)
        with self._counter_lock:
            self.waiting -= 1
            if not ok:
                raise HTTPException(429, "server busy: timed out waiting for GPU slot", headers={"Retry-After": "2"})
            self.active += 1

    def release(self) -> None:
        with self._counter_lock:
            self.active -= 1
        self._gate.release()


engine: Optional[ViZipVoiceEngine] = None
app = FastAPI(title="ViZipVoice OpenAI-Compatible Speech API", version="1.0.0")


def _sanitize_validation_detail(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return repr(val)
    if isinstance(val, dict):
        return {k: _sanitize_validation_detail(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_validation_detail(v) for v in val]
    if isinstance(val, BaseException):
        return str(val)
    return val


@app.exception_handler(RequestValidationError)
async def _request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    sanitized = _sanitize_validation_detail(exc.errors())
    encoded = jsonable_encoder(
        sanitized,
        custom_encoder={float: lambda v: v if math.isfinite(v) else repr(v)},
    )
    return JSONResponse(status_code=422, content={"detail": _sanitize_validation_detail(encoded)})


@app.on_event("startup")
def _startup() -> None:
    global engine
    engine = ViZipVoiceEngine()
    get_jobs()


def _token_ok(header: str) -> bool:
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    return hmac.compare_digest(token.encode("utf-8"), API_KEY.encode("utf-8"))


def _check_auth(request: Request) -> None:
    if not API_KEY:
        return
    if not _token_ok(request.headers.get("authorization", "")):
        raise HTTPException(401, "invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"})


_OPEN_EXACT = {("GET", "/health"), ("HEAD", "/health"), ("GET", "/"), ("HEAD", "/")}
_OPEN_PREFIX = ("/static/",)


def is_open_route(method: str, path: str) -> bool:
    """Routes reachable without a Bearer token: /health and the static UI shell (/ and /static/*)."""
    if (method.upper(), path) in _OPEN_EXACT:
        return True
    return method.upper() in ("GET", "HEAD") and path.startswith(_OPEN_PREFIX)


class BearerAuthMiddleware:
    """Pure ASGI gate (safe for streaming/SSE): every route needs the key when one is configured."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        scope_type = scope["type"]
        if scope_type == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope_type != "http":
            # No non-http application routes exist. Never let an unknown/websocket
            # scope bypass authentication merely because it is not HTTP.
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            raise RuntimeError(f"unsupported ASGI scope type {scope_type!r}")
        if not API_KEY or is_open_route(scope["method"], scope["path"]):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if _token_ok(headers.get("authorization", "")):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"detail": "invalid or missing bearer token"}).encode("utf-8")
        await send({
            "type": "http.response.start", "status": 401,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                        (b"www-authenticate", b"Bearer")],
        })
        await send({"type": "http.response.body", "body": body})


app.add_middleware(BearerAuthMiddleware)


class _McpGateway:
    """ASGI endpoint for /mcp. The Streamable HTTP session manager is created per app startup
    (its run() may only be entered once per instance) and mounted here."""

    def __init__(self):
        self.handler = None
        self._cm = None

    async def start(self) -> None:
        import mcp_server
        from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
        from mcp.server.transport_security import TransportSecuritySettings

        mcp_server.configure_http_mode(f"http://127.0.0.1:{os.environ.get('PORT', '8001')}", API_KEY)
        mcp_server.mcp.streamable_http_app(
            streamable_http_path="/mcp",
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )
        manager = mcp_server.mcp.session_manager
        self._cm = manager.run()
        await self._cm.__aenter__()
        self.handler = StreamableHTTPASGIApp(manager)

    async def stop(self) -> None:
        self.handler = None
        if self._cm is not None:
            cm, self._cm = self._cm, None
            await cm.__aexit__(None, None, None)

    async def __call__(self, scope, receive, send):
        if self.handler is None:
            resp = JSONResponse({"detail": "MCP chưa sẵn sàng"}, status_code=503)
            await resp(scope, receive, send)
            return
        await self.handler(scope, receive, send)


mcp_gateway = _McpGateway()
app.router.routes.append(Route("/mcp", endpoint=mcp_gateway, methods=["GET", "POST", "DELETE"]))
app.router.routes.append(Route("/mcp/", endpoint=mcp_gateway, methods=["GET", "POST", "DELETE"]))


@app.on_event("startup")
async def _mcp_startup() -> None:
    await mcp_gateway.start()


@app.on_event("shutdown")
async def _mcp_shutdown() -> None:
    await mcp_gateway.stop()


@app.get("/health")
def health():
    if engine is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    with _EMOTION_IO_LOCK:
        voice_count = len(engine.voices)
    return {
        "status": "ok",
        "backend": f"vizipvoice-{DEVICE}-{'fp16' if USE_FP16 else 'fp32'}",
        "max_streams": engine.max_streams,
        "active": engine.active,
        "waiting": engine.waiting,
        "sample_rate": DEFAULT_OUTPUT_SR,
        "voices": voice_count,
        "chunker": CHUNKER_MODE,
    }


@app.get("/v1/models")
def list_models(request: Request):
    _check_auth(request)
    return {
        "object": "list",
        "data": [
            {"id": MODEL_ID, "object": "model", "owned_by": "contextboxai"},
        ],
    }


@app.get("/v1/voices")
def list_voices(
    request: Request,
    gender: str = "",
    region: str = "",
    kind: str = "",
    q: str = "",
):
    _check_auth(request)
    assert engine is not None
    data = engine.list_voices()
    data = voice_meta.filter_voices(
        data,
        gender=gender or None,
        region=region or None,
        kind=kind or None,
        q=q or None,
    )
    return {"object": "list", "data": data}


def _read_fileobj_capped(fileobj, limit_bytes: int, error: str) -> bytes:
    """Read a binary file object incrementally, rejecting as soon as limit is exceeded."""
    chunks: List[bytes] = []
    total = 0
    while True:
        remaining = limit_bytes + 1 - total
        chunk = fileobj.read(min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > limit_bytes:
            raise HTTPException(413, error)
    return b"".join(chunks)


async def _read_upload_capped(upload, limit_bytes: int, error: str) -> bytes:
    """Async variant for Starlette UploadFile objects."""
    chunks: List[bytes] = []
    total = 0
    while True:
        remaining = limit_bytes + 1 - total
        chunk = await upload.read(min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > limit_bytes:
            raise HTTPException(413, error)
    return b"".join(chunks)


@app.post("/v1/voices", status_code=201)
def create_voice(
    request: Request,
    file: UploadFile = File(..., description="Reference clip (wav/mp3/flac, 3-10s)"),
    name: str = Form(..., min_length=1, max_length=80),
    denoise: bool = Form(True),
    description: str = Form(""),
    ref_text: str = Form(""),
    prompt_text: str = Form(""),
    gender: str = Form(""),
    region: str = Form(""),
    auto_transcribe: bool = Form(True),
    force: bool = Form(False),
    consent: bool = Form(False),
):
    _check_auth(request)
    assert engine is not None
    if not consent:
        raise HTTPException(
            400,
            "Cần consent=true: chỉ clone giọng khi người đó đồng ý và không dùng để mạo danh.",
        )
    try:
        name_clean = _validate_new_voice_name(name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        with _EMOTION_IO_LOCK:
            _validate_enrollment_target(
                getattr(engine, "voices", None),
                getattr(engine, "alias_map", None),
                name_clean,
                force=force,
                strict_custom_dir=False,
            )
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc

    raw = _read_fileobj_capped(file.file, 25 * 1024 * 1024, "reference audio exceeds 25 MB limit")
    if not raw:
        raise HTTPException(400, "empty audio file")

    resolved_prompt = (ref_text or prompt_text).strip()
    engine.acquire()
    try:
        entry = engine.enroll_voice(
            name=name_clean,
            wav_bytes=raw,
            prompt_text=resolved_prompt,
            description=description,
            force=force,
            gender=gender,
            region=region,
            auto_transcribe=auto_transcribe,
        )
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f" could not process reference audio: {exc}") from exc
    finally:
        engine.release()

    duration_s = 0.0
    try:
        info = sf.info(str(entry.wav_path))
        duration_s = round(float(info.frames) / float(info.samplerate), 3)
    except Exception:
        pass
    return {
        "id": entry.name,
        "name": entry.name,
        "description": entry.description,
        "status": "created",
        "prompt_text": entry.prompt_text,
        "transcript_source": entry.transcript_source,
        "gender": entry.gender,
        "region": entry.region,
        "duration_s": duration_s,
    }


def _tensor_to_int16_pcm(wav_1d: torch.Tensor, orig_sr: int, target_sr: int) -> np.ndarray:
    _, pcm_i16, _ = finalize_waveform_for_export(wav_1d, orig_sr=orig_sr, target_sr=target_sr)
    return pcm_i16


MULTI_VOICE_JOIN_MS = 250


def _qc_headers(qc: dict) -> Dict[str, str]:
    if not qc.get("ran"):
        return {}
    return {
        "X-QC-Max-CER": f"{float(qc.get('max_cer', 0.0)):.4f}",
        "X-QC-Retries": str(int(qc.get("retries", 0))),
    }


# ---------------------------------------------------------------------------
# Studio state (history, jobs, music) — lazily bound to the current TQD home
# ---------------------------------------------------------------------------
_STORE: Optional[tqd_store.Store] = None
_JOBS: Optional[tqd_jobs.JobManager] = None
_STATE_LOCK = threading.Lock()


def get_store() -> tqd_store.Store:
    global _STORE
    with _STATE_LOCK:
        if _STORE is None or _STORE.db_path != paths.db_path():
            _STORE = tqd_store.Store(paths.db_path())
        return _STORE


def get_jobs() -> tqd_jobs.JobManager:
    global _JOBS
    store = get_store()
    with _STATE_LOCK:
        if _JOBS is None or _JOBS.store is not store:
            if _JOBS is not None:
                _JOBS.stop()
            _JOBS = tqd_jobs.JobManager(
                store,
                paths.home() / "jobs",
                render=_job_render,
                assemble=_job_assemble,
                webhook_secret=tqd_config.ensure_webhook_secret,
                jobs_max=lambda: tqd_config.load().jobs_max,
            )
        return _JOBS


def _history_dir() -> Path:
    d = paths.home() / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _music_dir() -> Path:
    d = paths.home() / "music"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lexicon_hash() -> str:
    entries = lexicon.get()
    blob = json.dumps(entries, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _voice_content_fingerprint(entry: VoiceEntry) -> str:
    """Fingerprint the enrollment generation currently backing a voice.

    Enrollment/re-enrollment writes a fresh UUID in the voice JSON sidecar. Prefer that
    generation over file metadata: unlike mtime+size it changes even when replacement
    audio has exactly the same length and the filesystem timestamp granularity cooperates
    poorly. Legacy voices without a generation keep the old mtime+size fingerprint.
    """
    h = hashlib.sha256()
    wav_value = getattr(entry, "wav_path", None)
    generation = getattr(entry, "voice_gen", None)
    with _EMOTION_IO_LOCK:
        if not generation:
            sidecars: List[Path] = []
            if wav_value:
                wav = Path(wav_value)
                sidecars.append(wav.with_suffix(".json"))
            sidecars.append(CUSTOM_VOICES_DIR / f"{getattr(entry, 'name', '')}.json")
            seen_sidecars = set()
            for sidecar_path in sidecars:
                key = str(sidecar_path).lower()
                if key in seen_sidecars:
                    continue
                seen_sidecars.add(key)
                sidecar = voice_meta.read_sidecar(sidecar_path)
                if sidecar.get("gen"):
                    generation = str(sidecar["gen"])
                    break
        if generation:
            h.update(b"enrollment-gen\0")
            h.update(str(generation).encode("ascii", "ignore"))
            h.update(b"\0")
            h.update(str(getattr(entry, "prompt_text", "") or "").encode("utf-8"))
        else:
            candidates: List[Path] = []
            if wav_value:
                wav = Path(wav_value)
                candidates.extend([
                    wav,
                    wav.with_suffix(".txt"),
                    wav.parent / "ref.txt",
                    CUSTOM_VOICES_DIR / f"{getattr(entry, 'name', '')}.txt",
                ])
            seen = set()
            for path in candidates:
                key = str(path).lower()
                if key in seen:
                    continue
                seen.add(key)
                try:
                    st = path.stat()
                    h.update(f"{path}\0{st.st_mtime_ns}\0{st.st_size}\n".encode("utf-8", "surrogateescape"))
                except OSError:
                    h.update(f"{path}\0missing\n".encode("utf-8", "surrogateescape"))
            h.update(str(getattr(entry, "prompt_text", "") or "").encode("utf-8"))

        # Unconditionally hash all Emotion Bank clips (<voice>__<emo>.wav/.txt)
        entry_name = getattr(entry, "name", "")
        if entry_name:
            emo_dirs: List[Path] = [CUSTOM_VOICES_DIR]
            if wav_value:
                wp = Path(wav_value).parent
                if str(wp).lower() != str(CUSTOM_VOICES_DIR).lower():
                    emo_dirs.append(wp)
            seen_dirs = set()
            for d in emo_dirs:
                d_key = str(d).lower()
                if d_key in seen_dirs:
                    continue
                seen_dirs.add(d_key)
                for emo in sorted(EMOTIONS):
                    for ext in (".wav", ".txt"):
                        ep = d / f"{entry_name}__{emo}{ext}"
                        try:
                            st = ep.stat()
                            h.update(
                                f"emo\0{ep}\0{emo}\0{ext}\0{st.st_mtime_ns}\0{st.st_size}\0".encode(
                                    "utf-8", "surrogateescape"
                                )
                            )
                            if st.st_size <= 16 * 1024 * 1024:
                                h.update(hashlib.sha256(ep.read_bytes()).digest())
                        except OSError:
                            h.update(
                                f"emo\0{ep}\0{emo}\0{ext}\0missing\n".encode(
                                    "utf-8", "surrogateescape"
                                )
                            )
    return h.hexdigest()


def _request_voice_fingerprints(req: SpeechRequest) -> List[List[str]]:
    """Return deterministic [requested voice, enrollment fingerprint] pairs."""
    try:
        text = _prepare_text(req.input, req.cast)
    except HTTPException:
        text = req.input
    try:
        runs = script_voices.split_voice_runs(text, req.voice)
    except Exception:
        runs = []
    names: List[str] = []
    for voice_name, _run_text in runs or [(req.voice, text)]:
        if voice_name not in names:
            names.append(voice_name)
    out: List[List[str]] = []
    for voice_name in names:
        entry = None
        if engine is not None:
            try:
                entry = engine.resolve_voice(voice_name)
            except KeyError:
                entry = None
        fp = _voice_content_fingerprint(entry) if entry is not None else hashlib.sha256(
            f"missing:{voice_name}".encode("utf-8")
        ).hexdigest()
        out.append([voice_name, fp])
    return out


def _cache_key(req: SpeechRequest, kind: str) -> str:
    payload = {
        "kind": kind,
        "input": req.input,
        "voice": req.voice,
        "voice_fingerprints": _request_voice_fingerprints(req),
        "speed": req.speed,
        "style": req.style,
        "preset": req.preset,
        "emotion": req.emotion,
        "intensity": round(float(req.intensity), 4),
        "seed": req.seed,
        "expressive_takes": req.expressive_takes,
        "model": req.model,
        "response_format": req.response_format,
        "sample_rate": req.sample_rate,
        "normalize": req.normalize,
        "trim_silence": req.trim_silence,
        "music": req.music.model_dump() if req.music else None,
        "cast": dict(sorted(script_roles.normalize_cast(req.cast).items())) if req.cast else None,
        "lexicon": _lexicon_hash(),
        "quality_check": req.quality_check,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _prepare_text(text: str, cast: Optional[Dict[str, str]]) -> str:
    text = nfc(text)
    if not text:
        raise HTTPException(400, "input must not be empty")
    if cast:
        norm_cast = script_roles.normalize_cast(cast)
        try:
            return script_roles.apply_cast(text, norm_cast)
        except KeyError as exc:
            missing = exc.args[0]
            raise HTTPException(
                400,
                f"vai chưa gán giọng: {', '.join(missing)}. "
                f"Các vai trong văn bản: {', '.join(script_roles.parse_roles(text))}",
            ) from exc
    return text


def _build_role_run_plan(
    req_input: str,
    default_voice: str,
    cast: Optional[Dict[str, str]],
    text: Optional[str] = None,
) -> List[Tuple[bool, List[Tuple[str, str]]]]:
    """Build ``[(reset_on_entry, [(voice, run_text), ...]), ...]`` preserving role boundaries.

    - When ``text is not None`` (single-segment ``_job_render``), returns ``[(False, runs)]``.
    - When ``text is None`` and ``not cast``, resets ``open_stack`` at every explicit
      ``[voice=...]`` boundary while keeping pauses/paragraphs inside a run intact.
    - When ``text is None`` and ``cast`` is provided, partitions ``req_input`` by role turns
      via ``script_roles._role_of`` so distinct roles mapped to the same voice still reset
      ``open_stack`` (even across empty role headers or pause-only turns), without mutating
      text or injecting synthetic tags.
    """
    if text is not None:
        return [(False, script_voices.split_voice_runs(text, default_voice))]

    _prepare_text(req_input, cast)
    return tqd_jobs.build_role_run_plan(
        req_input, default_voice, script_voices.split_voice_runs, cast=cast
    )


def _synthesize_runs(
    req: SpeechRequest,
    text: Optional[str] = None,
) -> Tuple[torch.Tensor, List[dict], dict, List[Tuple[int, int]]]:
    """Split the input on [voice=...] tags and [pause:N] markers, resolve all voices up front,
    synthesize each run with its own voice and join runs with 250 ms of silence (explicit
    pauses are exact silences).

    Returns (wav_24k tensor, timed segments, qc stats dict, explicit pause ranges in samples).
    """
    run_plan = _build_role_run_plan(req.input, req.voice, req.cast, text=text)

    resolved_plan: List[Tuple[bool, List[Tuple[VoiceEntry, List[Tuple[str, str]]]]]] = []
    has_any_run = False
    for reset_on_entry, block_runs in run_plan:
        resolved_block: List[Tuple[VoiceEntry, List[Tuple[str, str]]]] = []
        for run_voice, run_text in block_runs:
            has_any_run = True
            try:
                entry = engine.resolve_voice(run_voice)
            except KeyError:
                raise HTTPException(
                    400,
                    f"unknown voice {run_voice!r}; see GET /v1/voices",
                )
            try:
                parts = pauses.split_pauses(run_text)
            except pauses.PauseError as exc:
                raise HTTPException(400, str(exc)) from exc
            resolved_block.append((entry, parts))
        resolved_plan.append((reset_on_entry, resolved_block))
    if not has_any_run:
        raise HTTPException(400, "input produced no speakable text")

    join_samples = int(NATIVE_SR * MULTI_VOICE_JOIN_MS / 1000)
    segments: List[dict] = []
    pause_ranges: List[Tuple[int, int]] = []
    qc: dict = {"ran": False, "max_cer": 0.0, "retries": 0}
    pieces: List[torch.Tensor] = []
    offset_samples = 0
    prev_speech = False
    has_speech = False
    effective_style = req.emotion.strip() if (req.emotion and req.emotion.strip()) else req.style
    sig_params = inspect.signature(engine.synthesize_tensor).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

    open_stack: List[Tuple[str, str, float]] = []
    prev_voice: Optional[str] = None
    for reset_on_entry, resolved_block in resolved_plan:
        if reset_on_entry:
            open_stack = []
        if not resolved_block:
            continue
        for run_entry, parts in resolved_block:
            if run_entry.name != prev_voice:
                open_stack = []
                prev_voice = run_entry.name
            for kind, value in parts:
                if kind == "pause":
                    n = int(round(float(value) * NATIVE_SR))
                    pieces.append(torch.zeros(1, n))
                    pause_ranges.append((offset_samples, offset_samples + n))
                    offset_samples += n
                    prev_speech = False
                    continue
                if not prosody.has_speakable_text(value):
                    open_stack = prosody.extract_open_emotion_stack(
                        value, open_stack, default_intensity=float(req.intensity)
                    )
                    continue
                effective_value = prosody.prepend_emotion_stack(value, open_stack)
                open_stack = prosody.extract_open_emotion_stack(
                    value, open_stack, default_intensity=float(req.intensity)
                )
                part_segments: List[dict] = []
                synth_kwargs = dict(
                    text=effective_value,
                    entry=run_entry,
                    speed=req.speed,
                    style=effective_style,
                    quality_check=req.quality_check,
                    segments_out=part_segments,
                    qc_out=qc,
                )
                for k, v in (
                    ("preset", req.preset),
                    ("emotion", req.emotion),
                    ("intensity", req.intensity),
                    ("seed", req.seed),
                    ("expressive_takes", req.expressive_takes),
                ):
                    if accepts_var_kw or k in sig_params:
                        synth_kwargs[k] = v
                try:
                    wav = engine.synthesize_tensor(**synth_kwargs)
                except KeyError as exc:
                    missing_name = str(exc.args[0]) if exc.args else run_entry.name
                    raise HTTPException(
                        status_code=404,
                        detail=f"Voice '{missing_name}' not found",
                    ) from exc
                except ValueError as exc:
                    if "no pronounceable clauses" in str(exc).lower():
                        continue
                    raise HTTPException(400, str(exc)) from exc
                if prev_speech:
                    pieces.append(torch.zeros(1, join_samples))
                    offset_samples += join_samples
                for s in part_segments:
                    segments.append(
                        {
                            "start": round(s["start"] + offset_samples / NATIVE_SR, 3),
                            "end": round(s["end"] + offset_samples / NATIVE_SR, 3),
                            "text": s["text"],
                            "voice": run_entry.name,
                        }
                    )
                pieces.append(wav)
                offset_samples += wav.shape[-1]
                prev_speech = True
                has_speech = True

    if not pieces or not has_speech:
        raise HTTPException(400, "input produced no speakable text")
    combined = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
    return combined, segments, qc, pause_ranges


def _load_music(music_id: str) -> np.ndarray:
    row = get_store().get_music(music_id)
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(400, f"unknown music id {music_id!r}; see GET /v1/music")
    wav, sr = sf.read(row["path"], dtype="float32", always_2d=True)
    mono = torch.from_numpy(wav.mean(axis=1)).unsqueeze(0)
    if sr != NATIVE_SR:
        mono = torchaudio.functional.resample(mono, sr, NATIVE_SR)
    return mono.squeeze(0).numpy()


def _finalize_audio(
    req: SpeechRequest,
    wav: np.ndarray,
    segments: List[dict],
    pause_ranges: List[Tuple[int, int]],
) -> Tuple[np.ndarray, List[dict]]:
    """Post-processing at 24 kHz: trim_silence -> music -> normalize (segments are remapped)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if req.trim_silence:
        x, cuts = mixing.trim_silences(x, NATIVE_SR, protected=pause_ranges)
        if cuts:
            segments = [
                {**s, "start": mixing.remap_time(s["start"], cuts, NATIVE_SR),
                 "end": mixing.remap_time(s["end"], cuts, NATIVE_SR)}
                for s in segments
            ]
    if req.music:
        music = _load_music(req.music.id)
        x = mixing.mix_music(
            x, music, NATIVE_SR,
            volume_db=req.music.volume_db, duck_db=req.music.duck_db, fade_s=req.music.fade_s,
        )
    if req.normalize:
        x = mixing.normalize_loudness(x, NATIVE_SR)
    return x, segments


def _store_output(
    req: SpeechRequest,
    kind: str,
    wav24: np.ndarray,
    segments: List[dict],
    cache_key: str,
) -> dict:
    pcm_i16 = _tensor_to_int16_pcm(torch.from_numpy(np.asarray(wav24, dtype=np.float32)), NATIVE_SR, req.sample_rate)
    raw = pcm_i16.tobytes()
    if req.response_format == "pcm":
        data, media_type = raw, f"audio/pcm;rate={req.sample_rate};encoding=signed-int;bits=16"
    else:
        try:
            data, media_type = audio_formats.encode_pcm16(raw, req.sample_rate, req.response_format)
        except RuntimeError as exc:
            raise HTTPException(500, str(exc)) from exc
    duration = len(pcm_i16) / float(req.sample_rate) if len(pcm_i16) else 0.0
    srt = subtitles.segments_to_srt(segments)
    vtt = subtitles.segments_to_vtt(segments)
    store = get_store()
    hid = tqd_store.new_id()
    path = _history_dir() / f"{hid}.{req.response_format}"
    path.write_bytes(data)
    store.add_history(
        id=hid, kind=kind, cache_key=cache_key, text=req.input, voice=req.voice, model=req.model,
        response_format=req.response_format, sample_rate=req.sample_rate, duration_s=round(duration, 3),
        audio_path=str(path), media_type=media_type, segments_json=json.dumps(segments, ensure_ascii=False),
        srt=srt, vtt=vtt, params_json=json.dumps({
            "speed": req.speed,
            "style": req.style,
            "preset": req.preset,
            "emotion": req.emotion,
            "intensity": req.intensity,
            "seed": req.seed,
            "expressive_takes": req.expressive_takes,
        }, ensure_ascii=False),
    )
    store.prune_history(tqd_config.load().history_max)
    return {"history_id": hid, "data": data, "media_type": media_type, "duration_s": round(duration, 3),
            "segments": segments, "srt": srt, "vtt": vtt}


def _row_to_output(row: dict) -> dict:
    return {
        "history_id": row["id"],
        "data": Path(row["audio_path"]).read_bytes(),
        "media_type": row["media_type"],
        "duration_s": row["duration_s"],
        "segments": json.loads(row["segments_json"] or "[]"),
        "srt": row["srt"],
        "vtt": row["vtt"],
    }


def _audio_response(out: dict, req: SpeechRequest, headers: Dict[str, str]):
    if req.response_format != "pcm":
        return Response(content=out["data"], media_type=out["media_type"], headers=headers)
    raw = out["data"]
    chunk_bytes = PCM_CHUNK_SAMPLES * 2

    def _pcm_iter() -> Iterator[bytes]:
        for offset in range(0, len(raw), chunk_bytes):
            yield raw[offset : offset + chunk_bytes]

    return StreamingResponse(_pcm_iter(), media_type=out["media_type"], headers=headers)


def _produce(req: SpeechRequest, kind: str) -> Tuple[dict, Dict[str, str]]:
    """Cache lookup -> synth -> post-process -> encode -> history. Returns (output, headers)."""
    if req.sample_rate not in SUPPORTED_RATES:
        raise HTTPException(400, f"sample_rate must be one of {SUPPORTED_RATES}")
    store = get_store()
    key = _cache_key(req, kind) if req.cache else ""
    headers = {"X-Sample-Rate": str(req.sample_rate)}
    if req.cache:
        row = store.find_cached(key)
        if row:
            try:
                out = _row_to_output(row)
            except FileNotFoundError:
                # The row can win the existence check and then lose a deletion race
                # before its bytes are read. Treat that exactly like a cache miss.
                pass
            else:
                headers.update({"X-TQD-Cache": "hit", "X-TQD-History-Id": row["id"]})
                return out, headers

    assert engine is not None
    engine.acquire()
    t0 = time.perf_counter()
    try:
        wav_24k, segments, qc, pause_ranges = _synthesize_runs(req)
    finally:
        engine.release()
    x, segments = _finalize_audio(req, wav_24k.squeeze(0).numpy(), segments, pause_ranges)
    out = _store_output(req, kind, x, segments, key)
    log.info(
        "speech done: voice=%s fmt=%s sr=%d synth=%.2fs audio=%.2fs",
        req.voice, req.response_format, req.sample_rate, time.perf_counter() - t0, out["duration_s"],
    )
    headers.update(_qc_headers(qc))
    headers.update({"X-TQD-Cache": "miss", "X-TQD-History-Id": out["history_id"]})
    return out, headers


# ---- job seams -------------------------------------------------------------
def _strip_emotion_tags_keep_pauses(text: str) -> str:
    parts = prosody._CANDIDATE_TAG_SPLIT_RE.split(text or "")
    out: List[str] = []
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("[") and tok.endswith("]"):
            classified = prosody._classify_tag(tok)
            if classified is not None and classified[0] in (
                "emo_open",
                "emo_short",
                "emo_close",
                "unknown_control",
            ):
                out.append(" ")
                continue
        out.append(tok)
    joined = "".join(out)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in joined.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _job_render(request: dict, seg: dict):
    req_data = {
        **request,
        "input": seg["text"],
        "voice": seg["voice"],
        "cast": None,
        "normalize": False,
        "trim_silence": False,
        "music": None,
    }
    if seg.get("emotion_override") is not None:
        req_data["emotion"] = seg["emotion_override"]
        req_data["style"] = seg["emotion_override"]
    if seg.get("intensity_override") is not None:
        req_data["intensity"] = seg["intensity_override"]
    for k in ("speed", "seed", "preset", "expressive_takes"):
        if seg.get(k) is not None:
            req_data[k] = seg[k]
    req = SpeechRequest(**req_data)
    assert engine is not None
    engine.acquire()
    try:
        wav, segments, _qc, pause_ranges = _synthesize_runs(req, text=seg["text"])
    finally:
        engine.release()
    return wav.squeeze(0).numpy(), segments, pause_ranges


def _job_assemble(request: dict, wav: np.ndarray, segments: List[dict], pauses_: List[Tuple[int, int]], subs: bool) -> str:
    req = SpeechRequest(**request)
    x, segments = _finalize_audio(req, wav, segments, pauses_)
    key = _cache_key(req, "job") if req.cache else ""
    return _store_output(req, "job", x, segments, key)["history_id"]


@app.post("/v1/audio/speech")
def create_speech(req: SpeechRequest, request: Request):
    _check_auth(request)
    out, headers = _produce(req, "speech")
    return _audio_response(out, req, headers)


@app.post("/v1/audio/speech/timed")
def create_speech_timed(req: TimedSpeechRequest, request: Request):
    _check_auth(request)
    out, headers = _produce(req, "timed")
    body = {
        "audio_base64": base64.b64encode(out["data"]).decode("ascii"),
        "response_format": req.response_format,
        "media_type": out["media_type"],
        "sample_rate": req.sample_rate,
        "duration_s": out["duration_s"],
        "segments": out["segments"],
    }
    sub_fmt = (req.subtitle_format or "both").strip().lower()
    if sub_fmt in ("srt", "both"):
        body["srt"] = out["srt"]
    if sub_fmt in ("vtt", "both"):
        body["vtt"] = out["vtt"]
    return JSONResponse(body, headers=headers)


@app.post("/v1/script/roles")
def script_roles_endpoint(body: RolesBody, request: Request):
    _check_auth(request)
    return {"roles": script_roles.parse_roles(body.input)}


# ---- jobs ------------------------------------------------------------------
@app.post("/v1/jobs", status_code=202)
def create_job(req: JobRequest, request: Request):
    _check_auth(request)
    assert engine is not None
    if req.sample_rate not in SUPPORTED_RATES:
        raise HTTPException(400, f"sample_rate must be one of {SUPPORTED_RATES}")
    if req.webhook_url and not re.match(r"^https?://", req.webhook_url):
        raise HTTPException(400, "webhook_url phải bắt đầu bằng http:// hoặc https://")
    text = _prepare_text(req.input, req.cast)
    runs = script_voices.split_voice_runs(text, req.voice)
    if not runs or not prosody.has_speakable_text(text):
        raise HTTPException(400, "input produced no speakable text")
    for run_voice, run_text in runs:
        try:
            engine.resolve_voice(run_voice)
        except KeyError:
            raise HTTPException(400, f"unknown voice {run_voice!r}; see GET /v1/voices")
        try:
            pauses.split_pauses(run_text)
        except pauses.PauseError as exc:
            raise HTTPException(400, str(exc)) from exc
    if req.music and not get_store().get_music(req.music.id):
        raise HTTPException(400, f"unknown music id {req.music.id!r}; see GET /v1/music")
    effective_style = req.emotion.strip() if (req.emotion and req.emotion.strip()) else req.style
    role_plan = _build_role_run_plan(req.input, req.voice, req.cast)
    try:
        plan = tqd_jobs.plan_segments(
            text,
            req.voice,
            script_voices.split_voice_runs,
            preset=req.preset,
            default_emotion=effective_style,
            default_intensity=req.intensity,
            cast=req.cast,
            raw_input=req.input,
            role_run_plan=role_plan,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not plan:
        raise HTTPException(400, "input produced no speakable text")
    request_dict = req.model_dump(exclude={"webhook_url", "subtitles"})
    request_dict.update({"input": text, "cast": None})
    jobs = get_jobs()
    jid = jobs.submit(request_dict, plan, req.webhook_url, req.subtitles)
    return {"id": jid, "status": "queued"}


def _job_or_404(jid: str) -> dict:
    row = get_store().get_job(jid)
    if not row:
        raise HTTPException(404, "job not found")
    return row


def _job_history(jid: str) -> dict:
    row = _job_or_404(jid)
    if row["status"] != "done" or not row["history_id"]:
        raise HTTPException(409, f"job chưa xong (trạng thái: {row['status']})")
    hist = get_store().get_history(row["history_id"])
    if not hist:
        raise HTTPException(404, "kết quả của job đã bị xóa khỏi lịch sử")
    return hist


@app.get("/v1/jobs")
def list_jobs(request: Request):
    _check_auth(request)
    jobs = get_jobs()
    return {"object": "list", "data": [jobs.view(r) for r in get_store().list_jobs()]}


@app.get("/v1/jobs/{jid}")
def get_job(jid: str, request: Request):
    _check_auth(request)
    return get_jobs().view(_job_or_404(jid))


@app.get("/v1/jobs/{jid}/audio")
def job_audio(jid: str, request: Request):
    _check_auth(request)
    hist = _job_history(jid)
    return Response(content=Path(hist["audio_path"]).read_bytes(), media_type=hist["media_type"])


@app.get("/v1/jobs/{jid}/subtitles.srt")
def job_srt(jid: str, request: Request):
    _check_auth(request)
    hist = _job_history(jid)
    return Response(content=hist["srt"] or "", media_type="application/x-subrip; charset=utf-8")


@app.get("/v1/jobs/{jid}/subtitles.vtt")
def job_vtt(jid: str, request: Request):
    _check_auth(request)
    hist = _job_history(jid)
    return Response(content=hist["vtt"] or "", media_type="text/vtt; charset=utf-8")


@app.post("/v1/jobs/{jid}/cancel")
def cancel_job(jid: str, request: Request):
    _check_auth(request)
    _job_or_404(jid)
    status = get_jobs().cancel(jid)
    return {"id": jid, "status": status}


@app.post("/v1/jobs/{jid}/segments/{idx}/rerender")
def rerender_job_segment(
    jid: str,
    idx: int,
    request: Request,
    body: Optional[SegmentRerenderRequest] = Body(default=None),
):
    _check_auth(request)
    assert engine is not None
    body = body or SegmentRerenderRequest()
    row = _job_or_404(jid)
    if row["status"] != "done":
        raise HTTPException(409, f"job chưa xong (trạng thái: {row['status']})")
    if idx < 0:
        raise HTTPException(400, f"segment index {idx} must be >= 0")
    try:
        plan = json.loads(row.get("plan_json") or "[]")
    except (TypeError, json.JSONDecodeError):
        plan = []
    if idx >= len(plan):
        raise HTTPException(404, f"segment {idx} not found")

    cleaned_text: Optional[str] = None
    if body.text is not None:
        cleaned_text = body.text.strip()
        if body.emotion is not None:
            cleaned_text = _strip_emotion_tags_keep_pauses(cleaned_text)
        if not cleaned_text or not prosody.has_speakable_text(cleaned_text):
            raise HTTPException(400, "text must contain speakable text")
        seg_default_voice = plan[idx].get("voice") or json.loads(row["request_json"]).get("voice", "")
        for run_voice, run_text in script_voices.split_voice_runs(cleaned_text, seg_default_voice):
            try:
                engine.resolve_voice(run_voice)
            except KeyError:
                raise HTTPException(400, f"unknown voice {run_voice!r}; see GET /v1/voices")
            try:
                pauses.split_pauses(run_text)
            except pauses.PauseError as exc:
                raise HTTPException(400, str(exc)) from exc

    try:
        return get_jobs().rerender_segment(
            jid,
            idx,
            emotion=body.emotion,
            intensity=body.intensity,
            speed=body.speed,
            seed=body.seed,
            preset=body.preset,
            text=cleaned_text,
            expressive_takes=body.expressive_takes,
            strip_emotion_tags=_strip_emotion_tags_keep_pauses,
        )
    except tqd_jobs.JobNotFoundError:
        raise HTTPException(404, "job not found")
    except tqd_jobs.JobStateError as exc:
        raise HTTPException(409, f"job chưa xong (trạng thái: {exc})")
    except tqd_jobs.SegmentIndexError as exc:
        if exc.negative:
            raise HTTPException(400, f"segment index {exc.idx} must be >= 0")
        raise HTTPException(404, f"segment {exc.idx} not found")


# ---- history + ratings -----------------------------------------------------
@app.get("/v1/history")
def list_history(request: Request, limit: int = 50, offset: int = 0):
    _check_auth(request)
    limit = max(1, min(limit, 500))
    return {"object": "list", "data": get_store().list_history(limit, max(offset, 0))}


@app.get("/v1/history/{hid}/audio")
def history_audio(hid: str, request: Request):
    _check_auth(request)
    row = get_store().get_history(hid)
    if not row or not Path(row["audio_path"]).is_file():
        raise HTTPException(404, "history item not found")
    return Response(content=Path(row["audio_path"]).read_bytes(), media_type=row["media_type"])


@app.delete("/v1/history/{hid}")
def delete_history(hid: str, request: Request):
    _check_auth(request)
    if not get_store().delete_history(hid):
        raise HTTPException(404, "history item not found")
    return {"id": hid, "deleted": True}


@app.post("/v1/ratings", status_code=201)
def create_rating(body: RatingBody, request: Request):
    _check_auth(request)
    store = get_store()
    if not body.history_id and not body.job_id:
        raise HTTPException(400, "cần history_id hoặc job_id")
    text, voice, model, history_id, job_id = "", "", "", body.history_id, body.job_id
    if body.job_id:
        job = _job_or_404(body.job_id)
        req = json.loads(job["request_json"])
        plan = json.loads(job["plan_json"])
        history_id = job["history_id"]
        text, voice, model = req.get("input", ""), req.get("voice", ""), req.get("model", "")
        if body.segment_index is not None:
            if not 0 <= body.segment_index < len(plan):
                raise HTTPException(400, "segment_index ngoài phạm vi")
            text, voice = plan[body.segment_index]["text"], plan[body.segment_index]["voice"]
    else:
        hist = store.get_history(body.history_id)
        if not hist:
            raise HTTPException(404, "history item not found")
        text, voice, model = hist["text"], hist["voice"], hist["model"]
        if body.segment_index is not None:
            segs = json.loads(hist["segments_json"] or "[]")
            if not 0 <= body.segment_index < len(segs):
                raise HTTPException(400, "segment_index ngoài phạm vi")
            text, voice = segs[body.segment_index]["text"], segs[body.segment_index].get("voice", voice)
    rid = store.add_rating(
        history_id=history_id, job_id=job_id, segment_index=body.segment_index,
        rating=body.rating, note=body.note, text=text, voice=voice, model=model,
    )
    return {"id": rid}


@app.get("/v1/ratings")
def list_ratings(request: Request, format: str = "json"):
    _check_auth(request)
    rows = get_store().list_ratings()
    if format == "jsonl":
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        return Response(content=body, media_type="application/x-ndjson; charset=utf-8")
    if format != "json":
        raise HTTPException(400, "format phải là json hoặc jsonl")
    return {"object": "list", "data": rows}


# ---- music -----------------------------------------------------------------
@app.post("/v1/music", status_code=201)
def upload_music(request: Request, file: UploadFile = File(...), name: str = Form("")):
    _check_auth(request)
    raw = _read_fileobj_capped(file.file, 50 * 1024 * 1024, "nhạc nền vượt quá giới hạn 50 MB")
    if not raw:
        raise HTTPException(400, "empty audio file")
    try:
        wav, sr = audio_formats.decode_audio(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    mid = tqd_store.new_id()
    path = _music_dir() / f"{mid}.wav"
    sf.write(str(path), wav, sr, subtype="PCM_16")
    duration = round(len(wav) / float(sr), 3)
    label = name.strip() or (file.filename or mid)
    get_store()._exec(
        "INSERT INTO music (id,name,duration,path,created_at) VALUES (?,?,?,?,?)",
        (mid, label, duration, str(path), time.time()),
    )
    return {"id": mid, "name": label, "duration": duration}


@app.get("/v1/music")
def list_music(request: Request):
    _check_auth(request)
    return {"object": "list", "data": get_store().list_music()}


@app.delete("/v1/music/{mid}")
def delete_music(mid: str, request: Request):
    _check_auth(request)
    if not get_store().delete_music(mid):
        raise HTTPException(404, "music not found")
    return {"id": mid, "deleted": True}


# ---- import ----------------------------------------------------------------
@app.post("/v1/import")
async def import_text(request: Request):
    _check_auth(request)
    ctype = request.headers.get("content-type", "")
    try:
        if ctype.startswith("application/json"):
            body = await request.json()
            url = (body or {}).get("url", "")
            if not url:
                raise HTTPException(400, "cần trường url")
            return await run_in_threadpool(importers.import_url, url)
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(400, "cần file (.txt .md .docx .pdf) hoặc JSON {url}")
        data = await _read_upload_capped(upload, 25 * 1024 * 1024, "file tải lên vượt quá giới hạn 25 MB")
        return await run_in_threadpool(importers.import_file, upload.filename or "", data)
    except importers.MissingDependency as exc:
        raise HTTPException(501, str(exc)) from exc
    except importers.ImportFailure as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/v1/voices/{name}")
def delete_voice(name: str, request: Request):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.delete_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return {"id": entry.name, "deleted": True}


# ---- Emotion Bank & Auto-Miner ---------------------------------------------
_CANDIDATE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def _miner_tmp_dir() -> Path:
    d = paths.home() / "tmp" / "miner"
    d.mkdir(parents=True, exist_ok=True)
    return d


class _MinedCandidateStore:
    """Thread-safe TTL/LRU cache of mined candidate WAV clips under ``paths.home()/tmp/miner``."""

    def __init__(self, max_entries: int = 128, ttl_s: float = 1800.0) -> None:
        self._max_entries = max_entries
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, dict]" = OrderedDict()

    @staticmethod
    def _unlink(path_str: Optional[str]) -> None:
        if not path_str:
            return
        try:
            _unlink_with_retry(Path(path_str), missing_ok=True)
        except OSError:
            pass

    def _purge_locked(self, now: float) -> None:
        expired = [
            cid for cid, item in self._items.items()
            if (now - float(item.get("created_at", 0.0))) > self._ttl_s
        ]
        for cid in expired:
            item = self._items.pop(cid, None)
            if item:
                self._unlink(item.get("wav_path"))
        while len(self._items) > self._max_entries:
            _, evicted = self._items.popitem(last=False)
            self._unlink(evicted.get("wav_path"))

    def register(
        self,
        *,
        candidate_id: str,
        voice_name: str,
        emotion: str,
        wav_bytes: bytes,
        transcript: str = "",
    ) -> dict:
        cid = str(candidate_id or "").strip()
        if not _CANDIDATE_ID_RE.fullmatch(cid):
            cid = f"cand_{uuid.uuid4().hex[:16]}"
        tmp_dir = _miner_tmp_dir()
        wav_path = tmp_dir / f"{cid}.wav"
        tmp_path = tmp_dir / f".{cid}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_path.write_bytes(wav_bytes)
            now = time.monotonic()
            record = {
                "candidate_id": cid,
                "voice_name": voice_name,
                "emotion": emotion,
                "wav_path": str(wav_path),
                "transcript": transcript,
                "created_at": now,
            }
            with self._lock:
                _replace_with_retry(tmp_path, wav_path)
                old = self._items.pop(cid, None)
                if old and old.get("wav_path") != str(wav_path):
                    self._unlink(old.get("wav_path"))
                self._items[cid] = record
                self._purge_locked(now)
            return record
        finally:
            try:
                _unlink_with_retry(tmp_path, missing_ok=True)
            except OSError:
                pass

    def get(self, candidate_id: str, voice_name: Optional[str] = None) -> Optional[dict]:
        cid = str(candidate_id or "").strip()
        if not _CANDIDATE_ID_RE.fullmatch(cid):
            return None
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            item = self._items.get(cid)
            if not item:
                return None
            if voice_name is not None and item.get("voice_name") != voice_name:
                return None
            wav_path = Path(item["wav_path"])
            if not wav_path.is_file():
                self._items.pop(cid, None)
                return None
            self._items.move_to_end(cid)
            return dict(item)

    def read_bytes(self, candidate_id: str, voice_name: Optional[str] = None) -> Optional[Tuple[dict, bytes]]:
        cid = str(candidate_id or "").strip()
        if not _CANDIDATE_ID_RE.fullmatch(cid):
            return None
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            item = self._items.get(cid)
            if not item:
                return None
            if voice_name is not None and item.get("voice_name") != voice_name:
                return None
            wav_path = Path(item["wav_path"])
            try:
                data = wav_path.read_bytes()
            except OSError:
                self._items.pop(cid, None)
                return None
            self._items.move_to_end(cid)
            return dict(item), data


_MINED_CANDIDATES = _MinedCandidateStore()


def _parse_bool_flag(raw, *, default: Optional[bool] = None) -> Optional[bool]:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if not s:
        return default
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise HTTPException(400, f"giá trị boolean không hợp lệ: {raw!r}")


def _parse_optional_consent(raw) -> Optional[bool]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    val = _parse_bool_flag(raw)
    if val is False:
        raise HTTPException(
            400,
            "Cần consent=true: chỉ lưu/clone mẫu giọng khi người đó đồng ý.",
        )
    return val


def _resolve_authorized_source_path(raw_path: str) -> Path:
    s = str(raw_path or "").strip()
    if not s:
        raise HTTPException(400, "source_path không được rỗng")
    if "\x00" in s:
        raise HTTPException(400, "source_path không được chứa ký tự null")
    raw_p = Path(s)
    if ".." in raw_p.parts:
        raise HTTPException(400, "source_path không được chứa '..'")
    try:
        resolved = raw_p.resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(400, f"source_path không hợp lệ: {exc}") from exc

    allowed_roots: List[Path] = [
        _miner_tmp_dir().resolve(),
        CUSTOM_VOICES_DIR.resolve(),
        paths.home().resolve(),
    ]
    extra = os.environ.get("VIZIPVOICE_ALLOWED_SOURCE_DIRS", "").strip()
    if extra:
        for chunk in extra.split(os.pathsep):
            if chunk.strip():
                try:
                    allowed_roots.append(Path(chunk.strip()).resolve())
                except (OSError, ValueError):
                    pass
    if not any(root == resolved or root in resolved.parents for root in allowed_roots):
        raise HTTPException(403, "source_path nằm ngoài thư mục được phép")
    try:
        is_file = resolved.is_file()
    except (OSError, ValueError) as exc:
        raise HTTPException(400, f"source_path không hợp lệ: {exc}") from exc
    if not is_file:
        raise HTTPException(404, "không tìm thấy file tại source_path")
    return resolved


def _emotion_clip_paths(voice_name: str, emo_norm: str) -> Tuple[Path, Path]:
    if _has_unsafe_path_component(voice_name) or _has_unsafe_path_component(emo_norm):
        raise HTTPException(400, "tên giọng hoặc emotion không hợp lệ")
    base = CUSTOM_VOICES_DIR.resolve()
    wav_p = Path(os.path.normpath(str(base / f"{voice_name}__{emo_norm}.wav")))
    txt_p = Path(os.path.normpath(str(base / f"{voice_name}__{emo_norm}.txt")))
    if wav_p.parent != base or txt_p.parent != base:
        raise HTTPException(400, "tên giọng hoặc emotion không hợp lệ")
    return wav_p, txt_p


def _voice_emotion_dirs(entry: VoiceEntry) -> List[Path]:
    dirs: List[Path] = [CUSTOM_VOICES_DIR]
    if getattr(entry, "wav_path", None):
        wp = Path(entry.wav_path).parent
        if str(wp).lower() != str(CUSTOM_VOICES_DIR).lower():
            dirs.append(wp)
    return dirs


def _wav_duration_seconds(path: Path) -> float:
    try:
        info = sf.info(str(path))
        if info.samplerate > 0:
            return round(float(info.frames) / float(info.samplerate), 3)
    except Exception:
        pass
    try:
        import wave as _wave
        with _wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            if sr > 0:
                return round(float(w.getnframes()) / float(sr), 3)
    except Exception:
        pass
    return 0.0


def _save_emotion_clip(
    entry: VoiceEntry,
    emo_norm: str,
    wav_f32: np.ndarray,
    sr: int,
    transcript: str,
    auto_transcribe: bool = True,
) -> dict:
    arr = voice_meta._to_mono_float32(wav_f32)
    if arr.size == 0 or sr <= 0:
        raise ValueError("empty audio file")
    tensor = torch.from_numpy(arr).unsqueeze(0)
    if sr != NATIVE_SR:
        tensor = torchaudio.functional.resample(tensor, sr, NATIVE_SR)

    resolved_text = nfc(transcript) if transcript and transcript.strip() else ""
    if not resolved_text and auto_transcribe and qc_asr.is_available():
        asr_tensor = tensor
        if asr_tensor.shape[-1] > 10 * NATIVE_SR:
            s0, s1 = select_prompt_segment(asr_tensor.squeeze(0).numpy(), NATIVE_SR)
            if s1 > s0:
                asr_tensor = asr_tensor[:, s0:s1]
        try:
            texts = qc_asr.transcribe([asr_tensor.squeeze(0).numpy()], NATIVE_SR)
            if texts and str(texts[0]).strip():
                resolved_text = nfc(str(texts[0]))
        except Exception:
            pass
    if not resolved_text:
        resolved_text = nfc(getattr(entry, "prompt_text", "") or "")

    max_samples = NATIVE_SR * 12
    if tensor.shape[-1] > max_samples:
        tensor = tensor[:, :max_samples]

    mono_out = np.ascontiguousarray(tensor.squeeze(0).cpu().numpy(), dtype=np.float32)
    gpu_lock = getattr(engine, "_gpu_lock", nullcontext()) if engine is not None else nullcontext()
    tmp_wav: Optional[Path] = None
    tmp_txt: Optional[Path] = None
    wav_p: Optional[Path] = None
    try:
        with gpu_lock, _EMOTION_IO_LOCK:
            CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
            wav_p, txt_p = _emotion_clip_paths(entry.name, emo_norm)
            if getattr(entry, "_deleted", False) or (
                engine is not None
                and (
                    entry.name not in engine.voices
                    or (entry.kind == "custom" and not Path(entry.wav_path).is_file())
                )
            ):
                raise KeyError(entry.name)
            tmp_wav = wav_p.with_name(f".{wav_p.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp_txt = txt_p.with_name(f".{txt_p.name}.{uuid.uuid4().hex[:8]}.tmp")
            sf.write(str(tmp_wav), mono_out, NATIVE_SR, format="WAV", subtype="PCM_16")
            tmp_txt.write_text(resolved_text, encoding="utf-8")
            _replace_with_retry(tmp_wav, wav_p)
            _replace_with_retry(tmp_txt, txt_p)
            sp = getattr(entry, "style_prompts", None)
            if isinstance(sp, dict):
                if emo_norm == "ke":
                    old_ke = sp.get("ke")
                    sp.pop("ke", None)
                    for k in [k for k, v in list(sp.items()) if v is old_ke]:
                        sp.pop(k, None)
                else:
                    sp.pop(emo_norm, None)
    finally:
        for tmp_p in (tmp_wav, tmp_txt):
            if tmp_p is not None:
                try:
                    _unlink_with_retry(tmp_p, missing_ok=True)
                except OSError:
                    pass

    dur_s = float(mono_out.size) / float(NATIVE_SR)
    return {
        "voice": entry.name,
        "emotion": emo_norm,
        "wav_path": str(wav_p),
        "transcript": resolved_text,
        "duration_s": round(dur_s, 3),
        "status": "saved",
    }


@app.get("/v1/voices/{name}/emotions")
def list_voice_emotions(name: str, request: Request):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.resolve_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")

    dirs = _voice_emotion_dirs(entry)
    items = []
    with _EMOTION_IO_LOCK:
        if getattr(entry, "_deleted", False) or (engine is not None and entry.name not in engine.voices):
            raise HTTPException(404, f"voice {name!r} not found")
        for emo in sorted(EMOTIONS):
            for d in dirs:
                if not d.is_dir():
                    continue
                wav_p = d / f"{entry.name}__{emo}.wav"
                if wav_p.is_file():
                    txt_p = d / f"{entry.name}__{emo}.txt"
                    transcript = ""
                    if txt_p.is_file():
                        try:
                            transcript = nfc(txt_p.read_text(encoding="utf-8"))
                        except OSError:
                            transcript = ""
                    items.append({
                        "emotion": emo,
                        "wav_path": str(wav_p),
                        "transcript": transcript,
                        "duration_s": _wav_duration_seconds(wav_p),
                    })
                    break
    return {"voice": entry.name, "emotions": items}


@app.post("/v1/voices/{name}/emotions", status_code=201)
async def upsert_voice_emotion(name: str, request: Request):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.resolve_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")

    ctype = (request.headers.get("content-type") or "").lower()
    raw_emo = ""
    raw_transcript = ""
    raw_consent = None
    raw_auto_transcribe = True
    candidate_id = ""
    source_path = ""
    upload = None

    if "application/json" in ctype:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON body phải là object")
        raw_emo = str(body.get("emotion") or "")
        raw_transcript = str(body.get("transcript") or body.get("ref_text") or "")
        raw_consent = body.get("consent")
        if "auto_transcribe" in body:
            raw_auto_transcribe = _parse_bool_flag(body.get("auto_transcribe"), default=True)
        candidate_id = str(body.get("candidate_id") or "").strip()
        source_path = str(body.get("source_path") or "").strip()
    else:
        form = await request.form()
        raw_emo = str(form.get("emotion") or "")
        raw_transcript = str(form.get("transcript") or form.get("ref_text") or "")
        raw_consent = form.get("consent")
        if "auto_transcribe" in form:
            raw_auto_transcribe = _parse_bool_flag(form.get("auto_transcribe"), default=True)
        candidate_id = str(form.get("candidate_id") or "").strip()
        source_path = str(form.get("source_path") or "").strip()
        upload = form.get("audio") or form.get("file")

    _parse_optional_consent(raw_consent)

    emo_clean = nfc(raw_emo)
    if not emo_clean or emo_clean.lower() == "auto" or any(c in emo_clean for c in "/\\:*?\"<>|[]") or ".." in emo_clean:
        raise HTTPException(400, f"emotion không hợp lệ: {raw_emo!r} (chọn một trong {EMOTIONS})")
    emo_norm = prosody.normalize_emotion_name(emo_clean)
    if emo_norm is None:
        raise HTTPException(400, f"emotion không hợp lệ: {raw_emo!r} (chọn một trong {EMOTIONS})")

    raw_bytes = b""
    if upload is not None and hasattr(upload, "read"):
        raw_bytes = await _read_upload_capped(upload, 25 * 1024 * 1024, "emotion audio exceeds 25 MB limit")
        if not raw_bytes:
            raise HTTPException(400, "empty audio file")
    elif candidate_id:
        if not _CANDIDATE_ID_RE.fullmatch(candidate_id):
            raise HTTPException(400, "candidate_id không hợp lệ")
        found = _MINED_CANDIDATES.read_bytes(candidate_id, voice_name=entry.name)
        if found is None:
            raise HTTPException(404, f"candidate_id {candidate_id!r} không tồn tại hoặc đã hết hạn")
        rec, raw_bytes = found
        if not raw_transcript.strip() and rec.get("transcript"):
            raw_transcript = str(rec["transcript"])
    elif source_path:
        src_p = _resolve_authorized_source_path(source_path)
        if src_p.stat().st_size > 25 * 1024 * 1024:
            raise HTTPException(413, "emotion audio exceeds 25 MB limit")
        raw_bytes = src_p.read_bytes()
        if not raw_bytes:
            raise HTTPException(400, "empty audio file")
    else:
        raise HTTPException(400, "cần file audio, candidate_id hoặc source_path")

    try:
        wav_f32, sr = await run_in_threadpool(audio_formats.decode_audio, raw_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if wav_f32.size == 0:
        raise HTTPException(400, "empty audio file")

    try:
        result = await run_in_threadpool(
            _save_emotion_clip,
            entry,
            emo_norm,
            wav_f32,
            sr,
            raw_transcript,
            bool(raw_auto_transcribe),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Voice '{name}' not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(status_code=201, content=result)


@app.delete("/v1/voices/{name}/emotions/{emo}")
def delete_voice_emotion(name: str, emo: str, request: Request):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.resolve_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")

    emo_clean = nfc(emo)
    if not emo_clean or emo_clean.lower() == "auto":
        raise HTTPException(404, f"emotion {emo!r} not found")
    emo_norm = prosody.normalize_emotion_name(emo_clean)
    if emo_norm is None:
        raise HTTPException(404, f"emotion {emo!r} not found")

    gpu_lock = getattr(engine, "_gpu_lock", nullcontext()) if engine is not None else nullcontext()
    with gpu_lock, _EMOTION_IO_LOCK:
        if getattr(entry, "_deleted", False) or (engine is not None and entry.name not in engine.voices):
            raise HTTPException(404, f"Voice '{name}' not found")
        wav_p, txt_p = _emotion_clip_paths(entry.name, emo_norm)
        json_p = wav_p.with_suffix(".json")
        if not wav_p.is_file() and not txt_p.is_file():
            for d in _voice_emotion_dirs(entry):
                if str(d).lower() != str(CUSTOM_VOICES_DIR).lower() and (d / f"{entry.name}__{emo_norm}.wav").is_file():
                    raise HTTPException(403, "không xóa được clip cảm xúc thuộc gói thư viện/studio (chỉ đọc)")
            raise HTTPException(404, f"emotion {emo_norm!r} not found for voice {entry.name!r}")

        _unlink_with_retry(wav_p, missing_ok=True)
        _unlink_with_retry(txt_p, missing_ok=True)
        _unlink_with_retry(json_p, missing_ok=True)
        sp = getattr(entry, "style_prompts", None)
        if isinstance(sp, dict):
            if emo_norm == "ke":
                old_ke = sp.get("ke")
                sp.pop("ke", None)
                for k in [k for k, v in list(sp.items()) if v is old_ke]:
                    sp.pop(k, None)
            else:
                sp.pop(emo_norm, None)
    return {"voice": entry.name, "emotion": emo_norm, "deleted": True}


@app.post("/v1/voices/{name}/emotions/mine")
async def mine_voice_emotions(
    name: str,
    request: Request,
    top: int = 3,
    auto_save: bool = False,
    save: bool = False,
    transcribe: bool = True,
    include_transcript: Optional[bool] = None,
    emotions: Optional[str] = None,
):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.resolve_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")

    ctype = (request.headers.get("content-type") or "").lower()
    raw_top = top
    do_auto_save = bool(auto_save or save)
    do_transcribe = bool(include_transcript) if include_transcript is not None else bool(transcribe)
    raw_emotions: Optional[Sequence[str]] = (
        [x.strip() for x in emotions.split(",") if x.strip()] if emotions is not None else None
    )
    raw_consent = request.query_params.get("consent")
    source_path = ""
    upload = None

    if "application/json" in ctype:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(400, f"JSON không hợp lệ: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON body phải là object")
        source_path = str(body.get("source_path") or "").strip()
        if "consent" in body:
            raw_consent = body.get("consent")
        if "top" in body and body["top"] is not None:
            raw_top = body["top"]
        if "auto_save" in body:
            do_auto_save = bool(_parse_bool_flag(body.get("auto_save"), default=do_auto_save))
        if "save" in body:
            do_auto_save = bool(_parse_bool_flag(body.get("save"), default=do_auto_save))
        if "transcribe" in body:
            do_transcribe = bool(_parse_bool_flag(body.get("transcribe"), default=do_transcribe))
        if "include_transcript" in body and body["include_transcript"] is not None:
            do_transcribe = bool(_parse_bool_flag(body.get("include_transcript"), default=do_transcribe))
        if body.get("emotions") is not None:
            ev = body["emotions"]
            raw_emotions = (
                [str(x).strip() for x in ev if str(x).strip()]
                if isinstance(ev, list)
                else [x.strip() for x in str(ev).split(",") if x.strip()]
            )
    else:
        form = await request.form()
        upload = form.get("audio") or form.get("file")
        source_path = str(form.get("source_path") or "").strip()
        if "consent" in form:
            raw_consent = form.get("consent")
        if form.get("top") is not None and str(form.get("top")).strip():
            raw_top = form.get("top")
        if "auto_save" in form:
            do_auto_save = bool(_parse_bool_flag(form.get("auto_save"), default=do_auto_save))
        if "save" in form:
            do_auto_save = bool(_parse_bool_flag(form.get("save"), default=do_auto_save))
        if "transcribe" in form:
            do_transcribe = bool(_parse_bool_flag(form.get("transcribe"), default=do_transcribe))
        if "include_transcript" in form and str(form.get("include_transcript")).strip():
            do_transcribe = bool(_parse_bool_flag(form.get("include_transcript"), default=do_transcribe))
        if form.get("emotions") is not None:
            raw_emotions = [x.strip() for x in str(form.get("emotions")).split(",") if x.strip()]

    if do_auto_save:
        _parse_optional_consent(raw_consent)

    if isinstance(raw_top, (bool, float)):
        raise HTTPException(400, "top phải là số nguyên trong khoảng 1..10")
    if isinstance(raw_top, str):
        raw_top = raw_top.strip()
    try:
        top_k = int(raw_top)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "top phải là số nguyên trong khoảng 1..10") from exc
    if not (1 <= top_k <= 10):
        raise HTTPException(400, "top phải trong khoảng 1..10")

    target_emotions: Optional[List[str]] = None
    if raw_emotions is not None:
        if not raw_emotions:
            raise HTTPException(400, f"emotions không được rỗng (chọn từ {EMOTIONS})")
        target_emotions = []
        for raw_e in raw_emotions:
            norm_e = prosody.normalize_emotion_name(raw_e)
            if norm_e is None:
                raise HTTPException(400, f"emotion không hợp lệ: {raw_e!r} (chọn một trong {EMOTIONS})")
            if norm_e not in target_emotions:
                target_emotions.append(norm_e)

    tmp_upload_path: Optional[Path] = None
    try:
        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await _read_upload_capped(
                upload, 100 * 1024 * 1024, "media tải lên vượt quá giới hạn 100 MB"
            )
            if not raw_bytes:
                raise HTTPException(400, "empty audio file")
            suffix = Path(getattr(upload, "filename", "") or "").suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
                suffix = ".bin"
            fd, tmp_name = tempfile.mkstemp(prefix="tqd-mine-", suffix=suffix)
            os.close(fd)
            tmp_upload_path = Path(tmp_name)
            tmp_upload_path.write_bytes(raw_bytes)
            media_target: Path = tmp_upload_path
        elif source_path:
            media_target = _resolve_authorized_source_path(source_path)
        else:
            raise HTTPException(400, "cần file audio/video hoặc source_path")

        try:
            wav_f32, sr = await run_in_threadpool(
                emotion_miner.decode_media, media_target, target_sr=NATIVE_SR
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    finally:
        if tmp_upload_path is not None:
            try:
                _unlink_with_retry(tmp_upload_path, missing_ok=True)
            except OSError:
                pass

    asr_callable = qc_asr.transcribe if (do_transcribe and qc_asr.is_available()) else None
    try:
        res = await run_in_threadpool(
            emotion_miner.mine_emotions_from_array,
            wav_f32,
            sr,
            top=top_k,
            emotions=target_emotions,
            transcribe=do_transcribe,
            asr_fn=asr_callable,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    cand_dicts: List[dict] = []
    for cand in res.candidates:
        clip_bytes = emotion_miner.slice_candidate_wav_bytes(
            wav_f32, sr, cand.start_s, cand.end_s, target_sr=NATIVE_SR
        )
        _MINED_CANDIDATES.register(
            candidate_id=cand.candidate_id,
            voice_name=entry.name,
            emotion=cand.emotion,
            wav_bytes=clip_bytes,
            transcript=cand.transcript,
        )
        cand_dicts.append(cand.to_dict())

    saved_items: List[dict] = []
    if do_auto_save:
        for emo_key, group in res.by_emotion.items():
            if not group:
                continue
            best = group[0]
            s0 = max(0, int(best.start_sample))
            s1 = min(wav_f32.size, int(best.end_sample))
            if s1 > s0:
                try:
                    saved_items.append(
                        await run_in_threadpool(
                            _save_emotion_clip,
                            entry,
                            emo_key,
                            wav_f32[s0:s1],
                            sr,
                            best.transcript,
                            False,
                        )
                    )
                except KeyError:
                    raise HTTPException(status_code=404, detail=f"Voice '{name}' not found")

    return {
        "voice": entry.name,
        "duration_s": round(res.duration_s, 3),
        "segments_scanned": res.segments_scanned,
        "asr_used": res.asr_used,
        "candidates": cand_dicts,
        "saved": saved_items,
    }


@app.get("/v1/voices/{name}/emotions/candidates/{cid}/audio")
def get_mined_candidate_audio(name: str, cid: str, request: Request):
    _check_auth(request)
    assert engine is not None
    try:
        entry = engine.resolve_voice(nfc(name))
    except KeyError:
        raise HTTPException(404, f"voice {name!r} not found")
    if not _CANDIDATE_ID_RE.fullmatch(cid):
        raise HTTPException(400, "candidate_id không hợp lệ")
    found = _MINED_CANDIDATES.read_bytes(cid, voice_name=entry.name)
    if found is None:
        raise HTTPException(404, f"candidate_id {cid!r} không tồn tại hoặc đã hết hạn")
    _rec, wav_bytes = found
    return Response(content=wav_bytes, media_type="audio/wav")


WEB_DIR = Path(tqd_voicestudio.__file__).resolve().parent / "web"


@app.get("/", include_in_schema=False)
def web_index():
    index = WEB_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(404, "web UI not installed")
    return Response(content=index.read_bytes(), media_type="text/html; charset=utf-8",
                    headers={"Cache-Control": "no-cache"})


@app.get("/static/{path:path}", include_in_schema=False)
def web_static(path: str):
    root = WEB_DIR.resolve()
    target = (WEB_DIR / path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "not found")
    ctype = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
             ".svg": "image/svg+xml", ".html": "text/html; charset=utf-8"}.get(target.suffix.lower(), "application/octet-stream")
    return Response(content=target.read_bytes(), media_type=ctype, headers={"Cache-Control": "no-cache"})


@app.get("/v1/lexicon")
def get_lexicon(request: Request):
    _check_auth(request)
    return {"entries": lexicon.get()}


@app.put("/v1/lexicon")
def put_lexicon(body: LexiconBody, request: Request):
    _check_auth(request)
    if not isinstance(body.entries, dict):
        raise HTTPException(400, "entries must be an object of string -> string")
    if any(str(k) == "" for k in body.entries):
        raise HTTPException(400, "lexicon key must not be empty")
    lexicon.replace(body.entries)
    return {"entries": lexicon.get(), "updated": len(body.entries)}


def main() -> None:
    host = os.environ.get("PORT_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8001"))
    if netsec.requires_key(host, API_KEY):
        print(netsec.REFUSE_MESSAGE.format(host=host), file=sys.stderr)
        raise SystemExit(2)
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
