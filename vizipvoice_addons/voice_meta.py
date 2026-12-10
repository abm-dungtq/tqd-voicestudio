"""Voice-name metadata helpers for the ``vi-<region>-<gender>-<name>-<style>-vN``
custom-voice convention plus sidecar JSON and voice filtering."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

VOICE_NAME_RE = re.compile(r"^vi-(bac|trung|nam)-(nam|nu)-([a-z0-9]+)-([a-z0-9]+)-v\d+$")

_REGION_TOKENS = {"bac": "Bắc", "trung": "Trung", "nam": "Nam"}
_GENDER_TOKENS = {"nam": "male", "nu": "female"}

_REGION_ALIASES = {
    "bac": "Bắc",
    "north": "Bắc",
    "northern": "Bắc",
    "trung": "Trung",
    "central": "Trung",
    "nam": "Nam",
    "south": "Nam",
    "southern": "Nam",
}

_GENDER_ALIASES = {
    "male": "male",
    "m": "male",
    "nam": "male",
    "female": "female",
    "f": "female",
    "nu": "female",
}


def strip_diacritics(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    out = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return out.replace("đ", "d").replace("Đ", "D")


def parse_voice_name(name: str) -> Optional[dict]:
    """Parse ``vi-bac-nam-ducanh-tunhien-v1`` style names.

    Returns ``{"region": "Bắc"|"Trung"|"Nam", "gender": "male"|"female",
    "name": ..., "style": ...}`` or ``None`` when the name does not match.
    """
    m = VOICE_NAME_RE.match(unicodedata.normalize("NFC", (name or "").strip()))
    if not m:
        return None
    region_tok, gender_tok, person, style = m.groups()
    return {
        "region": _REGION_TOKENS[region_tok],
        "gender": _GENDER_TOKENS[gender_tok],
        "name": person,
        "style": style,
    }


def normalize_region(s: Optional[str]) -> Optional[str]:
    """Map bac/bắc/north/trung/central/nam/south (any case/diacritics) to a
    canonical region label, or ``None`` when unrecognised."""
    if not s:
        return None
    key = strip_diacritics(str(s)).strip().lower()
    return _REGION_ALIASES.get(key)


def normalize_gender(s: Optional[str]) -> Optional[str]:
    """Map male/female/nam/nữ/nu (any case/diacritics) to canonical gender."""
    if not s:
        return None
    key = strip_diacritics(str(s)).strip().lower()
    return _GENDER_ALIASES.get(key)


def read_sidecar(path) -> dict:
    """Read ``voices/<name>.json``; returns ``{}`` when absent/invalid."""
    p = Path(path)
    try:
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_sidecar(path, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 400.0
_F0_FRAME_S = 0.040
_F0_HOP_S = 0.010
_F0_THRESHOLD = 0.1
_F0_MIN_VOICED_FRAMES = 10


def _yin_frame_f0(frame: np.ndarray, sr: int, tau_min: int, tau_max: int) -> Optional[float]:
    """YIN fundamental-frequency estimate for a single frame, or ``None``."""
    n = frame.shape[0]
    taus = np.arange(tau_min, min(tau_max, n - 2) + 1)
    if taus.size == 0:
        return None
    diff = np.empty(taus.shape[0], dtype=np.float64)
    for i, tau in enumerate(taus):
        d = frame[: n - tau] - frame[tau:]
        diff[i] = float(d @ d)
    # Cumulative mean normalised difference function.
    cumsum = np.cumsum(diff)
    with np.errstate(divide="ignore", invalid="ignore"):
        cmd = np.where(cumsum > 0, diff * taus / cumsum, 1.0)
    below = np.flatnonzero(cmd < _F0_THRESHOLD)
    if below.size == 0:
        return None
    first = int(below[0])
    # Local minimum within the dip.
    end = first
    while end + 1 < cmd.shape[0] and cmd[end + 1] < cmd[end]:
        end += 1
    tau = taus[first:end + 1][int(np.argmin(cmd[first:end + 1]))]
    idx = int(np.flatnonzero(taus == tau)[0])
    # Parabolic interpolation around the minimum.
    if 0 < idx < cmd.shape[0] - 1:
        y0, y1, y2 = cmd[idx - 1], cmd[idx], cmd[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) <= 1.0:
                tau = tau + shift
    if tau <= 0:
        return None
    return float(sr / tau)


def _to_mono_float32(wav) -> np.ndarray:
    """Convert a numpy array or torch tensor (1D, (C, T), or (T, C)) to mono float32 1D."""
    arr = wav
    if not isinstance(arr, np.ndarray):
        if hasattr(arr, "detach"):
            arr = arr.detach()
        if hasattr(arr, "float"):
            arr = arr.float()
        if hasattr(arr, "cpu"):
            arr = arr.cpu()
        if hasattr(arr, "numpy"):
            arr = arr.numpy()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] <= arr.shape[1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def _yin_f0_batch(
    frames: np.ndarray,
    sr: int,
    f0_min: float = _F0_MIN_HZ,
    f0_max: float = _F0_MAX_HZ,
    threshold: float = 0.12,
    chunk_size: int = 512,
) -> np.ndarray:
    """Pure-NumPy chunked FFT-YIN across frames ``(M, N)``; returns F0 Hz (0.0 if unvoiced)."""
    m, n = frames.shape
    if m == 0 or n < 16 or sr <= 0 or f0_min <= 0 or f0_max <= f0_min:
        return np.zeros(m, dtype=np.float64)

    tau_min = max(int(sr / f0_max), 2)
    tau_max = min(max(int(sr / f0_min), tau_min + 2), n // 2)
    w = n - tau_max
    if w < 16 or tau_max <= tau_min:
        return np.zeros(m, dtype=np.float64)

    fft_len = 1 << (n + w - 1).bit_length()
    taus = np.arange(0, tau_max + 1)
    lag_grid = np.arange(1, tau_max + 1, dtype=np.float64)[None, :]
    lo = tau_min - 1
    out = np.zeros(m, dtype=np.float64)
    step = max(int(chunk_size), 1)

    for start in range(0, m, step):
        x = np.asarray(frames[start : start + step], dtype=np.float64)
        k = x.shape[0]
        x_w = x[:, :w]
        s0 = np.sum(x_w * x_w, axis=1, keepdims=True)
        cs = np.concatenate(
            [np.zeros((k, 1), dtype=np.float64), np.cumsum(x * x, axis=1)], axis=1
        )
        s_tau = cs[:, taus + w] - cs[:, taus]

        xf = np.fft.rfft(x_w, n=fft_len, axis=1)
        yf = np.fft.rfft(x, n=fft_len, axis=1)
        r = np.fft.irfft(np.conj(xf) * yf, n=fft_len, axis=1)[:, : tau_max + 1]

        diff = np.maximum(s0 + s_tau - 2.0 * r, 0.0)[:, 1:]
        cumsum = np.cumsum(diff, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cmnd = np.where(cumsum > 1e-12, diff * lag_grid / cumsum, 1.0)

        sub = cmnd[:, lo:]
        for i in range(k):
            row = sub[i]
            below = np.flatnonzero(row < threshold)
            if below.size == 0:
                continue
            idx = int(below[0])
            while idx + 1 < row.size and row[idx + 1] < row[idx]:
                idx += 1
            tau = float(lo + 1 + idx)
            g_idx = lo + idx
            if 0 < g_idx < cmnd.shape[1] - 1:
                y0, y1, y2 = cmnd[i, g_idx - 1], cmnd[i, g_idx], cmnd[i, g_idx + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    shift = 0.5 * (y0 - y2) / denom
                    if abs(shift) <= 1.0:
                        tau += shift
            if tau > 0.0:
                f0 = sr / tau
                if f0_min <= f0 <= f0_max:
                    out[start + i] = f0
    return out


def estimate_f0_contour(
    wav,
    sr: int,
    *,
    frame_s: float = _F0_FRAME_S,
    hop_s: float = _F0_HOP_S,
    f0_min: float = _F0_MIN_HZ,
    f0_max: float = _F0_MAX_HZ,
    threshold: float = 0.12,
    energy_ratio: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(times_s, f0_hz)`` contour over frames (0.0 for silent/unvoiced frames)."""
    arr = _to_mono_float32(wav)
    if arr.size > 0:
        arr = arr - np.float32(np.mean(arr, dtype=np.float64))
    if sr <= 0 or arr.size == 0 or float(np.abs(arr).max()) < 1e-4:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    frame_len = max(int(round(frame_s * sr)), 8)
    hop = max(int(round(hop_s * sr)), 1)
    if arr.size < frame_len:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    frames = np.lib.stride_tricks.sliding_window_view(arr, frame_len)[::hop]
    n_frames = frames.shape[0]
    times_s = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * frame_len) / float(sr)
    f0_hz = np.zeros(n_frames, dtype=np.float64)

    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(rms.max()) if rms.size else 0.0
    if peak_rms <= 0.0:
        return times_s, f0_hz

    energy_ok = rms > peak_rms * float(energy_ratio)
    active_idx = np.flatnonzero(energy_ok)
    if active_idx.size > 0:
        f0_hz[active_idx] = _yin_f0_batch(
            frames[active_idx],
            sr,
            f0_min=f0_min,
            f0_max=f0_max,
            threshold=threshold,
        )
    return times_s, f0_hz


def summarize_f0_contour(
    f0_hz: np.ndarray,
    times_s: Optional[np.ndarray] = None,
    min_voiced_frames: int = _F0_MIN_VOICED_FRAMES,
) -> dict:
    """Summarize F0 contour into Hz and semitone statistics."""
    f0_arr = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    total_frames = int(f0_arr.size)
    voiced_mask = np.isfinite(f0_arr) & (f0_arr > 0.0)
    voiced_frames = int(np.count_nonzero(voiced_mask))
    voiced_fraction = float(voiced_frames / total_frames) if total_frames > 0 else 0.0

    if voiced_frames < max(int(min_voiced_frames), 1):
        return {
            "voiced_frames": voiced_frames,
            "total_frames": total_frames,
            "voiced_fraction": voiced_fraction,
            "median_hz": None,
            "mean_hz": None,
            "std_hz": None,
            "iqr_hz": None,
            "iqr_st": None,
            "std_st": None,
            "slope_st_per_s": None,
            "end_slope_st": None,
        }

    vf0 = f0_arr[voiced_mask]
    median_hz = float(np.median(vf0))
    mean_hz = float(np.mean(vf0))
    std_hz = float(np.std(vf0))
    iqr_hz = float(np.percentile(vf0, 75) - np.percentile(vf0, 25))
    f0_st = 12.0 * np.log2(vf0 / max(median_hz, 1e-6))
    iqr_st = float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25))
    std_st = float(np.std(f0_st))

    if f0_st.size >= 8:
        tail = float(np.median(f0_st[-max(2, f0_st.size // 4) :]))
        mid = float(np.median(f0_st[f0_st.size // 4 : (3 * f0_st.size) // 4]))
        end_slope_st = tail - mid
    elif f0_st.size >= 4:
        end_slope_st = float(f0_st[-1] - f0_st[0])
    else:
        end_slope_st = 0.0

    if times_s is not None and np.asarray(times_s).size == f0_arr.size:
        vt = np.asarray(times_s, dtype=np.float64).reshape(-1)[voiced_mask]
    else:
        vt = np.flatnonzero(voiced_mask).astype(np.float64) * _F0_HOP_S

    if vt.size >= 2:
        dt = vt - float(np.mean(vt))
        denom = float(np.sum(dt * dt))
        if denom > 1e-9:
            slope_st_per_s = float(np.sum(dt * (f0_st - float(np.mean(f0_st)))) / denom)
        else:
            slope_st_per_s = 0.0
    else:
        slope_st_per_s = 0.0

    return {
        "voiced_frames": voiced_frames,
        "total_frames": total_frames,
        "voiced_fraction": voiced_fraction,
        "median_hz": median_hz,
        "mean_hz": mean_hz,
        "std_hz": std_hz,
        "iqr_hz": iqr_hz,
        "iqr_st": iqr_st,
        "std_st": std_st,
        "slope_st_per_s": slope_st_per_s,
        "end_slope_st": float(end_slope_st),
    }


def estimate_f0_stats(wav, sr: int, **kwargs) -> dict:
    """Convenience wrapper returning ``summarize_f0_contour(*estimate_f0_contour(...))``."""
    min_voiced_frames = kwargs.pop("min_voiced_frames", _F0_MIN_VOICED_FRAMES)
    times_s, f0_hz = estimate_f0_contour(wav, sr, **kwargs)
    return summarize_f0_contour(f0_hz, times_s=times_s, min_voiced_frames=min_voiced_frames)


def estimate_median_f0(wav, sr: int) -> Optional[float]:
    """Median F0 in Hz over voiced frames (numpy YIN, 60-400 Hz), or
    ``None`` when fewer than 10 voiced frames are detected."""
    times_s, f0_hz = estimate_f0_contour(
        wav,
        sr,
        frame_s=_F0_FRAME_S,
        hop_s=_F0_HOP_S,
        f0_min=_F0_MIN_HZ,
        f0_max=_F0_MAX_HZ,
        threshold=_F0_THRESHOLD,
        energy_ratio=0.1,
    )
    return summarize_f0_contour(
        f0_hz, times_s=times_s, min_voiced_frames=_F0_MIN_VOICED_FRAMES
    )["median_hz"]


def filter_voices(
    voices: list,
    gender: Optional[str] = None,
    region: Optional[str] = None,
    kind: Optional[str] = None,
    q: Optional[str] = None,
) -> list:
    """Filter a list of voice dicts by gender/region/kind and free-text ``q``.

    ``q`` is a case-insensitive substring match over id/name/description/aliases.
    """
    g = normalize_gender(gender)
    r = normalize_region(region)
    query = unicodedata.normalize("NFC", q).lower() if q else None

    def _haystack(v: dict) -> str:
        parts = [
            str(v.get("id") or ""),
            str(v.get("name") or ""),
            str(v.get("description") or ""),
            " ".join(str(a) for a in (v.get("aliases") or [])),
        ]
        return unicodedata.normalize("NFC", " ".join(parts)).lower()

    out = []
    for v in voices:
        if g is not None and normalize_gender(v.get("gender")) != g:
            continue
        if r is not None and normalize_region(v.get("region")) != r:
            continue
        if kind and str(v.get("kind") or "") != kind:
            continue
        if query and query not in _haystack(v):
            continue
        out.append(v)
    return out
