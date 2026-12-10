"""Pure-NumPy Emotion Bank Auto-Miner for 1-10 minute audio/video recordings.

Scans decoded speech into silence-bounded candidate clips (default 1.5-10.0s),
extracts acoustic metrics (chunked FFT-YIN F0 contour from ``voice_meta``,
RMS dynamics, syllable-rate proxy, pause ratio, spectral balance), scores
candidates across the 6 canonical emotions (``ke``, ``tram``, ``nhan``,
``hoi``, ``nhanh``, ``nhe``), and optionally batch-transcribes only the
winning unique clips via ``vizipvoice_addons.asr`` (or an injected ``asr_fn``).

Runtime dependencies: Python stdlib + ``numpy`` + existing ``soundfile`` +
internal ``vizipvoice_addons`` (plus optional external ``ffmpeg``/``ffprobe``
subprocess fallback when available on ``PATH``). Zero GPL/AGPL Python imports.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import threading
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from vizipvoice_addons import asr, audio_formats, prompt_prep, prosody, voice_meta

EMOTIONS: Tuple[str, ...] = prosody.EMOTIONS
MAX_DURATION_S: float = audio_formats.MAX_DECODE_DURATION_S  # 600.0 s (10 min)
MAX_FFMPEG_DECODE_BYTES: int = audio_formats.MAX_FFMPEG_DECODE_BYTES
DEFAULT_MIN_CLIP_S: float = 1.5
DEFAULT_MAX_CLIP_S: float = 10.0
DEFAULT_TOP_K: int = 3
NATIVE_SR: int = 24000

_DURATION_ERROR: str = audio_formats._DURATION_ERROR
_SF_COUNT_MAX: int = (1 << 63) - 1


@dataclass
class AcousticMetrics:
    duration_s: float
    f0_hz: float
    f0_iqr_st: float
    f0_std_st: float
    f0_slope_st_per_s: float
    f0_end_slope_st: float
    rms_db: float
    relative_rms_db: float
    dynamic_range_db: float
    rms_std_db: float
    syllable_rate_hz: float
    voiced_fraction: float
    pause_ratio: float
    brightness_db: float
    air_ratio_db: float
    clip_fraction: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EmotionCandidate:
    candidate_id: str
    emotion: str
    score: float
    start_s: float
    end_s: float
    duration_s: float
    f0_hz: Optional[float]
    f0_iqr_st: float
    f0_slope_st_per_s: float
    f0_end_slope_st: float
    rms_db: float
    dynamic_range_db: float
    syllable_rate_hz: float
    voiced_fraction: float
    pause_ratio: float
    transcript: str = ""
    start_sample: int = 0
    end_sample: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "emotion": self.emotion,
            "score": round(float(self.score), 4),
            "start_s": round(float(self.start_s), 3),
            "end_s": round(float(self.end_s), 3),
            "duration_s": round(float(self.duration_s), 3),
            "f0_hz": round(float(self.f0_hz), 1) if self.f0_hz is not None else None,
            "f0_iqr_st": round(float(self.f0_iqr_st), 3),
            "f0_slope_st_per_s": round(float(self.f0_slope_st_per_s), 3),
            "f0_end_slope_st": round(float(self.f0_end_slope_st), 3),
            "rms_db": round(float(self.rms_db), 2),
            "dynamic_range_db": round(float(self.dynamic_range_db), 2),
            "syllable_rate_hz": round(float(self.syllable_rate_hz), 2),
            "voiced_fraction": round(float(self.voiced_fraction), 3),
            "pause_ratio": round(float(self.pause_ratio), 3),
            "transcript": self.transcript,
        }


@dataclass
class MineResult:
    duration_s: float
    sample_rate: int
    segments_scanned: int
    candidates: List[EmotionCandidate] = field(default_factory=list)
    by_emotion: Dict[str, List[EmotionCandidate]] = field(default_factory=dict)
    asr_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "duration_s": round(float(self.duration_s), 3),
            "sample_rate": int(self.sample_rate),
            "segments_scanned": int(self.segments_scanned),
            "asr_used": bool(self.asr_used),
            "candidates": [c.to_dict() for c in self.candidates],
            "by_emotion": {
                emo: [c.to_dict() for c in items]
                for emo, items in self.by_emotion.items()
            },
        }


def _bell(val: float, center: float, width: float) -> float:
    return float(math.exp(-0.5 * ((float(val) - float(center)) / max(float(width), 1e-6)) ** 2))


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-x_c)))


def _resample_mono(wav: np.ndarray, orig_sr: int, target_sr: Optional[int]) -> Tuple[np.ndarray, int]:
    arr = voice_meta._to_mono_float32(wav)
    sr = int(orig_sr)
    if target_sr is None or sr <= 0 or int(target_sr) == sr or arr.size == 0:
        return arr, sr
    dst_sr = int(target_sr)
    if dst_sr <= 0:
        raise ValueError(f"target_sr phải lớn hơn 0, nhận {target_sr}")
    if sr > dst_sr:
        k = max(1, int(math.floor(sr / float(dst_sr))))
        if k > 1 and arr.size >= k:
            kernel = np.ones(k, dtype=np.float32) / float(k)
            arr = np.convolve(arr, kernel, mode="same").astype(np.float32)
    n_out = max(int(round(arr.size * dst_sr / float(sr))), 1)
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    out = np.interp(x_new, x_old, arr).astype(np.float32)
    return out, dst_sr


def _validate_positive_finite(value: float, name: str, *, allow_zero: bool = False) -> float:
    fval = float(value)
    if not math.isfinite(fval) or (fval < 0.0 if allow_zero else fval <= 0.0):
        cmp_str = ">= 0" if allow_zero else "lớn hơn 0"
        raise ValueError(f"{name} phải {cmp_str}")
    return fval


def _decode_pcm_wav_stdlib(source: Union[bytes, Path], max_duration_s: float) -> Tuple[np.ndarray, int]:
    """Decode uncompressed PCM WAV via stdlib ``wave``, checking header duration first."""
    max_dur = _validate_positive_finite(max_duration_s, "max_duration_s")
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with wave.open(stream, "rb") as w:
        nchannels = w.getnchannels()
        sampwidth = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()
        if sr <= 0 or nchannels <= 0:
            raise ValueError("file WAV không hợp lệ")
        if (nframes / float(sr)) > max_dur:
            raise ValueError(_DURATION_ERROR)
        raw = w.readframes(nframes)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        n = b.size // 3
        b = b[: n * 3].reshape(n, 3)
        signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"WAV sampwidth không hỗ trợ: {sampwidth}")

    if nchannels > 1:
        usable = (arr.size // nchannels) * nchannels
        arr = arr[:usable].reshape(-1, nchannels).mean(axis=1).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def _decode_ffmpeg_path_capped(
    exe: str,
    input_path: Path,
    target_sr: Optional[int],
    max_duration_s: float,
) -> bytes:
    """Decode audio/video file via ffmpeg ``pipe:1`` with stdout cap (no unbounded decode)."""
    cmd = [exe, "-v", "error", "-i", str(input_path), "-vn", "-sn", "-dn", "-ac", "1"]
    if target_sr is not None and int(target_sr) > 0:
        cmd.extend(["-ar", str(int(target_sr))])
    cmd.extend(["-f", "wav", "pipe:1"])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_parts: List[bytes] = []

    def _drain_stderr() -> None:
        try:
            stderr_parts.append(proc.stderr.read() if proc.stderr else b"")
        except Exception:
            stderr_parts.append(b"")

    drain = threading.Thread(target=_drain_stderr, daemon=True)
    drain.start()
    output = bytearray()
    overflow = False
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(1024 * 1024)
            if not chunk:
                break
            if len(output) + len(chunk) > MAX_FFMPEG_DECODE_BYTES:
                overflow = True
                proc.kill()
                break
            output.extend(chunk)
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired as exc:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass
        drain.join(timeout=2)
        raise ValueError("quá thời gian giải mã media bằng ffmpeg") from exc
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass
        drain.join(timeout=2)
        raise
    drain.join(timeout=2)

    if overflow:
        raise ValueError(_DURATION_ERROR)
    stderr = b"".join(stderr_parts).decode("utf-8", "replace").strip()
    if proc.returncode != 0 or not output:
        detail = f": {stderr[:300]}" if stderr else ""
        raise ValueError(f"không giải mã được media{detail}")
    return bytes(output)


def decode_media(
    source: Union[str, Path, bytes, bytearray],
    *,
    target_sr: Optional[int] = NATIVE_SR,
    max_duration_s: float = MAX_DURATION_S,
) -> Tuple[np.ndarray, int]:
    """Decode audio or video file/bytes to ``(mono_float32, sr)``.

    Enforces ``max_duration_s`` (default 600s / 10 min) from container metadata
    BEFORE buffering large media into RAM. Uses ``soundfile`` + stdlib ``wave``
    first, falling back to external ``ffprobe``/``ffmpeg`` subprocesses when
    available on ``PATH``.
    """
    max_dur = _validate_positive_finite(max_duration_s, "max_duration_s")

    try:
        import soundfile as sf  # type: ignore
    except ImportError:
        sf = None

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if not raw:
            raise ValueError("file âm thanh trống")
        # Enforce custom max_duration_s from metadata before decoding when possible
        if sf is not None:
            try:
                info = sf.info(io.BytesIO(raw), verbose=False)
                if info.frames != _SF_COUNT_MAX and info.samplerate:
                    if (info.frames / float(info.samplerate)) > max_dur:
                        raise ValueError(_DURATION_ERROR)
            except ValueError:
                raise
            except Exception:
                pass
        try:
            wav, sr = audio_formats.decode_audio(raw)
        except ValueError as exc:
            if raw[:4] == b"RIFF" and b"WAVE" in raw[:16]:
                try:
                    wav, sr = _decode_pcm_wav_stdlib(raw, max_dur)
                except ValueError:
                    raise
                except Exception:
                    raise exc
            else:
                raise
        if sr > 0 and (len(wav) / float(sr)) > max_dur:
            raise ValueError(_DURATION_ERROR)
        return _resample_mono(wav, sr, target_sr)

    path = Path(source)
    if not path.is_file():
        raise ValueError(f"không tìm thấy file media: {path}")

    # 1. Try soundfile metadata first (avoids allocating full array if > max_dur)
    sf_readable = sf is not None
    if sf is not None:
        try:
            info = sf.info(str(path), verbose=False)
            if info.frames == _SF_COUNT_MAX:
                sf_readable = False
            elif info.samplerate and (info.frames / float(info.samplerate)) > max_dur:
                raise ValueError(_DURATION_ERROR)
        except ValueError:
            raise
        except Exception:
            sf_readable = False

    if sf_readable and sf is not None:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32)
            if int(sr) > 0 and (mono.size / float(sr)) > max_dur:
                raise ValueError(_DURATION_ERROR)
            return _resample_mono(mono, int(sr), target_sr)
        except ValueError:
            raise
        except Exception:
            pass

    # 2. Stdlib wave fallback for uncompressed .wav
    if path.suffix.lower() == ".wav":
        try:
            wav, sr = _decode_pcm_wav_stdlib(path, max_dur)
            return _resample_mono(wav, sr, target_sr)
        except ValueError:
            raise
        except Exception:
            pass

    # 3. External ffprobe/ffmpeg subprocess fallback (supports mp4, mkv, mov, mp3, m4a, etc.)
    probed = audio_formats._probe_duration_ffprobe(str(path))
    if probed is not None and probed > max_dur:
        raise ValueError(_DURATION_ERROR)

    exe = shutil.which(audio_formats.FFMPEG)
    if not exe:
        raise ValueError("không giải mã được file media (và không có ffmpeg trên PATH)")

    wav_bytes = _decode_ffmpeg_path_capped(exe, path, target_sr, max_dur)
    if sf is not None:
        try:
            data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32)
        except Exception as exc:
            raise ValueError("không giải mã được file media") from exc
    else:
        mono, sr = _decode_pcm_wav_stdlib(wav_bytes, max_dur)

    if int(sr) > 0 and (mono.size / float(sr)) > max_dur:
        raise ValueError(_DURATION_ERROR)
    return _resample_mono(mono, int(sr), target_sr)


def segment_speech_clips(
    wav: np.ndarray,
    sr: int,
    *,
    min_s: float = DEFAULT_MIN_CLIP_S,
    max_s: float = DEFAULT_MAX_CLIP_S,
    min_silence_s: float = 0.25,
    silence_drop_db: float = 35.0,
) -> List[Tuple[int, int]]:
    """Segment speech audio into silence-bounded ``(start_sample, end_sample)`` clips."""
    min_s_val = _validate_positive_finite(min_s, "min_s")
    max_s_val = _validate_positive_finite(max_s, "max_s")
    if max_s_val < min_s_val:
        raise ValueError("max_s phải >= min_s")
    min_silence_val = _validate_positive_finite(min_silence_s, "min_silence_s", allow_zero=True)
    silence_drop_val = _validate_positive_finite(silence_drop_db, "silence_drop_db", allow_zero=True)
    arr = voice_meta._to_mono_float32(wav)
    if arr.size > 0:
        arr = arr - np.float32(np.mean(arr, dtype=np.float64))
    if sr <= 0 or arr.size == 0 or float(np.max(np.abs(arr))) < 1e-4:
        return []
    min_samples = max(int(round(min_s_val * sr)), 1)
    if arr.size < min_samples:
        return []

    frame_len = max(int(round(prompt_prep.FRAME_S * sr)), 1)
    db = prompt_prep._frame_db(arr, frame_len)
    n_frames = int(db.size)
    if n_frames == 0:
        return []

    speech_ref = float(np.percentile(db, 95))
    noise_floor = float(np.percentile(db, 10))
    if speech_ref < -55.0:
        return []

    thresh = max(speech_ref - silence_drop_val, -60.0)
    if (speech_ref - noise_floor) > 15.0:
        thresh = max(thresh, min(noise_floor + 6.0, speech_ref - 12.0))

    is_silence = db < thresh
    if not np.any(~is_silence):
        return []

    min_sil_frames = max(int(round(min_silence_val / prompt_prep.FRAME_S)), 1)
    sil_runs: List[Tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if is_silence[i]:
            j = i
            while j < n_frames and is_silence[j]:
                j += 1
            if (j - i) >= min_sil_frames:
                sil_runs.append((i, j))
            i = j
        else:
            i += 1

    raw_blocks: List[Tuple[int, int]] = []
    prev_end = 0
    for rs, re_ in sil_runs:
        if rs > prev_end:
            raw_blocks.append((prev_end, rs))
        prev_end = re_
    if n_frames > prev_end:
        raw_blocks.append((prev_end, n_frames))

    # Trim leading/trailing sub-threshold frames inside each block
    blocks: List[Tuple[int, int]] = []
    for fs, fe in raw_blocks:
        active = np.flatnonzero(~is_silence[fs:fe])
        if active.size == 0:
            continue
        blocks.append((fs + int(active[0]), fs + int(active[-1]) + 1))

    if not blocks:
        return []

    min_frames = max(int(round(float(min_s) / prompt_prep.FRAME_S)), 1)
    max_frames = max(int(round(float(max_s) / prompt_prep.FRAME_S)), min_frames + 1)
    merge_gap_frames = max(int(round(0.8 / prompt_prep.FRAME_S)), 1)

    # Merge adjacent short fragments across short gaps if combined <= max_frames
    merged: List[Tuple[int, int]] = [blocks[0]]
    for fs, fe in blocks[1:]:
        ps, pe = merged[-1]
        gap = fs - pe
        if gap <= merge_gap_frames and (fe - ps) <= max_frames and ((pe - ps) < min_frames or (fe - fs) < min_frames):
            merged[-1] = (ps, fe)
        else:
            merged.append((fs, fe))

    # Split overly long blocks at lowest-energy frame inside [min_frames, max_frames]
    split_blocks: List[Tuple[int, int]] = []
    for fs, fe in merged:
        cur_s = fs
        while (fe - cur_s) > max_frames:
            w_start = cur_s + min_frames
            w_end = min(cur_s + max_frames, fe - min_frames)
            if w_end < w_start:
                w_end = min(cur_s + max_frames, fe - 1)
            if w_end <= w_start:
                break
            local_min = int(np.argmin(db[w_start : w_end + 1]))
            cut = w_start + local_min
            split_blocks.append((cur_s, cut))
            cur_s = cut
            # Trim leading silence on remainder
            rem_act = np.flatnonzero(~is_silence[cur_s:fe])
            if rem_act.size == 0:
                cur_s = fe
                break
            cur_s = cur_s + int(rem_act[0])
        if fe > cur_s:
            split_blocks.append((cur_s, fe))

    max_samples = max(int(round(float(max_s) * sr)), min_samples)
    pad_samples = int(round(0.050 * sr))
    out: List[Tuple[int, int]] = []
    for fs, fe in split_blocks:
        if (fe - fs) < min_frames:
            continue
        active_ratio = float(np.count_nonzero(~is_silence[fs:fe])) / float(max(fe - fs, 1))
        if active_ratio < 0.35:
            continue
        core_s0 = fs * frame_len
        core_s1 = min(arr.size, fe * frame_len)
        if (core_s1 - core_s0) >= max_samples:
            s0 = core_s0
            s1 = core_s0 + max_samples
        else:
            extra = max_samples - (core_s1 - core_s0)
            pad_each = min(pad_samples, extra // 2)
            s0 = max(0, core_s0 - pad_each)
            s1 = min(arr.size, core_s1 + min(pad_samples, extra - (core_s0 - s0)))
            if (s1 - s0) > max_samples:
                s1 = s0 + max_samples
        if (s1 - s0) >= min_samples:
            out.append((s0, s1))
    return out


def compute_clip_acoustics(
    wav: np.ndarray,
    sr: int,
    *,
    baseline_f0_hz: Optional[float] = None,
    baseline_rms_db: Optional[float] = None,
) -> AcousticMetrics:
    """Compute pure-NumPy acoustic features for a candidate speech clip."""
    if baseline_f0_hz is not None and not math.isfinite(float(baseline_f0_hz)):
        raise ValueError("baseline_f0_hz phải là số hữu hạn")
    if baseline_rms_db is not None and not math.isfinite(float(baseline_rms_db)):
        raise ValueError("baseline_rms_db phải là số hữu hạn")
    arr = voice_meta._to_mono_float32(wav)
    if sr <= 0 or arr.size == 0:
        return AcousticMetrics(
            duration_s=0.0,
            f0_hz=0.0,
            f0_iqr_st=0.0,
            f0_std_st=0.0,
            f0_slope_st_per_s=0.0,
            f0_end_slope_st=0.0,
            rms_db=-120.0,
            relative_rms_db=0.0,
            dynamic_range_db=0.0,
            rms_std_db=0.0,
            syllable_rate_hz=0.0,
            voiced_fraction=0.0,
            pause_ratio=1.0,
            brightness_db=-80.0,
            air_ratio_db=-80.0,
            clip_fraction=0.0,
        )

    clip_fraction = float(np.mean(np.abs(arr) > 0.99))
    arr = arr - np.float32(np.mean(arr, dtype=np.float64))
    duration_s = float(arr.size) / float(sr)
    f0_stats = voice_meta.estimate_f0_stats(arr, sr, min_voiced_frames=4)
    f0_hz = float(f0_stats["median_hz"]) if f0_stats["median_hz"] is not None else 0.0
    f0_iqr_st = float(f0_stats["iqr_st"] or 0.0)
    f0_std_st = float(f0_stats["std_st"] or 0.0)
    f0_slope = float(f0_stats["slope_st_per_s"] or 0.0)
    f0_end_slope = float(f0_stats["end_slope_st"] or 0.0)
    voiced_fraction = float(f0_stats["voiced_fraction"] or 0.0)

    # 20ms / 10ms RMS envelope
    frame_len = max(int(round(0.020 * sr)), 16)
    hop = max(int(round(0.010 * sr)), 1)
    if arr.size < frame_len:
        arr_f = np.pad(arr, (0, frame_len - arr.size))
    else:
        arr_f = arr
    frames = np.lib.stride_tricks.sliding_window_view(arr_f, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(rms.max()) if rms.size else 0.0
    active_mask = rms > max(peak_rms * 0.10, 1e-4)
    active_count = int(np.count_nonzero(active_mask))
    active_fraction = float(active_count) / float(max(rms.size, 1))
    pause_ratio = float(max(0.0, min(1.0, 1.0 - active_fraction)))

    if active_count > 0:
        act_rms = rms[active_mask]
        mean_act_rms = float(np.mean(act_rms))
        rms_db = float(20.0 * math.log10(max(mean_act_rms, 1e-9)))
        act_db = 20.0 * np.log10(act_rms + 1e-9)
        dynamic_range_db = float(np.percentile(act_db, 90) - np.percentile(act_db, 10))
        rms_std_db = float(np.std(act_db))
    else:
        rms_db = -120.0
        dynamic_range_db = 0.0
        rms_std_db = 0.0

    rel_rms_db = (rms_db - float(baseline_rms_db)) if baseline_rms_db is not None else 0.0

    # Syllable-rate proxy from smoothed 10 ms RMS envelope
    kernel = np.hanning(7)
    kernel /= kernel.sum()
    env = np.convolve(rms, kernel, mode="same")
    env_thresh = 0.25 * float(env.max()) if env.size else 0.0
    min_gap = max(int(round(0.080 / (hop / float(sr)))), 2)
    peaks = 0
    last_pk = -min_gap
    for idx in range(1, max(len(env) - 1, 1)):
        if env[idx] > env_thresh and env[idx] >= env[idx - 1] and env[idx] > env[idx + 1] and (idx - last_pk) >= min_gap:
            peaks += 1
            last_pk = idx
    active_dur_s = max(active_count * (hop / float(sr)), 0.08)
    syllable_rate_hz = float(peaks) / active_dur_s

    # Spectral balance across active frames
    if active_count > 0:
        act_frames = frames[active_mask]
        if len(act_frames) > 256:
            step = max(len(act_frames) // 256, 1)
            spec_frames = act_frames[::step]
        else:
            spec_frames = act_frames
        win = np.hanning(frame_len)[None, :]
        spec = np.fft.rfft(spec_frames * win, axis=1)
        power = np.mean(np.abs(spec) ** 2, axis=0)
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        e_low = float(np.sum(power[(freqs >= 100.0) & (freqs < 400.0)])) + 1e-12
        e_pres = float(np.sum(power[(freqs >= 1500.0) & (freqs <= 4500.0)])) + 1e-12
        e_air = float(np.sum(power[(freqs > 4500.0) & (freqs <= min(10000.0, 0.48 * sr))])) + 1e-12
        e_tot = float(np.sum(power[freqs >= 60.0])) + 1e-12
        brightness_db = float(10.0 * math.log10(e_pres / e_low))
        air_ratio_db = float(10.0 * math.log10(e_air / e_tot))
    else:
        brightness_db = -80.0
        air_ratio_db = -80.0

    return AcousticMetrics(
        duration_s=duration_s,
        f0_hz=f0_hz,
        f0_iqr_st=f0_iqr_st,
        f0_std_st=f0_std_st,
        f0_slope_st_per_s=f0_slope,
        f0_end_slope_st=f0_end_slope,
        rms_db=rms_db,
        relative_rms_db=rel_rms_db,
        dynamic_range_db=dynamic_range_db,
        rms_std_db=rms_std_db,
        syllable_rate_hz=syllable_rate_hz,
        voiced_fraction=voiced_fraction,
        pause_ratio=pause_ratio,
        brightness_db=brightness_db,
        air_ratio_db=air_ratio_db,
        clip_fraction=clip_fraction,
    )


def score_emotion_candidate(
    metrics: AcousticMetrics,
    emotion: str,
    *,
    baseline_f0_hz: Optional[float] = None,
    baseline_rms_db: Optional[float] = None,
) -> float:
    """Score how well ``metrics`` match ``emotion`` in ``[0.0, 1.0]``."""
    emo = prosody.normalize_emotion_name(emotion)
    if emo is None:
        raise ValueError(f"emotion không hợp lệ: {emotion!r} (chọn một trong {EMOTIONS})")
    if baseline_f0_hz is not None and not math.isfinite(float(baseline_f0_hz)):
        raise ValueError("baseline_f0_hz phải là số hữu hạn")
    if baseline_rms_db is not None and not math.isfinite(float(baseline_rms_db)):
        raise ValueError("baseline_rms_db phải là số hữu hạn")

    if metrics.rms_db <= -100.0 or metrics.duration_s <= 0.0:
        return 0.0

    if baseline_f0_hz is not None and baseline_f0_hz > 0.0 and metrics.f0_hz > 0.0:
        rel_f0_st = 12.0 * math.log2(metrics.f0_hz / baseline_f0_hz)
    else:
        rel_f0_st = 0.0

    rel_rms = (
        metrics.rms_db - float(baseline_rms_db)
        if baseline_rms_db is not None
        else metrics.relative_rms_db
    )
    has_broadband = metrics.brightness_db > -50.0
    rate = metrics.syllable_rate_hz

    if emo == "tram":
        warmth = _sigmoid((-metrics.brightness_db - 2.0) * 0.22) if has_broadband else 0.5
        score = (
            0.35 * _sigmoid((-rel_f0_st - 0.8) * 0.8)
            + 0.20 * _sigmoid((-metrics.f0_end_slope_st + 0.3) * 1.1)
            + 0.20 * _bell(rel_rms, -2.5, 2.8)
            + 0.15 * (_bell(rate, 2.8, 1.2) if rate > 0.2 else 0.5)
            + 0.10 * warmth
        )
    elif emo == "nhan":
        dynamics = max(
            _sigmoid((metrics.f0_iqr_st - 1.2) * 0.9),
            _sigmoid((metrics.rms_std_db - 3.0) * 0.5),
            _sigmoid((metrics.dynamic_range_db - 6.0) * 0.4),
        )
        presence = (
            _sigmoid((metrics.brightness_db + 6.0) * 0.25)
            if has_broadband
            else _sigmoid((rel_rms - 1.5) * 0.6)
        )
        score = (
            0.35 * _sigmoid((rel_rms - 1.5) * 0.7)
            + 0.25 * _sigmoid((rel_f0_st - 1.0) * 0.6)
            + 0.20 * dynamics
            + 0.10 * presence
            + 0.10 * _sigmoid((1.0 - metrics.pause_ratio - 0.55) * 4.0)
        )
    elif emo == "hoi":
        score = (
            0.45 * _sigmoid((metrics.f0_end_slope_st - 0.8) * 1.4)
            + 0.25 * _sigmoid((metrics.f0_slope_st_per_s - 0.3) * 1.2)
            + 0.20 * _sigmoid((metrics.f0_iqr_st - 1.5) * 0.8)
            + 0.10 * _sigmoid((rel_f0_st + 0.5) * 0.8)
        )
    elif emo == "nhanh":
        rate_term = _sigmoid((rate - 4.0) * 1.2) if rate > 0.2 else 0.5 * _sigmoid((rel_f0_st + 0.5) * 0.7)
        score = (
            0.50 * rate_term
            + 0.25 * _sigmoid((0.25 - metrics.pause_ratio) * 8.0)
            + 0.25 * (
                0.5 * _sigmoid((rel_f0_st + 0.5) * 0.7)
                + 0.5 * _sigmoid((rel_rms + 1.0) * 0.7)
            )
        )
    elif emo == "nhe":
        rate_term = _sigmoid((3.5 - rate) * 0.9) if rate > 0.2 else 0.5
        soft_spec = (
            _sigmoid((-metrics.brightness_db - 3.0) * 0.22)
            if has_broadband
            else _sigmoid((-rel_rms - 3.0) * 0.5)
        )
        score = (
            0.40 * _sigmoid((-rel_rms - 2.0) * 0.7)
            + 0.20 * rate_term
            + 0.20 * _bell(metrics.pause_ratio, 0.28, 0.18)
            + 0.10 * _bell(metrics.f0_iqr_st, 1.0, 1.5)
            + 0.10 * soft_spec
        )
    else:  # "ke"
        rate_term = _bell(rate, 3.7, 1.3) if rate > 0.2 else 0.5
        score = (
            0.30 * _bell(rel_f0_st, 0.0, 2.5)
            + 0.25 * _bell(rel_rms, 0.0, 2.5)
            + 0.20 * rate_term
            + 0.15 * _bell(metrics.f0_end_slope_st, 0.0, 1.5)
            + 0.10 * _sigmoid((1.0 - metrics.pause_ratio - 0.65) * 4.0)
        )

    score -= min(0.35, 3.5 * metrics.clip_fraction)
    return float(max(0.0, min(1.0, score)))


def _resolve_target_emotions(emotions: Optional[Iterable[str]]) -> List[str]:
    if emotions is None:
        return list(EMOTIONS)
    resolved: List[str] = []
    for raw in emotions:
        norm = prosody.normalize_emotion_name(raw)
        if norm is None:
            raise ValueError(f"emotion không hợp lệ: {raw!r} (chọn trong {EMOTIONS})")
        if norm not in resolved:
            resolved.append(norm)
    return resolved


def mine_emotions_from_array(
    wav: np.ndarray,
    sr: int,
    *,
    top: int = DEFAULT_TOP_K,
    emotions: Optional[Sequence[str]] = None,
    min_s: float = DEFAULT_MIN_CLIP_S,
    max_s: float = DEFAULT_MAX_CLIP_S,
    transcribe: bool = True,
    asr_fn: Optional[Callable[[List[np.ndarray], int], List[str]]] = None,
    transcribe_fn: Optional[Callable[[List[np.ndarray], int], List[str]]] = None,
    max_duration_s: float = MAX_DURATION_S,
) -> MineResult:
    """Scan a mono/stereo waveform array and return ranked emotion candidates."""
    if sr <= 0:
        raise ValueError(f"sample_rate phải lớn hơn 0, nhận {sr}")
    max_dur = _validate_positive_finite(max_duration_s, "max_duration_s")
    min_s_val = _validate_positive_finite(min_s, "min_s")
    max_s_val = _validate_positive_finite(max_s, "max_s")
    if max_s_val < min_s_val:
        raise ValueError("max_s phải >= min_s")
    top_k = int(top)
    if top_k < 1:
        raise ValueError("top phải >= 1")
    target_emotions = _resolve_target_emotions(emotions)
    arr = voice_meta._to_mono_float32(wav)
    duration_s = float(arr.size) / float(sr)
    if duration_s > max_dur:
        raise ValueError(_DURATION_ERROR)

    segments = segment_speech_clips(arr, sr, min_s=min_s_val, max_s=max_s_val)
    if not segments:
        return MineResult(
            duration_s=duration_s,
            sample_rate=int(sr),
            segments_scanned=0,
            candidates=[],
            by_emotion={e: [] for e in target_emotions},
            asr_used=False,
        )

    raw_metrics = [compute_clip_acoustics(arr[s0:s1], sr) for s0, s1 in segments]
    voiced_f0s = [m.f0_hz for m in raw_metrics if m.f0_hz > 0.0]
    baseline_f0 = float(np.median(voiced_f0s)) if voiced_f0s else None
    valid_rms = [m.rms_db for m in raw_metrics if m.rms_db > -100.0]
    baseline_rms = float(np.median(valid_rms)) if valid_rms else None

    if baseline_rms is not None:
        for m in raw_metrics:
            m.relative_rms_db = m.rms_db - baseline_rms

    by_emotion: Dict[str, List[EmotionCandidate]] = {}
    for emo in target_emotions:
        scored: List[EmotionCandidate] = []
        for idx, ((s0, s1), m) in enumerate(zip(segments, raw_metrics)):
            sc = score_emotion_candidate(
                m,
                emo,
                baseline_f0_hz=baseline_f0,
                baseline_rms_db=baseline_rms,
            )
            cid = f"cand_{idx:03d}_{emo}_{uuid.uuid4().hex[:8]}"
            scored.append(
                EmotionCandidate(
                    candidate_id=cid,
                    emotion=emo,
                    score=sc,
                    start_s=float(s0) / float(sr),
                    end_s=float(s1) / float(sr),
                    duration_s=float(s1 - s0) / float(sr),
                    f0_hz=m.f0_hz if m.f0_hz > 0.0 else None,
                    f0_iqr_st=m.f0_iqr_st,
                    f0_slope_st_per_s=m.f0_slope_st_per_s,
                    f0_end_slope_st=m.f0_end_slope_st,
                    rms_db=m.rms_db,
                    dynamic_range_db=m.dynamic_range_db,
                    syllable_rate_hz=m.syllable_rate_hz,
                    voiced_fraction=m.voiced_fraction,
                    pause_ratio=m.pause_ratio,
                    transcript="",
                    start_sample=int(s0),
                    end_sample=int(s1),
                )
            )
        scored.sort(key=lambda c: (-c.score, c.start_s))
        by_emotion[emo] = scored[:top_k]

    # Flatten candidates sorted by score descending
    all_cands: List[EmotionCandidate] = []
    for emo in target_emotions:
        all_cands.extend(by_emotion[emo])
    all_cands.sort(key=lambda c: (-c.score, c.emotion, c.start_s))

    # Deduplicate winning segment bounds for single-pass batch transcription
    fn = asr_fn if asr_fn is not None else transcribe_fn
    asr_used = False
    if transcribe and all_cands:
        if fn is None and asr.is_available():
            fn = asr.transcribe
        if fn is not None:
            unique_bounds: List[Tuple[int, int]] = []
            seen_bounds = set()
            for c in all_cands:
                key = (c.start_sample, c.end_sample)
                if key not in seen_bounds:
                    seen_bounds.add(key)
                    unique_bounds.append(key)
            chunks = [arr[s0:s1] for s0, s1 in unique_bounds]
            try:
                texts = fn(chunks, sr)
            except Exception:
                texts = []
            if isinstance(texts, (list, tuple)) and len(texts) == len(unique_bounds):
                transcript_map = {
                    bounds: str(txt or "").strip()
                    for bounds, txt in zip(unique_bounds, texts)
                }
                for c in all_cands:
                    c.transcript = transcript_map.get((c.start_sample, c.end_sample), "")
                asr_used = True

    return MineResult(
        duration_s=duration_s,
        sample_rate=int(sr),
        segments_scanned=len(segments),
        candidates=all_cands,
        by_emotion=by_emotion,
        asr_used=asr_used,
    )


def mine_emotions(
    source: Union[str, Path, bytes, bytearray],
    *,
    target_sr: Optional[int] = NATIVE_SR,
    max_duration_s: float = MAX_DURATION_S,
    **kwargs,
) -> MineResult:
    """Decode ``source`` (file path or bytes) and run ``mine_emotions_from_array``."""
    wav, sr = decode_media(source, target_sr=target_sr, max_duration_s=max_duration_s)
    return mine_emotions_from_array(wav, sr, max_duration_s=max_duration_s, **kwargs)


def slice_candidate_wav_bytes(
    wav: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    *,
    target_sr: int = NATIVE_SR,
) -> bytes:
    """Slice ``[start_s, end_s]`` from ``wav`` and return PCM_16 RIFF/WAVE bytes."""
    arr = voice_meta._to_mono_float32(wav)
    if sr <= 0:
        raise ValueError(f"sr phải lớn hơn 0, nhận {sr}")
    start_f = float(start_s)
    end_f = float(end_s)
    if not (math.isfinite(start_f) and math.isfinite(end_f)) or end_f <= start_f:
        raise ValueError("khoảng thời gian cắt không hợp lệ")
    s0 = max(0, int(round(start_f * sr)))
    s1 = min(arr.size, int(round(end_f * sr)))
    if s1 <= s0:
        raise ValueError("khoảng thời gian cắt không hợp lệ")
    seg, out_sr = _resample_mono(arr[s0:s1], sr, target_sr)
    peak = float(np.max(np.abs(seg))) if seg.size else 0.0
    if peak > 0.99:
        seg = (seg * (0.99 / peak)).astype(np.float32)

    try:
        import soundfile as sf  # type: ignore

        buf = io.BytesIO()
        sf.write(buf, seg, out_sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    except ImportError:
        pcm = np.clip(np.rint(seg * 32767.0), -32768, 32767).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(out_sr))
            w.writeframes(pcm)
        return buf.getvalue()
