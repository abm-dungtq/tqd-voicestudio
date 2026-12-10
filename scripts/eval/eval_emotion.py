#!/usr/bin/env python3
"""Acoustic & Listening Benchmark Gate for tqd-voicestudio v0.4 (Expressive Storytelling).

Compares pre-v0.4 baseline (commit ``5001565`` in an isolated temporary git worktree)
against current v0.4 expressive synthesis across:
  - 3 Vietnamese scenarios: ``story``, ``youtube``, ``podcast``
  - 3 voices: Emotion Bank ``vnavc-spk88`` (mined from vnavc_sample spk88),
    1-clip studio male ``Đinh-Quyết``, and 1-clip studio female ``Nhã-Uyên``
  - 6 matched single-emotion probe clauses (``ke``, ``tram``, ``nhan``, ``hoi``, ``nhanh``, ``nhe``)

Pure metric, tag-stripping, threshold-gate, and report-rendering functions are
importable without loading PyTorch, Transformers, or ViZipVoice models.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if "--worker-synth" not in sys.argv:
    if not sys.path or sys.path[0] != str(REPO):
        if str(REPO) in sys.path:
            sys.path.remove(str(REPO))
        sys.path.insert(0, str(REPO))
    from vizipvoice_addons import emotion_miner, pauses, prosody, voice_meta
else:
    emotion_miner = None  # type: ignore[assignment]
    pauses = None  # type: ignore[assignment]
    prosody = None  # type: ignore[assignment]
    voice_meta = None  # type: ignore[assignment]

NATIVE_SR = 24000
ASR_SR = 16000
SEED = 666
FAIL_CER = 0.20
V03_COMMIT = "5001565"
DEFAULT_INTENSITY = 0.7

DEFAULT_OUT_DIR = REPO / "outputs" / "eval_emotion"
DEFAULT_VOICES_DIR = Path(r"D:\TTS\tmp\v04_eval\voices")
DEFAULT_WORKTREE_DIR = Path(r"D:\TTS\tmp\v03_worktree")
DEFAULT_TMP_ROOT = Path(r"D:\TTS\tmp\v04_eval")
DEFAULT_MODEL_DIR = Path(r"D:\TTS\models\ViZipvoice")
DEFAULT_CT2_DIR = Path(r"D:\TTS\models\phowhisper-small-ct2")
DEFAULT_HF_HOME = Path(r"D:\TTS\.hf-cache")
DEFAULT_MANIFEST = Path(r"D:\TTS\datasets\vnavc_sample\manifest.jsonl")

EQUIV_WORDS = {"ngàn": "nghìn", "linh": "lẻ", "mốt": "một", "tư": "bốn", "lăm": "năm"}

SCENARIOS: List[Dict[str, str]] = [
    {
        "id": "story",
        "title": "Kể chuyện / Sách nói",
        "preset": "story",
        "text": (
            "[kể] Đêm ấy, cơn mưa đầu mùa trút xuống mái ngói cũ kỹ nơi cuối làng. "
            "[pause:0.6] "
            "[emo:tram:0.85] Bà Tư ngồi lặng bên ngọn đèn dầu leo lét, lắng nghe tiếng gió lùa qua khe cửa gỗ. [/emo] "
            "[nhanh] Bỗng ngoài ngõ có tiếng bước chân dồn dập chạy tới, gõ cửa thình thịch! "
            "[hỏi] Ai lại tìm đến nhà bà vào giờ khuya khoắt thế này? "
            "[pause:0.8] "
            "[nhấn] Mở cánh cửa ra, người đứng trước mặt bà chính là đứa cháu trai đi xa suốt năm năm trời. "
            "[nhẹ] Bà run rẩy đưa tay chạm vào vai cháu, nghẹn ngào chẳng nói nên lời."
        ),
    },
    {
        "id": "youtube",
        "title": "YouTube / Kiến thức / Review",
        "preset": "youtube",
        "text": (
            "[nhanh] Chào mừng các bạn đã quay trở lại với kênh đánh giá công nghệ thực tế! "
            "[pause:0.5] "
            "[kể] Hôm nay mình sẽ thử nghiệm chiếc máy quay 4K kết nối USB-C với thời lượng pin 30 giờ và bộ nhớ 512 GB. "
            "[hỏi] Liệu mức giá 2,5 triệu đồng có thực sự xứng đáng với chất lượng hình ảnh của nó không? "
            "[pause:0.6] "
            "[emo:nhan:0.85] Điểm ăn tiền nhất chính là khả năng lọc tạp âm tích hợp AI giảm tới 42 phần trăm tiếng gió! [/emo] "
            "[trầm] Tuy nhiên, thân máy hơi ấm lên nếu bạn quay liên tục quá 3 tiếng đồng hồ. "
            "[nhẹ] Nếu chỉ ghi hình nhẹ nhàng trong phòng làm việc, chiếc máy này vẫn rất ổn định."
        ),
    },
    {
        "id": "podcast",
        "title": "Podcast / Tâm sự",
        "preset": "podcast",
        "text": (
            "[trầm] Có bao giờ bạn ngồi một mình vào cuối tuần, nhìn dòng xe cộ lướt qua ô cửa sổ và tự hỏi mình đang chạy theo điều gì? "
            "[pause:0.7] "
            "[kể] Trong tập podcast tối nay, chúng ta cùng trò chuyện về nghệ thuật sống chậm giữa thành phố vội vã. "
            "[nhẹ] Đôi khi, buông bỏ một lịch trình dày đặc lại giúp tâm trí ta nhẹ nhõm hơn rất nhiều. "
            "[pause:0.5] "
            "[emo:nhanh:0.75] Chỉ cần dành 15 phút mỗi sáng để đi bộ và hít thở sâu, năng lượng cả ngày đã khác hẳn! [/emo] "
            "[hỏi] Vậy hôm nay bạn đã dành cho bản thân một khoảng lặng nào chưa? "
            "[nhấn] Hãy nhớ rằng, chăm sóc sức khỏe tinh thần chính là nền tảng quan trọng nhất."
        ),
    },
]

_MATCHED_PROBE_TEXT = (
    "Buổi chiều hôm ấy, chúng tôi cùng nhau đi dạo dọc theo bờ sông lộng gió."
)
PROBE_CLAUSES: Dict[str, str] = {
    "ke": _MATCHED_PROBE_TEXT,
    "tram": _MATCHED_PROBE_TEXT,
    "nhan": _MATCHED_PROBE_TEXT,
    "hoi": _MATCHED_PROBE_TEXT,
    "nhanh": _MATCHED_PROBE_TEXT,
    "nhe": _MATCHED_PROBE_TEXT,
}

# Grounded thresholds anchored prior to GPU benchmark execution:
# - CER: v0.4 should not degrade intelligibility beyond +0.015 over v0.3 baseline (or > 0.12 abs).
# - WavLM speaker similarity: 1-clip keeps exact prompt (drop <= 0.025); Emotion Bank uses distinct
#   emotional prompt clips of the same speaker (drop <= 0.060); overall drop <= 0.040.
# - Prosody differentiation: derived from prosody.STYLE_SPECS at intensity=0.7
#   (nhan +1.47 dB vs nhe -2.45 dB -> ~3.9 dB nominal delta; story-scaled nhanh 1.0524x vs nhe 0.8930x -> ~1.18x speed ratio)
#   requiring clear gains over v0.3 baseline for BOTH Emotion Bank and 1-clip voices, plus >= 2.5 dB
#   nhan-vs-nhe span loudness contrast inside -16 LUFS normalized full scenarios.
# - Speaker-tone preservation: zero pitch-shift keeps same-speaker F0 spread bounded across emotions.
# - Pause realization: explicit [pause:0.5..0.8] (total 1.1..1.4s scripted) + emotion transitions
#   must produce >= 3 pauses >= 100ms, max pause >= 450ms, and total pause >= 1.5s.
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "max_cer_regression": 0.015,
    "max_abs_cer": 0.12,
    "max_fail_rate_regression": 0.05,
    "max_sim_drop_all": 0.040,
    "max_sim_drop_1clip": 0.025,
    "max_sim_drop_emotion_bank": 0.060,
    "min_probe_nhan_nhe_rms_delta_db": 2.5,
    "min_probe_nhan_nhe_rms_gain_over_v03_db": 2.0,
    "min_probe_nhanh_nhe_wps_ratio": 1.10,
    "min_probe_nhanh_nhe_wps_ratio_gain_over_v03": 0.08,
    "min_scenario_span_nhan_nhe_rms_db": 2.5,
    "max_probe_f0_spread_1clip_hz": 35.0,
    "max_probe_f0_spread_emotion_bank_hz": 60.0,
    "min_scenario_pause_count": 3.0,
    "min_scenario_pause_max_ms": 450.0,
    "min_scenario_pause_total_s": 1.5,
    "max_clip_fraction": 0.005,
}


def _canon(text: str) -> str:
    return " ".join(EQUIV_WORDS.get(w, w) for w in text.split())


def strip_emotion_tags_keep_pauses(text: str) -> str:
    """Strip v0.4 emotion tags for fair v0.3 baseline synthesis while keeping pause/voice tags."""
    parts = prosody._CANDIDATE_TAG_SPLIT_RE.split(text or "")
    out: List[str] = []
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("[") and tok.endswith("]"):
            classified = prosody._classify_tag(tok)
            if classified is not None:
                kind = classified[0]
                if kind == "pause_ms":
                    ms = int(classified[1])
                    if prosody._PAUSE_COLON_RE.match(prosody._nfc(tok)):
                        out.append(tok)
                    else:
                        out.append(f"[pause:{ms / 1000.0:.3f}]")
                elif kind == "voice_skip":
                    out.append(tok)
                else:
                    out.append(" ")
                continue
        out.append(tok)
    joined = "".join(out)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    joined = re.sub(r"\s+([,.;:!?])", r"\1", joined)
    return joined.strip()


def strip_all_tags(text: str) -> str:
    """Strip all recognized emotion, pause, and voice tags for ASR CER reference."""
    return prosody.strip_tags(text)


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text or "", flags=re.UNICODE))


def plan_v04_span_metadata(
    text: str,
    *,
    default_style: str = "auto",
    preset: Optional[str] = "story",
    intensity: float = DEFAULT_INTENSITY,
    text_preprocessor: Optional[Callable[[str], str]] = None,
    sentence_splitter: Optional[Callable[[str], List[str]]] = None,
    chunker_fn: Optional[Callable[[List[str]], List[str]]] = None,
    chunker_mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Mirror _synthesize_runs + synthesize_tensor span grouping to align segments with emotion tags."""
    parts = pauses.split_pauses(text)
    open_stack: List[Tuple[str, str, float]] = []
    spans_meta: List[Dict[str, Any]] = []

    for kind, value in parts:
        if kind == "pause":
            continue
        if not prosody.has_speakable_text(value):
            open_stack = prosody.extract_open_emotion_stack(
                value, open_stack, default_intensity=float(intensity)
            )
            continue

        effective_value = prosody.prepend_emotion_stack(value, open_stack)
        open_stack = prosody.extract_open_emotion_stack(
            value, open_stack, default_intensity=float(intensity)
        )
        clauses = prosody.parse_expressive_script(
            effective_value,
            default_style=default_style,
            preset=preset,
            intensity=float(intensity),
            normalizer=text_preprocessor,
            sentence_splitter=sentence_splitter,
            chunker_fn=chunker_fn,
            chunker_mode=chunker_mode,
        )
        part_spans: List[Dict[str, Any]] = []
        for clause in clauses:
            if (
                part_spans
                and part_spans[-1]["style"] == clause.style
                and abs(part_spans[-1]["intensity"] - clause.intensity) < 1e-6
                and abs(part_spans[-1]["speed_mult"] - clause.speed_mult) < 1e-6
                and abs(part_spans[-1]["gain_db"] - clause.gain_db) < 1e-6
                and part_spans[-1]["eq_profile"] == clause.eq_profile
                and part_spans[-1]["paragraph_idx"] == clause.paragraph_idx
                and part_spans[-1]["pause_after_ms"] <= 360
                and clause.pause_before_ms <= 0
                and (_count_words(part_spans[-1]["text"]) + _count_words(clause.text) <= 60)
                and (len(part_spans[-1]["text"]) + 1 + len(clause.text) <= 450)
            ):
                part_spans[-1]["text"] = f"{part_spans[-1]['text']} {clause.text}"
                part_spans[-1]["pause_after_ms"] = clause.pause_after_ms
            else:
                part_spans.append(
                    {
                        "text": clause.text,
                        "style": clause.style,
                        "intensity": round(float(clause.intensity), 4),
                        "speed_mult": float(clause.speed_mult),
                        "gain_db": float(clause.gain_db),
                        "eq_profile": clause.eq_profile,
                        "paragraph_idx": int(clause.paragraph_idx),
                        "pause_after_ms": int(clause.pause_after_ms),
                    }
                )
        spans_meta.extend(part_spans)
    return spans_meta


def detect_pauses(
    wav: np.ndarray,
    sr: int,
    *,
    min_pause_ms: float = 100.0,
    silence_drop_db: float = 35.0,
    min_thresh_db: float = -50.0,
) -> Dict[str, Any]:
    """Detect internal silent pauses >= ``min_pause_ms`` between first and last active frames."""
    arr = voice_meta._to_mono_float32(wav)
    if sr <= 0 or arr.size == 0:
        return {
            "pause_count": 0,
            "pause_total_s": 0.0,
            "pause_mean_ms": 0.0,
            "pause_max_ms": 0.0,
            "active_speech_s": 0.0,
            "pauses_ms": [],
        }

    frame_len = max(int(round(0.020 * sr)), 16)
    hop = max(int(round(0.010 * sr)), 1)
    hop_s = hop / float(sr)
    if arr.size < frame_len:
        arr = np.pad(arr, (0, frame_len - arr.size))
    frames = np.lib.stride_tricks.sliding_window_view(arr, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)
    peak_db = float(np.max(rms_db)) if rms_db.size else -120.0
    if peak_db < -90.0:
        return {
            "pause_count": 0,
            "pause_total_s": 0.0,
            "pause_mean_ms": 0.0,
            "pause_max_ms": 0.0,
            "active_speech_s": 0.0,
            "pauses_ms": [],
        }

    thresh_db = max(peak_db - float(silence_drop_db), float(min_thresh_db))
    active = rms_db >= thresh_db
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        return {
            "pause_count": 0,
            "pause_total_s": 0.0,
            "pause_mean_ms": 0.0,
            "pause_max_ms": 0.0,
            "active_speech_s": 0.0,
            "pauses_ms": [],
        }

    active_speech_s = float(active_idx.size) * hop_s
    first = int(active_idx[0])
    last = int(active_idx[-1])
    pauses_ms: List[float] = []
    run = 0
    for is_act in active[first : last + 1]:
        if not is_act:
            run += 1
        elif run > 0:
            dur_ms = run * hop_s * 1000.0
            if dur_ms >= float(min_pause_ms):
                pauses_ms.append(round(dur_ms, 1))
            run = 0

    pause_total_s = round(sum(pauses_ms) / 1000.0, 4)
    pause_mean_ms = round(float(np.mean(pauses_ms)), 1) if pauses_ms else 0.0
    pause_max_ms = round(float(max(pauses_ms)), 1) if pauses_ms else 0.0
    return {
        "pause_count": len(pauses_ms),
        "pause_total_s": pause_total_s,
        "pause_mean_ms": pause_mean_ms,
        "pause_max_ms": pause_max_ms,
        "active_speech_s": round(active_speech_s, 4),
        "pauses_ms": pauses_ms,
    }


def analyze_utterance_acoustics(
    wav: np.ndarray,
    sr: int,
    *,
    text: str = "",
    baseline_f0_hz: Optional[float] = None,
    baseline_rms_db: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute pure-NumPy YIN F0, RMS dynamics, speech rate, and pause metrics."""
    arr = voice_meta._to_mono_float32(wav)
    f0_stats = voice_meta.estimate_f0_stats(arr, sr, min_voiced_frames=4)
    clip_m = emotion_miner.compute_clip_acoustics(
        arr, sr, baseline_f0_hz=baseline_f0_hz, baseline_rms_db=baseline_rms_db
    )
    pause_m = detect_pauses(arr, sr)
    clean_text = strip_all_tags(text)
    word_count = _count_words(clean_text)
    active_s = float(pause_m["active_speech_s"])
    dur_s = float(clip_m.duration_s)
    word_rate_wps = round(word_count / active_s, 4) if (word_count > 0 and active_s > 0.0) else 0.0
    total_word_rate_wps = (
        round(word_count / dur_s, 4) if (word_count > 0 and active_s > 0.0 and dur_s > 0.0) else 0.0
    )

    return {
        "duration_s": round(dur_s, 4),
        "active_speech_s": round(active_s, 4),
        "f0_median_hz": _round_opt(f0_stats["median_hz"], 2),
        "f0_mean_hz": _round_opt(f0_stats["mean_hz"], 2),
        "f0_std_hz": _round_opt(f0_stats["std_hz"], 2),
        "f0_iqr_hz": _round_opt(f0_stats["iqr_hz"], 2),
        "f0_iqr_st": round(float(clip_m.f0_iqr_st), 3),
        "f0_std_st": round(float(clip_m.f0_std_st), 3),
        "f0_slope_st_per_s": round(float(clip_m.f0_slope_st_per_s), 3),
        "f0_end_slope_st": round(float(clip_m.f0_end_slope_st), 3),
        "voiced_fraction": round(float(clip_m.voiced_fraction), 4),
        "rms_db": round(float(clip_m.rms_db), 3),
        "relative_rms_db": round(float(clip_m.relative_rms_db), 3),
        "rms_std_db": round(float(clip_m.rms_std_db), 3),
        "dynamic_range_db": round(float(clip_m.dynamic_range_db), 3),
        "brightness_db": round(float(clip_m.brightness_db), 3),
        "air_ratio_db": round(float(clip_m.air_ratio_db), 3),
        "syllable_rate_hz": round(float(clip_m.syllable_rate_hz), 4),
        "word_rate_wps": word_rate_wps,
        "total_word_rate_wps": total_word_rate_wps,
        "word_count": word_count,
        "pause_count": int(pause_m["pause_count"]),
        "pause_total_s": float(pause_m["pause_total_s"]),
        "pause_mean_ms": float(pause_m["pause_mean_ms"]),
        "pause_max_ms": float(pause_m["pause_max_ms"]),
        "pause_ratio": round(float(clip_m.pause_ratio), 4),
        "clip_fraction": round(float(clip_m.clip_fraction), 6),
    }


def _round_opt(val: Optional[float], digits: int) -> Optional[float]:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


def _mean_opt(values: Iterable[Optional[float]], digits: int = 4) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(float(np.mean(clean)), digits)


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate utterance or probe rows into summary statistics."""
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for key in (
        "cer",
        "sim",
        "duration_s",
        "active_speech_s",
        "f0_median_hz",
        "f0_std_hz",
        "f0_iqr_hz",
        "f0_iqr_st",
        "f0_std_st",
        "f0_end_slope_st",
        "rms_db",
        "rms_std_db",
        "dynamic_range_db",
        "brightness_db",
        "syllable_rate_hz",
        "word_rate_wps",
        "total_word_rate_wps",
        "pause_count",
        "pause_total_s",
        "pause_mean_ms",
        "pause_max_ms",
        "clip_fraction",
    ):
        val = _mean_opt((r.get(key) for r in rows), digits=4)
        if val is not None:
            out[f"mean_{key}" if key in ("cer", "sim") else key] = val
    if any("cer" in r for r in rows):
        cers = [float(r["cer"]) for r in rows if r.get("cer") is not None]
        if cers:
            out["median_cer"] = round(float(np.median(cers)), 4)
            out["fail_rate"] = round(float(np.mean([c > FAIL_CER for c in cers])), 4)
    return out


def compute_cross_emotion_deltas(per_emotion_metrics: Mapping[str, Mapping[str, Any]]) -> Dict[str, Optional[float]]:
    """Compute cross-emotion acoustic contrast deltas and F0 spread across styles."""
    def _get(emo: str, field: str) -> Optional[float]:
        row = per_emotion_metrics.get(emo)
        if not row:
            return None
        v = row.get(field)
        return float(v) if v is not None and math.isfinite(float(v)) else None

    nhan_rms = _get("nhan", "rms_db")
    nhe_rms = _get("nhe", "rms_db")
    nhan_minus_nhe_rms = (
        round(nhan_rms - nhe_rms, 3) if nhan_rms is not None and nhe_rms is not None else None
    )

    nhanh_syl = _get("nhanh", "syllable_rate_hz")
    nhe_syl = _get("nhe", "syllable_rate_hz")
    tram_syl = _get("tram", "syllable_rate_hz")
    nhanh_over_nhe_syl = (
        round(nhanh_syl / nhe_syl, 4) if nhanh_syl and nhe_syl and nhe_syl > 0 else None
    )
    nhanh_over_tram_syl = (
        round(nhanh_syl / tram_syl, 4) if nhanh_syl and tram_syl and tram_syl > 0 else None
    )

    nhanh_wps = _get("nhanh", "word_rate_wps")
    nhe_wps = _get("nhe", "word_rate_wps")
    tram_wps = _get("tram", "word_rate_wps")
    nhanh_over_nhe_wps = (
        round(nhanh_wps / nhe_wps, 4) if nhanh_wps and nhe_wps and nhe_wps > 0 else None
    )
    nhanh_over_tram_wps = (
        round(nhanh_wps / tram_wps, 4) if nhanh_wps and tram_wps and tram_wps > 0 else None
    )

    nhanh_tot_wps = _get("nhanh", "total_word_rate_wps")
    nhe_tot_wps = _get("nhe", "total_word_rate_wps")
    nhanh_over_nhe_tot_wps = (
        round(nhanh_tot_wps / nhe_tot_wps, 4)
        if nhanh_tot_wps and nhe_tot_wps and nhe_tot_wps > 0
        else None
    )

    f0_vals = [
        float(m["f0_median_hz"])
        for m in per_emotion_metrics.values()
        if m.get("f0_median_hz") is not None and math.isfinite(float(m["f0_median_hz"]))
    ]
    f0_spread_hz = round(max(f0_vals) - min(f0_vals), 2) if len(f0_vals) >= 2 else None
    f0_mean_hz = round(float(np.mean(f0_vals)), 2) if f0_vals else None

    rms_vals = [
        float(m["rms_db"])
        for m in per_emotion_metrics.values()
        if m.get("rms_db") is not None and math.isfinite(float(m["rms_db"]))
    ]
    rms_span_db = round(max(rms_vals) - min(rms_vals), 3) if len(rms_vals) >= 2 else None

    hoi_slope = _get("hoi", "f0_end_slope_st")
    tram_slope = _get("tram", "f0_end_slope_st")
    hoi_minus_tram_slope = (
        round(hoi_slope - tram_slope, 3)
        if hoi_slope is not None and tram_slope is not None
        else None
    )

    return {
        "nhan_minus_nhe_rms_db": nhan_minus_nhe_rms,
        "nhanh_over_nhe_syl_ratio": nhanh_over_nhe_syl,
        "nhanh_over_tram_syl_ratio": nhanh_over_tram_syl,
        "nhanh_over_nhe_wps_ratio": nhanh_over_nhe_wps,
        "nhanh_over_nhe_tot_wps_ratio": nhanh_over_nhe_tot_wps,
        "nhanh_over_tram_wps_ratio": nhanh_over_tram_wps,
        "f0_spread_hz": f0_spread_hz,
        "f0_median_mean_hz": f0_mean_hz,
        "rms_span_db": rms_span_db,
        "hoi_minus_tram_end_slope_st": hoi_minus_tram_slope,
    }


def evaluate_benchmark_gate(
    summary: Mapping[str, Any],
    thresholds: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate grounded PASS/FAIL gate checks from v0.3 baseline vs v0.4 expressive summary."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items()})

    checks: List[Dict[str, Any]] = []

    def _add(name: str, group: str, passed: bool, actual: Any, rule: str, detail: str) -> None:
        checks.append(
            {
                "name": name,
                "group": group,
                "passed": bool(passed),
                "actual": actual,
                "rule": rule,
                "detail": detail,
            }
        )

    v03_all = summary["v03"]["all"]
    v04_all = summary["v04"]["all"]
    v03_cer = float(v03_all["mean_cer"])
    v04_cer = float(v04_all["mean_cer"])
    cer_delta = round(v04_cer - v03_cer, 4)
    _add(
        "cer_non_degradation",
        "intelligibility",
        (
            math.isfinite(cer_delta)
            and math.isfinite(v04_cer)
            and cer_delta <= th["max_cer_regression"]
            and v04_cer <= th["max_abs_cer"]
        ),
        {"v03_cer": v03_all["mean_cer"], "v04_cer": v04_all["mean_cer"], "delta": cer_delta},
        f"v04_cer <= v03_cer + {th['max_cer_regression']:.3f} and v04_cer <= {th['max_abs_cer']:.2f}",
        f"v0.3={v03_cer:.4f}, v0.4={v04_cer:.4f} (delta {cer_delta:+.4f})",
    )
    v03_fail = float(v03_all["fail_rate"])
    v04_fail = float(v04_all["fail_rate"])
    fail_delta = round(v04_fail - v03_fail, 4)
    _add(
        "fail_rate_non_degradation",
        "intelligibility",
        math.isfinite(fail_delta) and fail_delta <= th["max_fail_rate_regression"],
        {"v03_fail": v03_all["fail_rate"], "v04_fail": v04_all["fail_rate"], "delta": fail_delta},
        f"v04_fail_rate <= v03_fail_rate + {th['max_fail_rate_regression']:.2f}",
        f"v0.3={v03_fail:.4f}, v0.4={v04_fail:.4f} (delta {fail_delta:+.4f})",
    )

    # Speaker similarity checks (overall + 1-clip + Emotion Bank)
    v03_sim = float(v03_all["mean_sim"])
    v04_sim = float(v04_all["mean_sim"])
    sim_drop_all = round(v03_sim - v04_sim, 4)
    _add(
        "speaker_sim_overall",
        "speaker_identity",
        math.isfinite(sim_drop_all) and sim_drop_all <= th["max_sim_drop_all"],
        {"v03_sim": v03_all["mean_sim"], "v04_sim": v04_all["mean_sim"], "drop": sim_drop_all},
        f"v04_sim >= v03_sim - {th['max_sim_drop_all']:.3f}",
        f"v0.3={v03_sim:.4f}, v0.4={v04_sim:.4f} (drop {sim_drop_all:+.4f})",
    )

    for vgroup, limit_key in (
        ("emotion_bank", "max_sim_drop_emotion_bank"),
        ("one_clip", "max_sim_drop_1clip"),
    ):
        b_g = summary["v03"].get("by_voice_group", {}).get(vgroup)
        c_g = summary["v04"].get("by_voice_group", {}).get(vgroup)
        if b_g and c_g and b_g.get("mean_sim") is not None and c_g.get("mean_sim") is not None:
            b_sim = float(b_g["mean_sim"])
            c_sim = float(c_g["mean_sim"])
            drop = round(b_sim - c_sim, 4)
            _add(
                f"speaker_sim_{vgroup}",
                "speaker_identity",
                math.isfinite(drop) and drop <= th[limit_key],
                {"v03_sim": b_g["mean_sim"], "v04_sim": c_g["mean_sim"], "drop": drop},
                f"v04_sim >= v03_sim - {th[limit_key]:.3f}",
                f"[{vgroup}] v0.3={b_sim:.4f}, v0.4={c_sim:.4f} (drop {drop:+.4f})",
            )
        else:
            _add(
                f"speaker_sim_{vgroup}",
                "speaker_identity",
                False,
                None,
                f"v04_sim >= v03_sim - {th[limit_key]:.3f}",
                f"missing voice group {vgroup}",
            )

    # Scenario macro loudness contrast (nhan vs nhe span RMS inside -16 LUFS utterances)
    span_nhan_nhe = summary["v04"].get("scenario_span_deltas", {}).get("nhan_minus_nhe_rms_db")
    _add(
        "scenario_span_nhan_nhe_rms",
        "prosody",
        (
            span_nhan_nhe is not None
            and math.isfinite(float(span_nhan_nhe))
            and float(span_nhan_nhe) >= th["min_scenario_span_nhan_nhe_rms_db"]
        ),
        {"nhan_minus_nhe_rms_db": span_nhan_nhe},
        f"v04_scenario_span(nhan - nhe) >= {th['min_scenario_span_nhan_nhe_rms_db']:.1f} dB",
        f"v0.4 scenario span nhan - nhe = {span_nhan_nhe} dB",
    )

    # Probe contrast & tone preservation for BOTH Emotion Bank and 1-clip voices
    for vgroup, f0_key in (
        ("emotion_bank", "max_probe_f0_spread_emotion_bank_hz"),
        ("one_clip", "max_probe_f0_spread_1clip_hz"),
    ):
        b_deltas = summary["v03"].get("probe_deltas_by_voice_group", {}).get(vgroup)
        c_deltas = summary["v04"].get("probe_deltas_by_voice_group", {}).get(vgroup)
        if not (b_deltas and c_deltas):
            _add(
                f"probe_present_{vgroup}",
                "prosody",
                False,
                None,
                "probe deltas present",
                f"missing probe deltas for {vgroup}",
            )
            continue

        b_rms_d = b_deltas.get("nhan_minus_nhe_rms_db")
        c_rms_d = c_deltas.get("nhan_minus_nhe_rms_db")
        rms_gain = (
            round(float(c_rms_d) - float(b_rms_d), 3)
            if c_rms_d is not None and b_rms_d is not None
            else None
        )
        rms_ok = (
            c_rms_d is not None
            and rms_gain is not None
            and math.isfinite(float(c_rms_d))
            and math.isfinite(float(rms_gain))
            and float(c_rms_d) >= th["min_probe_nhan_nhe_rms_delta_db"]
            and float(rms_gain) >= th["min_probe_nhan_nhe_rms_gain_over_v03_db"]
        )
        _add(
            f"probe_nhan_nhe_rms_{vgroup}",
            "prosody",
            rms_ok,
            {"v03": b_rms_d, "v04": c_rms_d, "gain_over_v03": rms_gain},
            (
                f"v04 >= {th['min_probe_nhan_nhe_rms_delta_db']:.1f} dB and "
                f"v04 - v03 >= {th['min_probe_nhan_nhe_rms_gain_over_v03_db']:.1f} dB"
            ),
            f"[{vgroup}] v0.3={b_rms_d} dB, v0.4={c_rms_d} dB (gain {rms_gain} dB)",
        )

        b_wps_r = b_deltas.get("nhanh_over_nhe_wps_ratio")
        c_wps_r = c_deltas.get("nhanh_over_nhe_wps_ratio")
        wps_gain = (
            round(float(c_wps_r) - float(b_wps_r), 4)
            if c_wps_r is not None and b_wps_r is not None
            else None
        )
        wps_ok = (
            c_wps_r is not None
            and wps_gain is not None
            and math.isfinite(float(c_wps_r))
            and math.isfinite(float(wps_gain))
            and float(c_wps_r) >= th["min_probe_nhanh_nhe_wps_ratio"]
            and float(wps_gain) >= th["min_probe_nhanh_nhe_wps_ratio_gain_over_v03"]
        )
        _add(
            f"probe_nhanh_nhe_rate_{vgroup}",
            "prosody",
            wps_ok,
            {"v03": b_wps_r, "v04": c_wps_r, "gain_over_v03": wps_gain},
            (
                f"v04 >= {th['min_probe_nhanh_nhe_wps_ratio']:.2f}x and "
                f"v04 - v03 >= {th['min_probe_nhanh_nhe_wps_ratio_gain_over_v03']:.2f}"
            ),
            f"[{vgroup}] v0.3={b_wps_r}x, v0.4={c_wps_r}x (gain {wps_gain})",
        )

        # Tone preservation (bounded F0 spread across emotions per speaker)
        spread_vals = [
            float(d["f0_spread_hz"])
            for vname, d in summary["v04"].get("probe_deltas_by_voice", {}).items()
            if summary.get("voice_groups", {}).get(vname) == vgroup
            and d.get("f0_spread_hz") is not None
        ]
        all_finite = bool(spread_vals) and all(math.isfinite(x) for x in spread_vals)
        max_spread = round(max(spread_vals), 2) if all_finite else None
        _add(
            f"tone_preservation_f0_spread_{vgroup}",
            "speaker_identity",
            all_finite and max_spread is not None and max_spread <= th[f0_key],
            {"max_f0_spread_hz": max_spread, "per_voice": spread_vals},
            f"max_f0_spread_hz <= {th[f0_key]:.1f} Hz",
            (
                f"[{vgroup}] max F0 spread={max_spread} Hz (limit {th[f0_key]:.1f} Hz)"
                if all_finite
                else f"[{vgroup}] invalid/missing F0 spread values"
            ),
        )

    # Pause realization & clipping safety
    p_cnt = float(v04_all.get("pause_count", 0.0))
    p_max = float(v04_all.get("pause_max_ms", 0.0))
    p_tot = float(v04_all.get("pause_total_s", 0.0))
    _add(
        "pause_realization",
        "pauses",
        (
            all(math.isfinite(x) for x in (p_cnt, p_max, p_tot))
            and p_cnt >= th["min_scenario_pause_count"]
            and p_max >= th["min_scenario_pause_max_ms"]
            and p_tot >= th["min_scenario_pause_total_s"]
        ),
        {
            "pause_count": p_cnt,
            "pause_max_ms": p_max,
            "v03_pause_total_s": v03_all.get("pause_total_s"),
            "v04_pause_total_s": p_tot,
        },
        (
            f"pause_count >= {th['min_scenario_pause_count']:.1f}, "
            f"pause_max_ms >= {th['min_scenario_pause_max_ms']:.0f} ms, "
            f"pause_total_s >= {th['min_scenario_pause_total_s']:.2f}s"
        ),
        (
            f"count={p_cnt:.2f}, max={p_max:.1f} ms, "
            f"total v0.3={v03_all.get('pause_total_s', 0):.3f}s -> v0.4={p_tot:.3f}s"
        ),
    )

    clip_val = float(v04_all.get("clip_fraction", 0.0))
    clip_max = max(clip_val, 0.0) if math.isfinite(clip_val) else clip_val
    _add(
        "no_clipping",
        "safety",
        math.isfinite(clip_val) and clip_max <= th["max_clip_fraction"],
        {"clip_fraction": clip_max},
        f"clip_fraction <= {th['max_clip_fraction']:.4f}",
        f"mean clip_fraction={clip_max:.6f}",
    )

    passed_count = sum(1 for c in checks if c["passed"])
    gate_passed = all(c["passed"] for c in checks)
    return {
        "gate_passed": gate_passed,
        "passed_count": passed_count,
        "total_checks": len(checks),
        "thresholds": th,
        "checks": checks,
    }


def render_ab_html(
    summary: Mapping[str, Any],
    utterances: Sequence[Mapping[str, Any]],
    *,
    probes: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    """Render standalone single-page A/B listening & metrics report HTML."""
    gate = summary.get("gate", {})
    gate_passed = bool(gate.get("gate_passed"))
    verdict_cls = "pass" if gate_passed else "fail"
    verdict_txt = "PASS" if gate_passed else "FAIL"

    v03_all = summary["v03"]["all"]
    v04_all = summary["v04"]["all"]

    # Gate checks table
    gate_rows_html = []
    for chk in gate.get("checks", []):
        st_cls = "pass" if chk["passed"] else "fail"
        st_lbl = "PASS" if chk["passed"] else "FAIL"
        gate_rows_html.append(
            f"<tr><td>{html.escape(chk['name'])}</td>"
            f"<td>{html.escape(chk['group'])}</td>"
            f"<td class={st_cls}><b>{st_lbl}</b></td>"
            f"<td><code>{html.escape(chk['rule'])}</code></td>"
            f"<td>{html.escape(chk['detail'])}</td></tr>"
        )

    # Probe per-emotion table
    probe_rows_html = []
    for vgroup in ("emotion_bank", "one_clip"):
        b_pe = summary["v03"].get("probe_by_voice_group_emotion", {}).get(vgroup, {})
        c_pe = summary["v04"].get("probe_by_voice_group_emotion", {}).get(vgroup, {})
        b_dl = summary["v03"].get("probe_deltas_by_voice_group", {}).get(vgroup, {})
        c_dl = summary["v04"].get("probe_deltas_by_voice_group", {}).get(vgroup, {})
        for emo in prosody.EMOTIONS:
            bm = b_pe.get(emo, {})
            cm = c_pe.get(emo, {})
            probe_rows_html.append(
                f"<tr><td>{html.escape(vgroup)}</td><td><b>{html.escape(emo)}</b></td>"
                f"<td>{_fmt(bm.get('rms_db'), 2)} &rarr; {_fmt(cm.get('rms_db'), 2)}</td>"
                f"<td>{_fmt(bm.get('word_rate_wps'), 2)} &rarr; {_fmt(cm.get('word_rate_wps'), 2)}</td>"
                f"<td>{_fmt(bm.get('syllable_rate_hz'), 2)} &rarr; {_fmt(cm.get('syllable_rate_hz'), 2)}</td>"
                f"<td>{_fmt(bm.get('f0_median_hz'), 1)} &rarr; {_fmt(cm.get('f0_median_hz'), 1)}</td>"
                f"<td>{_fmt(bm.get('f0_iqr_st'), 2)} &rarr; {_fmt(cm.get('f0_iqr_st'), 2)}</td>"
                f"<td>{_fmt(bm.get('f0_end_slope_st'), 2)} &rarr; {_fmt(cm.get('f0_end_slope_st'), 2)}</td>"
                f"<td>{_fmt(bm.get('brightness_db'), 2)} &rarr; {_fmt(cm.get('brightness_db'), 2)}</td></tr>"
            )
        probe_rows_html.append(
            f"<tr class=summary><td colspan=2><b>Biến thiên nhóm {html.escape(vgroup)}</b></td>"
            f"<td colspan=7>nhấn-nhẹ RMS: {_fmt(b_dl.get('nhan_minus_nhe_rms_db'), 2)} &rarr; <b>{_fmt(c_dl.get('nhan_minus_nhe_rms_db'), 2)} dB</b> | "
            f"nhanh/nhẹ WPS (nói): {_fmt(b_dl.get('nhanh_over_nhe_wps_ratio'), 4)}x &rarr; <b>{_fmt(c_dl.get('nhanh_over_nhe_wps_ratio'), 4)}x</b> | "
            f"nhanh/nhẹ WPS (tổng): {_fmt(b_dl.get('nhanh_over_nhe_tot_wps_ratio'), 4)}x &rarr; <b>{_fmt(c_dl.get('nhanh_over_nhe_tot_wps_ratio'), 4)}x</b> | "
            f"Biên độ F0: {_fmt(b_dl.get('f0_spread_hz'), 1)} &rarr; {_fmt(c_dl.get('f0_spread_hz'), 1)} Hz</td></tr>"
        )

    # Utterance A/B pairs grouped by voice
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for u in utterances:
        grouped.setdefault(str(u["voice"]), []).append(u)

    sections_html = []
    voice_refs = summary.get("voice_refs", {})
    voice_groups = summary.get("voice_groups", {})
    for voice, items in grouped.items():
        vgroup = voice_groups.get(voice, "")
        ref_rel = voice_refs.get(voice, "")
        ref_player = (
            f'<div class=pr>Giọng gốc (reference): <audio controls preload=none src="{html.escape(ref_rel)}"></audio></div>'
            if ref_rel
            else ""
        )
        rows_html = []
        for u in items:
            v3 = u["v03"]
            v4 = u["v04"]
            k = f"{voice}__{u['scenario']}"
            diff = (
                abs(float(v4["rms_std_db"]) - float(v3["rms_std_db"])) >= 0.15
                or abs(float(v4["duration_s"]) - float(v3["duration_s"])) >= 0.5
                or abs(float(v4["cer"]) - float(v3["cer"])) > 0.01
                or bool(v3.get("fail")) != bool(v4.get("fail"))
            )
            diff_cls = " diff" if diff else ""
            diff_val = "1" if diff else "0"
            c3_cls = "bad" if v3.get("fail") else ("warn" if float(v3["cer"]) > 0.05 else "")
            c4_cls = "bad" if v4.get("fail") else ("warn" if float(v4["cer"]) > 0.05 else "")
            rows_html.append(
                f'<tr class="row{diff_cls}" data-diff="{diff_val}" data-k="{html.escape(k)}" data-v="{html.escape(voice)}" data-s="{html.escape(u["scenario"])}">'
                f"<td><b>{html.escape(u['scenario'])}</b> <small>({html.escape(u['preset'])})</small><br>"
                f"<small>{html.escape(u['clean_text'])}</small></td>"
                f'<td class="{c3_cls}">'
                f'<audio controls preload=none src="{html.escape(v3["wav_rel"])}"></audio><br>'
                f'CER {v3["cer"]:.3f} · Sim {v3["sim"]:.3f} · Dur {v3["duration_s"]:.2f}s<br>'
                f'F0 { _fmt(v3.get("f0_median_hz"), 1) } Hz (IQR { _fmt(v3.get("f0_iqr_st"), 2) } st) · '
                f'RMS std {v3["rms_std_db"]:.2f} dB · Ngắt {v3["pause_count"]} (tối đa {v3["pause_max_ms"]:.0f} ms)<br>'
                f'<small>ASR: {html.escape(v3.get("asr", ""))}</small></td>'
                f'<td class="{c4_cls}">'
                f'<audio controls preload=none src="{html.escape(v4["wav_rel"])}"></audio><br>'
                f'CER {v4["cer"]:.3f} · Sim {v4["sim"]:.3f} · Dur {v4["duration_s"]:.2f}s<br>'
                f'F0 { _fmt(v4.get("f0_median_hz"), 1) } Hz (IQR { _fmt(v4.get("f0_iqr_st"), 2) } st) · '
                f'RMS std {v4["rms_std_db"]:.2f} dB · Ngắt {v4["pause_count"]} (tối đa {v4["pause_max_ms"]:.0f} ms)<br>'
                f'<small>ASR: {html.escape(v4.get("asr", ""))}</small></td>'
                f'<td><label><input type=radio name="v{html.escape(k)}" value=A>A (v0.3)</label><br>'
                f'<label><input type=radio name="v{html.escape(k)}" value=B>B (v0.4)</label><br>'
                f'<label><input type=radio name="v{html.escape(k)}" value=same>=</label></td></tr>'
            )
        sections_html.append(
            f"<section><h2>{html.escape(voice)} <small>[{html.escape(vgroup)}]</small></h2>"
            f"{ref_player}<table>"
            "<tr><th>Kịch bản</th><th>A — v0.3 baseline (5001565)</th><th>B — v0.4 expressive</th><th>Bạn chọn</th></tr>"
            f"{''.join(rows_html)}</table></section>"
        )

    probe_audio_html = ""
    if probes:
        prows = []
        for p in probes:
            v3 = p["v03"]
            v4 = p["v04"]
            prows.append(
                f"<tr><td>{html.escape(p['voice'])}</td><td><b>{html.escape(p['emotion'])}</b></td>"
                f'<td><audio controls preload=none src="{html.escape(v3["wav_rel"])}"></audio><br>'
                f'RMS {v3["rms_db"]:.2f} dB · WPS {v3["word_rate_wps"]:.2f} · F0 {_fmt(v3.get("f0_median_hz"), 1)} Hz</td>'
                f'<td><audio controls preload=none src="{html.escape(v4["wav_rel"])}"></audio><br>'
                f'RMS {v4["rms_db"]:.2f} dB · WPS {v4["word_rate_wps"]:.2f} · F0 {_fmt(v4.get("f0_median_hz"), 1)} Hz</td></tr>'
            )
        probe_audio_html = (
            "<section><h2>Mẫu nghe Probe theo từng sắc thái (v0.3 vs v0.4, headroom -3 dB đồng nhất)</h2>"
            "<table><tr><th>Giọng</th><th>Sắc thái</th><th>A — v0.3</th><th>B — v0.4</th></tr>"
            f"{''.join(prows)}</table></section>"
        )

    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tqd-voicestudio v0.3 vs v0.4 — Đánh giá Âm học &amp; Nghe so sánh A/B</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:16px auto;max-width:1280px;line-height:1.4;color:#111}}
h1,h2{{margin:14px 0 8px}}
table{{border-collapse:collapse;width:100%;margin-bottom:16px}}
td,th{{border:1px solid #d0d7de;padding:6px 8px;vertical-align:top;font-size:13px;text-align:left}}
th{{background:#f6f8fa}}
audio{{width:240px;height:32px}}
.pass{{background:#dafbe1;color:#116329}}
.fail{{background:#ffebe9;color:#82071e}}
.bad{{background:#ffebe9}}
.warn{{background:#fff8c5}}
.summary{{background:#f0f6fc}}
.pr{{margin:6px 0 10px;display:flex;align-items:center;gap:10px}}
.bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #d0d7de;z-index:10;display:flex;gap:14px;align-items:center}}
body.only .row:not(.diff){{display:none}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:12px 0}}
.card{{border:1px solid #d0d7de;border-radius:8px;padding:10px;background:#fafbfc}}
</style>
</head>
<body>
<h1>Đánh giá tqd-voicestudio: v0.3 Baseline (A) vs v0.4 Expressive (B)</h1>
<div class="cards">
  <div class="card {verdict_cls}"><b>Kết quả Gate</b><br><span style="font-size:20px;font-weight:700">{verdict_txt}</span> ({gate.get('passed_count', 0)}/{gate.get('total_checks', 0)})</div>
  <div class="card"><b>CER trung bình (PhoWhisper)</b><br>v0.3: {v03_all['mean_cer']:.4f} &rarr; v0.4: <b>{v04_all['mean_cer']:.4f}</b></div>
  <div class="card"><b>Tương đồng giọng (WavLM Sim)</b><br>v0.3: {v03_all['mean_sim']:.4f} &rarr; v0.4: <b>{v04_all['mean_sim']:.4f}</b></div>
  <div class="card"><b>Chênh lệch RMS kịch bản (nhấn-nhẹ)</b><br>v0.4: <b>{_fmt((summary["v04"].get("scenario_span_deltas") or {}).get("nhan_minus_nhe_rms_db"), 2)} dB</b> (RMS std {v04_all['rms_std_db']:.2f} dB)</div>
  <div class="card"><b>Ngắt nghỉ (Số lần / Tối đa)</b><br>v0.3: {v03_all['pause_count']:.1f} / {v03_all['pause_max_ms']:.0f}ms &rarr; v0.4: <b>{v04_all['pause_count']:.1f} / {v04_all['pause_max_ms']:.0f}ms</b></div>
</div>

<h2>Kiểm tra ngưỡng cổng chất lượng (Threshold Gate Checks)</h2>
<table>
<tr><th>Chỉ tiêu (Check)</th><th>Nhóm</th><th>Trạng thái</th><th>Ngưỡng quy định</th><th>Giá trị đo thực tế</th></tr>
{"".join(gate_rows_html)}
</table>

<h2>So sánh Probe theo từng sắc thái (v0.3 &rarr; v0.4)</h2>
<table>
<tr><th>Nhóm giọng</th><th>Sắc thái</th><th>RMS (dB)</th><th>Tốc độ từ (wps)</th><th>Tốc độ âm tiết (Hz)</th><th>F0 trung vị (Hz)</th><th>F0 IQR (st)</th><th>F0 dốc cuối (st)</th><th>Độ sáng (dB)</th></tr>
{"".join(probe_rows_html)}
</table>

<div class="bar">
  <label><input type="checkbox" id="only" onchange="document.body.classList.toggle('only',this.checked)"> Chỉ hiện câu khác biệt</label>
  <button onclick="expVotes()">Xuất CSV</button>
  <span id="cnt"></span>
</div>

{"".join(sections_html)}
{probe_audio_html}

<script>
const K='tqd_eval_emotion_votes_v04';
const s=JSON.parse(localStorage[K]||'{{}}');
document.querySelectorAll('input[type=radio]').forEach(r=>{{
  const k=r.name.slice(1);
  if(s[k]===r.value)r.checked=true;
  r.onchange=()=>{{s[k]=r.value;localStorage[K]=JSON.stringify(s);upd();}};
}});
function upd(){{
  const v=Object.values(s);
  document.getElementById('cnt').textContent=`Đã chọn ${{v.length}} — A:${{v.filter(x=>x=='A').length}} B:${{v.filter(x=>x=='B').length}} =:${{v.filter(x=>x=='same').length}}`;
}}
upd();
function expVotes(){{
  let t='voice,scenario,vote\\n';
  document.querySelectorAll('tr.row').forEach(r=>{{
    const k=r.dataset.k;
    if(s[k]) t+=`"${{r.dataset.v}}","${{r.dataset.s}}",${{s[k]}}\\n`;
  }});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\\ufeff'+t],{{type:'text/csv'}}));
  a.download='ab_votes.csv';
  a.click();
}}
</script>
</body>
</html>
"""


def _fmt(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "-"
    return f"{float(val):.{digits}f}"


def build_eval_voices_dir(
    voices_dir: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    speaker_id: str = "88",
    max_duration_s: float = 10.0,
) -> Dict[str, Any]:
    """Deterministically populate ``vnavc-spk88`` (6 distinct top-1 emotion clips) in ``voices_dir``."""
    import soundfile as sf

    voices_dir = Path(voices_dir)
    voices_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale vnavc-spk88 files to keep run deterministic
    for old in voices_dir.glob("vnavc-spk88*"):
        old.unlink()

    candidates: List[Dict[str, Any]] = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("kept"):
                continue
            if str(r.get("speaker", "")) != str(speaker_id):
                continue
            dur = float(r.get("duration", 0.0))
            if dur <= 0.0 or dur > float(max_duration_s):
                continue
            wav_p = Path(r["wav"])
            if not wav_p.is_file() or not str(r.get("text", "")).strip():
                continue
            candidates.append(r)

    if len(candidates) < len(prosody.EMOTIONS):
        raise RuntimeError(
            f"Need >= {len(prosody.EMOTIONS)} kept clips <= {max_duration_s}s for speaker {speaker_id}, found {len(candidates)}"
        )

    candidates.sort(key=lambda r: str(r.get("id") or r["wav"]))
    measured: List[Tuple[Dict[str, Any], emotion_miner.AcousticMetrics]] = []
    for r in candidates:
        wav, sr = sf.read(r["wav"], dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        m = emotion_miner.compute_clip_acoustics(mono, sr)
        measured.append((r, m))

    f0s = [m.f0_hz for _, m in measured if m.f0_hz > 0.0]
    rmss = [m.rms_db for _, m in measured if m.rms_db > -100.0]
    base_f0 = float(np.median(f0s)) if f0s else None
    base_rms = float(np.median(rmss)) if rmss else None

    used_ids = set()
    selected: Dict[str, Dict[str, Any]] = {}
    for emo in ("ke", "tram", "nhan", "hoi", "nhanh", "nhe"):
        scored: List[Tuple[float, str, Dict[str, Any], emotion_miner.AcousticMetrics]] = []
        for r, m in measured:
            cid = str(r.get("id") or r["wav"])
            if cid in used_ids:
                continue
            sc = emotion_miner.score_emotion_candidate(
                m, emo, baseline_f0_hz=base_f0, baseline_rms_db=base_rms
            )
            scored.append((sc, cid, r, m))
        scored.sort(key=lambda x: (-x[0], x[1]))
        best_sc, best_id, best_r, best_m = scored[0]
        used_ids.add(best_id)

        stem = "vnavc-spk88" if emo == "ke" else f"vnavc-spk88__{emo}"
        dst_wav = voices_dir / f"{stem}.wav"
        dst_txt = voices_dir / f"{stem}.txt"
        shutil.copyfile(best_r["wav"], dst_wav)
        dst_txt.write_text(str(best_r["text"]).strip(), encoding="utf-8")
        selected[emo] = {
            "id": best_id,
            "score": round(float(best_sc), 4),
            "duration_s": round(float(best_m.duration_s), 3),
            "f0_hz": round(float(best_m.f0_hz), 2),
            "rms_db": round(float(best_m.rms_db), 2),
            "wav": str(dst_wav),
            "txt": str(dst_txt),
            "text": str(best_r["text"]).strip(),
        }

    meta_path = voices_dir / "vnavc-spk88.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": "vnavc-spk88",
                "region": "Bắc",
                "source": str(manifest_path),
                "speaker": speaker_id,
                "baseline_f0_hz": round(base_f0, 2) if base_f0 else None,
                "baseline_rms_db": round(base_rms, 2) if base_rms else None,
                "selected": selected,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "voice": "vnavc-spk88",
        "baseline_f0_hz": base_f0,
        "baseline_rms_db": base_rms,
        "selected": selected,
    }


def _worker_synth(args: argparse.Namespace) -> int:
    """Subprocess entry point: runs in-process TTS synthesis (no bound ports) and exits."""
    global pauses, prosody
    import soundfile as sf
    import torch

    repo_dir = Path(args.repo_dir).resolve()
    sys.path.insert(0, str(repo_dir))
    import vizipvoice_openai_server as srv  # noqa: E402

    srv_path = Path(srv.__file__).resolve()
    if not srv_path.is_relative_to(repo_dir):
        raise RuntimeError(f"Shadowed import detected: {srv_path} not inside {repo_dir}")
    pauses_mod = sys.modules.get("vizipvoice_addons.pauses")
    if pauses_mod is not None and not Path(pauses_mod.__file__).resolve().is_relative_to(repo_dir):
        raise RuntimeError(f"Shadowed pauses import detected: {pauses_mod.__file__} not inside {repo_dir}")

    if args.version == "v04":
        from vizipvoice_addons import pauses as _pauses, prosody as _prosody

        pauses = _pauses
        prosody = _prosody

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    srv.engine = srv.ViZipVoiceEngine()
    version = args.version

    scenario_results = []
    for job in jobs["scenarios"]:
        t0 = time.time()
        req_kwargs: Dict[str, Any] = {
            "input": job["text"],
            "voice": job["voice"],
            "style": "auto",
            "response_format": "wav",
            "sample_rate": NATIVE_SR,
            "normalize": True,
            "trim_silence": False,
            "cache": False,
        }
        if version == "v04":
            req_kwargs["preset"] = job["preset"]
            req_kwargs["intensity"] = float(job.get("intensity", DEFAULT_INTENSITY))
            req_kwargs["seed"] = int(job.get("seed", SEED))

        req = srv.SpeechRequest(**req_kwargs)
        wav_t, segments, _qc, pause_ranges = srv._synthesize_runs(req)
        wav_np, final_segs = srv._finalize_audio(
            req, wav_t.squeeze(0).numpy(), segments, pause_ranges
        )
        wav_path = wavs_dir / f"{version}_{job['voice']}__{job['scenario']}.wav"
        sf.write(str(wav_path), np.asarray(wav_np, dtype=np.float32), NATIVE_SR, subtype="PCM_16")

        aligned_spans: List[Dict[str, Any]] = []
        if version == "v04":
            span_meta = plan_v04_span_metadata(
                job["text"],
                default_style="auto",
                preset=job["preset"],
                intensity=float(job.get("intensity", DEFAULT_INTENSITY)),
                text_preprocessor=getattr(srv, "preprocess_youtube_vietnamese", None),
                sentence_splitter=getattr(srv, "split_text_into_sentences", None),
                chunker_fn=(
                    srv.chunker.chunk_sentences
                    if getattr(srv, "CHUNKER_MODE", "legacy") == "v2" and hasattr(srv, "chunker")
                    else None
                ),
                chunker_mode=getattr(srv, "CHUNKER_MODE", None),
            )
            if len(span_meta) != len(final_segs):
                raise RuntimeError(
                    f"Span mismatch for {job['voice']}/{job['scenario']}: "
                    f"meta={len(span_meta)} != segs={len(final_segs)}"
                )
            for seg, meta in zip(final_segs, span_meta):
                aligned_spans.append(
                    {
                        "start_s": float(seg["start"]),
                        "end_s": float(seg["end"]),
                        "style": meta["style"],
                        "intensity": meta["intensity"],
                        "text": seg["text"],
                    }
                )

        scenario_results.append(
            {
                "version": version,
                "voice": job["voice"],
                "scenario": job["scenario"],
                "preset": job["preset"],
                "wav_path": str(wav_path),
                "segments": final_segs,
                "aligned_spans": aligned_spans,
                "elapsed_s": round(time.time() - t0, 3),
            }
        )
        print(
            f"[{version}] scenario {job['voice']} / {job['scenario']} -> {wav_path.name} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    probe_results = []
    for pjob in jobs["probes"]:
        entry = srv.engine.resolve_voice(pjob["voice"])
        if version == "v04":
            wav_t = srv.engine.synthesize_tensor(
                pjob["text"],
                entry,
                style="auto",
                preset="story",
                intensity=float(pjob.get("intensity", DEFAULT_INTENSITY)),
                seed=int(pjob.get("seed", SEED)),
            )
        else:
            wav_t = srv.engine.synthesize_tensor(
                pjob["text"],
                entry,
                style="auto",
            )
        wav_np = wav_t.squeeze(0).cpu().numpy().astype(np.float32)
        wav_np = (wav_np * np.float32(10.0 ** (-3.0 / 20.0))).astype(np.float32)
        wav_path = wavs_dir / f"{version}_probe_{pjob['voice']}__{pjob['emotion']}.wav"
        sf.write(str(wav_path), wav_np, NATIVE_SR, subtype="PCM_16")
        probe_results.append(
            {
                "version": version,
                "voice": pjob["voice"],
                "emotion": pjob["emotion"],
                "clean_text": pjob["clean_text"],
                "wav_path": str(wav_path),
            }
        )

    out_json = out_dir / f"synth_{version}.json"
    out_json.write_text(
        json.dumps({"scenarios": scenario_results, "probes": probe_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[{version}] worker done -> {out_json}", flush=True)
    return 0


def _load_16k(path: str) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    t = torch.from_numpy(wav.mean(axis=1)).unsqueeze(0)
    if sr != ASR_SR:
        t = torchaudio.functional.resample(t, sr, ASR_SR)
    return t.squeeze(0).numpy()


class _SpeakerSim:
    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        mid = "microsoft/wavlm-base-plus-sv"
        self.fe = AutoFeatureExtractor.from_pretrained(mid, local_files_only=True)
        self.model = WavLMForXVector.from_pretrained(mid, local_files_only=True).to(device).eval()
        self.device = device
        self._torch = torch

    def embed(self, wav16: np.ndarray):
        with self._torch.inference_mode():
            inputs = self.fe(wav16, sampling_rate=ASR_SR, return_tensors="pt").to(self.device)
            emb = self.model(**inputs).embeddings[0]
            return self._torch.nn.functional.normalize(emb, dim=-1).cpu()


def _transcribe_long_safe(
    wav24: np.ndarray,
    segments: Sequence[Mapping[str, Any]],
    asr_mod: Any,
    max_chunk_s: float = 25.0,
) -> str:
    """Transcribe utterances > 25s in <= 25s chunks aligned on span boundaries so Whisper never truncates."""
    dur_s = len(wav24) / float(NATIVE_SR)
    if dur_s <= max_chunk_s or not segments:
        return asr_mod.transcribe([wav24], NATIVE_SR)[0]

    chunks: List[np.ndarray] = []
    cur_start: Optional[float] = None
    cur_end: float = 0.0
    for seg in segments:
        s0 = max(0.0, float(seg["start"]) - 0.05)
        s1 = min(dur_s, float(seg["end"]) + 0.05)
        if cur_start is None:
            cur_start, cur_end = s0, s1
            continue
        if (s1 - cur_start) <= max_chunk_s:
            cur_end = s1
        else:
            a = int(round(cur_start * NATIVE_SR))
            b = int(round(cur_end * NATIVE_SR))
            if b > a:
                chunks.append(wav24[a:b])
            cur_start, cur_end = s0, s1
    if cur_start is not None:
        a = int(round(cur_start * NATIVE_SR))
        b = int(round(cur_end * NATIVE_SR))
        if b > a:
            chunks.append(wav24[a:b])

    if not chunks:
        return asr_mod.transcribe([wav24], NATIVE_SR)[0]
    hyps = asr_mod.transcribe(chunks, NATIVE_SR)
    return " ".join(h.strip() for h in hyps if h and h.strip())


def _run_subprocess_worker(
    *,
    repo_dir: Path,
    version: str,
    jobs_json: Path,
    out_dir: Path,
    voices_dir: Path,
    tmp_home: Path,
    model_dir: Path,
    hf_home: Path,
    ct2_dir: Path,
) -> None:
    tmp_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("VIZIPVOICE_LIBRARY_DIR", None)
    env["PYTHONPATH"] = str(repo_dir)
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_OFFLINE"] = "1"
    env["VIZIPVOICE_MODEL_DIR"] = str(model_dir)
    env["VIZIPVOICE_VOICES_DIR"] = str(voices_dir)
    env["TQD_VOICESTUDIO_HOME"] = str(tmp_home)
    env["VIZIPVOICE_CT2_MODEL"] = str(ct2_dir)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-synth",
        "--repo-dir",
        str(repo_dir),
        "--version",
        version,
        "--jobs-json",
        str(jobs_json),
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Synthesis worker {version} exited with code {proc.returncode}")


def _ensure_v03_worktree(worktree_dir: Path, commit: str = V03_COMMIT) -> None:
    if worktree_dir.exists():
        subprocess.run(
            ["git", "-C", str(REPO), "worktree", "remove", "--force", str(worktree_dir)],
            check=False,
        )
        if worktree_dir.exists():
            shutil.rmtree(worktree_dir, ignore_errors=True)
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", str(REPO), "worktree", "add", "--detach", str(worktree_dir), commit],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed creating git worktree at {commit}: {proc.stderr}")


def _remove_v03_worktree(worktree_dir: Path) -> None:
    if worktree_dir.exists():
        subprocess.run(
            ["git", "-C", str(REPO), "worktree", "remove", "--force", str(worktree_dir)],
            check=False,
        )
        if worktree_dir.exists():
            shutil.rmtree(worktree_dir, ignore_errors=True)
    subprocess.run(["git", "-C", str(REPO), "worktree", "prune"], check=False)


def run_benchmark(args: argparse.Namespace) -> int:
    import soundfile as sf
    import torch
    from vizipvoice_addons import asr
    from zipvoice.vizipvoice import normalize_vietnamese_text

    os.environ["PYTHONUTF8"] = "1"
    os.environ["HF_HOME"] = str(args.hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VIZIPVOICE_MODEL_DIR"] = str(args.model_dir)
    os.environ["VIZIPVOICE_CT2_MODEL"] = str(args.ct2_dir)

    out_dir = Path(args.out_dir).resolve()
    voices_dir = Path(args.voices_dir).resolve()
    worktree_dir = Path(args.worktree_dir).resolve()
    tmp_root = Path(args.tmp_root).resolve()
    model_dir = Path(args.model_dir).resolve()
    studio_audio = model_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wavs").mkdir(parents=True, exist_ok=True)

    # 1. Build isolated Emotion Bank voice vnavc-spk88 + verify 1-clip voices
    eb_info = build_eval_voices_dir(voices_dir, manifest_path=Path(args.manifest))
    voice_specs = [
        {"name": "vnavc-spk88", "group": "emotion_bank", "ref_wav": str(voices_dir / "vnavc-spk88.wav")},
        {"name": "Đinh-Quyết", "group": "one_clip", "ref_wav": str(studio_audio / "Đinh-Quyết.wav")},
        {"name": "Nhã-Uyên", "group": "one_clip", "ref_wav": str(studio_audio / "Nhã-Uyên.wav")},
    ]
    for vs in voice_specs:
        if not Path(vs["ref_wav"]).is_file():
            raise FileNotFoundError(f"Missing reference prompt WAV: {vs['ref_wav']}")
        ref_dst = out_dir / "wavs" / f"ref_{vs['name']}.wav"
        shutil.copyfile(vs["ref_wav"], ref_dst)
        vs["ref_rel"] = f"wavs/{ref_dst.name}"

    voice_groups = {vs["name"]: vs["group"] for vs in voice_specs}
    voice_refs_rel = {vs["name"]: vs["ref_rel"] for vs in voice_specs}

    # Prepare jobs for v0.3 and v0.4
    jobs_dir = tmp_root / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    v03_jobs = {
        "scenarios": [
            {
                "voice": vs["name"],
                "scenario": sc["id"],
                "preset": sc["preset"],
                "text": strip_emotion_tags_keep_pauses(sc["text"]),
            }
            for vs in voice_specs
            for sc in SCENARIOS
        ],
        "probes": [
            {
                "voice": vs["name"],
                "emotion": emo,
                "clean_text": txt,
                "text": txt,
            }
            for vs in voice_specs
            for emo, txt in PROBE_CLAUSES.items()
        ],
    }
    v04_jobs = {
        "scenarios": [
            {
                "voice": vs["name"],
                "scenario": sc["id"],
                "preset": sc["preset"],
                "text": sc["text"],
                "intensity": DEFAULT_INTENSITY,
                "seed": SEED,
            }
            for vs in voice_specs
            for sc in SCENARIOS
        ],
        "probes": [
            {
                "voice": vs["name"],
                "emotion": emo,
                "clean_text": txt,
                "text": f"[emo:{emo}:{DEFAULT_INTENSITY:.1f}] {txt} [/emo]",
                "intensity": DEFAULT_INTENSITY,
                "seed": SEED,
            }
            for vs in voice_specs
            for emo, txt in PROBE_CLAUSES.items()
        ],
    }
    v03_jobs_path = jobs_dir / "v03_jobs.json"
    v04_jobs_path = jobs_dir / "v04_jobs.json"
    v03_jobs_path.write_text(json.dumps(v03_jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    v04_jobs_path.write_text(json.dumps(v04_jobs, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Subprocess Pass 1 (v0.3 baseline in isolated git worktree)
    _ensure_v03_worktree(worktree_dir, V03_COMMIT)
    try:
        _run_subprocess_worker(
            repo_dir=worktree_dir,
            version="v03",
            jobs_json=v03_jobs_path,
            out_dir=out_dir,
            voices_dir=voices_dir,
            tmp_home=tmp_root / "home_v03",
            model_dir=model_dir,
            hf_home=Path(args.hf_home),
            ct2_dir=Path(args.ct2_dir),
        )
    finally:
        _remove_v03_worktree(worktree_dir)

    # 3. Subprocess Pass 2 (v0.4 expressive in D:\TTS\tqd-voice)
    _run_subprocess_worker(
        repo_dir=REPO,
        version="v04",
        jobs_json=v04_jobs_path,
        out_dir=out_dir,
        voices_dir=voices_dir,
        tmp_home=tmp_root / "home_v04",
        model_dir=model_dir,
        hf_home=Path(args.hf_home),
        ct2_dir=Path(args.ct2_dir),
    )

    synth_v03 = json.loads((out_dir / "synth_v03.json").read_text(encoding="utf-8"))
    synth_v04 = json.loads((out_dir / "synth_v04.json").read_text(encoding="utf-8"))

    # 4. Phase 3: Scoring (PhoWhisper CER + WavLM Speaker Sim + Pure-NumPy Prosody)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim_model = _SpeakerSim(device)
    prompt_embs = {vs["name"]: sim_model.embed(_load_16k(vs["ref_wav"])) for vs in voice_specs}
    norm_fn = lambda t: normalize_vietnamese_text(t, enabled=True)  # noqa: E731

    scenario_clean = {sc["id"]: strip_all_tags(sc["text"]) for sc in SCENARIOS}

    def _score_scenario(rec: Mapping[str, Any]) -> Dict[str, Any]:
        wav, sr = sf.read(rec["wav_path"], dtype="float32", always_2d=True)
        wav24 = wav.mean(axis=1).astype(np.float32)
        assert sr == NATIVE_SR, sr
        clean_ref = scenario_clean[rec["scenario"]]
        hyp = _transcribe_long_safe(wav24, rec.get("segments", []), asr)
        c = asr.cer(
            _canon(asr.normalize_for_compare(clean_ref, normalizer=norm_fn)),
            _canon(asr.normalize_for_compare(hyp, normalizer=norm_fn)),
        )
        wav16 = _load_16k(rec["wav_path"])
        s = float(torch.dot(prompt_embs[rec["voice"]], sim_model.embed(wav16)))
        ac = analyze_utterance_acoustics(wav24, NATIVE_SR, text=clean_ref)
        rel_wav = f"wavs/{Path(rec['wav_path']).name}"
        return {
            **ac,
            "voice": rec["voice"],
            "voice_group": voice_groups[rec["voice"]],
            "scenario": rec["scenario"],
            "preset": rec["preset"],
            "cer": round(float(c), 4),
            "sim": round(float(s), 4),
            "fail": bool(c > FAIL_CER),
            "asr": hyp,
            "wav_path": rec["wav_path"],
            "wav_rel": rel_wav,
            "aligned_spans": rec.get("aligned_spans", []),
        }

    v03_sc_rows = [_score_scenario(r) for r in synth_v03["scenarios"]]
    v04_sc_rows = [_score_scenario(r) for r in synth_v04["scenarios"]]

    # Per-emotion metrics from v0.4 aligned scenario spans
    v04_span_rows: List[Dict[str, Any]] = []
    for rec in v04_sc_rows:
        wav, _sr = sf.read(rec["wav_path"], dtype="float32", always_2d=True)
        wav24 = wav.mean(axis=1).astype(np.float32)
        for sp in rec.get("aligned_spans", []):
            a = max(0, int(round(float(sp["start_s"]) * NATIVE_SR)))
            b = min(len(wav24), int(round(float(sp["end_s"]) * NATIVE_SR)))
            if b - a < int(0.1 * NATIVE_SR):
                continue
            ac = analyze_utterance_acoustics(wav24[a:b], NATIVE_SR, text=sp["text"])
            v04_span_rows.append(
                {
                    **ac,
                    "voice": rec["voice"],
                    "voice_group": rec["voice_group"],
                    "scenario": rec["scenario"],
                    "emotion": sp["style"],
                    "intensity": sp["intensity"],
                }
            )

    def _score_probe(rec: Mapping[str, Any]) -> Dict[str, Any]:
        wav, sr = sf.read(rec["wav_path"], dtype="float32", always_2d=True)
        wav24 = wav.mean(axis=1).astype(np.float32)
        assert sr == NATIVE_SR, sr
        ac = analyze_utterance_acoustics(wav24, NATIVE_SR, text=rec["clean_text"])
        return {
            **ac,
            "voice": rec["voice"],
            "voice_group": voice_groups[rec["voice"]],
            "emotion": rec["emotion"],
            "clean_text": rec["clean_text"],
            "wav_path": rec["wav_path"],
            "wav_rel": f"wavs/{Path(rec['wav_path']).name}",
        }

    v03_probe_rows = [_score_probe(r) for r in synth_v03["probes"]]
    v04_probe_rows = [_score_probe(r) for r in synth_v04["probes"]]

    def _build_version_block(
        sc_rows: Sequence[Mapping[str, Any]],
        pr_rows: Sequence[Mapping[str, Any]],
        span_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        by_vg: Dict[str, Any] = {}
        for vg in ("emotion_bank", "one_clip"):
            sub = [r for r in sc_rows if r["voice_group"] == vg]
            by_vg[vg] = aggregate_metrics(sub)
        by_voice = {
            vs["name"]: aggregate_metrics([r for r in sc_rows if r["voice"] == vs["name"]])
            for vs in voice_specs
        }
        by_scenario = {
            sc["id"]: aggregate_metrics([r for r in sc_rows if r["scenario"] == sc["id"]])
            for sc in SCENARIOS
        }

        probe_by_vg_emo: Dict[str, Dict[str, Any]] = {}
        probe_deltas_by_vg: Dict[str, Any] = {}
        for vg in ("emotion_bank", "one_clip"):
            pe: Dict[str, Any] = {}
            for emo in prosody.EMOTIONS:
                sub = [r for r in pr_rows if r["voice_group"] == vg and r["emotion"] == emo]
                if sub:
                    pe[emo] = aggregate_metrics(sub)
            probe_by_vg_emo[vg] = pe
            probe_deltas_by_vg[vg] = compute_cross_emotion_deltas(pe)

        probe_deltas_by_voice: Dict[str, Any] = {}
        for vs in voice_specs:
            pe_v = {
                r["emotion"]: r for r in pr_rows if r["voice"] == vs["name"]
            }
            probe_deltas_by_voice[vs["name"]] = compute_cross_emotion_deltas(pe_v)

        block: Dict[str, Any] = {
            "all": aggregate_metrics(sc_rows),
            "by_voice_group": by_vg,
            "by_voice": by_voice,
            "by_scenario": by_scenario,
            "probe_by_voice_group_emotion": probe_by_vg_emo,
            "probe_deltas_by_voice_group": probe_deltas_by_vg,
            "probe_deltas_by_voice": probe_deltas_by_voice,
        }
        if span_rows is not None:
            span_by_emo = {}
            for emo in prosody.EMOTIONS:
                sub = [r for r in span_rows if r["emotion"] == emo]
                if sub:
                    span_by_emo[emo] = aggregate_metrics(sub)
            block["scenario_spans_by_emotion"] = span_by_emo
            block["scenario_span_deltas"] = compute_cross_emotion_deltas(span_by_emo)
        return block

    # Pair utterance rows & probe rows for utterances.jsonl and HTML report
    paired_utterances: List[Dict[str, Any]] = []
    for r3, r4 in zip(v03_sc_rows, v04_sc_rows):
        assert r3["voice"] == r4["voice"] and r3["scenario"] == r4["scenario"]
        paired_utterances.append(
            {
                "voice": r3["voice"],
                "voice_group": r3["voice_group"],
                "scenario": r3["scenario"],
                "preset": r3["preset"],
                "clean_text": scenario_clean[r3["scenario"]],
                "v03": r3,
                "v04": r4,
            }
        )

    paired_probes: List[Dict[str, Any]] = []
    for p3, p4 in zip(v03_probe_rows, v04_probe_rows):
        assert p3["voice"] == p4["voice"] and p3["emotion"] == p4["emotion"]
        paired_probes.append(
            {
                "voice": p3["voice"],
                "voice_group": p3["voice_group"],
                "emotion": p3["emotion"],
                "clean_text": p3["clean_text"],
                "v03": p3,
                "v04": p4,
            }
        )

    summary: Dict[str, Any] = {
        "v03_commit": V03_COMMIT,
        "seed": SEED,
        "intensity": DEFAULT_INTENSITY,
        "voice_groups": voice_groups,
        "voice_refs": voice_refs_rel,
        "emotion_bank_selection": eb_info["selected"],
        "v03": _build_version_block(v03_sc_rows, v03_probe_rows),
        "v04": _build_version_block(v04_sc_rows, v04_probe_rows, span_rows=v04_span_rows),
    }
    summary["gate"] = evaluate_benchmark_gate(summary)

    with open(out_dir / "utterances.jsonl", "w", encoding="utf-8") as f:
        for row in paired_utterances:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "probes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in paired_probes),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    html_text = render_ab_html(summary, paired_utterances, probes=paired_probes)
    (out_dir / "ab_compare.html").write_text(html_text, encoding="utf-8")

    # Clean intermediate worker files inside out_dir if desired? Keep or remove?
    # Keeping synth_v03.json/synth_v04.json is fine or we can clean temp_root; let's print gate summary.
    print(json.dumps(summary["gate"], ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["gate"]["gate_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--voices-dir", default=str(DEFAULT_VOICES_DIR))
    ap.add_argument("--worktree-dir", default=str(DEFAULT_WORKTREE_DIR))
    ap.add_argument("--tmp-root", default=str(DEFAULT_TMP_ROOT))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--ct2-dir", default=str(DEFAULT_CT2_DIR))
    ap.add_argument("--hf-home", default=str(DEFAULT_HF_HOME))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    # Internal subprocess worker flags
    ap.add_argument("--worker-synth", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--repo-dir", default=str(REPO), help=argparse.SUPPRESS)
    ap.add_argument("--version", choices=("v03", "v04"), default="v04", help=argparse.SUPPRESS)
    ap.add_argument("--jobs-json", default="", help=argparse.SUPPRESS)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.worker_synth:
        return _worker_synth(args)
    return run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
