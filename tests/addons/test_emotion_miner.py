"""Model-free unit tests for ``vizipvoice_addons.emotion_miner`` and ``voice_meta`` F0 contour."""

from __future__ import annotations

import ast
import io
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vizipvoice_addons import emotion_miner, voice_meta

SR = 24000
ROOT = Path(__file__).resolve().parents[2]


def _harmonic_segment(
    seconds: float,
    f0_start: float,
    f0_end: float | None = None,
    *,
    amp: float = 0.16,
    syllable_hz: float = 3.5,
    vibrato_st: float = 0.0,
    internal_pause_s: float = 0.0,
    sr: int = SR,
) -> np.ndarray:
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0_end_val = f0_start if f0_end is None else f0_end
    f0_t = np.linspace(f0_start, f0_end_val, n)
    if vibrato_st > 0.0:
        f0_t = f0_t * (2.0 ** ((vibrato_st / 12.0) * np.sin(2.0 * np.pi * 2.2 * t)))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)
    sig = np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase)
    if syllable_hz > 0.0:
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_hz * t)
    else:
        env = np.ones_like(t)
    wav = (amp * env * sig / 1.5).astype(np.float32)
    if internal_pause_s > 0.0:
        gap = int(round(internal_pause_s * sr))
        mid = n // 2
        g0 = max(0, mid - gap // 2)
        g1 = min(n, g0 + gap)
        wav[g0:g1] = 0.0
    return wav


def _silence(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(seconds * sr)), dtype=np.float32)


def test_ast_import_and_license_purity():
    forbidden = {
        "torch",
        "torchaudio",
        "scipy",
        "av",
        "librosa",
        "pydub",
        "soxr",
        "cv2",
        "moviepy",
        "vizipvoice_openai_server",
    }
    for rel in ("vizipvoice_addons/emotion_miner.py", "vizipvoice_addons/voice_meta.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{rel} imports forbidden module {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{rel} imports from forbidden module {top}"


def test_yin_contour_rising_steady_stereo_and_silence():
    # 1. Rising chirp 140 -> 260 Hz over 2.0s
    chirp = _harmonic_segment(2.0, 140.0, 260.0, syllable_hz=0.0)
    times, f0 = voice_meta.estimate_f0_contour(chirp, SR)
    assert times.size == f0.size and times.size > 50
    stats = voice_meta.summarize_f0_contour(f0, times_s=times)
    assert stats["voiced_frames"] > 50
    assert stats["slope_st_per_s"] > 2.0
    assert stats["end_slope_st"] > 1.0
    assert stats["iqr_st"] > 2.0

    # 2. Steady harmonic tone 180 Hz
    steady = _harmonic_segment(1.5, 180.0, syllable_hz=0.0)
    st_stats = voice_meta.estimate_f0_stats(steady, SR)
    assert abs(st_stats["median_hz"] - 180.0) / 180.0 < 0.02
    assert st_stats["iqr_st"] < 0.3
    assert abs(st_stats["end_slope_st"]) < 0.3

    # 3. (N, 2) soundfile-shaped and (2, N) torch-shaped arrays
    stereo_tc = np.stack([steady, steady * 0.8], axis=1)  # (N, 2)
    stereo_ct = np.stack([steady, steady * 0.8], axis=0)  # (2, N)
    f0_tc = voice_meta.estimate_median_f0(stereo_tc, SR)
    f0_ct = voice_meta.estimate_median_f0(stereo_ct, SR)
    assert f0_tc is not None and abs(f0_tc - 180.0) / 180.0 < 0.02
    assert f0_ct is not None and abs(f0_ct - 180.0) / 180.0 < 0.02

    # 4. Silence
    sil = _silence(1.0)
    assert voice_meta.estimate_median_f0(sil, SR) is None
    assert voice_meta.estimate_f0_stats(sil, SR)["voiced_frames"] == 0


def test_segment_speech_clips_boundaries_split_and_soft_voice():
    # Multi-segment with silence gaps
    audio = np.concatenate(
        [
            _harmonic_segment(3.5, 150.0, amp=0.14),
            _silence(0.8),
            _harmonic_segment(4.0, 210.0, amp=0.18),
            _silence(0.8),
            _harmonic_segment(3.5, 180.0, amp=0.12),
        ]
    )
    clips = emotion_miner.segment_speech_clips(audio, SR, min_s=2.0, max_s=10.0)
    assert len(clips) == 3
    for s0, s1 in clips:
        dur = (s1 - s0) / float(SR)
        assert 2.0 <= dur <= 10.0

    # Continuous 22s block with quiet dips -> splits into [3.0, 10.0]s chunks
    long_block = _harmonic_segment(22.0, 175.0, amp=0.16, syllable_hz=3.5)
    for dip_s in (6.5, 14.0):
        d0 = int(dip_s * SR)
        long_block[d0 : d0 + int(0.18 * SR)] *= 0.02
    split_clips = emotion_miner.segment_speech_clips(long_block, SR, min_s=3.0, max_s=10.0)
    assert len(split_clips) >= 3
    for s0, s1 in split_clips:
        dur = (s1 - s0) / float(SR)
        assert 3.0 <= dur <= 10.05

    # Silence and sub-1s return []
    assert emotion_miner.segment_speech_clips(_silence(5.0), SR) == []
    assert emotion_miner.segment_speech_clips(_harmonic_segment(0.6, 180.0), SR) == []

    # Soft nhe segment (-28 dB relative to loud nhan segment) is preserved
    loud_soft = np.concatenate(
        [
            _harmonic_segment(3.0, 230.0, amp=0.50),
            _silence(0.8),
            _harmonic_segment(3.0, 160.0, amp=0.50 * (10.0 ** (-28.0 / 20.0))),
        ]
    )
    preserved = emotion_miner.segment_speech_clips(loud_soft, SR, min_s=1.5, max_s=10.0)
    assert len(preserved) == 2


def test_acoustic_differentiation_across_all_6_emotions():
    # Build 6 distinct synthetic clips matching the 6 canonical emotions
    gap = _silence(0.9)
    seg_tram = _harmonic_segment(3.0, 115.0, 112.0, amp=0.11, syllable_hz=2.6)
    seg_nhan = _harmonic_segment(3.0, 240.0, 240.0, amp=0.34, syllable_hz=3.8, vibrato_st=2.6)
    seg_hoi = _harmonic_segment(3.0, 175.0, 295.0, amp=0.16, syllable_hz=3.5)
    seg_nhanh = _harmonic_segment(3.0, 205.0, 205.0, amp=0.16, syllable_hz=5.8)
    seg_nhe = _harmonic_segment(3.0, 155.0, 155.0, amp=0.06, syllable_hz=2.3, internal_pause_s=0.75)
    seg_ke = _harmonic_segment(3.0, 175.0, 175.0, amp=0.16, syllable_hz=3.7)

    ordered = [
        ("tram", seg_tram),
        ("nhan", seg_nhan),
        ("hoi", seg_hoi),
        ("nhanh", seg_nhanh),
        ("nhe", seg_nhe),
        ("ke", seg_ke),
    ]
    parts = []
    windows: dict[str, tuple[float, float]] = {}
    cur_t = 0.0
    for name, seg in ordered:
        parts.append(seg)
        dur = seg.size / float(SR)
        windows[name] = (cur_t, cur_t + dur)
        parts.append(gap)
        cur_t += dur + (gap.size / float(SR))
    mix = np.concatenate(parts)

    res = emotion_miner.mine_emotions_from_array(mix, SR, top=2, transcribe=False)
    assert res.segments_scanned == 6
    assert set(res.by_emotion.keys()) == set(emotion_miner.EMOTIONS)

    for emo, (w0, w1) in windows.items():
        cands = res.by_emotion[emo]
        assert 1 <= len(cands) <= 2
        scores = [c.score for c in cands]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)
        top1 = cands[0]
        # Top-1 candidate center should fall inside the corresponding synthetic clip
        center = 0.5 * (top1.start_s + top1.end_s)
        assert w0 <= center <= w1, (
            f"Emotion {emo!r} matched ({top1.start_s:.2f}, {top1.end_s:.2f}) "
            f"instead of expected ({w0:.2f}, {w1:.2f}); all={[(c.start_s, c.score) for c in cands]}"
        )


def test_asr_injection_deduplication_and_fallbacks():
    audio = np.concatenate(
        [
            _harmonic_segment(2.5, 130.0, amp=0.12),
            _silence(0.8),
            _harmonic_segment(2.5, 230.0, amp=0.25),
        ]
    )
    calls = []

    def fake_asr(chunks, sr):
        calls.append((len(chunks), sr))
        return [f"transcript {i}" for i in range(len(chunks))]

    res = emotion_miner.mine_emotions_from_array(audio, SR, top=1, transcribe=True, asr_fn=fake_asr)
    assert res.asr_used is True
    assert len(calls) == 1
    # Only 2 unique segments even though 6 emotions are returned
    assert calls[0][0] == 2
    assert all(c.transcript.startswith("transcript ") for c in res.candidates)

    # transcribe=False skips ASR
    calls.clear()
    res_no_asr = emotion_miner.mine_emotions_from_array(audio, SR, top=1, transcribe=False, asr_fn=fake_asr)
    assert calls == []
    assert res_no_asr.asr_used is False
    assert all(c.transcript == "" for c in res_no_asr.candidates)

    # Failing asr_fn degrades gracefully without raising
    def broken_asr(chunks, sr):
        raise RuntimeError("boom")

    res_err = emotion_miner.mine_emotions_from_array(audio, SR, top=1, transcribe=True, asr_fn=broken_asr)
    assert res_err.asr_used is False
    assert all(c.transcript == "" for c in res_err.candidates)


def test_decode_media_wav_slice_duration_cap_and_missing_ffmpeg(tmp_path, monkeypatch):
    audio = np.concatenate(
        [
            _harmonic_segment(2.2, 150.0, amp=0.14),
            _silence(0.8),
            _harmonic_segment(2.2, 240.0, amp=0.24),
        ]
    )
    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), audio, 48000 if False else SR, format="WAV", subtype="PCM_16")

    # Decode from path and bytes
    decoded_p, sr_p = emotion_miner.decode_media(wav_path, target_sr=SR)
    assert sr_p == SR and decoded_p.dtype == np.float32 and decoded_p.ndim == 1

    decoded_b, sr_b = emotion_miner.decode_media(wav_path.read_bytes(), target_sr=16000)
    assert sr_b == 16000 and abs(len(decoded_b) / 16000.0 - len(audio) / float(SR)) < 0.05

    # slice_candidate_wav_bytes produces valid 24kHz PCM16 RIFF/WAVE
    clip_bytes = emotion_miner.slice_candidate_wav_bytes(audio, SR, 0.0, 2.0, target_sr=24000)
    with wave.open(io.BytesIO(clip_bytes), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert abs((w.getnframes() / 24000.0) - 2.0) < 0.02

    # mine_emotions end-to-end on file path
    res = emotion_miner.mine_emotions(wav_path, top=1, transcribe=False)
    assert res.segments_scanned == 2
    assert len(res.candidates) > 0

    # Over-duration array rejected cleanly
    too_long = np.zeros(24000 * 5, dtype=np.float32)
    with pytest.raises(ValueError, match="10 phút"):
        emotion_miner.mine_emotions_from_array(too_long, 24000, max_duration_s=2.0)

    # Mocked soundfile.info > max_duration_s rejects BEFORE sf.read is called
    class _FakeInfo:
        frames = 24000 * 700
        samplerate = 24000

    monkeypatch.setattr(sf, "info", lambda *a, **kw: _FakeInfo())
    monkeypatch.setattr(sf, "read", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not read")))
    with pytest.raises(ValueError, match="10 phút"):
        emotion_miner.decode_media(wav_path, max_duration_s=600.0)

    # Missing ffmpeg on non-WAV/corrupt file raises graceful ValueError
    monkeypatch.undo()
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a real mp4")
    monkeypatch.setattr(shutil, "which", lambda *_a, **_kw: None)
    with pytest.raises(ValueError):
        emotion_miner.decode_media(bad_mp4)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed on PATH")
def test_decode_media_mp4_via_ffmpeg(tmp_path):
    wav_in = tmp_path / "src.wav"
    mp4_out = tmp_path / "src.mp4"
    tone = _harmonic_segment(2.0, 190.0, amp=0.18)
    sf.write(str(wav_in), tone, SR, format="WAV", subtype="PCM_16")
    proc = subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=2",
            "-i",
            str(wav_in),
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(mp4_out),
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        pytest.skip("ffmpeg cannot encode test mp4 in this build")
    wav, sr = emotion_miner.decode_media(mp4_out, target_sr=SR)
    assert sr == SR
    assert 1.5 <= (wav.size / float(SR)) <= 2.5


def test_nan_inf_dc_offset_max_s_clamp_and_ffmpeg_timeout(tmp_path, monkeypatch):
    # 1. All-NaN and all-Inf return [] / None, and non-finite +/-Inf zeroed consistently
    assert np.allclose(
        voice_meta._to_mono_float32(np.array([np.nan, np.inf, -np.inf, 0.25], dtype=np.float32)),
        np.array([0.0, 0.0, 0.0, 0.25], dtype=np.float32),
    )
    assert emotion_miner.segment_speech_clips(np.full(SR * 3, np.nan, dtype=np.float32), SR) == []
    assert emotion_miner.segment_speech_clips(np.full(SR * 3, np.inf, dtype=np.float32), SR) == []
    assert voice_meta.estimate_median_f0(np.full(SR * 2, np.nan, dtype=np.float32), SR) is None
    assert voice_meta.estimate_median_f0(np.full(SR * 2, 0.5, dtype=np.float32), SR) is None

    # 2. Isolated NaN/Inf samples do not swallow silence gaps or poison F0/RMS metrics
    s1 = _harmonic_segment(3.0, 180.0, amp=0.14)
    s2 = _harmonic_segment(3.0, 210.0, amp=0.14)
    s2_glitch = s2.copy()
    s2_glitch[100] = np.nan
    s2_glitch[500] = np.inf
    mixed = np.concatenate([s1, _silence(2.0), s2_glitch, _silence(2.0)])
    segs_nan = emotion_miner.segment_speech_clips(mixed, SR, min_s=1.5, max_s=10.0)
    assert len(segs_nan) == 2

    f0_glitch = voice_meta.estimate_median_f0(s2_glitch, SR)
    assert f0_glitch is not None and abs(f0_glitch - 210.0) / 210.0 < 0.02
    ac_glitch = emotion_miner.compute_clip_acoustics(s2_glitch, SR)
    assert ac_glitch.f0_hz > 180.0
    assert -60.0 < ac_glitch.rms_db < 0.0
    assert ac_glitch.pause_ratio < 0.5

    wav_bytes = emotion_miner.slice_candidate_wav_bytes(s2_glitch, SR, 0.0, 2.0, target_sr=SR)
    assert wav_bytes[:4] == b"RIFF"

    # 3. +0.5 DC offset still splits across 2s silence and measures pause_ratio accurately
    quiet = _harmonic_segment(3.0, 180.0, amp=0.05)
    dc_mix = (np.concatenate([quiet, _silence(2.0), quiet]) + 0.5).astype(np.float32)
    segs_dc = emotion_miner.segment_speech_clips(dc_mix, SR, min_s=1.5, max_s=10.0)
    assert len(segs_dc) == 2

    gap_clip = _harmonic_segment(3.0, 180.0, amp=0.05, internal_pause_s=1.0)
    ac_dc = emotion_miner.compute_clip_acoustics((gap_clip + 0.5).astype(np.float32), SR)
    assert 0.20 <= ac_dc.pause_ratio <= 0.50
    assert ac_dc.f0_hz > 150.0

    # 4. 10.0s burst flanked by 2.0s silence never exceeds max_s=10.0 after padding
    burst_10 = _harmonic_segment(10.0, 180.0, amp=0.20)
    padded_burst = np.concatenate([_silence(2.0), burst_10, _silence(2.0)])
    segs_10 = emotion_miner.segment_speech_clips(padded_burst, SR, min_s=1.5, max_s=10.0)
    assert len(segs_10) == 1
    assert (segs_10[0][1] - segs_10[0][0]) / float(SR) <= 10.0

    flat_25 = _harmonic_segment(25.0, 180.0, amp=0.20, syllable_hz=0.0)
    segs_25 = emotion_miner.segment_speech_clips(flat_25, SR, min_s=1.5, max_s=10.0)
    assert len(segs_25) >= 2
    assert all((b - a) / float(SR) <= 10.0 for a, b in segs_25)

    # 5. _decode_ffmpeg_path_capped converts TimeoutExpired into clean ValueError
    class _TimeoutProc:
        def __init__(self):
            self.stdout = io.BytesIO(b"RIFF")
            self.stderr = io.BytesIO(b"")
            self.returncode = None
            self.killed = False

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 10)
            return -9

        def kill(self):
            self.killed = True

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _TimeoutProc())
    with pytest.raises(ValueError, match="quá thời gian"):
        emotion_miner._decode_ffmpeg_path_capped("ffmpeg", tmp_path / "x.mp4", SR, 600.0)


def test_empty_2d_arrays_do_not_emit_nan_or_warnings():
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for shape in ((0, 2), (2, 0), (0,)):
            mono = voice_meta._to_mono_float32(np.zeros(shape, dtype=np.float32))
            assert mono.shape == (0,) and mono.dtype == np.float32
            ac = emotion_miner.compute_clip_acoustics(np.zeros(shape, dtype=np.float32), SR)
            assert ac.duration_s == 0.0
    assert [w for w in rec if issubclass(w.category, RuntimeWarning)] == []


def test_nonfinite_and_invalid_numeric_bounds_rejected():
    tone = _harmonic_segment(1.5, 180.0, amp=0.14)
    buf = io.BytesIO()
    sf.write(buf, tone, SR, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    for bad_dur in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ValueError, match="max_duration_s"):
            emotion_miner.decode_media(wav_bytes, max_duration_s=bad_dur)
        with pytest.raises(ValueError, match="max_duration_s"):
            emotion_miner.mine_emotions_from_array(tone, SR, max_duration_s=bad_dur)

    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
        with pytest.raises(ValueError, match="min_s"):
            emotion_miner.segment_speech_clips(tone, SR, min_s=bad_val)
        with pytest.raises(ValueError, match="max_s"):
            emotion_miner.segment_speech_clips(tone, SR, max_s=bad_val)

    with pytest.raises(ValueError, match="max_s"):
        emotion_miner.segment_speech_clips(tone, SR, min_s=4.0, max_s=2.0)

    for bad_sil in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="min_silence_s"):
            emotion_miner.segment_speech_clips(tone, SR, min_silence_s=bad_sil)
        with pytest.raises(ValueError, match="silence_drop_db"):
            emotion_miner.segment_speech_clips(tone, SR, silence_drop_db=bad_sil)

    with pytest.raises(ValueError):
        emotion_miner.slice_candidate_wav_bytes(tone, SR, float("nan"), 1.0)
    with pytest.raises(ValueError):
        emotion_miner.slice_candidate_wav_bytes(tone, SR, 0.0, float("inf"))
