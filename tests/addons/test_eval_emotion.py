"""Model-free unit tests for scripts/eval/eval_emotion.py (Milestone M5)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval import eval_emotion as ee  # noqa: E402


def _make_harmonic_tone(
    sr: int,
    dur_s: float,
    f0_hz: float = 180.0,
    amp: float = 0.2,
    f0_end_hz: float | None = None,
    am_hz: float = 0.0,
) -> np.ndarray:
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    if f0_end_hz is None or abs(f0_end_hz - f0_hz) < 1e-6:
        phase = 2.0 * np.pi * f0_hz * t
    else:
        f_inst = np.linspace(f0_hz, f0_end_hz, n)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    sig = 0.6 * np.sin(phase) + 0.3 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase)
    if am_hz > 0.0:
        sig = sig * (0.55 + 0.45 * np.sin(2.0 * np.pi * am_hz * t))
    env = np.ones(n, dtype=np.float64)
    fade = min(int(0.01 * sr), n // 4)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (sig * env * amp).astype(np.float32)


def _make_summary(
    *,
    v03_cer: float = 0.04,
    v04_cer: float = 0.042,
    v03_fail: float = 0.0,
    v04_fail: float = 0.0,
    v03_sim_eb: float = 0.86,
    v04_sim_eb: float = 0.84,
    v03_sim_1c: float = 0.88,
    v04_sim_1c: float = 0.87,
    v03_rms_std: float = 2.2,
    v04_rms_std: float = 3.0,
    v03_nhan_nhe_db: float = 0.2,
    v04_nhan_nhe_db: float = 3.8,
    v03_nhanh_nhe_wps: float = 1.01,
    v04_nhanh_nhe_wps: float = 1.20,
    v04_f0_spread_eb: float = 38.0,
    v04_f0_spread_1c: float = 14.0,
    v03_pause_total: float = 1.6,
    v04_pause_total: float = 2.4,
    v04_pause_count: float = 5.0,
    v04_pause_max_ms: float = 780.0,
    v04_clip: float = 0.0,
) -> dict:
    v03_all_sim = round((v03_sim_eb + 2.0 * v03_sim_1c) / 3.0, 4)
    v04_all_sim = round((v04_sim_eb + 2.0 * v04_sim_1c) / 3.0, 4)
    return {
        "voice_groups": {
            "vnavc-spk88": "emotion_bank",
            "Đinh-Quyết": "one_clip",
            "Nhã-Uyên": "one_clip",
        },
        "voice_refs": {
            "vnavc-spk88": "wavs/ref_vnavc-spk88.wav",
            "Đinh-Quyết": "wavs/ref_Đinh-Quyết.wav",
            "Nhã-Uyên": "wavs/ref_Nhã-Uyên.wav",
        },
        "v03": {
            "all": {
                "n": 9,
                "mean_cer": v03_cer,
                "median_cer": v03_cer,
                "fail_rate": v03_fail,
                "mean_sim": v03_all_sim,
                "rms_std_db": v03_rms_std,
                "pause_count": 2.5,
                "pause_total_s": v03_pause_total,
                "pause_max_ms": 740.0,
                "clip_fraction": 0.0,
            },
            "by_voice_group": {
                "emotion_bank": {"n": 3, "mean_cer": v03_cer, "mean_sim": v03_sim_eb},
                "one_clip": {"n": 6, "mean_cer": v03_cer, "mean_sim": v03_sim_1c},
            },
            "probe_by_voice_group_emotion": {
                "emotion_bank": {
                    "nhan": {"rms_db": -16.0, "word_rate_wps": 4.2, "syllable_rate_hz": 5.0, "f0_median_hz": 225.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                    "nhe": {"rms_db": -16.0 - v03_nhan_nhe_db, "word_rate_wps": 4.2, "syllable_rate_hz": 5.0, "f0_median_hz": 225.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                    "nhanh": {"rms_db": -16.0, "word_rate_wps": 4.2 * v03_nhanh_nhe_wps, "syllable_rate_hz": 5.0, "f0_median_hz": 225.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                },
                "one_clip": {
                    "nhan": {"rms_db": -16.0, "word_rate_wps": 4.2, "syllable_rate_hz": 5.0, "f0_median_hz": 140.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                    "nhe": {"rms_db": -16.0 - v03_nhan_nhe_db, "word_rate_wps": 4.2, "syllable_rate_hz": 5.0, "f0_median_hz": 140.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                    "nhanh": {"rms_db": -16.0, "word_rate_wps": 4.2 * v03_nhanh_nhe_wps, "syllable_rate_hz": 5.0, "f0_median_hz": 140.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.5, "brightness_db": -5.0},
                },
            },
            "probe_deltas_by_voice_group": {
                "emotion_bank": {"nhan_minus_nhe_rms_db": v03_nhan_nhe_db, "nhanh_over_nhe_wps_ratio": v03_nhanh_nhe_wps, "f0_spread_hz": 5.0},
                "one_clip": {"nhan_minus_nhe_rms_db": v03_nhan_nhe_db, "nhanh_over_nhe_wps_ratio": v03_nhanh_nhe_wps, "f0_spread_hz": 5.0},
            },
            "probe_deltas_by_voice": {},
        },
        "v04": {
            "all": {
                "n": 9,
                "mean_cer": v04_cer,
                "median_cer": v04_cer,
                "fail_rate": v04_fail,
                "mean_sim": v04_all_sim,
                "rms_std_db": v04_rms_std,
                "pause_count": v04_pause_count,
                "pause_total_s": v04_pause_total,
                "pause_max_ms": v04_pause_max_ms,
                "clip_fraction": v04_clip,
            },
            "by_voice_group": {
                "emotion_bank": {"n": 3, "mean_cer": v04_cer, "mean_sim": v04_sim_eb},
                "one_clip": {"n": 6, "mean_cer": v04_cer, "mean_sim": v04_sim_1c},
            },
            "probe_by_voice_group_emotion": {
                "emotion_bank": {
                    "nhan": {"rms_db": -14.5, "word_rate_wps": 4.1, "syllable_rate_hz": 5.0, "f0_median_hz": 240.0, "f0_iqr_st": 3.0, "f0_end_slope_st": -1.2, "brightness_db": -3.0},
                    "nhe": {"rms_db": -14.5 - v04_nhan_nhe_db, "word_rate_wps": 3.9, "syllable_rate_hz": 4.3, "f0_median_hz": 230.0, "f0_iqr_st": 2.1, "f0_end_slope_st": -0.7, "brightness_db": -8.0},
                    "nhanh": {"rms_db": -15.0, "word_rate_wps": 3.9 * v04_nhanh_nhe_wps, "syllable_rate_hz": 5.8, "f0_median_hz": 235.0, "f0_iqr_st": 2.6, "f0_end_slope_st": -0.4, "brightness_db": -4.0},
                },
                "one_clip": {
                    "nhan": {"rms_db": -14.5, "word_rate_wps": 4.1, "syllable_rate_hz": 5.0, "f0_median_hz": 144.0, "f0_iqr_st": 2.9, "f0_end_slope_st": -1.0, "brightness_db": -3.0},
                    "nhe": {"rms_db": -14.5 - v04_nhan_nhe_db, "word_rate_wps": 3.9, "syllable_rate_hz": 4.3, "f0_median_hz": 139.0, "f0_iqr_st": 2.0, "f0_end_slope_st": -0.6, "brightness_db": -8.0},
                    "nhanh": {"rms_db": -15.0, "word_rate_wps": 3.9 * v04_nhanh_nhe_wps, "syllable_rate_hz": 5.8, "f0_median_hz": 142.0, "f0_iqr_st": 2.5, "f0_end_slope_st": -0.3, "brightness_db": -4.0},
                },
            },
            "probe_deltas_by_voice_group": {
                "emotion_bank": {"nhan_minus_nhe_rms_db": v04_nhan_nhe_db, "nhanh_over_nhe_wps_ratio": v04_nhanh_nhe_wps, "f0_spread_hz": v04_f0_spread_eb},
                "one_clip": {"nhan_minus_nhe_rms_db": v04_nhan_nhe_db, "nhanh_over_nhe_wps_ratio": v04_nhanh_nhe_wps, "f0_spread_hz": v04_f0_spread_1c},
            },
            "probe_deltas_by_voice": {
                "vnavc-spk88": {"f0_spread_hz": v04_f0_spread_eb},
                "Đinh-Quyết": {"f0_spread_hz": v04_f0_spread_1c},
                "Nhã-Uyên": {"f0_spread_hz": v04_f0_spread_1c - 2.0},
            },
            "scenario_span_deltas": {"nhan_minus_nhe_rms_db": 4.2},
        },
    }


def test_import_does_not_load_torch_or_transformers():
    code = (
        "import sys; from scripts.eval import eval_emotion; "
        "heavy = [m for m in ('torch', 'transformers', 'vizipvoice_openai_server') if m in sys.modules]; "
        "assert not heavy, f'unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_strip_emotion_tags_keep_pauses_and_scenarios():
    raw = (
        "[kể] Đêm ấy. [pause:0.6] [emo:tram:0.85] Bà ngồi lặng. [/emo] "
        "[nhanh] Bước chân! [hỏi] Ai thế? [nhấn] Mở cửa! [nhẹ] Khẽ thôi. [ngắt=350]"
    )
    v03_txt = ee.strip_emotion_tags_keep_pauses(raw)
    assert "[pause:0.6]" in v03_txt
    assert "[pause:0.350]" in v03_txt
    assert "[ngắt=350]" not in v03_txt
    for bad in ("[kể]", "[emo:tram:0.85]", "[/emo]", "[nhanh]", "[hỏi]", "[nhấn]", "[nhẹ]"):
        assert bad not in v03_txt

    clean = ee.strip_all_tags(raw)
    assert "[pause:0.6]" not in clean
    assert "[ngắt=350]" not in clean
    assert "Đêm ấy." in clean and "Khẽ thôi." in clean

    assert len(ee.SCENARIOS) == 3
    for sc in ee.SCENARIOS:
        spans = ee.plan_v04_span_metadata(sc["text"], preset=sc["preset"], intensity=0.7)
        styles = {s["style"] for s in spans}
        assert len(styles) >= 5, f"scenario {sc['id']} styles={styles}"


def test_detect_pauses_and_acoustics_on_synthetic_waveforms():
    sr = 24000
    part1 = _make_harmonic_tone(sr, 0.8, f0_hz=160.0, amp=0.25, am_hz=4.0)
    gap = np.zeros(int(0.6 * sr), dtype=np.float32)
    part2 = _make_harmonic_tone(sr, 0.8, f0_hz=200.0, amp=0.25, am_hz=5.0)
    wav = np.concatenate([part1, gap, part2])

    pm = ee.detect_pauses(wav, sr, min_pause_ms=100.0)
    assert pm["pause_count"] == 1
    assert 550.0 <= pm["pause_max_ms"] <= 640.0
    assert 0.55 <= pm["pause_total_s"] <= 0.65

    ac = ee.analyze_utterance_acoustics(wav, sr, text="Một hai ba bốn năm sáu bảy tám.")
    assert ac["f0_median_hz"] is not None
    assert 150.0 <= ac["f0_median_hz"] <= 210.0
    assert ac["word_count"] == 8
    assert ac["word_rate_wps"] > 2.0
    assert ac["pause_count"] == 1
    assert ac["clip_fraction"] == 0.0

    # Empty / silence edge cases
    empty_ac = ee.analyze_utterance_acoustics(np.zeros(0, dtype=np.float32), sr)
    assert empty_ac["pause_count"] == 0
    assert empty_ac["word_rate_wps"] == 0.0
    sil_ac = ee.analyze_utterance_acoustics(np.zeros(sr, dtype=np.float32), sr)
    assert sil_ac["pause_count"] == 0


def test_cross_emotion_deltas_from_synthetic_emotion_clips():
    sr = 24000
    clips = {
        "ke": (_make_harmonic_tone(sr, 2.0, f0_hz=180.0, amp=0.18, am_hz=4.5), "một hai ba bốn năm sáu bảy tám"),
        "tram": (_make_harmonic_tone(sr, 2.2, f0_hz=168.0, f0_end_hz=155.0, amp=0.15, am_hz=3.2), "một hai ba bốn năm sáu bảy tám"),
        "nhan": (_make_harmonic_tone(sr, 2.1, f0_hz=192.0, amp=0.35, am_hz=4.2), "một hai ba bốn năm sáu bảy tám"),
        "hoi": (_make_harmonic_tone(sr, 2.0, f0_hz=175.0, f0_end_hz=225.0, amp=0.20, am_hz=4.0), "một hai ba bốn năm sáu bảy tám"),
        "nhanh": (_make_harmonic_tone(sr, 1.5, f0_hz=188.0, amp=0.24, am_hz=6.5), "một hai ba bốn năm sáu bảy tám"),
        "nhe": (_make_harmonic_tone(sr, 2.4, f0_hz=178.0, amp=0.10, am_hz=2.8), "một hai ba bốn năm sáu bảy tám"),
    }
    per_emo = {emo: ee.analyze_utterance_acoustics(w, sr, text=txt) for emo, (w, txt) in clips.items()}
    deltas = ee.compute_cross_emotion_deltas(per_emo)
    assert deltas["nhan_minus_nhe_rms_db"] is not None and deltas["nhan_minus_nhe_rms_db"] > 8.0
    assert deltas["nhanh_over_nhe_wps_ratio"] is not None and deltas["nhanh_over_nhe_wps_ratio"] > 1.4
    assert deltas["nhanh_over_nhe_syl_ratio"] is not None and deltas["nhanh_over_nhe_syl_ratio"] > 1.5
    assert deltas["hoi_minus_tram_end_slope_st"] is not None and deltas["hoi_minus_tram_end_slope_st"] > 1.0
    assert deltas["f0_spread_hz"] is not None and 10.0 <= deltas["f0_spread_hz"] <= 40.0


def test_evaluate_benchmark_gate_pass_and_failure_modes():
    ok = ee.evaluate_benchmark_gate(_make_summary())
    assert ok["gate_passed"] is True
    assert ok["passed_count"] == ok["total_checks"]

    cer_fail = ee.evaluate_benchmark_gate(_make_summary(v03_cer=0.04, v04_cer=0.09))
    assert cer_fail["gate_passed"] is False
    assert any(c["name"] == "cer_non_degradation" and not c["passed"] for c in cer_fail["checks"])

    sim_fail = ee.evaluate_benchmark_gate(_make_summary(v03_sim_1c=0.88, v04_sim_1c=0.81))
    assert sim_fail["gate_passed"] is False
    assert any(c["name"] == "speaker_sim_one_clip" and not c["passed"] for c in sim_fail["checks"])

    flat_prosody = ee.evaluate_benchmark_gate(_make_summary(v04_nhan_nhe_db=0.4, v04_nhanh_nhe_wps=1.01))
    assert flat_prosody["gate_passed"] is False
    failed_names = {c["name"] for c in flat_prosody["checks"] if not c["passed"]}
    assert "probe_nhan_nhe_rms_emotion_bank" in failed_names
    assert "probe_nhan_nhe_rms_one_clip" in failed_names
    assert "probe_nhanh_nhe_rate_emotion_bank" in failed_names
    assert "probe_nhanh_nhe_rate_one_clip" in failed_names

    pause_fail = ee.evaluate_benchmark_gate(_make_summary(v04_pause_count=1.0, v04_pause_max_ms=150.0))
    assert pause_fail["gate_passed"] is False
    assert any(c["name"] == "pause_realization" and not c["passed"] for c in pause_fail["checks"])


def test_build_eval_voices_dir_selects_six_distinct_clips(tmp_path: Path):
    sr = 24000
    wav_dir = tmp_path / "ds" / "wavs"
    wav_dir.mkdir(parents=True)
    manifest = tmp_path / "ds" / "manifest.jsonl"

    specs = [
        ("c1", "88", True, 3.0, 220.0, 220.0, 0.18, 4.0, "câu kể chuẩn"),
        ("c2", "88", True, 3.0, 185.0, 170.0, 0.12, 2.8, "câu trầm lắng"),
        ("c3", "88", True, 3.0, 255.0, 255.0, 0.34, 4.5, "câu nhấn mạnh"),
        ("c4", "88", True, 3.0, 215.0, 275.0, 0.18, 3.8, "câu hỏi tu từ"),
        ("c5", "88", True, 3.0, 235.0, 235.0, 0.24, 6.2, "câu nói nhanh"),
        ("c6", "88", True, 3.0, 225.0, 220.0, 0.08, 2.5, "câu nhẹ nhàng"),
        ("c_long", "88", True, 12.0, 220.0, 220.0, 0.18, 4.0, "câu quá dài bị loại"),
        ("c_unkept", "88", False, 3.0, 220.0, 220.0, 0.18, 4.0, "câu không giữ"),
        ("c_other", "99", True, 3.0, 220.0, 220.0, 0.18, 4.0, "speaker khác"),
    ]
    rows = []
    for cid, spk, kept, dur, f0, f1, amp, am, txt in specs:
        p = wav_dir / f"{cid}.wav"
        wav = _make_harmonic_tone(sr, min(dur, 3.0), f0_hz=f0, f0_end_hz=f1, amp=amp, am_hz=am)
        sf.write(str(p), wav, sr, subtype="PCM_16")
        rows.append({"id": cid, "speaker": spk, "kept": kept, "duration": dur, "text": txt, "wav": str(p)})
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    voices_dir = tmp_path / "eval_voices"
    res = ee.build_eval_voices_dir(voices_dir, manifest_path=manifest, speaker_id="88")
    selected_ids = {v["id"] for v in res["selected"].values()}
    assert len(selected_ids) == 6
    assert selected_ids.isdisjoint({"c_long", "c_unkept", "c_other"})
    assert (voices_dir / "vnavc-spk88.wav").is_file()
    assert (voices_dir / "vnavc-spk88.txt").is_file()
    for emo in ("tram", "nhan", "hoi", "nhanh", "nhe"):
        assert (voices_dir / f"vnavc-spk88__{emo}.wav").is_file()
        assert (voices_dir / f"vnavc-spk88__{emo}.txt").is_file()


def test_render_ab_html_and_artifacts(tmp_path: Path):
    summary = _make_summary()
    summary["gate"] = ee.evaluate_benchmark_gate(summary)
    utterances = [
        {
            "voice": "vnavc-spk88",
            "voice_group": "emotion_bank",
            "scenario": "story",
            "preset": "story",
            "clean_text": "Đêm ấy trời mưa.",
            "v03": {
                "wav_rel": "wavs/v03_vnavc-spk88__story.wav",
                "cer": 0.03,
                "sim": 0.86,
                "fail": False,
                "duration_s": 5.2,
                "f0_median_hz": 228.0,
                "f0_iqr_st": 2.1,
                "rms_std_db": 2.1,
                "pause_count": 3,
                "pause_max_ms": 620.0,
                "asr": "Đêm ấy trời mưa.",
            },
            "v04": {
                "wav_rel": "wavs/v04_vnavc-spk88__story.wav",
                "cer": 0.031,
                "sim": 0.84,
                "fail": False,
                "duration_s": 5.8,
                "f0_median_hz": 231.0,
                "f0_iqr_st": 3.0,
                "rms_std_db": 3.2,
                "pause_count": 5,
                "pause_max_ms": 780.0,
                "asr": "Đêm ấy trời mưa.",
            },
        }
    ]
    probes = [
        {
            "voice": "vnavc-spk88",
            "emotion": "nhan",
            "v03": {"wav_rel": "wavs/v03_probe.wav", "rms_db": -16.0, "word_rate_wps": 4.2, "f0_median_hz": 225.0},
            "v04": {"wav_rel": "wavs/v04_probe.wav", "rms_db": -14.5, "word_rate_wps": 4.0, "f0_median_hz": 235.0},
        }
    ]
    html_out = ee.render_ab_html(summary, utterances, probes=probes)
    out_html = tmp_path / "ab_compare.html"
    out_html.write_text(html_out, encoding="utf-8")
    text = out_html.read_text(encoding="utf-8")
    assert "PASS" in text
    assert "<audio controls" in text
    assert "Chỉ hiện câu khác biệt" in text
    assert "localStorage" in text
    assert "ab_votes.csv" in text


def test_evaluate_benchmark_gate_nan_missing_groups_and_remaining_failures():
    # NaN at index 1 in f0_spread_hz must NOT be swallowed by max()
    s_nan = _make_summary()
    s_nan["v04"]["probe_deltas_by_voice"]["Đinh-Quyết"]["f0_spread_hz"] = 10.0
    s_nan["v04"]["probe_deltas_by_voice"]["Nhã-Uyên"]["f0_spread_hz"] = float("nan")
    res_nan = ee.evaluate_benchmark_gate(s_nan)
    assert res_nan["gate_passed"] is False
    assert any(
        c["name"] == "tone_preservation_f0_spread_one_clip" and not c["passed"]
        for c in res_nan["checks"]
    )

    # Missing voice group in by_voice_group must fail explicitly (not skip)
    for missing_group in ("one_clip", "emotion_bank"):
        s_missing = _make_summary()
        del s_missing["v04"]["by_voice_group"][missing_group]
        res_missing = ee.evaluate_benchmark_gate(s_missing)
        assert res_missing["gate_passed"] is False
        assert any(
            c["name"] == f"speaker_sim_{missing_group}" and not c["passed"]
            for c in res_missing["checks"]
        )

    # Failure modes for speaker_sim_emotion_bank, tone_preservation_f0_spread_*,
    # scenario_span_nhan_nhe_rms, and no_clipping
    s_eb_sim = _make_summary(v03_sim_eb=0.88, v04_sim_eb=0.80)
    res_eb_sim = ee.evaluate_benchmark_gate(s_eb_sim)
    assert res_eb_sim["gate_passed"] is False
    assert any(c["name"] == "speaker_sim_emotion_bank" and not c["passed"] for c in res_eb_sim["checks"])

    s_f0_eb = _make_summary(v04_f0_spread_eb=75.0)
    res_f0_eb = ee.evaluate_benchmark_gate(s_f0_eb)
    assert res_f0_eb["gate_passed"] is False
    assert any(
        c["name"] == "tone_preservation_f0_spread_emotion_bank" and not c["passed"]
        for c in res_f0_eb["checks"]
    )

    s_f0_1c = _make_summary(v04_f0_spread_1c=42.0)
    res_f0_1c = ee.evaluate_benchmark_gate(s_f0_1c)
    assert res_f0_1c["gate_passed"] is False
    assert any(
        c["name"] == "tone_preservation_f0_spread_one_clip" and not c["passed"]
        for c in res_f0_1c["checks"]
    )

    s_span = _make_summary()
    s_span["v04"]["scenario_span_deltas"]["nhan_minus_nhe_rms_db"] = 1.2
    res_span = ee.evaluate_benchmark_gate(s_span)
    assert res_span["gate_passed"] is False
    assert any(c["name"] == "scenario_span_nhan_nhe_rms" and not c["passed"] for c in res_span["checks"])

    s_clip = _make_summary(v04_clip=0.02)
    res_clip = ee.evaluate_benchmark_gate(s_clip)
    assert res_clip["gate_passed"] is False
    assert any(c["name"] == "no_clipping" and not c["passed"] for c in res_clip["checks"])


def test_silence_word_rate_and_total_word_rate_diagnostics():
    sil = ee.analyze_utterance_acoustics(np.zeros(24000, dtype=np.float32), 24000, text="Một hai ba.")
    assert sil["active_speech_s"] == 0.0
    assert sil["word_rate_wps"] == 0.0
    assert sil["total_word_rate_wps"] == 0.0

    # Non-silent clip produces positive total_word_rate_wps and nhanh_over_nhe_tot_wps_ratio
    sr = 24000
    fast_w = _make_harmonic_tone(sr, 1.5, f0_hz=180.0, amp=0.2, am_hz=6.0)
    slow_w = np.concatenate([
        _make_harmonic_tone(sr, 1.8, f0_hz=180.0, amp=0.15, am_hz=3.0),
        np.zeros(int(0.4 * sr), dtype=np.float32),
        _make_harmonic_tone(sr, 0.8, f0_hz=180.0, amp=0.15, am_hz=3.0),
    ])
    ac_fast = ee.analyze_utterance_acoustics(fast_w, sr, text="một hai ba bốn năm sáu")
    ac_slow = ee.analyze_utterance_acoustics(slow_w, sr, text="một hai ba bốn năm sáu")
    assert ac_fast["total_word_rate_wps"] > ac_slow["total_word_rate_wps"] > 0.0
    deltas = ee.compute_cross_emotion_deltas({"nhanh": ac_fast, "nhe": ac_slow})
    assert deltas["nhanh_over_nhe_tot_wps_ratio"] is not None
    assert deltas["nhanh_over_nhe_tot_wps_ratio"] > 1.5


def test_strip_emotion_tags_normalizes_pause_ms_aliases():
    out = ee.strip_emotion_tags_keep_pauses("[trầm] A [ngắt=400] B [pause=250] C")
    assert "[pause:0.400]" in out
    assert "[pause:0.250]" in out
    assert "[trầm]" not in out
    assert "[ngắt=400]" not in out
    assert "[pause=250]" not in out


def test_plan_v04_span_metadata_word_count_and_preprocessor_parity():
    # r"\w+" counts "a - b" as 2 words (56 total <= 60 -> 1 span), whereas r"\S+" would give 84 (> 60)
    hyphen_text = "[kể] " + " ".join(["a - b"] * 18) + ". " + " ".join(["c - d"] * 10) + "."
    spans_hyphen = ee.plan_v04_span_metadata(hyphen_text, preset="story", intensity=0.7)
    assert len(spans_hyphen) == 1

    # Preprocessor expanding numbers pushes 1000 x18 + 2000 x18 over 60 words -> 2 spans
    num_text = "[kể] " + " ".join(["1000"] * 18) + ". " + " ".join(["2000"] * 18) + "."
    assert len(ee.plan_v04_span_metadata(num_text, preset="story", intensity=0.7)) == 1

    def _mock_norm(s: str) -> str:
        return s.replace("1000", "một không không không").replace("2000", "hai không không không")

    spans_norm = ee.plan_v04_span_metadata(
        num_text,
        preset="story",
        intensity=0.7,
        text_preprocessor=_mock_norm,
    )
    assert len(spans_norm) == 2


def test_render_ab_html_fail_escaping_and_data_diff():
    summary = _make_summary(v04_nhanh_nhe_wps=1.01)
    summary["gate"] = ee.evaluate_benchmark_gate(summary)
    assert summary["gate"]["gate_passed"] is False

    xss = '<script>alert("xss")</script>'
    utterances = [
        {
            "voice": "vnavc-spk88",
            "voice_group": "emotion_bank",
            "scenario": "story",
            "preset": "story",
            "clean_text": f"Đêm ấy {xss}",
            "v03": {
                "wav_rel": "wavs/v03.wav",
                "cer": 0.03,
                "sim": 0.86,
                "fail": False,
                "duration_s": 5.2,
                "f0_median_hz": 228.0,
                "f0_iqr_st": 2.1,
                "rms_std_db": 2.1,
                "pause_count": 3,
                "pause_max_ms": 620.0,
                "asr": f"ASR {xss}",
            },
            "v04": {
                "wav_rel": "wavs/v04.wav",
                "cer": 0.031,
                "sim": 0.84,
                "fail": False,
                "duration_s": 5.8,
                "f0_median_hz": 231.0,
                "f0_iqr_st": 3.0,
                "rms_std_db": 2.30,  # delta 0.20 >= 0.15 and duration delta 0.6 >= 0.5
                "pause_count": 5,
                "pause_max_ms": 780.0,
                "asr": "Đêm ấy trời mưa.",
            },
        }
    ]
    html_out = ee.render_ab_html(summary, utterances, probes=[])
    assert "FAIL" in html_out
    assert "<script>alert" not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert 'data-diff="1"' in html_out

