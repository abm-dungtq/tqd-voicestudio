import ast
from pathlib import Path

import numpy as np
import pytest

from vizipvoice_addons import prosody, script_roles, script_voices

ROOT = Path(__file__).resolve().parents[2]
SR = 24000


def _harmonic_speech(
    seconds: float = 1.6,
    f0_start: float = 150.0,
    f0_end: float = 150.0,
    amp: float = 0.14,
    syllable_hz: float = 4.0,
    bright: bool = False,
) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2.0 * np.pi * np.cumsum(f0) / SR
    sig = np.sin(phase) + 0.55 * np.sin(2.0 * phase) + 0.3 * np.sin(3.0 * phase)
    if bright:
        # Boost ~2.4 kHz harmonic richness for presence/brightness tests
        sig += 0.45 * np.sin(14.0 * phase) + 0.30 * np.sin(18.0 * phase)
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_hz * t)
    return (amp * env * sig / 2.2).astype(np.float32)


def test_constants_and_zero_pitch_shift_invariant():
    assert prosody.PRESETS == ("story", "youtube", "podcast", "news", "manual")
    assert prosody.EMOTIONS == ("ke", "tram", "nhan", "hoi", "nhanh", "nhe")
    assert set(prosody.STYLE_SPECS.keys()) == set(prosody.EMOTIONS)
    for emo, spec in prosody.STYLE_SPECS.items():
        assert spec.key == emo
        assert spec.name == emo
        assert spec.pitch_steps == 0.0
    for preset in prosody.PRESETS:
        for emo in prosody.EMOTIONS:
            for inten in (0.0, 0.35, 0.7, 1.0):
                resolved = prosody.resolve_clause_params(emo, intensity=inten, preset=preset)
                assert resolved.pitch_steps == 0.0


def test_pure_module_has_no_forbidden_imports_or_dong_y_hardcoding():
    prosody_src = (ROOT / "vizipvoice_addons" / "prosody.py").read_text(encoding="utf-8")
    server_src = (ROOT / "vizipvoice_openai_server.py").read_text(encoding="utf-8")

    tree = ast.parse(prosody_src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"scipy", "torch", "torchaudio", "vizipvoice_openai_server", "zipvoice"})

    forbidden = (
        "đông y",
        "âm dương",
        "ngũ hành",
        "quy luật cốt lõi",
        "phép trị cốt yếu",
        "cổ nhân từng nói",
        "người xưa có câu",
    )
    for phrase in forbidden:
        assert phrase not in prosody_src.lower()
        assert phrase not in server_src.lower()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("kể", "ke"),
        ("neutral", "ke"),
        ("story", "ke"),
        ("trầm", "tram"),
        ("ấm", "tram"),
        ("warm", "tram"),
        ("calm", "tram"),
        ("nhấn", "nhan"),
        ("cao trào", "nhan"),
        ("cao_trao", "nhan"),
        ("dramatic", "nhan"),
        ("climax", "nhan"),
        ("hỏi", "hoi"),
        ("question", "hoi"),
        ("nhanh", "nhanh"),
        ("hào hứng", "nhanh"),
        ("sôi nổi", "nhanh"),
        ("excited", "nhanh"),
        ("brisk", "nhanh"),
        ("nhẹ", "nhe"),
        ("thì thầm", "nhe"),
        ("buồn", "nhe"),
        ("soft", "nhe"),
        ("sad", "nhe"),
        ("whisper", "nhe"),
    ],
)
def test_alias_normalization(raw, expected):
    assert prosody.normalize_emotion_name(raw) == expected
    assert prosody.normalize_style_name(raw) == expected


def test_short_tags_and_structured_emo_nesting_and_unmatched_close():
    script = (
        "[emo:tram:0.85] Đoạn mở đầu thật trầm lắng. "
        "[emo:nhan:0.95] Điểm mấu chốt ở đây! [/emo] "
        "Quay lại giọng trầm lắng hơn. [/emo] "
        "[/emo] Đoạn kết bình thường. "
        "[hào hứng] Hook mới đầy năng lượng! "
        "[thì thầm] Lời nhắn nhỏ cuối cùng."
    )
    clauses = prosody.parse_expressive_script(script, preset="manual")
    styles = [c.style for c in clauses]
    assert styles == ["tram", "nhan", "tram", "ke", "nhanh", "nhe"]
    assert clauses[0].intensity == pytest.approx(0.85)
    assert clauses[1].intensity == pytest.approx(0.95)
    assert clauses[2].intensity == pytest.approx(0.85)
    for c in clauses:
        assert "[emo" not in c.text
        assert "[/emo]" not in c.text
        assert "[hào hứng]" not in c.text
        assert "[thì thầm]" not in c.text


def test_intensity_interpolation_targets_and_monotonicity():
    # intensity=0.0 collapses to ke under same preset
    ke0 = prosody.resolve_clause_params("ke", intensity=0.0, preset="manual")
    for emo in prosody.EMOTIONS:
        c0 = prosody.resolve_clause_params(emo, intensity=0.0, preset="manual")
        assert c0.speed_mult == pytest.approx(ke0.speed_mult)
        assert c0.gain_db == pytest.approx(0.0)
        assert c0.eq_profile.is_flat

    # Default intensity=0.7 hits calibrated R2 targets under manual (scale=1.0)
    tram = prosody.resolve_clause_params("tram", 0.7, "manual")
    nhan = prosody.resolve_clause_params("nhan", 0.7, "manual")
    hoi = prosody.resolve_clause_params("hoi", 0.7, "manual")
    nhanh = prosody.resolve_clause_params("nhanh", 0.7, "manual")
    nhe = prosody.resolve_clause_params("nhe", 0.7, "manual")
    assert 0.90 <= tram.speed_mult <= 0.94
    assert 0.92 <= nhan.speed_mult <= 0.96 and 1.3 <= nhan.gain_db <= 1.7 and 190 <= nhan.pause_before_ms <= 230
    assert 400 <= hoi.pause_after_ms <= 450
    assert 1.19 <= nhanh.speed_mult <= 1.23 and 125 <= nhanh.pause_after_ms <= 160 and 0.6 <= nhanh.gain_db <= 1.0
    assert 0.83 <= nhe.speed_mult <= 0.87 and -2.7 <= nhe.gain_db <= -2.2

    # Monotonicity across 0.2 < 0.7 < 1.0
    for emo in ("tram", "nhan", "nhanh", "nhe"):
        p_low = prosody.resolve_clause_params(emo, 0.2, "manual")
        p_mid = prosody.resolve_clause_params(emo, 0.7, "manual")
        p_hi = prosody.resolve_clause_params(emo, 1.0, "manual")
        assert abs(p_low.speed_mult - 1.0) < abs(p_mid.speed_mult - 1.0) < abs(p_hi.speed_mult - 1.0)
        assert abs(p_low.gain_db) < abs(p_mid.gain_db) < abs(p_hi.gain_db)


def test_presets_behavior_manual_vs_auto_presets():
    untagged = (
        "Tại sao chuyện này lại xảy ra thế? "
        "Điều quan trọng nhất trong bài là đây! "
        "Ngẫm lại suốt nhiều năm sau đó..."
    )
    manual_clauses = prosody.parse_expressive_script(untagged, preset="manual")
    assert [c.style for c in manual_clauses] == ["ke", "ke", "ke"]

    # Manual still honors explicit tags
    manual_tagged = prosody.parse_expressive_script(
        "[nhấn] Câu nhấn mạnh. Câu bình thường.", preset="manual"
    )
    assert manual_tagged[0].style == "nhan"

    # Story detects question, emphasis, contemplative
    story_clauses = prosody.parse_expressive_script(untagged, preset="story")
    assert [c.style for c in story_clauses] == ["hoi", "nhan", "tram"]

    # News excludes auto tram/nhe
    news_clauses = prosody.parse_expressive_script("Ngẫm lại nhiều năm sau...", preset="news")
    assert news_clauses[0].style == "ke"

    # YouTube hook opening triggers nhanh
    yt_clauses = prosody.parse_expressive_script("Chào mừng các bạn đến với video hôm nay.", preset="youtube")
    assert yt_clauses[0].style == "nhanh"


def test_paragraph_propagation_and_state_helpers_and_multirole():
    script = "[emo:tram:0.8] Đoạn thứ nhất trầm lắng.\n\nĐoạn thứ hai vẫn còn trong vùng trầm."
    clauses = prosody.parse_expressive_script(script, preset="manual")
    assert len(clauses) == 2
    assert clauses[0].style == "tram" and clauses[1].style == "tram"
    assert clauses[0].paragraph_idx == 0 and clauses[1].paragraph_idx == 1

    # State helpers across chunk splits
    st, inten = prosody.extract_open_emotion_state("[emo:nhan:0.9] Đoạn một.")
    assert (st, inten) == ("nhan", pytest.approx(0.9))
    rebuilt = prosody.prepend_emotion_state("Đoạn hai. [/emo] Đoạn ba.", st, inten)
    c2 = prosody.parse_expressive_script(rebuilt, preset="manual")
    assert [c.style for c in c2] == ["nhan", "ke"]

    st_closed, _ = prosody.extract_open_emotion_state("[emo:tram:0.8] X. [/emo] Y.")
    assert st_closed is None

    # Pause & literal bracket handling
    p_clauses = prosody.parse_expressive_script(
        "Mục [1] bắt đầu. [pause:2.5] Tiếp theo [ngắt=900] kết thúc.", preset="manual"
    )
    assert "[1]" in p_clauses[0].text
    assert p_clauses[0].pause_after_ms == 2500
    assert p_clauses[1].pause_after_ms == 900

    # Multi-role compatibility
    casted = script_roles.apply_cast("Lan: [trầm] Chào anh.\nNam: [nhấn] Tuyệt vời!", {"Lan": "V1", "Nam": "V2"})
    runs = script_voices.split_voice_runs(casted, "V1")
    assert len(runs) == 2
    assert prosody.parse_expressive_script(runs[0][1], preset="manual")[0].style == "tram"
    assert prosody.parse_expressive_script(runs[1][1], preset="manual")[0].style == "nhan"

    # Tag-only detection
    assert prosody.has_speakable_text("[trầm]   [emo:nhan:0.8]") is False
    assert prosody.has_speakable_text("[trầm] Xin chào.") is True


def test_chunker_v2_flag_via_prosody():
    clauses = prosody.parse_expressive_script(
        "Xin chào. Cảm ơn bạn rất nhiều. Hôm nay trời đẹp quá!",
        chunker_mode="v2",
    )
    assert len(clauses) == 1


def test_compute_prosody_score_discriminates_acoustic_cues():
    assert prosody.compute_prosody_score(np.zeros(SR, dtype=np.float32), SR, "ke") == 0.0
    assert prosody.compute_prosody_score(np.ones(100, dtype=np.float32) * 0.2, SR, "ke") == 0.0
    nan_wav = np.full(SR, np.nan, dtype=np.float32)
    assert prosody.compute_prosody_score(nan_wav, SR, "nhan") == 0.0

    rising = _harmonic_speech(f0_start=140.0, f0_end=220.0, amp=0.14)
    falling = _harmonic_speech(f0_start=210.0, f0_end=125.0, amp=0.14)
    assert prosody.compute_prosody_score(rising, SR, "hoi", 0.8) > prosody.compute_prosody_score(
        falling, SR, "hoi", 0.8
    )

    emphatic = _harmonic_speech(f0_start=140.0, f0_end=200.0, amp=0.22, syllable_hz=4.0, bright=True)
    quiet = _harmonic_speech(f0_start=150.0, f0_end=150.0, amp=0.03, syllable_hz=2.5, bright=False)
    assert prosody.compute_prosody_score(emphatic, SR, "nhan", 0.8) > prosody.compute_prosody_score(
        quiet, SR, "nhan", 0.8
    )

    brisk = _harmonic_speech(syllable_hz=5.8, amp=0.14, bright=True)
    slow = _harmonic_speech(syllable_hz=1.8, amp=0.14, bright=False)
    assert prosody.compute_prosody_score(brisk, SR, "nhanh", 0.8) > prosody.compute_prosody_score(
        slow, SR, "nhanh", 0.8
    )


def test_short_tag_inside_scoped_emo_closes_outer_scope():
    c1 = prosody.parse_expressive_script("[emo:tram:0.8] A. [nhấn] B. [/emo] C.", preset="manual")
    assert [x.style for x in c1] == ["tram", "nhan", "ke"]

    c2 = prosody.parse_expressive_script(
        "[emo:tram:0.8] A. [emo:nhan:0.9] B. [nhẹ] C. [/emo] D. [/emo] E.",
        preset="manual",
    )
    assert [x.style for x in c2] == ["tram", "nhan", "nhe", "tram", "ke"]
    assert c2[3].intensity == pytest.approx(0.8)


def test_malformed_and_leading_dot_emo_tags():
    c_dot = prosody.parse_expressive_script("[emo:nhan:.5] Câu chấm. [emo:tram:,4] Câu phẩy.", preset="manual")
    assert [x.style for x in c_dot] == ["nhan", "tram"]
    assert c_dot[0].intensity == pytest.approx(0.5)
    assert c_dot[1].intensity == pytest.approx(0.4)

    c_bad = prosody.parse_expressive_script(
        "Xin chào [emo:nhan:abc] một hai ba bốn năm sáu bảy [emo:] [emo:xyz] [emo:tram:1:2] nhé.",
        preset="manual",
    )
    assert len(c_bad) == 1
    assert "[emo" not in c_bad[0].text
    assert c_bad[0].style == "ke"

    stripped = prosody.strip_tags(
        "[emo:tram:0.9] A [emo:nhan:abc] B [emo:] [emo:xyz] C [1] [2026] [/emo]"
    )
    assert stripped == "A B C [1] [2026]"


def test_tu_tu_alias_does_not_collide_with_slowly():
    assert prosody.normalize_emotion_name("từ từ") is None
    assert prosody.normalize_emotion_name("tu từ") == "hoi"
    assert prosody.normalize_emotion_name("tu tu") == "hoi"
    assert prosody.normalize_emotion_name("câu hỏi tu từ") == "hoi"

    c = prosody.parse_expressive_script("[từ từ] Nói chậm lại thôi.", preset="manual")
    assert len(c) == 1
    assert c[0].style == "ke"
    assert not c[0].text.endswith("?")


def test_consecutive_inline_pauses_accumulate_and_cap():
    c = prosody.parse_expressive_script("Câu một. [pause:1.0] [pause:1.5] Câu hai.", preset="manual")
    assert len(c) == 2
    assert c[0].pause_after_ms == 2500

    c_cap = prosody.parse_expressive_script("Câu một. [pause:6.0] [pause:6.0] Câu hai.", preset="manual")
    assert len(c_cap) == 2
    assert c_cap[0].pause_after_ms == 10000


def test_extract_and_prepend_emotion_stack_preserves_nesting():
    stack = prosody.extract_open_emotion_stack("[emo:tram:0.9] A. [emo:nhan:0.5] B. ")
    assert stack == [("scoped", "tram", pytest.approx(0.9)), ("scoped", "nhan", pytest.approx(0.5))]
    rebuilt = prosody.prepend_emotion_stack("C. [/emo] D. [/emo] E.", stack)
    clauses = prosody.parse_expressive_script(rebuilt, preset="manual")
    assert [(x.style, round(x.intensity, 2)) for x in clauses] == [
        ("nhan", 0.5),
        ("tram", 0.9),
        ("ke", 0.7),
    ]


def test_has_speakable_text_rejects_underscores_and_tag_only_inputs():
    assert prosody.has_speakable_text("___") is False
    assert prosody.has_speakable_text("[trầm] ___") is False
    assert prosody.has_speakable_text("[pause:1.0] ___") is False
    assert prosody.has_speakable_text("[pause:1.0] ___ [pause:1.0]") is False
    assert prosody.has_speakable_text("[emo:tram:0.8] ___ [/emo]") is False
    assert prosody.has_speakable_text("a_b") is True
    assert prosody.has_speakable_text("[trầm] Xin chào.") is True


def test_tag_only_leading_paragraph_does_not_inject_spurious_480ms_pause():
    c1 = prosody.parse_expressive_script("[emo:tram:0.8]\nCâu 1.", preset="manual")
    assert len(c1) == 1
    assert c1[0].style == "tram"
    assert c1[0].pause_before_ms == 0

    rebuilt = prosody.prepend_emotion_stack("\nCâu 2.", [("scoped", "tram", 0.8)])
    c2 = prosody.parse_expressive_script(rebuilt, preset="manual")
    assert len(c2) == 1
    assert c2[0].style == "tram"
    assert c2[0].intensity == pytest.approx(0.8)
    assert c2[0].pause_before_ms == 0

    # Leading explicit [pause:1.0] before newline retains 1000ms (not overwritten by 480ms)
    c_pause = prosody.parse_expressive_script("[pause:1.0]\nCâu 1.", preset="manual")
    assert len(c_pause) == 1
    assert c_pause[0].pause_before_ms == 1000

    # Tag-only paragraph between spoken paragraphs preserves the 480ms paragraph gap
    c_mid = prosody.parse_expressive_script("Câu 1.\n\n[trầm]\nCâu 2.", preset="manual")
    assert len(c_mid) == 2
    assert c_mid[0].pause_after_ms == 480
    assert c_mid[1].style == "tram"


def test_prosody_pause_leading_decimals_and_negative_or_out_of_range_tags():
    c_dot = prosody.parse_expressive_script("Câu một. [pause:.5] Câu hai.", preset="manual")
    assert len(c_dot) == 2
    assert c_dot[0].pause_after_ms == 500
    assert "[pause" not in c_dot[0].text and "[pause" not in c_dot[1].text

    c_comma = prosody.parse_expressive_script("Câu một. [pause:,5] Câu hai.", preset="manual")
    assert len(c_comma) == 2
    assert c_comma[0].pause_after_ms == 500
    assert "[pause" not in c_comma[0].text and "[pause" not in c_comma[1].text

    c_ngat = prosody.parse_expressive_script("Câu một. [ngắt=.5] Câu hai.", preset="manual")
    assert len(c_ngat) == 2
    assert c_ngat[0].pause_after_ms == 80
    assert "[ngắt" not in c_ngat[0].text and "[ngắt" not in c_ngat[1].text

    assert prosody.strip_tags("a [pause:-1] [ngắt=-100] [pause=-100] [pause:11] [pause:.5] [pause:,5] b") == "a b"
    c_neg = prosody.parse_expressive_script("a [pause:-1] [ngắt=-100] [pause=-100] [pause:11] b", preset="manual")
    assert len(c_neg) == 1
    assert c_neg[0].text == "a b."


def test_prosody_empty_2d_audio_returns_empty_without_warnings():
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for shape in ((0, 2), (2, 0), (0,)):
            mono = prosody._to_mono_float32(np.zeros(shape, dtype=np.float32))
            assert mono.shape == (0,) and mono.dtype == np.float32
            score = prosody.compute_prosody_score(np.zeros(shape, dtype=np.float32), 24000, "tram", 0.7)
            assert score == 0.0
    assert [w for w in rec if issubclass(w.category, RuntimeWarning)] == []


def test_punctuation_only_fragments_around_tags_are_not_emitted_as_clauses():
    c_quote = prosody.parse_expressive_script('"[trầm] Này!"', preset="manual")
    assert len(c_quote) == 1
    assert c_quote[0].style == "tram"
    assert "Này" in c_quote[0].text

    c_brackets = prosody.parse_expressive_script("[[trầm]] Xin chào.", preset="manual")
    assert len(c_brackets) == 1
    assert c_brackets[0].style == "tram"
    assert "Xin chào" in c_brackets[0].text

    c_dots = prosody.parse_expressive_script("... [nhấn] Tuyệt vời!", preset="manual")
    assert len(c_dots) == 1
    assert c_dots[0].style == "nhan"
    assert "Tuyệt vời" in c_dots[0].text

    # Oversized pause tags must never trigger OverflowError inside prosody
    c_big_pause = prosody.parse_expressive_script(
        f"Câu một. [ngắt={'9' * 55}] [pause:{'9' * 55}] Câu hai.",
        preset="manual",
    )
    assert len(c_big_pause) == 2
    assert c_big_pause[0].pause_after_ms == 10000


def test_long_tags_over_64_chars_parsed_and_stripped_consistently():
    long_voice_tag = f"[voice=v_{'a' * 78}]"
    assert len(long_voice_tag) == 88
    assert prosody.strip_tags(f"{long_voice_tag} Xin chào.") == "Xin chào."
    assert prosody.has_speakable_text(long_voice_tag) is False
    c_voice = prosody.parse_expressive_script(f"{long_voice_tag} Xin chào.", preset="manual")
    assert len(c_voice) == 1
    assert c_voice[0].text == "Xin chào."

    long_emo_tag = f"[emo: cau_hoi_tu_tu : 0.8{'0' * 50}]"
    assert len(long_emo_tag) > 64
    assert prosody.strip_tags(f"{long_emo_tag} Xin chào.") == "Xin chào."
    assert prosody.has_speakable_text(long_emo_tag) is False
    c_emo = prosody.parse_expressive_script(f"{long_emo_tag} Xin chào mọi người.", preset="manual")
    assert len(c_emo) == 1
    assert c_emo[0].style == "hoi"
    assert c_emo[0].intensity == pytest.approx(0.8)
    assert "[emo:" not in c_emo[0].text

    long_pause_tag = f"[ngắt=0{'0' * 65}500]"
    assert len(long_pause_tag) > 64
    assert prosody.strip_tags(f"Câu một. {long_pause_tag} Câu hai.") == "Câu một. Câu hai."
    assert prosody.has_speakable_text(long_pause_tag) is False
    c_pause = prosody.parse_expressive_script(f"Câu một. {long_pause_tag} Câu hai.", preset="manual")
    assert len(c_pause) == 2
    assert c_pause[0].pause_after_ms == 500
    assert "[ngắt" not in c_pause[0].text

    literal_note = "[đây là ghi chú dài hơn sáu mươi bốn ký tự nhưng không phải thẻ điều khiển]"
    assert len(literal_note) > 64
    assert prosody.strip_tags(f"{literal_note} Xin chào.") == f"{literal_note} Xin chào."
    c_lit = prosody.parse_expressive_script(f"{literal_note} Xin chào.", preset="manual")
    assert len(c_lit) == 1
    assert literal_note in c_lit[0].text


def test_prosody_tag_classification_redos_linear_time_at_24k():
    import time

    n = 24000
    # Valid spaced tags preserve exact semantics
    assert prosody._classify_tag("[ emo : tram : 0.85 ]") == ("emo_open", "tram", pytest.approx(0.85))
    assert prosody._classify_tag("[ pause : 1.5 giây ]") == ("pause_ms", 1500, None)
    assert prosody._classify_tag("[ ngắt = 450 ms ]") == ("pause_ms", 450, None)
    assert prosody._classify_tag("[ trầm ]") == ("emo_short", "tram", pytest.approx(0.7))
    assert prosody._classify_tag("[ voice = Beta ]") == ("voice_skip", None, None)

    for tok in (
        "[emo:a" + " " * n + ":x]",
        "[emo:tram:" + " " * n + "]",
        "[pause:1.5" + " " * n + "x]",
        "[ngắt=100" + " " * n + "x]",
        "[voice=a" + " " * n + "x",
        "[a" + " " * n + ":]",
    ):
        t0 = time.perf_counter()
        prosody._classify_tag(tok)
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in prosody._classify_tag: {dt:.4f}s"

    t0 = time.perf_counter()
    clauses = prosody.parse_expressive_script(
        "Xin chào. [emo:a" + " " * n + ":x] [a" + " " * 1000 + ":]",
        preset="manual",
    )
    dt = time.perf_counter() - t0
    assert dt < 0.1, f"ReDoS regression in parse_expressive_script: {dt:.4f}s"
    assert len(clauses) >= 1 and "Xin chào" in clauses[0].text
