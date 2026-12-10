import unicodedata

import pytest

from vizipvoice_addons import pauses


def test_split_pauses_colon_and_equals_unified():
    text = "Xin chào. [pause:1.5] Tạm biệt [ngắt=800] tiếp tục [pause=500] và [ngắt] hết [pause:2s] xong"
    parts = pauses.split_pauses(text)
    assert [p[0] for p in parts] == [
        "text",
        "pause",
        "text",
        "pause",
        "text",
        "pause",
        "text",
        "pause",
        "text",
        "pause",
        "text",
    ]
    pause_vals = [p[1] for p in parts if p[0] == "pause"]
    assert pause_vals == [1.5, 0.8, 0.5, 0.38, 2.0]


def test_split_pauses_ngat_variants_and_clamping():
    parts = pauses.split_pauses("a [ngat=50] b [ngắt=15000] c [pause=250ms] d")
    vals = [p[1] for p in parts if p[0] == "pause"]
    assert vals == [0.08, 10.0, 0.25]


@pytest.mark.parametrize("bad", ["[pause:0]", "[pause:10.5]", "[pause:11]"])
def test_split_pauses_colon_out_of_range_raises(bad):
    with pytest.raises(pauses.PauseError):
        pauses.split_pauses(f"x {bad} y")


def test_split_pauses_preserves_emotion_and_voice_tags():
    text = "[voice=Lan] [emo:tram:0.8] Câu một [ngắt=600] câu hai [/emo] [trầm] câu ba [pause:1.2] hết"
    parts = pauses.split_pauses(text)
    assert parts[0] == ("text", "[voice=Lan] [emo:tram:0.8] Câu một ")
    assert parts[1] == ("pause", 0.6)
    assert parts[2] == ("text", " câu hai [/emo] [trầm] câu ba ")
    assert parts[3] == ("pause", 1.2)
    assert parts[4] == ("text", " hết")


def test_strip_pauses_keeps_emotion_tags_and_strips_all_pause_syntaxes():
    cleaned = pauses.strip_pauses("[emo:nhan:0.9] A [pause:1.5] B [ngắt=700] C [pause=400] [/emo]")
    assert cleaned == "[emo:nhan:0.9] A B C [/emo]"


@pytest.mark.parametrize("bad", ["[ngắt=-100]", "[ngat=-100]", "[pause=-100]", "[ngắt=-0.5]"])
def test_split_pauses_negative_ms_raises(bad):
    with pytest.raises(pauses.PauseError):
        pauses.split_pauses(f"a {bad} b")


def test_split_pauses_leading_decimal_colon_and_ngat():
    parts_colon = pauses.split_pauses("a [pause:.5] b [pause:,5] c")
    assert [p[1] for p in parts_colon if p[0] == "pause"] == [0.5, 0.5]

    parts_ngat = pauses.split_pauses("a [ngắt=.5] b")
    assert parts_ngat == [("text", "a "), ("pause", 0.08), ("text", " b")]


def test_nfd_vietnamese_pause_tags_split_find_strip_and_validate():
    nfd_ngat = unicodedata.normalize("NFD", "Câu một. [ngắt=500] Câu hai.")
    parts_ngat = pauses.split_pauses(nfd_ngat)
    assert parts_ngat == [("text", "Câu một. "), ("pause", 0.5), ("text", " Câu hai.")]

    nfd_giay = unicodedata.normalize("NFD", "Câu một. [pause:1.5giây] Câu hai.")
    parts_giay = pauses.split_pauses(nfd_giay)
    assert parts_giay == [("text", "Câu một. "), ("pause", 1.5), ("text", " Câu hai.")]

    nfd_both = unicodedata.normalize("NFD", "A [ngắt=500] B [pause:1.5giây] C")
    assert pauses.strip_pauses(nfd_both) == "A B C"
    assert pauses.find_pause_tags(nfd_both) == ["[ngắt=500]", "[pause:1.5giây]"]

    for bad in ("[ngắt=-100]", "[pause:20giây]"):
        with pytest.raises(pauses.PauseError):
            pauses.split_pauses(unicodedata.normalize("NFD", f"Một {bad} hai"))


def test_split_pauses_oversized_numeric_strings_raise_pause_error_not_overflow():
    for bad in (
        f"[ngắt={'9' * 310}]",
        f"[pause={'9' * 310}]",
        f"[pause:{'9' * 310}]",
    ):
        with pytest.raises(pauses.PauseError):
            pauses.split_pauses(f"a {bad} b")

    # Large finite ms value still clamps cleanly to MAX_PAUSE_MS (10.0s)
    parts = pauses.split_pauses(f"a [ngắt={'9' * 20}] b")
    assert parts == [("text", "a "), ("pause", 10.0), ("text", " b")]


def test_split_pauses_redos_linear_time_on_malformed_24k_payloads():
    import time

    n = 24000
    for payload in (
        "[ngắt=100" + " " * n + "x]",
        "[pause:1.5" + " " * n + "x]",
        "[pause:1.5" + " " * (n // 2) + "s" + " " * (n // 2) + "x]",
        "[pause" + " " * n,
        "[ngắt=100 " * 2000,
    ):
        t0 = time.perf_counter()
        parts = pauses.split_pauses(payload)
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in pauses.split_pauses: {dt:.4f}s"
        assert parts == [("text", unicodedata.normalize("NFC", payload))]
