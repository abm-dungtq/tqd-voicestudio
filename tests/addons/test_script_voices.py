import unicodedata

from vizipvoice_addons.script_voices import split_voice_runs


def test_no_tags_single_run():
    assert split_voice_runs("xin chào thế giới", "Đinh-Quyết") == [
        ("Đinh-Quyết", "xin chào thế giới")
    ]


def test_voice_and_giong_tags():
    text = "[voice=MC]Chào buổi sáng.[giọng=Thanh-Vân] Tin tức hôm nay."
    runs = split_voice_runs(text, "Default")
    assert runs == [("MC", "Chào buổi sáng."), ("Thanh-Vân", " Tin tức hôm nay.")]


def test_default_voice_prefix_and_diacritic_names():
    text = "Mở đầu. [voice=Nhã Uyên]Phần hai."
    runs = split_voice_runs(text, "Đinh-Quyết")
    assert runs == [("Đinh-Quyết", "Mở đầu. "), ("Nhã Uyên", "Phần hai.")]


def test_empty_runs_dropped():
    text = "[voice=A]  [voice=B]Nội dung [voice=C]   "
    runs = split_voice_runs(text, "D")
    assert runs == [("B", "Nội dung ")]


def test_empty_input():
    assert split_voice_runs("", "D") == []
    assert split_voice_runs("   ", "D") == []


def test_nfd_giong_tag_switches_voice():
    nfd_text = unicodedata.normalize("NFD", "[giọng=Beta] Xin chào.")
    assert split_voice_runs(nfd_text, "Alpha") == [("Beta", " Xin chào.")]


def test_split_voice_runs_whitespace_only_and_redos_linear_time():
    import time

    # Whitespace-only [voice=   ] is ignored (does not switch to empty voice) while [voice=] is literal
    assert split_voice_runs("[voice=   ] Xin chào.", "Alpha") == [("Alpha", " Xin chào.")]
    assert split_voice_runs("[voice=  Beta  ] Xin chào.", "Alpha") == [("Beta", " Xin chào.")]
    assert split_voice_runs("[voice=] Xin chào.", "Alpha") == [("Alpha", "[voice=] Xin chào.")]

    n = 24000
    for payload in (
        "[voice=" + " " * n,
        "[giọng=" + " " * n + "x",
        "[voice= " * 3000,
    ):
        t0 = time.perf_counter()
        runs = split_voice_runs(payload, "Alpha")
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in split_voice_runs: {dt:.4f}s"
        assert len(runs) >= 1
