import vizipvoice_openai_server as srv


def _setup(tmp_path, monkeypatch):
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "lan-anh.txt").write_text("lời của mẫu cũ", encoding="utf-8")
    lib = tmp_path / "lib"
    (lib / "vivos-a").mkdir(parents=True)
    (lib / "vivos-a" / "ref.txt").write_text("lời thư viện", encoding="utf-8")
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices)
    monkeypatch.setattr(srv, "LIBRARY_DIR", lib)


def test_reenroll_does_not_reuse_previous_custom_transcript(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    find = srv.ViZipVoiceEngine._find_library_ref_text
    assert find(None, "lan-anh", include_custom=False) == ""
    assert find(None, "lan-anh") == "lời của mẫu cũ"


def test_library_transcript_still_used_on_reenroll(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert srv.ViZipVoiceEngine._find_library_ref_text(None, "vivos-a", include_custom=False) == "lời thư viện"
