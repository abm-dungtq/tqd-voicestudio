import socket

import pytest

from tqd_voicestudio import daemon
from tqd_voicestudio.cli import main
from tqd_voicestudio.config import Config


def test_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_health_none_on_closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert daemon.health(Config(port=port)) is None


def test_say_without_text_is_usage_error():
    with pytest.raises(SystemExit) as exc:
        main(["say"])
    assert exc.value.code == 2


def test_ensure_server_waits_for_loading_server(monkeypatch):
    states = iter([{"status": "loading"}, {"status": "loading"}, {"status": "ok", "voices": 3}])
    monkeypatch.setattr(daemon, "health", lambda cfg, timeout=1.0: next(states))
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)

    def boom(*a, **k):
        raise AssertionError("Popen must not be called while a server is loading")

    monkeypatch.setattr(daemon.subprocess, "Popen", boom)
    cfg = Config(port=8765)
    assert daemon.ensure_server(cfg, wait_s=30) == "http://127.0.0.1:8765"


def _windows_ensure(monkeypatch, tmp_path, wmi, detached):
    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)
    states = iter([None, {"status": "ok", "voices": 1}])
    monkeypatch.setattr(daemon, "health", lambda cfg, timeout=1.0: next(states))
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    monkeypatch.setattr(daemon, "_spawn_wmi", wmi)
    monkeypatch.setattr(daemon, "_spawn_detached", detached)
    cfg = Config(port=8765, device="cpu", fp16=False)
    return daemon.ensure_server(cfg, wait_s=30)


def test_windows_uses_wmi_and_writes_pid(monkeypatch, tmp_path):
    import json

    def no_detached(cmd, env):
        raise AssertionError("detached must not be used when WMI works")

    url = _windows_ensure(monkeypatch, tmp_path, lambda cmd, cwd: 4242, no_detached)
    assert url == "http://127.0.0.1:8765"
    assert (tmp_path / "server.pid").read_text(encoding="utf-8") == "4242"
    env = json.loads((tmp_path / "server.env.json").read_text(encoding="utf-8"))
    assert env["VIZIPVOICE_DEVICE"] == "cpu" and env["VIZIPVOICE_FP16"] == "0"
    assert env["PORT"] == "8765"


def test_windows_falls_back_to_detached_when_wmi_fails(monkeypatch, tmp_path, capsys):
    def wmi_fail(cmd, cwd):
        raise RuntimeError("WMI spawn failed: denied")

    _windows_ensure(monkeypatch, tmp_path, wmi_fail, lambda cmd, env: 777)
    assert (tmp_path / "server.pid").read_text(encoding="utf-8") == "777"
    assert "spawn: detached (WMI failed: WMI spawn failed: denied)" in capsys.readouterr().err


def test_serve_env_file_is_loaded(monkeypatch, tmp_path):
    import json

    from tqd_voicestudio import cli

    f = tmp_path / "env.json"
    f.write_text(json.dumps({"TQD_TEST_ENV_KEY": "giá trị"}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.delenv("TQD_TEST_ENV_KEY", raising=False)
    cli._load_env_file(f)
    import os

    assert os.environ["TQD_TEST_ENV_KEY"] == "giá trị"
    monkeypatch.delenv("TQD_TEST_ENV_KEY")


def test_env_file_prepends_pythonpath_to_sys_path(monkeypatch, tmp_path):
    import json
    import os
    import sys

    from tqd_voicestudio import cli

    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    f = tmp_path / "env.json"
    f.write_text(json.dumps({"PYTHONPATH": os.pathsep.join([a, "", b, a])}), encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    cli._load_env_file(f)
    assert sys.path[:2] == [a, b]
    assert sys.path.count(a) == 1


def test_new_subcommands_parse_and_consent_required(monkeypatch, tmp_path, capsys):
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    p = cli.build_parser()
    a = p.parse_args(["say", "xin chào", "--normalize", "--trim-silence", "--music", "m1", "--job"])
    assert a.normalize and a.trim_silence and a.music == "m1" and a.job
    assert p.parse_args(["jobs", "show", "abc"]).job_id == "abc"
    assert p.parse_args(["import", "x.md", "-o", "o.txt"]).output == "o.txt"
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))
    assert cli.main(["clone", "x", "a.wav"]) == 2
    assert "--consent" in capsys.readouterr().err
    assert cli.main(["key", "webhook"]) == 0
    assert len(capsys.readouterr().out.strip()) >= 32


def test_say_v04_flags_parse_and_say_body_compat(monkeypatch, tmp_path):
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    p = cli.build_parser()
    cfg = Config(default_voice="Alpha")

    a_plain = p.parse_args(["say", "xin chào"])
    body_plain = cli._say_body(a_plain, cfg)
    assert body_plain == {"input": "xin chào", "voice": "Alpha", "response_format": "wav"}

    a_v04 = p.parse_args(["say", "xin chào", "--preset", "youtube", "--emotion", "nhan", "--intensity", "0.85"])
    body_v04 = cli._say_body(a_v04, cfg)
    assert body_v04["preset"] == "youtube"
    assert body_v04["emotion"] == "nhan"
    assert body_v04["intensity"] == pytest.approx(0.85)


@pytest.mark.parametrize(
    "argv",
    [
        ["say", "xin chào", "--preset", "invalid_preset"],
        ["say", "xin chào", "--intensity", "-0.1"],
        ["say", "xin chào", "--intensity", "1.1"],
        ["say", "xin chào", "--intensity", "nan"],
        ["say", "xin chào", "--intensity", "abc"],
        ["say", "xin chào", "--speed", "nan"],
        ["say", "xin chào", "--speed", "inf"],
        ["say", "xin chào", "--speed", "-inf"],
        ["say", "xin chào", "--speed", "0.4"],
        ["say", "xin chào", "--speed", "2.1"],
        ["say", "xin chào", "--speed", "abc"],
    ],
)
def test_say_invalid_preset_intensity_and_speed_exit_2_before_daemon(monkeypatch, argv):
    from tqd_voicestudio import cli

    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("speed_str,expected", [("0.5", 0.5), ("1.0", 1.0), ("2.0", 2.0)])
def test_say_valid_speed_boundaries_accepted(speed_str, expected):
    from tqd_voicestudio import cli

    p = cli.build_parser()
    cfg = Config(default_voice="Alpha")
    args = p.parse_args(["say", "xin chào", "--speed", speed_str])
    body = cli._say_body(args, cfg)
    assert body["speed"] == pytest.approx(expected)


def test_say_posts_v04_fields_to_speech_and_jobs(monkeypatch, tmp_path):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    posts = []

    def fake_post(url, json=None, headers=None, timeout=None, **kw):
        posts.append((url, json))
        if url.endswith("/v1/jobs"):
            return httpx.Response(202, json={"id": "j42", "status": "queued"})
        return httpx.Response(200, content=b"RIFFdata")

    def fake_get(url, headers=None, timeout=None, **kw):
        if url.endswith("/v1/jobs/j42"):
            return httpx.Response(
                200,
                json={"id": "j42", "status": "done", "segments_done": 1, "segments_total": 1, "progress": 1.0, "audio_url": "/v1/jobs/j42/audio"},
            )
        return httpx.Response(200, content=b"RIFFjob")

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    out1 = tmp_path / "out1.wav"
    assert main(["say", "hello", "--preset", "story", "--emotion", "tram", "--intensity", "0.8", "-o", str(out1)]) == 0
    assert out1.read_bytes() == b"RIFFdata"
    assert posts[0][0].endswith("/v1/audio/speech")
    assert posts[0][1]["preset"] == "story" and posts[0][1]["emotion"] == "tram" and posts[0][1]["intensity"] == 0.8

    out2 = tmp_path / "out2.wav"
    assert main(["say", "hello", "--preset", "podcast", "--emotion", "nhe", "--intensity", "0.65", "--job", "-o", str(out2)]) == 0
    assert out2.read_bytes() == b"RIFFjob"
    assert posts[1][0].endswith("/v1/jobs")
    assert posts[1][1]["preset"] == "podcast" and posts[1][1]["emotion"] == "nhe" and posts[1][1]["intensity"] == 0.65


def test_voice_emotions_list_json_table_and_errors(monkeypatch, tmp_path, capsys):
    import json as _json
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    seen_urls = []

    def fake_get(url, headers=None, timeout=None, **kw):
        seen_urls.append(url)
        if "NoSuchVoice" in url:
            return httpx.Response(404, json={"detail": "voice not found"})
        return httpx.Response(
            200,
            json={
                "voice": "Đinh Quyết",
                "emotions": [{"emotion": "tram", "duration_s": 3.4, "transcript": "Xin chào"}],
            },
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    assert main(["voice", "emotions", "list", "Đinh Quyết", "--json"]) == 0
    assert "/v1/voices/%C4%90inh%20Quy%E1%BA%BFt/emotions" in seen_urls[0]
    parsed = _json.loads(capsys.readouterr().out)
    assert parsed["emotions"][0]["emotion"] == "tram"

    assert main(["voice", "emotions", "list", "Đinh Quyết"]) == 0
    out_txt = capsys.readouterr().out
    assert "tram" in out_txt and "3.40s" in out_txt and "Xin chào" in out_txt

    assert main(["voice", "emotions", "list", "NoSuchVoice"]) == 1
    assert "voice not found" in capsys.readouterr().err


def test_voice_emotions_add_missing_file_and_multipart_upload(monkeypatch, tmp_path):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))
    assert main(["voice", "emotions", "add", "Alpha", "--emotion", "tram", "--file", str(tmp_path / "missing.wav")]) == 1

    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF....WAVE")
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    seen = {}

    def fake_post(url, data=None, files=None, headers=None, timeout=None, **kw):
        seen["url"] = url
        seen["data"] = data
        seen["file_keys"] = list(files.keys())
        seen["filename"] = files["audio"][0]
        return httpx.Response(201, json={"emotion": "tram", "voice": "Alpha"})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert main(["voice", "emotions", "add", "Alpha", "--emotion", "tram", "--file", str(wav), "--transcript", "Lời mẫu"]) == 0
    assert seen["url"].endswith("/v1/voices/Alpha/emotions")
    assert seen["data"] == {"emotion": "tram", "transcript": "Lời mẫu"}
    assert seen["file_keys"] == ["audio"] and seen["filename"] == "clip.wav"


def test_voice_emotions_mine_dry_run_vs_save_and_top(monkeypatch, tmp_path, capsys):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))
    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(tmp_path / "missing.wav")]) == 1
    with pytest.raises(SystemExit) as exc:
        main(["voice", "emotions", "mine", "Alpha", "--file", "x.wav", "--top", "0"])
    assert exc.value.code == 2

    media = tmp_path / "long.wav"
    media.write_bytes(b"RIFF....WAVE")
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    calls = []

    def fake_post(url, params=None, files=None, json=None, headers=None, timeout=None, **kw):
        calls.append({"url": url, "params": params, "file_keys": list(files.keys()) if files else None, "json": json})
        if url.endswith("/mine"):
            top = int((params or {}).get("top", 3))
            cands = [
                {"candidate_id": "c1", "emotion": "tram", "start_s": 1.0, "end_s": 5.0, "score": 0.91, "transcript": "Câu trầm\ndòng 2"},
                {"candidate_id": "c2", "emotion": "tram", "start_s": 6.0, "end_s": 9.5, "score": 0.72, "transcript": "Câu trầm 2"},
                {"candidate_id": "c3", "emotion": "nhan", "start_s": 10.0, "end_s": 14.0, "score": 0.88, "transcript": "Câu nhấn"},
            ][:top]
            return httpx.Response(200, json={"candidates": cands})
        return httpx.Response(201, json={"emotion": json["emotion"], "saved": True})

    monkeypatch.setattr(httpx, "post", fake_post)

    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(media), "--top", "1"]) == 0
    out_top1 = capsys.readouterr().out.strip()
    assert len(calls) == 1
    assert calls[0]["params"] == {"top": 1} and calls[0]["file_keys"] == ["audio"]

    calls.clear()
    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(media), "--top", "2"]) == 0
    out_top2 = capsys.readouterr().out.strip()
    assert len(calls) == 1
    assert len(out_top1.splitlines()) <= len(out_top2.splitlines())

    calls.clear()
    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(media), "--top", "3", "--save"]) == 0
    capsys.readouterr()
    assert len(calls) == 3  # 1 mine + 2 unique emotions saved (c1 for tram, c3 for nhan)
    saved_bodies = [c["json"] for c in calls[1:]]
    assert {b["candidate_id"] for b in saved_bodies} == {"c1", "c3"}


def test_voice_emotions_rm_success_and_404_exits_1(monkeypatch, tmp_path):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")

    def fake_delete(url, headers=None, timeout=None, **kw):
        if url.endswith("/nope"):
            return httpx.Response(404, json={"detail": "emotion not found"})
        return httpx.Response(200, json={"deleted": "tram"})

    monkeypatch.setattr(httpx, "delete", fake_delete)
    assert main(["voice", "emotions", "rm", "Alpha", "--emotion", "tram"]) == 0
    assert main(["voice", "emotions", "rm", "Alpha", "--emotion", "nope"]) == 1


def test_voice_emotions_mine_save_handles_null_score(monkeypatch, tmp_path, capsys):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    media = tmp_path / "long.wav"
    media.write_bytes(b"RIFF....WAVE")
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    calls = []

    def fake_post(url, params=None, files=None, json=None, headers=None, timeout=None, **kw):
        calls.append({"url": url, "json": json})
        if url.endswith("/mine"):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"candidate_id": "c_null", "emotion": "tram", "start_s": 0.0, "end_s": 3.0, "score": None, "transcript": "A"},
                        {"candidate_id": "c_best", "emotion": "tram", "start_s": 4.0, "end_s": 7.0, "score": 0.85, "transcript": "B"},
                        {"candidate_id": "c_nhe", "emotion": "nhe", "start_s": 8.0, "end_s": 11.0, "score": None, "transcript": "C"},
                    ]
                },
            )
        return httpx.Response(201, json={"emotion": json["emotion"], "saved": True})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(media), "--save"]) == 0
    capsys.readouterr()
    saved_bodies = [c["json"] for c in calls[1:]]
    assert {b["candidate_id"] for b in saved_bodies} == {"c_best", "c_nhe"}


def test_say_missing_file_exits_1_without_traceback_and_empty_emotion_exits_2(monkeypatch, tmp_path, capsys):
    import json as _json
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))

    missing = tmp_path / "does_not_exist.txt"
    assert main(["say", "-f", str(missing)]) == 1
    assert str(missing) in capsys.readouterr().err

    for bad_argv in (
        ["say", "ok", "--emotion", "  "],
        ["say", "ok", "--emotion", ""],
        ["voice", "emotions", "add", "Alpha", "--emotion", "", "--file", "x.wav"],
        ["voice", "emotions", "add", "Alpha", "--emotion", "  ", "--file", "x.wav"],
        ["voice", "emotions", "rm", "Alpha", "--emotion", ""],
        ["voice", "emotions", "rm", "Alpha", "--emotion", "   "],
    ):
        with pytest.raises(SystemExit) as exc:
            main(bad_argv)
        assert exc.value.code == 2, bad_argv

    media = tmp_path / "empty_mine.wav"
    media.write_bytes(b"RIFF....WAVE")
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: "http://127.0.0.1:9999")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: httpx.Response(200, json={"voice": "Alpha", "candidates": []}),
    )
    capsys.readouterr()
    assert main(["voice", "emotions", "mine", "Alpha", "--file", str(media), "--save", "--json"]) == 0
    out_json = _json.loads(capsys.readouterr().out)
    assert out_json["candidates"] == []


def test_cli_rejects_dot_segment_and_traversal_before_http_requests(monkeypatch, tmp_path, capsys):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))
    for meth in ("get", "post", "delete"):
        monkeypatch.setattr(httpx, meth, lambda *a, **kw: (_ for _ in ()).throw(AssertionError(f"httpx.{meth} must not run")))

    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF....WAVE")

    for bad_emo in ("..", ".", "a/b", "a\\b", "a..b", "bad\x00emo"):
        for argv in (
            ["voice", "emotions", "rm", "Alpha", "--emotion", bad_emo],
            ["voice", "emotions", "add", "Alpha", "--emotion", bad_emo, "--file", str(wav)],
        ):
            with pytest.raises(SystemExit) as exc:
                main(argv)
            assert exc.value.code == 2, argv
        capsys.readouterr()

    for bad_voice in ("..", ".", "a/b", "a\\b", "../voices", " "):
        assert main(["voice", "emotions", "list", bad_voice]) == 2
        assert main(["voice", "emotions", "add", bad_voice, "--emotion", "tram", "--file", str(wav)]) == 2
        assert main(["voice", "emotions", "mine", bad_voice, "--file", str(wav)]) == 2
        assert main(["voice", "emotions", "rm", bad_voice, "--emotion", "tram"]) == 2
        with pytest.raises(ValueError):
            cli._voice_emotions_url("http://127.0.0.1:9999", bad_voice)
        capsys.readouterr()

    for bad_jid in ("../voices", "..", ".", "a/b", "a\\b", "j\x7f1", "   "):
        assert main(["jobs", "show", bad_jid]) == 2
        assert main(["jobs", "cancel", bad_jid]) == 2
        capsys.readouterr()


def test_clone_and_import_missing_file_exit_1_before_daemon(monkeypatch, tmp_path, capsys):
    import httpx
    from tqd_voicestudio import cli

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cli.daemon, "ensure_server", lambda cfg: (_ for _ in ()).throw(AssertionError("no server")))

    missing_wav = tmp_path / "missing.wav"
    assert main(["clone", "VoiceA", str(missing_wav), "--consent", "--text", "hi"]) == 1
    assert str(missing_wav) in capsys.readouterr().err

    assert main(["clone", "../evil", str(missing_wav), "--consent"]) == 2
    capsys.readouterr()

    missing_md = tmp_path / "missing.md"
    assert main(["import", str(missing_md)]) == 1
    assert str(missing_md) in capsys.readouterr().err

    calls = []
    monkeypatch.setattr(
        cli.daemon,
        "ensure_server",
        lambda cfg: calls.append("ensure_server") or "http://127.0.0.1:9999",
    )

    def fake_post(url, json=None, files=None, headers=None, timeout=None, **kw):
        calls.append(("post", url, json))
        return httpx.Response(200, json={"text": "Nội dung từ URL", "title": "Bài mẫu", "words": 4})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert main(["import", "https://example.com/story.html"]) == 0
    captured = capsys.readouterr()
    assert "Nội dung từ URL" in captured.out
    assert calls == ["ensure_server", ("post", "http://127.0.0.1:9999/v1/import", {"url": "https://example.com/story.html"})]
