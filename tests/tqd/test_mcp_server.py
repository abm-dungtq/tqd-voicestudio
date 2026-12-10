import asyncio

import httpx

import mcp_server


def _run_create_voice(monkeypatch, tmp_path, **kwargs):
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF....WAVE")
    calls = []

    async def fake_request(method, path, **kw):
        calls.append((method, path, kw))
        return httpx.Response(201, json={"name": "x"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    asyncio.run(mcp_server.create_voice("x", str(wav), consent=kwargs.pop("consent", True), **kwargs))
    assert len(calls) == 1
    method, path, kw = calls[0]
    assert (method, path) == ("POST", "/v1/voices")
    return kw["data"]


def test_create_voice_omits_transcript_when_absent(monkeypatch, tmp_path):
    form = _run_create_voice(monkeypatch, tmp_path)
    assert "ref_text" not in form and "prompt_text" not in form


def test_create_voice_sends_transcript(monkeypatch, tmp_path):
    form = _run_create_voice(monkeypatch, tmp_path, ref_text="abc")
    assert form["ref_text"] == "abc"


def test_create_voice_sends_gender_and_region(monkeypatch, tmp_path):
    form = _run_create_voice(monkeypatch, tmp_path, gender="female", region="nam")
    assert form["gender"] == "female" and form["region"] == "nam"


def test_create_voice_refuses_without_consent(monkeypatch, tmp_path):
    import pytest

    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF....WAVE")

    async def boom(*a, **k):
        raise AssertionError("must not call the API")

    monkeypatch.setattr(mcp_server, "_request", boom)
    with pytest.raises(ValueError, match="consent"):
        asyncio.run(mcp_server.create_voice("x", str(wav)))


def test_create_voice_sends_consent(monkeypatch, tmp_path):
    form = _run_create_voice(monkeypatch, tmp_path)
    assert form["consent"] == "true"


def test_create_job_payload(monkeypatch):
    seen = {}

    async def fake(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(202, json={"id": "j1", "status": "queued"})

    monkeypatch.setattr(mcp_server, "_request", fake)
    out = asyncio.run(mcp_server.create_job("Xin chào", voice_id="V", normalize=True, music_id="m1"))
    assert seen["path"] == "/v1/jobs" and seen["json"]["voice"] == "V" and seen["json"]["music"] == {"id": "m1"}
    assert '"j1"' in out


def test_mcp_tool_schemas_expose_v04_params():
    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert {"list_voices", "synthesize_speech", "create_voice", "create_job", "job_status", "rerender_job_segment"} <= set(tools)
    for name in ("synthesize_speech", "create_job"):
        props = tools[name].input_schema["properties"]
        assert {"preset", "emotion", "intensity", "seed", "expressive_takes"} <= set(props)
    retake_props = tools["rerender_job_segment"].input_schema["properties"]
    assert {"job_id", "segment_index", "emotion", "intensity", "speed", "seed", "preset", "text"} <= set(retake_props)


def test_list_voices_and_resource_preserve_and_default_emotions(monkeypatch):
    import json as _json

    async def fake_request(method, path, **kw):
        assert (method, path) == ("GET", "/v1/voices")
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "V1", "name": "V1", "emotions": ["nhan", "tram"]},
                    {"id": "V2", "name": "V2"},
                ],
            },
        )

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    v_tool = _json.loads(asyncio.run(mcp_server.list_voices()))
    v_res = _json.loads(asyncio.run(mcp_server.voices_resource()))
    for payload in (v_tool, v_res):
        assert payload["data"][0]["emotions"] == ["nhan", "tram"]
        assert payload["data"][1]["emotions"] == []


def test_synthesize_speech_backward_compatible_omits_optional_v04_fields(monkeypatch, tmp_path):
    seen = {}

    async def fake_request(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(200, content=b"RIFF\x00\x00\x00\x00WAVE", headers={"x-tqd-history-id": "h1"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    monkeypatch.setattr(mcp_server, "HTTP_MODE", False)
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mcp_server, "_audio_duration_seconds", lambda c, f, r: 0.5)

    blocks = asyncio.run(mcp_server.synthesize_speech("Xin chào", voice_id="Alpha"))
    assert seen["path"] == "/v1/audio/speech"
    assert seen["json"]["style"] == "auto"
    for k in ("preset", "emotion", "intensity", "seed", "expressive_takes"):
        assert k not in seen["json"]
    assert len(blocks) == 1 and '"status": "success"' in blocks[0].text


def test_synthesize_speech_forwards_v04_params_and_http_mode(monkeypatch, tmp_path):
    import json as _json

    seen = {}

    async def fake_request(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(200, content=b"RIFF\x00\x00\x00\x00WAVE", headers={"x-tqd-history-id": "h2"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mcp_server, "_audio_duration_seconds", lambda c, f, r: 0.5)

    monkeypatch.setattr(mcp_server, "HTTP_MODE", False)
    asyncio.run(
        mcp_server.synthesize_speech(
            "Xin chào",
            voice_id="Alpha",
            preset="youtube",
            emotion="trầm",
            intensity=0.85,
            seed=123,
            expressive_takes=2,
        )
    )
    assert seen["json"]["preset"] == "youtube"
    assert seen["json"]["emotion"] == "tram"
    assert seen["json"]["intensity"] == 0.85
    assert seen["json"]["seed"] == 123
    assert seen["json"]["expressive_takes"] == 2

    monkeypatch.setattr(mcp_server, "HTTP_MODE", True)
    blocks = asyncio.run(
        mcp_server.synthesize_speech(
            "Xin chào",
            voice_id="Alpha",
            preset="story",
            emotion="nhan",
            intensity=0.9,
        )
    )
    assert len(blocks) == 2
    assert blocks[0].type == "audio"
    assert _json.loads(blocks[1].text)["history_id"] == "h2"


def test_synthesize_speech_validation_errors(monkeypatch):
    import pytest

    async def boom(*a, **k):
        raise AssertionError("must not call _request")

    monkeypatch.setattr(mcp_server, "_request", boom)
    bad_cases = [
        {"text": "   "},
        {"text": "ok", "preset": ""},
        {"text": "ok", "preset": "   "},
        {"text": "ok", "preset": "bad_preset"},
        {"text": "ok", "emotion": ""},
        {"text": "ok", "emotion": "   "},
        {"text": "ok", "emotion": "angry_bird"},
        {"text": "ok", "intensity": 1.8},
        {"text": "ok", "intensity": -0.1},
        {"text": "ok", "intensity": float("nan")},
        {"text": "ok", "speed": 2.5},
        {"text": "ok", "seed": -1},
        {"text": "ok", "expressive_takes": 5},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mcp_server.synthesize_speech(**kwargs))


def test_create_job_forwards_v04_params_and_validates(monkeypatch):
    import pytest

    seen = {}

    async def fake(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(202, json={"id": "j9", "status": "queued"})

    monkeypatch.setattr(mcp_server, "_request", fake)
    out = asyncio.run(
        mcp_server.create_job(
            "Xin chào dài",
            voice_id="Alpha",
            preset="podcast",
            emotion="nhẹ",
            intensity=0.75,
            seed=7,
            expressive_takes=2,
        )
    )
    assert seen["path"] == "/v1/jobs"
    assert seen["json"]["sample_rate"] == 48000
    assert seen["json"]["preset"] == "podcast"
    assert seen["json"]["emotion"] == "nhe"
    assert seen["json"]["intensity"] == 0.75
    assert seen["json"]["seed"] == 7
    assert seen["json"]["expressive_takes"] == 2
    assert '"j9"' in out

    for bad in (
        {"text": "   "},
        {"text": "ok", "preset": ""},
        {"text": "ok", "preset": "   "},
        {"text": "ok", "preset": "invalid"},
        {"text": "ok", "emotion": ""},
        {"text": "ok", "emotion": "   "},
        {"text": "ok", "intensity": 1.5},
        {"text": "ok", "speed": 3.0},
    ):
        with pytest.raises(ValueError):
            asyncio.run(mcp_server.create_job(**bad))


def test_rerender_job_segment_payload_and_validation(monkeypatch):
    import json as _json
    import pytest

    seen = {}

    async def fake(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(200, json={"id": "j1", "status": "done", "segments": [{"idx": 1, "emotion": "nhan"}]})

    monkeypatch.setattr(mcp_server, "_request", fake)
    res = _json.loads(
        asyncio.run(
            mcp_server.rerender_job_segment(
                "j1",
                1,
                emotion="nhấn",
                intensity=0.85,
                speed=0.95,
                seed=99,
                preset="story",
                text="Đoạn mới",
            )
        )
    )
    assert seen["method"] == "POST"
    assert seen["path"] == "/v1/jobs/j1/segments/1/rerender"
    assert seen["json"] == {
        "speed": 0.95,
        "preset": "story",
        "emotion": "nhan",
        "intensity": 0.85,
        "seed": 99,
        "text": "Đoạn mới",
    }
    assert res["segments"][0]["emotion"] == "nhan"

    for bad in (
        {"job_id": "  ", "segment_index": 0},
        {"job_id": "j1", "segment_index": -1},
        {"job_id": "j1", "segment_index": 0, "text": "   "},
        {"job_id": "j1", "segment_index": 0, "intensity": 2.0},
        {"job_id": "j1", "segment_index": 0, "speed": 0.2},
        {"job_id": "j1", "segment_index": 0, "emotion": ""},
        {"job_id": "j1", "segment_index": 0, "emotion": "   "},
        {"job_id": "j1", "segment_index": 0, "emotion": "invalid"},
        {"job_id": "j1", "segment_index": 0, "preset": ""},
        {"job_id": "j1", "segment_index": 0, "preset": "   "},
        {"job_id": "j1", "segment_index": 0, "preset": "invalid"},
    ):
        with pytest.raises(ValueError):
            asyncio.run(mcp_server.rerender_job_segment(**bad))


def test_mcp_call_tool_rejects_bool_numeric_params_and_allows_json_numbers(monkeypatch, tmp_path):
    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    async def boom(*a, **k):
        raise AssertionError("must not call _request on invalid tool input")

    monkeypatch.setattr(mcp_server, "_request", boom)

    bool_cases = [
        ("synthesize_speech", {"text": "Xin chào", "intensity": True}),
        ("synthesize_speech", {"text": "Xin chào", "intensity": False}),
        ("synthesize_speech", {"text": "Xin chào", "seed": True}),
        ("synthesize_speech", {"text": "Xin chào", "seed": False}),
        ("synthesize_speech", {"text": "Xin chào", "expressive_takes": True}),
        ("synthesize_speech", {"text": "Xin chào", "speed": True}),
        ("create_job", {"text": "Xin chào", "intensity": True}),
        ("create_job", {"text": "Xin chào", "seed": True}),
        ("create_job", {"text": "Xin chào", "expressive_takes": True}),
        ("create_job", {"text": "Xin chào", "speed": False}),
        ("rerender_job_segment", {"job_id": "j1", "segment_index": True}),
        ("rerender_job_segment", {"job_id": "j1", "segment_index": False}),
        ("rerender_job_segment", {"job_id": "j1", "segment_index": 0, "intensity": True}),
        ("rerender_job_segment", {"job_id": "j1", "segment_index": 0, "seed": True}),
        ("rerender_job_segment", {"job_id": "j1", "segment_index": 0, "speed": False}),
        ("synthesize_speech", {"text": "Xin chào", "preset": "   "}),
        ("synthesize_speech", {"text": "Xin chào", "emotion": ""}),
    ]
    for tool_name, args in bool_cases:
        with pytest.raises(ToolError):
            asyncio.run(mcp_server.mcp.call_tool(tool_name, args))

    seen = {}

    async def fake_request(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(200, content=b"RIFF\x00\x00\x00\x00WAVE", headers={"x-tqd-history-id": "h3"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    monkeypatch.setattr(mcp_server, "HTTP_MODE", False)
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mcp_server, "_audio_duration_seconds", lambda c, f, r: 0.5)

    res = asyncio.run(
        mcp_server.mcp.call_tool(
            "synthesize_speech",
            {"text": "Xin chào", "voice_id": "Alpha", "intensity": 1, "seed": 0, "expressive_takes": 2, "speed": 1},
        )
    )
    assert not res.is_error
    assert seen["json"]["intensity"] == 1.0
    assert seen["json"]["seed"] == 0
    assert seen["json"]["expressive_takes"] == 2
    assert seen["json"]["speed"] == 1.0


def test_job_status_and_rerender_validate_and_quote_job_id(monkeypatch):
    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    async def boom(*a, **k):
        raise AssertionError("must not call _request on invalid job_id")

    monkeypatch.setattr(mcp_server, "_request", boom)

    for bad_jid in ("", "   ", ".", " . ", "../voices", "a/b", "a\\b", "j\x001", "a..b"):
        with pytest.raises(ValueError):
            asyncio.run(mcp_server.job_status(bad_jid))
        with pytest.raises(ValueError):
            asyncio.run(mcp_server.rerender_job_segment(bad_jid, 0))
        with pytest.raises(ToolError):
            asyncio.run(mcp_server.mcp.call_tool("job_status", {"job_id": bad_jid}))
        with pytest.raises(ToolError):
            asyncio.run(mcp_server.mcp.call_tool("rerender_job_segment", {"job_id": bad_jid, "segment_index": 0}))

    seen_paths = []

    async def fake_request(method, path, **kw):
        seen_paths.append((method, path))
        return httpx.Response(200, json={"id": "job 1#a", "status": "queued"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    asyncio.run(mcp_server.job_status("job 1#a"))
    asyncio.run(mcp_server.rerender_job_segment("job 1#a", 0))
    asyncio.run(mcp_server.job_status("job-123_abc.xyz"))
    assert seen_paths == [
        ("GET", "/v1/jobs/job%201%23a"),
        ("POST", "/v1/jobs/job%201%23a/segments/0/rerender"),
        ("GET", "/v1/jobs/job-123_abc.xyz"),
    ]


def test_job_status_save_audio_derives_extension_from_content_type(monkeypatch, tmp_path):
    import json as _json

    monkeypatch.setattr(mcp_server, "HTTP_MODE", False)
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path)

    for ctype, expected_ext in (
        ("audio/mpeg", "mp3"),
        ("audio/mpeg; charset=binary", "mp3"),
        ("audio/flac", "flac"),
        ("audio/ogg; codecs=opus", "opus"),
        ("audio/wav", "wav"),
        ("audio/pcm", "pcm"),
        ("application/octet-stream", "bin"),
    ):
        async def fake_request(method, path, _ct=ctype, **kw):
            if path == "/v1/jobs/j1":
                return httpx.Response(200, json={"id": "j1", "status": "done", "audio_url": "/v1/jobs/j1/audio"})
            return httpx.Response(200, content=b"AUDIOBYTES", headers={"content-type": _ct})

        monkeypatch.setattr(mcp_server, "_request", fake_request)
        info = _json.loads(asyncio.run(mcp_server.job_status("j1", save_audio=True)))
        assert info["path"].endswith(f"job-j1.{expected_ext}"), f"{ctype} -> {info['path']}"
        assert (tmp_path / f"job-j1.{expected_ext}").read_bytes() == b"AUDIOBYTES"


def test_mcp_nfd_vietnamese_emotion_normalized(monkeypatch, tmp_path):
    import unicodedata

    seen = {}

    async def fake_request(method, path, **kw):
        seen.update(method=method, path=path, json=kw["json"])
        return httpx.Response(200, content=b"RIFF\x00\x00\x00\x00WAVE", headers={"x-tqd-history-id": "h-nfd"})

    monkeypatch.setattr(mcp_server, "_request", fake_request)
    monkeypatch.setattr(mcp_server, "HTTP_MODE", False)
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mcp_server, "_audio_duration_seconds", lambda c, f, r: 0.5)

    nfd_tram = unicodedata.normalize("NFD", "trầm")
    asyncio.run(mcp_server.synthesize_speech("Xin chào", voice_id="Alpha", emotion=nfd_tram))
    assert seen["json"]["emotion"] == "tram"


def test_mcp_rejects_seed_above_uint32_max(monkeypatch):
    import pytest

    async def boom(*a, **k):
        raise AssertionError("must not call _request")

    monkeypatch.setattr(mcp_server, "_request", boom)
    with pytest.raises(ValueError, match="seed"):
        asyncio.run(mcp_server.synthesize_speech("Xin chào", seed=2**32))
    with pytest.raises(ValueError, match="seed"):
        asyncio.run(mcp_server.create_job("Xin chào", seed=2**32))
    with pytest.raises(ValueError, match="seed"):
        asyncio.run(mcp_server.rerender_job_segment("j1", 0, seed=2**32))
