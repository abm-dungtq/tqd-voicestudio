import base64
import hashlib
import hmac
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import vizipvoice_openai_server as srv
from tqd_voicestudio import config, jobs as tqd_jobs, store as tqd_store

SR = 24000


def _tone(seconds, freq, amp=0.1):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class FakeEngine:
    max_streams = 1
    active = 0
    waiting = 0

    def __init__(self):
        self.voices = {
            "Alpha": SimpleNamespace(name="Alpha", kind="preset"),
            "Beta": SimpleNamespace(name="Beta", kind="preset"),
        }
        self.calls = []
        self.call_kwargs = []
        self.gate = None
        self.on_call = None

    def list_voices(self):
        return [{"id": v.name, "name": v.name, "kind": v.kind, "gender": None, "region": None} for v in self.voices.values()]

    def resolve_voice(self, name):
        if name in self.voices:
            return self.voices[name]
        raise KeyError(name)

    def delete_voice(self, name):
        entry = self.resolve_voice(name)
        if entry.kind != "custom":
            raise PermissionError("không xóa được giọng studio có sẵn")
        self.voices.pop(entry.name, None)
        return entry

    def acquire(self):
        pass

    def release(self):
        pass

    def synthesize_tensor(
        self,
        text,
        entry,
        speed=None,
        style="auto",
        quality_check=None,
        segments_out=None,
        qc_out=None,
        preset=None,
        emotion=None,
        intensity=0.7,
        seed=None,
        expressive_takes=1,
        **kwargs,
    ):
        self.calls.append((entry.name, text))
        self.call_kwargs.append({
            "voice": entry.name,
            "text": text,
            "speed": speed,
            "style": style,
            "preset": preset,
            "emotion": emotion,
            "intensity": intensity,
            "seed": seed,
            "expressive_takes": expressive_takes,
        })
        if self.on_call:
            self.on_call(text)
        if self.gate is not None:
            self.gate.wait(10)
        freq = 200 + (int(hashlib.md5(entry.name.encode()).hexdigest(), 16) % 5) * 60
        if seed is not None:
            freq += ((int(seed) % 97) - 48) * 0.75
        emo_key = emotion or (style if style and style != "auto" else "")
        if emo_key:
            freq += (sum(ord(c) for c in emo_key) % 23) * 1.5
        if preset:
            freq += (sum(ord(c) for c in preset) % 13) * 0.5
        amp = 0.1 * (0.85 + 0.3 * float(intensity if intensity is not None else 0.7))
        if "SILENCE" in text:
            wav = np.concatenate([_tone(1.0, freq), np.zeros(int(2.0 * SR), np.float32), _tone(1.0, freq)])
        else:
            dur = max(0.5, 0.3 * len(text.split()))
            if speed is not None and float(speed) > 0:
                dur = max(0.25, dur / float(speed))
            wav = _tone(dur, freq, amp=amp)
        if segments_out is not None:
            segments_out.append({"start": 0.0, "end": round(len(wav) / SR, 3), "text": text})
        return torch.from_numpy(wav).unsqueeze(0)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("VIZIPVOICE_LEXICON_PATH", str(tmp_path / "lex.json"))
    for name in ("VIZIPVOICE_API_KEY",):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(srv, "API_KEY", "")
    eng = FakeEngine()
    monkeypatch.setattr(srv, "engine", eng)
    monkeypatch.setattr(srv, "_STORE", None)
    monkeypatch.setattr(srv, "_JOBS", None)
    store = srv.get_store()
    mgr = tqd_jobs.JobManager(
        store, tmp_path / "jobs", render=srv._job_render, assemble=srv._job_assemble,
        webhook_secret=config.ensure_webhook_secret, backoff=(0, 0, 0),
        jobs_max=lambda: config.load().jobs_max,
    )
    monkeypatch.setattr(srv, "_JOBS", mgr)
    client = TestClient(srv.app)
    yield client, eng, tmp_path
    mgr.stop()
    store.close()


def speech(c, **body):
    payload = {"input": "Xin chào các bạn", "voice": "Alpha", "response_format": "wav", "sample_rate": 24000}
    payload.update(body)
    return c.post("/v1/audio/speech", json=payload)


def wait_job(c, jid, status=("done", "failed", "canceled"), timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in status:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {j}")


def wait_job_attempts(c, jid, count=1, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        attempts = c.get(f"/v1/jobs/{jid}").json()["webhook_attempts"]
        if len(attempts) >= count:
            return attempts
        time.sleep(0.05)
    raise AssertionError(f"webhook attempts did not reach {count}: {attempts}")


# ---- cache + history ----
def test_cache_miss_hit_bypass(env):
    c, eng, _ = env
    r1 = speech(c)
    assert r1.status_code == 200 and r1.headers["x-tqd-cache"] == "miss"
    r2 = speech(c)
    assert r2.headers["x-tqd-cache"] == "hit" and r2.content == r1.content
    assert r2.headers["x-tqd-history-id"] == r1.headers["x-tqd-history-id"]
    assert len(eng.calls) == 1
    r3 = speech(c, cache=False)
    assert r3.headers["x-tqd-cache"] == "miss" and len(eng.calls) == 2
    assert speech(c, speed=1.2).headers["x-tqd-cache"] == "miss"


def test_cache_false_never_populates_cache(env):
    c, eng, _ = env
    text = "Câu không được ghi cache"
    r1 = speech(c, input=text, cache=False)
    assert r1.status_code == 200 and r1.headers["x-tqd-cache"] == "miss"
    rows = [r for r in srv.get_store().list_history() if r["text"] == text]
    assert len(rows) == 1 and srv.get_store().get_history(rows[0]["id"])["cache_key"] == ""
    r2 = speech(c, input=text)
    assert r2.headers["x-tqd-cache"] == "miss"
    r3 = speech(c, input=text)
    assert r3.headers["x-tqd-cache"] == "hit"
    assert len(eng.calls) == 2


def test_cache_invalidated_by_voice_reenrollment(env):
    c, eng, tmp = env
    voice_dir = tmp / "enrolled-voices"
    voice_dir.mkdir()
    counter = {"n": 0}

    def enroll(name, wav_bytes, prompt_text, description, force, gender, region, auto_transcribe):
        counter["n"] += 1
        wav_p = voice_dir / f"{name}.wav"
        txt_p = voice_dir / f"{name}.txt"
        # Append one byte per enrollment so size differs even if the mtime granularity
        # cooperates poorly on a fast test machine.
        wav_p.write_bytes(wav_bytes + bytes([counter["n"]]))
        txt_p.write_text(prompt_text or "lời nhắc", encoding="utf-8")
        ns = time.time_ns() + counter["n"] * 1000
        os.utime(wav_p, ns=(ns, ns))
        os.utime(txt_p, ns=(ns, ns))
        entry = SimpleNamespace(
            name=name, kind="custom", wav_path=wav_p, prompt_text=txt_p.read_text(encoding="utf-8"),
            description=description or "fake", transcript_source="user", gender=gender, region=region,
        )
        eng.voices[name] = entry
        return entry

    eng.enroll_voice = enroll
    data = {"name": "ReEnroll", "consent": "true", "prompt_text": "lời nhắc"}
    r = c.post("/v1/voices", files={"file": ("a.wav", wav_bytes(_tone(1, 200)), "audio/wav")}, data=data)
    assert r.status_code == 201, r.text
    assert speech(c, voice="ReEnroll").headers["x-tqd-cache"] == "miss"
    assert speech(c, voice="ReEnroll").headers["x-tqd-cache"] == "hit"
    calls_before = len(eng.calls)
    data["force"] = "true"
    r = c.post("/v1/voices", files={"file": ("a.wav", wav_bytes(_tone(1, 200)), "audio/wav")}, data=data)
    assert r.status_code == 201, r.text
    assert speech(c, voice="ReEnroll").headers["x-tqd-cache"] == "miss"
    assert len(eng.calls) == calls_before + 1


def test_missing_cached_file_falls_back_to_rerender(env, monkeypatch):
    c, eng, _ = env
    text = "Câu cache bị mất file"
    first = speech(c, input=text)
    assert first.headers["x-tqd-cache"] == "miss"
    store = srv.get_store()
    row = store.get_history(first.headers["x-tqd-history-id"])
    os.unlink(row["audio_path"])
    monkeypatch.setattr(store, "find_cached", lambda key: row)
    second = speech(c, input=text)
    assert second.status_code == 200 and second.headers["x-tqd-cache"] == "miss"
    assert len(eng.calls) == 2


def test_prune_history_preserves_rows_referenced_by_jobs(env):
    c, _, _ = env
    old = speech(c, input="Kết quả job cần giữ").headers["x-tqd-history-id"]
    middle = speech(c, input="Kết quả giữa").headers["x-tqd-history-id"]
    newest = speech(c, input="Kết quả mới nhất").headers["x-tqd-history-id"]
    store = srv.get_store()
    jid = store.add_job({"input": "x"}, [{"voice": "Alpha", "text": "x", "join": None}], None, True)
    store.update_job(jid, status="done", history_id=old, finished_at=time.time())
    store.prune_history(1)
    remaining = {r["id"] for r in store.list_history()}
    assert old in remaining and newest in remaining and middle not in remaining
    assert os.path.exists(store.get_history(old)["audio_path"])


def test_cache_invalidated_by_lexicon_change(env):
    c, eng, _ = env
    speech(c)
    assert speech(c).headers["x-tqd-cache"] == "hit"
    assert c.put("/v1/lexicon", json={"entries": {"COVID": "cô vít"}}).status_code == 200
    assert speech(c).headers["x-tqd-cache"] == "miss"
    assert speech(c).headers["x-tqd-cache"] == "hit"


def test_history_list_audio_delete_and_prune(env):
    c, _, tmp = env
    ids = [speech(c, input=f"Câu số {i} ở đây").headers["x-tqd-history-id"] for i in range(3)]
    items = c.get("/v1/history").json()["data"]
    assert [i["id"] for i in items] == ids[::-1]
    assert c.get("/v1/history?limit=1&offset=1").json()["data"][0]["id"] == ids[1]
    audio = c.get(f"/v1/history/{ids[0]}/audio")
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
    assert c.delete(f"/v1/history/{ids[0]}").status_code == 200
    assert c.get(f"/v1/history/{ids[0]}/audio").status_code == 404
    assert c.delete(f"/v1/history/{ids[0]}").status_code == 404
    cfg = config.load()
    cfg.history_max = 2
    config.save(cfg)
    speech(c, input="Câu mới nhất để cắt tỉa")
    remaining = [i["id"] for i in c.get("/v1/history").json()["data"]]
    assert len(remaining) == 2 and ids[1] not in remaining
    assert len(list((tmp / "history").glob("*"))) == 2


# ---- ratings ----
def test_ratings_json_and_jsonl(env):
    c, _, _ = env
    hid = speech(c).headers["x-tqd-history-id"]
    assert c.post("/v1/ratings", json={"history_id": hid, "rating": 1, "note": "tốt"}).status_code == 201
    assert c.post("/v1/ratings", json={"history_id": hid, "segment_index": 0, "rating": -1}).status_code == 201
    assert c.post("/v1/ratings", json={"history_id": hid, "rating": 5}).status_code == 422
    assert c.post("/v1/ratings", json={"rating": 1}).status_code == 400
    assert c.post("/v1/ratings", json={"history_id": "nope", "rating": 1}).status_code == 404
    data = c.get("/v1/ratings").json()["data"]
    assert [r["rating"] for r in data] == [1, -1]
    assert data[0]["text"] == "Xin chào các bạn" and data[0]["voice"] == "Alpha" and data[0]["note"] == "tốt"
    lines = c.get("/v1/ratings?format=jsonl").text.strip().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["segment_index"] == 0


# ---- pauses / roles ----
def test_pause_exact_and_stripped_from_subtitles(env):
    c, _, _ = env
    r = c.post("/v1/audio/speech/timed", json={
        "input": "Xin chào các bạn [pause:2] tạm biệt nhé", "voice": "Alpha",
        "response_format": "wav", "sample_rate": 24000}).json()
    segs = r["segments"]
    assert len(segs) == 2 and "[pause" not in json.dumps(segs) and "[pause" not in r["srt"]
    assert abs((segs[1]["start"] - segs[0]["end"]) - 2.0) < 0.01


def test_pause_validation_400(env):
    c, _, _ = env
    assert speech(c, input="a b [pause:11] c d").status_code == 400
    assert speech(c, input="a b [pause:0] c d").status_code == 400


def test_roles_cast_and_unknown_role(env):
    c, eng, _ = env
    text = "Lan: Chào anh nhé.\nNam: Chào chị nhé."
    assert c.post("/v1/script/roles", json={"input": text}).json() == {"roles": ["Lan", "Nam"]}
    r = c.post("/v1/audio/speech/timed", json={
        "input": text, "voice": "Alpha", "cast": {"Lan": "Alpha", "Nam": "Beta"},
        "response_format": "wav", "sample_rate": 24000}).json()
    assert [s["voice"] for s in r["segments"]] == ["Alpha", "Beta"]
    bad = speech(c, input=text, cast={"Lan": "Alpha"})
    assert bad.status_code == 400 and "Nam" in bad.json()["detail"] and "Lan, Nam" in bad.json()["detail"]
    assert speech(c, input=text, cast={"Lan": "Alpha", "Nam": "Zzz"}).status_code == 400


# ---- post-processing ----
def decode(resp):
    wav, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
    return wav, sr


def test_normalize_hits_minus_16_lufs(env):
    import pyloudnorm

    c, _, _ = env
    r = speech(c, input="một hai ba bốn năm sáu bảy tám chín mười mười một mười hai", normalize=True)
    wav, sr = decode(r)
    lufs = pyloudnorm.Meter(sr).integrated_loudness(wav.astype(np.float64))
    assert abs(lufs + 16.0) < 0.5


def test_trim_silence_keeps_explicit_pause(env):
    c, _, _ = env
    plain = decode(speech(c, input="SILENCE một hai"))[0]
    trimmed = decode(speech(c, input="SILENCE một hai", trim_silence=True))[0]
    assert len(plain) - len(trimmed) > 1.2 * SR
    with_pause = decode(speech(c, input="một hai [pause:2] ba bốn", trim_silence=True))[0]
    without = decode(speech(c, input="một hai ba bốn", trim_silence=True))[0]
    assert abs((len(with_pause) - len(without)) - 2 * SR) < 0.1 * SR
    timed = c.post("/v1/audio/speech/timed", json={
        "input": "SILENCE một hai", "trim_silence": True, "voice": "Alpha", "response_format": "wav",
        "sample_rate": 24000}).json()
    assert timed["segments"][0]["end"] < len(plain) / SR - 1.0


def wav_bytes(wav, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


def test_music_upload_list_delete_and_mix(env):
    c, _, _ = env
    r = c.post("/v1/music", files={"file": ("loop.wav", wav_bytes(_tone(1.0, 330)), "audio/wav")}, data={"name": "nhạc"})
    assert r.status_code == 201
    mid = r.json()["id"]
    assert r.json()["name"] == "nhạc" and abs(r.json()["duration"] - 1.0) < 0.01
    assert [m["id"] for m in c.get("/v1/music").json()["data"]] == [mid]
    base = decode(speech(c, input="một hai ba bốn năm sáu"))[0]
    mixed = decode(speech(c, input="một hai ba bốn năm sáu", music={"id": mid, "volume_db": -6, "fade_s": 0.5}))[0]
    assert len(mixed) == len(base) and not np.allclose(mixed, base)
    assert speech(c, music={"id": "nope"}).status_code == 400
    assert c.post("/v1/music", files={"file": ("x.wav", b"not audio", "audio/wav")}).status_code == 400
    assert c.delete(f"/v1/music/{mid}").status_code == 200
    assert c.delete(f"/v1/music/{mid}").status_code == 404


# ---- jobs ----
class Receiver:
    def __init__(self, statuses, delay=0.0):
        self.statuses = list(statuses)
        self.delay = delay
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append((dict(self.headers), body))
                if outer.delay:
                    time.sleep(outer.delay)
                code = outer.statuses[min(len(outer.requests) - 1, len(outer.statuses) - 1)]
                self.send_response(code)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/hook"

    def close(self):
        self.server.shutdown()


def test_job_lifecycle_webhook_signature_and_downloads(env):
    c, eng, _ = env
    rx = Receiver([200])
    try:
        text = "Đoạn một có nội dung.\n\nĐoạn hai tiếp theo.\n\n[voice=Beta] Đoạn ba khác giọng."
        r = c.post("/v1/jobs", json={"input": text, "voice": "Alpha", "webhook_url": rx.url})
        assert r.status_code == 202
        jid = r.json()["id"]
        job = wait_job(c, jid)
        assert job["status"] == "done" and job["progress"] == 1.0
        assert job["segments_total"] == 3 and job["segments_done"] == 3
        assert job["audio_url"] == f"/v1/jobs/{jid}/audio" and job["history_id"]
        audio = c.get(job["audio_url"])
        assert audio.status_code == 200 and len(decode(audio)[0]) > SR
        srt = c.get(job["srt_url"]).text
        vtt = c.get(job["vtt_url"]).text
        assert "Đoạn hai" in srt and vtt.startswith("WEBVTT")
        assert [j["id"] for j in c.get("/v1/jobs").json()["data"]] == [jid]
        end = time.time() + 5
        while not rx.requests and time.time() < end:
            time.sleep(0.05)
        headers, body = rx.requests[0]
        secret = config.load().webhook_secret
        expect = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert {k.lower(): v for k, v in headers.items()}["x-tqd-signature"] == expect
        payload = json.loads(body)
        assert payload["event"] == "job.done" and payload["job"]["id"] == jid
        assert wait_job_attempts(c, jid)[0]["status"] == 200
    finally:
        rx.close()


def test_job_audio_matches_sync_for_single_segment(env):
    c, _, _ = env
    sync = decode(speech(c, input="Một câu đơn giản thôi"))[0]
    jid = c.post("/v1/jobs", json={"input": "Một câu đơn giản thôi", "voice": "Alpha", "response_format": "wav",
                                   "sample_rate": 24000}).json()["id"]
    wait_job(c, jid)
    job_audio = decode(c.get(f"/v1/jobs/{jid}/audio"))[0]
    assert len(job_audio) == len(sync) and np.allclose(job_audio, sync, atol=1e-3)


def test_webhook_three_attempts_on_500(env):
    c, _, _ = env
    rx = Receiver([500, 500, 500])
    try:
        jid = c.post("/v1/jobs", json={"input": "Một hai ba", "voice": "Alpha", "webhook_url": rx.url}).json()["id"]
        wait_job(c, jid)
        end = time.time() + 5
        while len(rx.requests) < 3 and time.time() < end:
            time.sleep(0.05)
        assert len(rx.requests) == 3
        attempts = wait_job_attempts(c, jid, 3)
        assert [a["status"] for a in attempts] == [500, 500, 500]
    finally:
        rx.close()


def test_done_job_retains_segment_artifacts_until_pruned_while_canceled_deletes(env):
    c, eng, tmp = env
    cfg = config.load()
    cfg.jobs_max = 1
    config.save(cfg)

    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done"
    job_dir = tmp / "jobs" / jid
    assert (job_dir / "seg-0000.wav").is_file() and (job_dir / "seg-0000.json").is_file()
    assert (job_dir / "seg-0001.wav").is_file() and (job_dir / "seg-0001.json").is_file()
    assert len(job["segments"]) == 2
    assert job["segments"][0]["idx"] == 0 and job["segments"][1]["idx"] == 1
    hist = srv.get_store().get_history(job["history_id"])
    assert hist and os.path.isfile(hist["audio_path"]) and os.path.getsize(hist["audio_path"]) > 44

    # Canceled jobs clean up their segment files
    eng.gate = threading.Event()
    started = threading.Event()
    eng.on_call = lambda t: started.set()
    jid_cancel = c.post("/v1/jobs", json={"input": "Đoạn hủy một.\n\nĐoạn hủy hai.", "voice": "Alpha"}).json()["id"]
    assert started.wait(5)
    c.post(f"/v1/jobs/{jid_cancel}/cancel")
    eng.gate.set()
    eng.gate = None
    eng.on_call = None
    assert wait_job(c, jid_cancel)["status"] == "canceled"
    cancel_dir = tmp / "jobs" / jid_cancel
    end = time.time() + 5
    while cancel_dir.exists() and list(cancel_dir.glob("seg-*")) and time.time() < end:
        time.sleep(0.05)
    assert not list(cancel_dir.glob("seg-*")) if cancel_dir.exists() else True

    # Done job segment directory is evicted once prune_jobs() drops it past jobs_max
    jid_newer = c.post("/v1/jobs", json={"input": "Đoạn mới.", "voice": "Alpha"}).json()["id"]
    assert wait_job(c, jid_newer)["status"] == "done"
    assert not job_dir.exists()


def test_create_job_rejects_non_speakable_input_400(env):
    c, _, _ = env
    for bad in ("[pause:2.0]", "[trầm]", "___", "[trầm] [/emo] [pause:1.0]"):
        r = c.post("/v1/jobs", json={"input": bad, "voice": "Alpha"})
        assert r.status_code == 400, (bad, r.status_code, r.text)


def test_job_seed_and_emotion_forwarded_to_engine(env):
    c, eng, _ = env
    jid = c.post(
        "/v1/jobs",
        json={
            "input": "Đoạn một.\n\nĐoạn hai.",
            "voice": "Alpha",
            "preset": "podcast",
            "emotion": "tram",
            "intensity": 0.8,
            "seed": 123,
        },
    ).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done"
    assert len(job["segments"]) == 2
    assert all(s["emotion"] == "tram" and s["seed"] == 123 for s in job["segments"])
    assert all(kw["seed"] == 123 and kw["preset"] == "podcast" and kw["emotion"] == "tram" for kw in eng.call_kwargs)


def test_job_rerender_segment_updates_only_target_segment_audio_and_subtitles(env):
    c, eng, _ = env
    jid = c.post(
        "/v1/jobs",
        json={
            "input": "[trầm] Đoạn một ban đầu khá dài để kiểm tra.\n\nĐoạn hai giữ nguyên.",
            "voice": "Alpha",
            "preset": "manual",
            "subtitles": True,
        },
    ).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done" and len(eng.calls) == 2
    old_hid = job["history_id"]
    old_seg1_start = job["segments"][1]["start_s"]
    old_srt = c.get(job["srt_url"]).text

    r = c.post(
        f"/v1/jobs/{jid}/segments/0/rerender",
        json={"emotion": "nhanh", "speed": 0.75, "seed": 999},
    )
    assert r.status_code == 200, r.text
    upd = r.json()
    assert len(eng.calls) == 3  # only segment 0 was re-rendered
    assert upd["history_id"] != old_hid
    assert upd["segments"][0]["emotion"] == "nhanh"
    assert upd["segments"][0]["seed"] == 999
    assert upd["segments"][0]["speed"] == 0.75
    assert "[trầm]" not in upd["segments"][0]["text"] and "[tram]" not in upd["segments"][0]["text"]
    assert upd["segments"][1]["start_s"] > old_seg1_start
    assert eng.call_kwargs[-1]["emotion"] == "nhanh" and eng.call_kwargs[-1]["seed"] == 999
    new_srt = c.get(upd["srt_url"]).text
    new_vtt = c.get(upd["vtt_url"]).text
    assert new_srt != old_srt and new_vtt.startswith("WEBVTT")


def test_job_rerender_edited_text_and_preset(env):
    c, _, _ = env
    jid = c.post(
        "/v1/jobs",
        json={"input": "Câu gốc ban đầu.\n\nĐoạn hai bình thường.", "voice": "Alpha", "subtitles": True},
    ).json()["id"]
    wait_job(c, jid)
    r = c.post(
        f"/v1/jobs/{jid}/segments/0/rerender",
        json={"text": "Câu đã sửa hoàn toàn mới.", "preset": "news"},
    )
    assert r.status_code == 200, r.text
    upd = r.json()
    assert "Câu đã sửa hoàn toàn mới." in c.get(upd["srt_url"]).text
    assert "Câu đã sửa hoàn toàn mới." in c.get(upd["vtt_url"]).text


def test_job_rerender_error_codes(env):
    c, eng, _ = env
    assert c.post("/v1/jobs/missing/segments/0/rerender", json={"emotion": "tram"}).status_code == 404

    eng.gate = threading.Event()
    started = threading.Event()
    eng.on_call = lambda _t: started.set()
    try:
        jid_cancel = c.post("/v1/jobs", json={"input": "Đoạn hủy.", "voice": "Alpha"}).json()["id"]
        assert started.wait(5)
        assert c.post(f"/v1/jobs/{jid_cancel}/cancel").json()["status"] == "canceled"
    finally:
        eng.gate.set()
        eng.gate = None
        eng.on_call = None
    assert wait_job(c, jid_cancel)["status"] == "canceled"
    assert c.post(f"/v1/jobs/{jid_cancel}/segments/0/rerender", json={"emotion": "nhanh"}).status_code == 409

    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    wait_job(c, jid)
    assert c.post(f"/v1/jobs/{jid}/segments/-1/rerender", json={"emotion": "tram"}).status_code == 400
    assert c.post(f"/v1/jobs/{jid}/segments/999/rerender", json={"emotion": "tram"}).status_code == 404
    for bad in ({"speed": 0.4}, {"speed": 2.1}, {"intensity": -0.5}, {"intensity": 1.5}, {"emotion": "auto"}, {"emotion": "invalid_emo"}):
        assert c.post(f"/v1/jobs/{jid}/segments/0/rerender", json=bad).status_code == 422, bad
    assert c.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"text": "[pause:1.0]"}).status_code == 400
    assert c.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"text": "[voice=NoSuch] Xin chào."}).status_code == 400


def test_job_multi_role_same_voice_no_emotion_leak(env):
    c, _, _ = env
    jid = c.post(
        "/v1/jobs",
        json={
            "input": "Lan: [trầm] Đoạn một của Lan.\n\nTiếp tục lời Lan.\nNam: Lời của Nam.",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Alpha"},
            "preset": "manual",
        },
    ).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done"
    assert [(s["voice"], s["emotion"]) for s in job["segments"]] == [
        ("Alpha", "tram"),
        ("Alpha", "tram"),
        ("Alpha", "ke"),
    ]


def test_job_rerender_with_text_and_emotion_strips_inline_tags(env):
    from vizipvoice_addons import prosody

    c, eng, _ = env
    jid = c.post(
        "/v1/jobs",
        json={"input": "Câu gốc ban đầu.\n\nĐoạn hai.", "voice": "Alpha", "preset": "manual"},
    ).json()["id"]
    wait_job(c, jid)

    bad = c.post(
        f"/v1/jobs/{jid}/segments/0/rerender",
        json={"text": "[trầm] [pause:1.0]", "emotion": "nhanh"},
    )
    assert bad.status_code == 400

    r = c.post(
        f"/v1/jobs/{jid}/segments/0/rerender",
        json={"text": "[trầm] Câu mới. [pause:0.5] Tiếp theo.", "emotion": "nhanh"},
    )
    assert r.status_code == 200, r.text
    upd = r.json()
    seg0 = upd["segments"][0]
    assert seg0["emotion"] == "nhanh"
    assert "[trầm]" not in seg0["text"] and "[tram]" not in seg0["text"]
    assert "[pause:0.5]" in seg0["text"]
    # _synthesize_runs splits [pause:0.5] into two engine calls with an exact 0.5s gap
    recent = eng.call_kwargs[-2:]
    assert [kw["emotion"] for kw in recent] == ["nhanh", "nhanh"]
    assert all("[trầm]" not in kw["text"] and "[tram]" not in kw["text"] for kw in recent)
    for kw in recent:
        clauses = prosody.parse_expressive_script(
            kw["text"],
            default_style=kw["emotion"],
            preset=kw["preset"],
            intensity=kw["intensity"],
        )
        assert clauses and all(cl.style == "nhanh" for cl in clauses)


def test_job_rerender_concurrent_prune_race_returns_200_without_orphans(env):
    c, eng, tmp = env
    cfg = config.load()
    cfg.jobs_max = 1
    config.save(cfg)

    j1 = c.post("/v1/jobs", json={"input": "Việc cũ.", "voice": "Alpha"}).json()["id"]
    assert wait_job(c, j1)["status"] == "done"

    mgr = srv.get_jobs()
    # Add a second done job directly without triggering _finish->prune yet so j1 is evictable
    j2 = srv.get_store().add_job(
        {"input": "Việc mới.", "voice": "Alpha"},
        [{"voice": "Alpha", "text": "Việc mới.", "join": None}],
        None,
        True,
    )
    srv.get_store().update_job(j2, status="done", finished_at=time.time() + 10, history_id="hist-j2")

    snap_taken = threading.Event()
    rerender_in_flight = threading.Event()
    release_rerender = threading.Event()
    orig_active_ids = mgr._active_ids
    snap_calls = {"n": 0}

    def hooked_active_ids():
        ids = orig_active_ids()
        snap_calls["n"] += 1
        if snap_calls["n"] == 1:
            snap_taken.set()
            assert rerender_in_flight.wait(5)
        return ids

    mgr._active_ids = hooked_active_ids
    eng.gate = release_rerender
    eng.on_call = lambda _t: rerender_in_flight.set()

    prune_out = {}
    t_prune = threading.Thread(target=lambda: prune_out.update(removed=mgr.prune_jobs()))
    t_prune.start()
    assert snap_taken.wait(5)

    resp_holder = {}
    t_rr = threading.Thread(
        target=lambda: resp_holder.update(
            r=c.post(f"/v1/jobs/{j1}/segments/0/rerender", json={"emotion": "nhanh"})
        )
    )
    t_rr.start()
    assert rerender_in_flight.wait(5)
    release_rerender.set()
    t_prune.join(5)
    t_rr.join(5)
    eng.gate = None
    eng.on_call = None

    assert prune_out["removed"] == 0
    assert resp_holder["r"].status_code == 200
    assert resp_holder["r"].json()["segments"][0]["emotion"] == "nhanh"
    assert srv.get_store().get_job(j1) is not None
    assert (tmp / "jobs" / j1 / "seg-0000.wav").is_file()


def test_failed_job_keeps_segment_artifacts(env):
    c, eng, tmp = env
    state = {"calls": 0}

    def fail_after_first(text):
        state["calls"] += 1
        if state["calls"] > 1:
            raise RuntimeError("hỏng ở đoạn hai")

    eng.on_call = fail_after_first
    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    assert wait_job(c, jid)["status"] == "failed"
    job_dir = tmp / "jobs" / jid
    assert (job_dir / "seg-0000.wav").is_file() and (job_dir / "seg-0000.json").is_file()


def test_slow_webhook_does_not_block_job_worker(env):
    c, _, _ = env
    rx = Receiver([200], delay=5.0)
    try:
        start = time.time()
        j1 = c.post("/v1/jobs", json={"input": "Việc một", "voice": "Alpha", "webhook_url": rx.url}).json()["id"]
        assert wait_job(c, j1, timeout=2)["status"] == "done"
        j2 = c.post("/v1/jobs", json={"input": "Việc hai", "voice": "Alpha"}).json()["id"]
        assert wait_job(c, j2, timeout=2)["status"] == "done"
        assert time.time() - start < 2.0
        end = time.time() + 8
        while not rx.requests and time.time() < end:
            time.sleep(0.05)
        assert rx.requests, "webhook delivery never happened"
        assert wait_job_attempts(c, j1)[0]["status"] == 200
    finally:
        rx.close()


def test_jobs_pruned_to_configured_terminal_cap(env):
    c, _, _ = env
    cfg = config.load()
    cfg.jobs_max = 2
    config.save(cfg)
    ids = []
    for i in range(4):
        jid = c.post("/v1/jobs", json={"input": f"Việc số {i}", "voice": "Alpha"}).json()["id"]
        wait_job(c, jid)
        ids.append(jid)
    rows = c.get("/v1/jobs").json()["data"]
    assert len(rows) == 2
    assert {r["id"] for r in rows} == set(ids[-2:])
    assert srv.get_store().get_job(ids[0]) is None and srv.get_store().get_job(ids[1]) is None


def test_job_cancel_running_and_queued(env):
    c, eng, _ = env
    eng.gate = threading.Event()
    started = threading.Event()
    eng.on_call = lambda t: started.set()
    j1 = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.\n\nĐoạn ba.", "voice": "Alpha"}).json()["id"]
    j2 = c.post("/v1/jobs", json={"input": "Việc thứ hai", "voice": "Alpha"}).json()["id"]
    assert started.wait(5)
    assert c.post(f"/v1/jobs/{j2}/cancel").json()["status"] == "canceled"
    assert c.post(f"/v1/jobs/{j1}/cancel").status_code == 200
    eng.gate.set()
    assert wait_job(c, j1)["status"] == "canceled"
    assert c.get(f"/v1/jobs/{j2}").json()["status"] == "canceled"
    assert c.get(f"/v1/jobs/{j1}/audio").status_code == 409
    assert c.get("/v1/jobs/nope").status_code == 404


def test_job_validation_errors(env):
    c, _, _ = env
    assert c.post("/v1/jobs", json={"input": "x y", "voice": "Zzz"}).status_code == 400
    assert c.post("/v1/jobs", json={"input": "x [pause:99] y", "voice": "Alpha"}).status_code == 400
    assert c.post("/v1/jobs", json={"input": "x y", "voice": "Alpha", "webhook_url": "ftp://a"}).status_code == 400
    assert c.post("/v1/jobs", json={"input": "x y", "voice": "Alpha", "music": {"id": "nope"}}).status_code == 400


def test_job_failure_is_recorded(env):
    c, eng, _ = env

    def boom(text):
        raise RuntimeError("hỏng")

    eng.on_call = boom
    jid = c.post("/v1/jobs", json={"input": "Một hai", "voice": "Alpha"}).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "failed" and "hỏng" in job["error"]


def test_job_ratings_by_segment(env):
    c, _, _ = env
    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    wait_job(c, jid)
    assert c.post("/v1/ratings", json={"job_id": jid, "segment_index": 1, "rating": -1, "note": "lỗi"}).status_code == 201
    row = c.get("/v1/ratings").json()["data"][0]
    assert row["job_id"] == jid and row["text"] == "Đoạn hai." and row["segment_index"] == 1


# ---- consent ----
def test_clone_requires_consent(env):
    c, _, _ = env
    r = c.post("/v1/voices", files={"file": ("a.wav", wav_bytes(_tone(1, 200)), "audio/wav")}, data={"name": "x"})
    assert r.status_code == 400 and "consent" in r.json()["detail"]
    r = c.post("/v1/voices", files={"file": ("a.wav", wav_bytes(_tone(1, 200)), "audio/wav")},
               data={"name": "x", "consent": "false"})
    assert r.status_code == 400


def test_voice_name_brackets_are_rejected():
    fake = SimpleNamespace(voices={})
    for name in ("bad[name", "bad]name"):
        with pytest.raises(ValueError, match="bracket"):
            srv.ViZipVoiceEngine.enroll_voice(fake, name, b"x", prompt_text="lời")


def test_upload_size_caps(env):
    c, _, _ = env
    too_big_25 = b"x" * (25 * 1024 * 1024 + 1)
    r = c.post("/v1/import", files={"file": ("big.txt", too_big_25, "text/plain")})
    assert r.status_code == 413 and "25 MB" in r.json()["detail"]
    r = c.post(
        "/v1/voices",
        files={"file": ("big.wav", too_big_25, "audio/wav")},
        data={"name": "big", "consent": "true", "prompt_text": "lời"},
    )
    assert r.status_code == 413 and "25 MB" in r.json()["detail"]
    too_big_50 = b"x" * (50 * 1024 * 1024 + 1)
    r = c.post("/v1/music", files={"file": ("big.wav", too_big_50, "audio/wav")})
    assert r.status_code == 413 and "50 MB" in r.json()["detail"]


def test_decoded_audio_duration_cap_for_music_and_clone(env, monkeypatch, tmp_path):
    c, _, _ = env
    sr = 1000
    long_wav = wav_bytes(np.zeros(int(601 * sr), dtype=np.float32), sr=sr)
    r = c.post("/v1/music", files={"file": ("long.wav", long_wav, "audio/wav")})
    assert r.status_code == 400 and "10 phút" in r.json()["detail"]

    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", tmp_path / "voices")
    fake = SimpleNamespace(voices={})
    with pytest.raises(ValueError, match="10 phút"):
        srv.ViZipVoiceEngine.enroll_voice(fake, "LongVoice", long_wav, prompt_text="lời")


# ---- import ----
def test_import_endpoint_txt_md_and_errors(env):
    c, _, _ = env
    r = c.post("/v1/import", files={"file": ("a.txt", "Tiêu đề\n\nMột hai ba.".encode("utf-8"))})
    assert r.status_code == 200 and r.json()["title"] == "Tiêu đề" and r.json()["words"] == 5
    r = c.post("/v1/import", files={"file": ("a.md", "# Tiêu đề\n\nĐoạn [link](http://x).".encode("utf-8"))})
    assert "http" not in r.json()["text"]
    assert c.post("/v1/import", files={"file": ("a.exe", b"x")}).status_code == 400
    assert c.post("/v1/import", json={}).status_code == 400


def test_import_missing_dependency_is_501(env, monkeypatch):
    from vizipvoice_addons import importers

    def missing(data):
        raise importers.MissingDependency("pypdf")

    monkeypatch.setattr(importers, "from_pdf", missing)
    c, _, _ = env
    r = c.post("/v1/import", files={"file": ("a.pdf", b"%PDF")})
    assert r.status_code == 501 and "uv tool install" in r.json()["detail"]


# ---- web static shell + voice deletion ----
def test_web_index_and_static_assets(env):
    c, _, _ = env
    index = c.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    assert "TQD-VoiceStudio" in index.text
    js = c.get("/static/app.js")
    assert js.status_code == 200 and js.headers["content-type"].startswith("text/javascript")
    css = c.get("/static/app.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")


def test_web_static_traversal_is_blocked(env):
    c, _, _ = env
    for path in (
        "/static/../pyproject.toml",
        "/static/%2e%2e/pyproject.toml",
        "/static/%2e%2e%2fpyproject.toml",
        "/static/sub/..%2f..%2fpyproject.toml",
    ):
        assert c.get(path).status_code == 404, path


def test_delete_voice_custom_ok_preset_forbidden(env):
    c, eng, _ = env
    eng.voices["Mine"] = SimpleNamespace(name="Mine", kind="custom")
    assert c.delete("/v1/voices/Mine").status_code == 200
    assert "Mine" not in eng.voices
    assert c.delete("/v1/voices/Mine").status_code == 404
    r = c.delete("/v1/voices/Alpha")
    assert r.status_code == 403 and "không xóa được" in r.json()["detail"]


def test_engine_delete_voice_refuses_library_pack_copy(monkeypatch, tmp_path):
    custom = tmp_path / "voices"
    lib = tmp_path / "library" / "PackVoice"
    custom.mkdir()
    lib.mkdir(parents=True)
    wav = custom / "PackVoice.wav"
    wav.write_bytes(b"x")
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", custom)
    monkeypatch.setattr(srv, "LIBRARY_DIR", lib.parent)
    entry = SimpleNamespace(name="PackVoice", kind="custom", wav_path=wav)
    fake = SimpleNamespace(
        resolve_voice=lambda name: entry,
        voices={"PackVoice": entry},
        alias_map={"packvoice": "PackVoice"},
    )
    with pytest.raises(PermissionError, match="gói thư viện"):
        srv.ViZipVoiceEngine.delete_voice(fake, "PackVoice")
    assert wav.exists()


def test_job_rerender_rejects_bool_numeric_fields_and_preserves_numbers(env):
    c, _, _ = env
    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    wait_job(c, jid)

    for bad in (
        {"intensity": True},
        {"intensity": False},
        {"speed": True},
        {"speed": False},
        {"seed": True},
        {"seed": False},
        {"expressive_takes": True},
        {"expressive_takes": False},
        {"emotion": "auto"},
    ):
        assert c.post(f"/v1/jobs/{jid}/segments/0/rerender", json=bad).status_code == 422, bad

    ok = c.post(
        f"/v1/jobs/{jid}/segments/0/rerender",
        json={"intensity": 0, "speed": 1, "seed": 0, "expressive_takes": 1},
    )
    assert ok.status_code == 200, ok.text
    seg0 = ok.json()["segments"][0]
    assert seg0["intensity"] == 0.0
    assert seg0["speed"] == 1.0
    assert seg0["seed"] == 0


def test_music_spec_bounds_and_nonfinite_rejected_with_422(env):
    c, _, _ = env
    r = c.post("/v1/music", files={"file": ("loop.wav", wav_bytes(_tone(1.0, 330)), "audio/wav")}, data={"name": "nhạc"})
    mid = r.json()["id"]

    for bad_music in (
        {"id": mid, "volume_db": 1e10},
        {"id": mid, "volume_db": 25.0},
        {"id": mid, "volume_db": -121.0},
        {"id": mid, "volume_db": True},
        {"id": mid, "duck_db": 1.0},
        {"id": mid, "duck_db": -121.0},
        {"id": mid, "duck_db": False},
        {"id": mid, "fade_s": True},
    ):
        resp = c.post(
            "/v1/audio/speech",
            json={"input": "Xin chào.", "voice": "Alpha", "music": bad_music, "response_format": "wav", "sample_rate": 24000},
        )
        assert resp.status_code == 422, f"{bad_music!r} -> {resp.status_code}"

    for raw_val in ("NaN", "Infinity", "-Infinity"):
        raw_json = f'{{"input":"Xin chào.","voice":"Alpha","music":{{"id":"{mid}","volume_db":{raw_val}}}}}'
        resp = c.post("/v1/audio/speech", content=raw_json, headers={"Content-Type": "application/json"})
        assert resp.status_code == 422, f"{raw_val} -> {resp.status_code}"


def test_create_voice_rejects_dot_names_and_case_collisions(env, monkeypatch, tmp_path):
    c, eng, _ = env
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", tmp_path / "voices")
    eng.alias_map = {}
    eng._ensure_cached_prompt = lambda entry: None
    eng._list_voice_emotions = lambda entry: srv.ViZipVoiceEngine._list_voice_emotions(eng, entry)
    eng.enroll_voice = lambda *a, **kw: srv.ViZipVoiceEngine.enroll_voice(eng, *a, **kw)

    wav = wav_bytes(_tone(1.5, 220))
    for bad_name in (".", "..", "...", " . "):
        r = c.post(
            "/v1/voices",
            files={"file": ("a.wav", wav, "audio/wav")},
            data={"name": bad_name, "consent": "true", "prompt_text": "lời thoại"},
        )
        assert r.status_code == 400, f"{bad_name!r} -> {r.status_code}: {r.text}"

    # Existing preset "Beta" blocks "beta" when force=False
    r_coll = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "beta", "consent": "true", "prompt_text": "lời thoại"},
    )
    assert r_coll.status_code == 409, r_coll.text

    # Enrolling "CustomCase" then "customcase" without force=True returns 409 without overwriting
    r1 = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "CustomCase", "consent": "true", "prompt_text": "giọng gốc"},
    )
    assert r1.status_code == 201, r1.text
    r2 = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "customcase", "consent": "true", "prompt_text": "ghi đè"},
    )
    assert r2.status_code == 409, r2.text
    assert eng.voices["CustomCase"].prompt_text == "giọng gốc"


def test_create_voice_force_cross_case_cleanup_and_preset_protection(env, monkeypatch, tmp_path):
    c, eng, _ = env
    voices_dir = tmp_path / "voices"
    studio_dir = tmp_path / "studio"
    lib_dir = tmp_path / "library"
    studio_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "PackVoice").mkdir(parents=True, exist_ok=True)
    wav = wav_bytes(_tone(1.5, 220))
    alpha_wav = studio_dir / "Alpha.wav"
    beta_wav = studio_dir / "Beta.wav"
    pack_wav = lib_dir / "PackVoice" / "ref.wav"
    alpha_wav.write_bytes(wav)
    beta_wav.write_bytes(wav)
    pack_wav.write_bytes(wav)

    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", lib_dir)
    eng._gpu_lock = threading.RLock()
    eng.voices = {
        "Alpha": srv.VoiceEntry(name="Alpha", wav_path=alpha_wav, prompt_text="alpha", kind="preset"),
        "Beta": srv.VoiceEntry(name="Beta", wav_path=beta_wav, prompt_text="beta", kind="preset", aliases=["beta-alias"]),
        "PackVoice": srv.VoiceEntry(name="PackVoice", wav_path=pack_wav, prompt_text="pack", kind="custom"),
    }
    eng.alias_map = {"alpha": "Alpha", "beta": "Beta", "beta-alias": "Beta", "packvoice": "PackVoice"}
    eng._ensure_cached_prompt = lambda entry: None
    eng._list_voice_emotions = lambda entry: srv.ViZipVoiceEngine._list_voice_emotions(eng, entry)
    eng.enroll_voice = lambda *a, **kw: srv.ViZipVoiceEngine.enroll_voice(eng, *a, **kw)
    eng.delete_voice = lambda name: srv.ViZipVoiceEngine.delete_voice(eng, name)
    eng.resolve_voice = lambda name: srv.ViZipVoiceEngine.resolve_voice(eng, name)
    eng.list_voices = lambda: srv.ViZipVoiceEngine.list_voices(eng)

    # 1. force=True against studio preset (cross-case & exact-case) must return 403 and preserve preset/aliases
    for bad_target in ("beta", "Beta"):
        r_preset = c.post(
            "/v1/voices",
            files={"file": ("a.wav", wav, "audio/wav")},
            data={"name": bad_target, "consent": "true", "force": "true", "prompt_text": "cướp giọng"},
        )
        assert r_preset.status_code == 403, f"{bad_target!r} -> {r_preset.status_code}: {r_preset.text}"
    assert "beta" not in eng.voices
    assert eng.voices["Beta"].kind == "preset"
    assert eng.alias_map["beta"] == "Beta"
    assert eng.alias_map["beta-alias"] == "Beta"

    # 2. force=True against read-only VIVOS library voice (cross-case & exact-case) must return 403
    for bad_pack in ("packvoice", "PackVoice"):
        r_pack = c.post(
            "/v1/voices",
            files={"file": ("a.wav", wav, "audio/wav")},
            data={"name": bad_pack, "consent": "true", "force": "true", "prompt_text": "cướp thư viện"},
        )
        assert r_pack.status_code == 403, f"{bad_pack!r} -> {r_pack.status_code}: {r_pack.text}"
    assert "packvoice" not in eng.voices
    assert eng.voices["PackVoice"].wav_path == pack_wav

    # 3. Enroll "CaseTest", attach emotion clip "tram", then re-enroll "casetest" with force=True
    r1 = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "CaseTest", "consent": "true", "prompt_text": "giọng cũ"},
    )
    assert r1.status_code == 201, r1.text

    r_emo = c.post(
        "/v1/voices/CaseTest/emotions",
        files={"audio": ("tram.wav", wav_bytes(_tone(1.4, 150)), "audio/wav")},
        data={"emotion": "tram", "transcript": "giọng trầm"},
    )
    assert r_emo.status_code == 201, r_emo.text

    r2 = c.post(
        "/v1/voices",
        files={"file": ("b.wav", wav_bytes(_tone(1.5, 260)), "audio/wav")},
        data={"name": "casetest", "consent": "true", "force": "true", "prompt_text": "giọng mới"},
    )
    assert r2.status_code == 201, r2.text

    voices_resp = c.get("/v1/voices")
    assert voices_resp.status_code == 200
    voice_items = voices_resp.json()["data"]
    voice_names = [v["name"] for v in voice_items]
    assert "casetest" in voice_names
    assert "CaseTest" not in voice_names
    casetest_item = next(v for v in voice_items if v["name"] == "casetest")
    assert "tram" in casetest_item["emotions"]
    assert eng.voices["casetest"].prompt_text == "giọng mới"

    # Disk filenames must have normalized "casetest" casing (critical on NTFS & POSIX)
    disk_names = sorted(p.name for p in voices_dir.iterdir())
    assert "casetest.wav" in disk_names
    assert "casetest__tram.wav" in disk_names
    assert "CaseTest.wav" not in disk_names
    assert "CaseTest__tram.wav" not in disk_names

    # Synthesis works for "casetest"
    r_synth = c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào.", "voice": "casetest", "response_format": "wav", "sample_rate": 24000},
    )
    assert r_synth.status_code == 200, r_synth.text
    assert r_synth.content[:4] == b"RIFF"

    # Delete "casetest" cleans everything with zero zombie keys or leftover files
    r_del = c.delete("/v1/voices/casetest")
    assert r_del.status_code == 200, r_del.text

    voices_after_del = [v["name"] for v in c.get("/v1/voices").json()["data"]]
    assert "casetest" not in voices_after_del
    assert "CaseTest" not in voices_after_del
    assert "casetest" not in eng.voices and "CaseTest" not in eng.voices
    assert "casetest" not in eng.alias_map
    assert list(voices_dir.iterdir()) == []

    for gone_voice in ("casetest", "CaseTest"):
        r_gone = c.post(
            "/v1/audio/speech",
            json={"input": "Xin chào.", "voice": gone_voice, "response_format": "wav", "sample_rate": 24000},
        )
        assert r_gone.status_code == 400, f"{gone_voice!r} -> {r_gone.status_code}: {r_gone.text}"


def test_create_voice_protects_studio_and_library_aliases_and_preserves_on_delete(env, monkeypatch, tmp_path):
    import unicodedata

    c, eng, _ = env
    voices_dir = tmp_path / "voices"
    studio_dir = tmp_path / "studio"
    lib_dir = tmp_path / "library"
    voices_dir.mkdir(parents=True, exist_ok=True)
    studio_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "PackVoice").mkdir(parents=True, exist_ok=True)

    wav = wav_bytes(_tone(1.5, 220))
    studio_wav = studio_dir / "Đinh-Quyết.wav"
    pack_wav = lib_dir / "PackVoice" / "ref.wav"
    my_wav = voices_dir / "MyVoice.wav"
    studio_wav.write_bytes(wav)
    pack_wav.write_bytes(wav)
    my_wav.write_bytes(wav)

    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", lib_dir)
    eng._gpu_lock = threading.RLock()
    eng.voices = {
        "Đinh-Quyết": srv.VoiceEntry(
            name="Đinh-Quyết",
            wav_path=studio_wav,
            prompt_text="studio",
            kind="preset",
            aliases=["Minh Đức", "minh-duc"],
        ),
        "PackVoice": srv.VoiceEntry(name="PackVoice", wav_path=pack_wav, prompt_text="pack", kind="custom"),
        "MyVoice": srv.VoiceEntry(name="MyVoice", wav_path=my_wav, prompt_text="custom", kind="custom"),
    }
    eng.alias_map = {
        "đinh-quyết": "Đinh-Quyết",
        "minh đức": "Đinh-Quyết",
        "minh-duc": "Đinh-Quyết",
        "packvoice": "PackVoice",
        "pack-alias": "PackVoice",
        "myvoice": "MyVoice",
        "custom-alias": "MyVoice",
    }
    eng._ensure_cached_prompt = lambda entry: None
    eng._list_voice_emotions = lambda entry: srv.ViZipVoiceEngine._list_voice_emotions(eng, entry)
    eng.enroll_voice = lambda *a, **kw: srv.ViZipVoiceEngine.enroll_voice(eng, *a, **kw)
    eng.delete_voice = lambda name: srv.ViZipVoiceEngine.delete_voice(eng, name)
    eng.resolve_voice = lambda name: srv.ViZipVoiceEngine.resolve_voice(eng, name)
    eng.list_voices = lambda: srv.ViZipVoiceEngine.list_voices(eng)

    nfd_alias = unicodedata.normalize("NFD", "Minh Đức")
    for alias_name in ("Minh Đức", "minh đức", "minh-duc", nfd_alias, "pack-alias"):
        for force_flag in ("false", "true"):
            r = c.post(
                "/v1/voices",
                files={"file": ("a.wav", wav, "audio/wav")},
                data={"name": alias_name, "consent": "true", "force": force_flag, "prompt_text": "cướp bí danh"},
            )
            assert r.status_code == 403, f"({alias_name!r}, force={force_flag}) -> {r.status_code}: {r.text}"

    with pytest.raises(PermissionError):
        eng.enroll_voice("Minh Đức", wav, prompt_text="cướp trực tiếp", force=True)

    assert eng.resolve_voice("Minh Đức").name == "Đinh-Quyết"
    assert eng.alias_map["minh đức"] == "Đinh-Quyết"
    assert eng.alias_map["minh-duc"] == "Đinh-Quyết"
    assert eng.alias_map["pack-alias"] == "PackVoice"
    assert "Minh Đức" not in eng.voices

    r_del_alias = c.delete("/v1/voices/Minh%20%C4%90%E1%BB%A9c")
    assert r_del_alias.status_code == 403
    assert eng.resolve_voice("Minh Đức").name == "Đinh-Quyết"

    for force_flag in ("false", "true"):
        r_cust_alias = c.post(
            "/v1/voices",
            files={"file": ("a.wav", wav, "audio/wav")},
            data={"name": "custom-alias", "consent": "true", "force": force_flag, "prompt_text": "chiếm alias"},
        )
        assert r_cust_alias.status_code == 409, f"custom-alias force={force_flag} -> {r_cust_alias.status_code}"
    assert eng.alias_map["custom-alias"] == "MyVoice"


def test_long_emo_tag_over_64_chars_stripped_in_speech_and_job(env):
    from vizipvoice_addons import prosody

    c, eng, _ = env
    long_emo = f"[emo: cau_hoi_tu_tu : 0.8{'0' * 50}]"
    assert len(long_emo) > 64
    assert srv._strip_emotion_tags_keep_pauses(f"{long_emo} Xin chào.") == "Xin chào."

    r_speech = c.post(
        "/v1/audio/speech",
        json={
            "input": f"{long_emo} Xin chào mọi người.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_speech.status_code == 200, r_speech.text
    clauses = prosody.parse_expressive_script(
        eng.call_kwargs[-1]["text"],
        default_style=eng.call_kwargs[-1]["emotion"] or eng.call_kwargs[-1]["style"],
        preset=eng.call_kwargs[-1]["preset"],
        intensity=eng.call_kwargs[-1]["intensity"],
    )
    assert len(clauses) == 1
    assert clauses[0].style == "hoi"
    assert clauses[0].intensity == pytest.approx(0.8)
    assert "[emo:" not in clauses[0].text

    jid = c.post(
        "/v1/jobs",
        json={"input": f"{long_emo} Xin chào mọi người.", "voice": "Alpha", "preset": "manual", "subtitles": True},
    ).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done"
    assert job["segments"][0]["emotion"] == "hoi"

    # Rerendering with a new emotion invokes srv._strip_emotion_tags_keep_pauses on the >64-char tag
    r_rr = c.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"emotion": "nhan"})
    assert r_rr.status_code == 200, r_rr.text
    upd = r_rr.json()
    assert upd["segments"][0]["emotion"] == "nhan"
    assert "[emo:" not in upd["segments"][0]["text"]
    assert upd["segments"][0]["text"] == "Xin chào mọi người."
    assert "[emo:" not in c.get(upd["srt_url"]).text
    assert "[emo:" not in c.get(upd["vtt_url"]).text


def test_engine_delete_voice_cleans_nfd_emotion_clips(monkeypatch, tmp_path):
    import unicodedata

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)

    nfc_name = unicodedata.normalize("NFC", "Giọng_Mới")
    nfd_name = unicodedata.normalize("NFD", "Giọng_Mới")
    base_wav = voices_dir / f"{nfc_name}.wav"
    base_wav.write_bytes(b"wav")
    (voices_dir / f"{nfc_name}.txt").write_text("xin chào", encoding="utf-8")
    (voices_dir / f"{nfc_name}.json").write_text("{}", encoding="utf-8")
    (voices_dir / f"{nfd_name}__tram.wav").write_bytes(b"tram-wav")
    (voices_dir / f"{nfd_name}__tram.txt").write_text("trầm", encoding="utf-8")
    (voices_dir / f"{nfd_name}__tram.json").write_text("{}", encoding="utf-8")

    entry = srv.VoiceEntry(name=nfc_name, wav_path=base_wav, prompt_text="xin chào", kind="custom")
    fake = SimpleNamespace(
        resolve_voice=lambda name: entry,
        voices={nfc_name: entry},
        alias_map={nfc_name.lower(): nfc_name},
    )
    srv.ViZipVoiceEngine.delete_voice(fake, nfc_name)
    assert list(voices_dir.iterdir()) == []
    assert nfc_name not in fake.voices
    assert nfc_name.lower() not in fake.alias_map


def test_casefold_unicode_voice_resolution_and_cross_case_emotion_cleanup(env, monkeypatch, tmp_path):
    import unicodedata

    c, eng, _ = env
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)
    eng._gpu_lock = threading.RLock()
    eng.voices = {}
    eng.alias_map = {}
    eng._ensure_cached_prompt = lambda entry: None
    eng._list_voice_emotions = lambda entry: srv.ViZipVoiceEngine._list_voice_emotions(eng, entry)
    eng.enroll_voice = lambda *a, **kw: srv.ViZipVoiceEngine.enroll_voice(eng, *a, **kw)
    eng.delete_voice = lambda name: srv.ViZipVoiceEngine.delete_voice(eng, name)
    eng.resolve_voice = lambda name: srv.ViZipVoiceEngine.resolve_voice(eng, name)
    eng.list_voices = lambda: srv.ViZipVoiceEngine.list_voices(eng)

    wav = wav_bytes(_tone(1.5, 220))
    r1 = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "Straße", "consent": "true", "prompt_text": "giọng gốc"},
    )
    assert r1.status_code == 201, r1.text
    assert "strasse" in eng.alias_map

    # Duplicate collision via casefold ("STRASSE") returns 409
    r_dup = c.post(
        "/v1/voices",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"name": "STRASSE", "consent": "true", "prompt_text": "trùng"},
    )
    assert r_dup.status_code == 409, r_dup.text

    # Emotion CRUD & speech synthesis resolve "STRASSE" -> "Straße" consistently
    r_add_emo = c.post(
        "/v1/voices/STRASSE/emotions",
        files={"audio": ("tram.wav", wav_bytes(_tone(1.3, 150)), "audio/wav")},
        data={"emotion": "tram", "transcript": "giọng trầm"},
    )
    assert r_add_emo.status_code == 201, r_add_emo.text
    r_get_emo = c.get("/v1/voices/STRASSE/emotions")
    assert r_get_emo.status_code == 200, r_get_emo.text
    assert r_get_emo.json()["voice"] == "Straße"
    assert [e["emotion"] for e in r_get_emo.json()["emotions"]] == ["tram"]

    r_speech = c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào.", "voice": "STRASSE", "response_format": "wav", "sample_rate": 24000},
    )
    assert r_speech.status_code == 200, r_speech.text

    # Re-enroll with force=True ("Straße" -> "strasse") must preserve "tram" without slicing "__tram" -> "__ram"
    r_force = c.post(
        "/v1/voices",
        files={"file": ("b.wav", wav_bytes(_tone(1.5, 250)), "audio/wav")},
        data={"name": "strasse", "consent": "true", "force": "true", "prompt_text": "giọng mới"},
    )
    assert r_force.status_code == 201, r_force.text
    disk_names = sorted(p.name for p in voices_dir.iterdir())
    assert "strasse__tram.wav" in disk_names
    assert "strasse__ram.wav" not in disk_names
    assert "Straße__tram.wav" not in disk_names

    # Direct _cleanup_cross_case_voice_files handles length-changing casefold ("STRASSE" -> "strasse") and NFD old_name
    (voices_dir / "Straße.wav").write_bytes(b"old")
    (voices_dir / "Straße__hoi.wav").write_bytes(b"hoi")
    nfd_old = unicodedata.normalize("NFD", "Giọng")
    nfc_new = unicodedata.normalize("NFC", "Giọng")
    (voices_dir / f"{nfd_old}__nhan.wav").write_bytes(b"nhan")
    srv._cleanup_cross_case_voice_files("STRASSE", "strasse")
    srv._cleanup_cross_case_voice_files(nfd_old, nfc_new)
    names_after = sorted(p.name for p in voices_dir.iterdir())
    assert "strasse__hoi.wav" in names_after
    assert "strasse__ram.wav" not in names_after
    assert "Straße.wav" not in names_after
    assert f"{nfc_new}__nhan.wav" in names_after

    # DELETE via "STRASSE" resolves and cleans up "strasse"
    r_del = c.delete("/v1/voices/STRASSE")
    assert r_del.status_code == 200, r_del.text
    assert "strasse" not in eng.voices
    assert "strasse" not in eng.alias_map


def test_load_persisted_voices_prevents_studio_voice_and_alias_hijack(monkeypatch, tmp_path):
    import unicodedata

    voices_dir = tmp_path / "voices"
    studio_dir = tmp_path / "studio"
    lib_dir = tmp_path / "library"
    voices_dir.mkdir(parents=True)
    studio_dir.mkdir(parents=True)
    (lib_dir / "Minh Đức").mkdir(parents=True)
    (lib_dir / "đinh-quyết").mkdir(parents=True)
    (lib_dir / "ValidPack").mkdir(parents=True)

    wav = wav_bytes(_tone(1.2, 190))
    (studio_dir / "Đinh-Quyết.wav").write_bytes(wav)
    (studio_dir / "Đinh-Quyết.txt").write_text("giọng studio", encoding="utf-8")
    meta_path = studio_dir / "voices_meta.json"
    meta_path.write_text(
        json.dumps({"default_voice": "Đinh-Quyết", "voices": {}, "aliases": {"Minh Đức": "Đinh-Quyết"}}),
        encoding="utf-8",
    )

    # Hostile lowercase / NFD alias files in CUSTOM_VOICES_DIR and LIBRARY_DIR
    (voices_dir / "đinh-quyết.wav").write_bytes(wav)
    (voices_dir / "minh đức.wav").write_bytes(wav)
    (voices_dir / (unicodedata.normalize("NFD", "Minh Đức") + ".wav")).write_bytes(wav)
    (voices_dir / "ValidCustom.wav").write_bytes(wav)
    for bad_lib in ("Minh Đức", "đinh-quyết"):
        (lib_dir / bad_lib / "ref.wav").write_bytes(wav)
        (lib_dir / bad_lib / "ref.txt").write_text("cướp giọng", encoding="utf-8")
    (lib_dir / "ValidPack" / "ref.wav").write_bytes(wav)
    (lib_dir / "ValidPack" / "ref.txt").write_text("gói hợp lệ", encoding="utf-8")

    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "STUDIO_AUDIO_DIR", studio_dir)
    monkeypatch.setattr(srv, "META_JSON_PATH", meta_path)
    monkeypatch.setattr(srv, "LIBRARY_DIR", lib_dir)

    eng = srv.ViZipVoiceEngine.__new__(srv.ViZipVoiceEngine)
    eng.voices = {}
    eng.alias_map = {}
    eng._load_studio_voices()
    eng._load_persisted_voices()

    assert set(eng.voices.keys()) == {"Đinh-Quyết", "ValidCustom", "ValidPack"}
    assert eng.voices["Đinh-Quyết"].kind == "preset"
    assert eng.alias_map["minh đức"] == "Đinh-Quyết"
    assert eng.resolve_voice("Minh Đức").name == "Đinh-Quyết"
    assert eng.resolve_voice("đinh-quyết").name == "Đinh-Quyết"
    assert eng.resolve_voice("ValidCustom").name == "ValidCustom"
    assert eng.resolve_voice("ValidPack").name == "ValidPack"


def test_engine_delete_voice_cleans_case_mismatched_files_with_prefix_isolation(monkeypatch, tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)

    base_wav = voices_dir / "Alpha.wav"
    base_wav.write_bytes(b"base")
    (voices_dir / "alpha.txt").write_text("xin chào", encoding="utf-8")
    (voices_dir / "alpha__tram.wav").write_bytes(b"tram")
    (voices_dir / "alpha__tram.txt").write_text("trầm", encoding="utf-8")
    (voices_dir / "ALPHA__nhan.json").write_text("{}", encoding="utf-8")
    # Unrelated voice sharing prefix without "__" must remain untouched
    (voices_dir / "Alpha2.wav").write_bytes(b"keep-base")
    (voices_dir / "Alpha2__tram.wav").write_bytes(b"keep-tram")

    entry = srv.VoiceEntry(name="Alpha", wav_path=base_wav, prompt_text="xin chào", kind="custom")
    entry2 = srv.VoiceEntry(name="Alpha2", wav_path=voices_dir / "Alpha2.wav", prompt_text="alpha2", kind="custom")
    fake = SimpleNamespace(
        resolve_voice=lambda name: entry,
        voices={"Alpha": entry, "Alpha2": entry2},
        alias_map={"alpha": "Alpha", "alpha2": "Alpha2"},
    )
    srv.ViZipVoiceEngine.delete_voice(fake, "Alpha")

    remaining = sorted(p.name for p in voices_dir.iterdir())
    assert remaining == ["Alpha2.wav", "Alpha2__tram.wav"]
    assert "Alpha" not in fake.voices and "Alpha2" in fake.voices
    assert "alpha" not in fake.alias_map and "alpha2" in fake.alias_map


def test_create_job_huge_trailing_pauses_succeeds_and_unplaceable_returns_400(env):
    c, _, _ = env

    # 134 x [ngắt = 500] trailing after 400-word sentence must complete cleanly (not 202 -> async failed)
    ok_script = " ".join(["từ"] * 400) + ".\n\n" + " ".join(["[ngắt = 500]"] * 134)
    r_ok = c.post("/v1/jobs", json={"input": ok_script, "voice": "Alpha", "preset": "manual"})
    assert r_ok.status_code == 202, r_ok.text
    job = wait_job(c, r_ok.json()["id"])
    assert job["status"] == "done", job
    assert len(job["segments"]) == 2
    assert all(len(s["text"].split()) <= 400 for s in job["segments"])

    # Unplaceable >400-word pause block returns 400 synchronously instead of 202 -> async failed
    bad_script = " ".join(["[pause:10]"] * 450) + "\n\nXin chào mọi người."
    r_bad = c.post("/v1/jobs", json={"input": bad_script, "voice": "Alpha", "preset": "manual"})
    assert r_bad.status_code == 400, r_bad.text


def test_speech_endpoint_malformed_24k_tags_no_redos(env):
    c, _, _ = env
    n = 24000
    for payload in (
        "Xin chào. [voice=" + " " * n,
        "Xin chào. [emo:a" + " " * n + ":x]",
        "Xin chào. [ngắt=100" + " " * n + "x]",
    ):
        t0 = time.perf_counter()
        r = c.post(
            "/v1/audio/speech",
            json={"input": payload, "voice": "Alpha", "preset": "manual"},
        )
        dt = time.perf_counter() - t0
        assert r.status_code == 200, r.text
        assert dt < 1.0, f"ReDoS regression on /v1/audio/speech: {dt:.4f}s"


def test_concurrent_resolve_voice_and_enrollment_validation_no_dict_race(monkeypatch, tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)

    eng = srv.ViZipVoiceEngine.__new__(srv.ViZipVoiceEngine)
    eng._gpu_lock = threading.RLock()
    eng.voices = {
        "Alpha": srv.VoiceEntry(name="Alpha", wav_path=tmp_path / "alpha.wav", prompt_text="alpha", kind="preset"),
    }
    eng.alias_map = {"alpha": "Alpha", "alpha-alias": "Alpha"}

    errors = []
    stop_evt = threading.Event()

    def mutator():
        try:
            for i in range(400):
                name = f"RaceVoice_{i % 12}"
                entry = srv.VoiceEntry(
                    name=name,
                    wav_path=voices_dir / f"{name}.wav",
                    prompt_text="mẫu",
                    kind="custom",
                )
                with eng._gpu_lock, srv._EMOTION_IO_LOCK:
                    if name in eng.voices:
                        eng.voices.pop(name, None)
                        eng.alias_map.pop(name.casefold(), None)
                    else:
                        eng.voices[name] = entry
                        eng.alias_map[name.casefold()] = name
        except Exception as exc:
            errors.append(("mutator", type(exc).__name__, str(exc)))
        finally:
            stop_evt.set()

    def reader(tid: int):
        try:
            while not stop_evt.is_set():
                try:
                    eng.resolve_voice("NonExistentVoice_XYZ")
                except KeyError:
                    pass
                assert eng.resolve_voice("alpha-alias").name == "Alpha"
                with srv._EMOTION_IO_LOCK:
                    srv._validate_enrollment_target(
                        eng.voices,
                        eng.alias_map,
                        f"FreshProbe_{tid}",
                        force=False,
                        strict_custom_dir=False,
                    )
        except Exception as exc:
            errors.append((f"reader-{tid}", type(exc).__name__, str(exc)))

    threads = [threading.Thread(target=mutator)] + [
        threading.Thread(target=reader, args=(t,)) for t in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads), "concurrent voice threads deadlocked"
    assert errors == [], f"concurrent voice race errors: {errors}"


def test_lexicon_emptied_text_returns_400_or_200_never_500(env):
    c, eng, _ = env
    orig_synth = eng.synthesize_tensor

    def realistic_synth(*, text, entry, speed=None, style="auto", preset=None, emotion=None, intensity=0.7, **kw):
        eff_style = emotion.strip() if (emotion and emotion.strip()) else style
        clauses = srv.parse_expressive_script(
            text,
            default_style=eff_style,
            preset=preset,
            intensity=float(intensity),
        )
        if not clauses:
            raise ValueError("input produced no pronounceable clauses")
        return orig_synth(
            text=text,
            entry=entry,
            speed=speed,
            style=style,
            preset=preset,
            emotion=emotion,
            intensity=intensity,
            **kw,
        )

    eng.synthesize_tensor = realistic_synth

    assert c.put("/v1/lexicon", json={"entries": {"xyzskip": "..."}}).status_code == 200

    # Single run reduced to punctuation -> 400 (never 500)
    for bad_input in ("xyzskip", "[trầm] xyzskip"):
        r = c.post(
            "/v1/audio/speech",
            json={"input": bad_input, "voice": "Alpha", "response_format": "wav", "sample_rate": 24000},
        )
        assert r.status_code == 400, (bad_input, r.status_code, r.text)

    # Timed speech with empty-after-lexicon run + pause only -> 400
    r_pause_only = c.post(
        "/v1/audio/speech/timed",
        json={"input": "xyzskip [pause:1]", "voice": "Alpha", "response_format": "wav", "sample_rate": 24000},
    )
    assert r_pause_only.status_code == 400, r_pause_only.text

    # Multi-part speech with valid speech + pause + skipped token -> 200 preserving remaining speech & pause
    r_timed = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Xin chào. [pause:1] xyzskip",
            "voice": "Alpha",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_timed.status_code == 200, r_timed.text
    body = r_timed.json()
    assert len(body["segments"]) == 1
    assert "Xin chào" in body["segments"][0]["text"]
    assert body["duration_s"] >= 1.2

    # Multi-voice run where middle voice is skipped after lexicon -> 200 with 2 clean segments
    r_mv = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[voice=Alpha] Xin chào. [voice=Beta] xyzskip [voice=Alpha] Tạm biệt.",
            "voice": "Alpha",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_mv.status_code == 200, r_mv.text
    mv_segs = r_mv.json()["segments"]
    assert len(mv_segs) == 2

    # Segment rerender with lexicon-emptied text -> 400 (never 500), preserving job state
    jid = c.post("/v1/jobs", json={"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"}).json()["id"]
    job = wait_job(c, jid)
    assert job["status"] == "done"
    r_rr = c.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"text": "xyzskip"})
    assert r_rr.status_code == 400, r_rr.text
    after = c.get(f"/v1/jobs/{jid}").json()
    assert after["segments"][0]["text"] == "Đoạn một."
    assert after["history_id"] == job["history_id"]


def test_concurrent_emotion_crud_no_ntfs_400(env, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    c, eng, _ = env
    voices_dir = tmp_path / "voices_emo_race"
    voices_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)

    wav_buf = io.BytesIO()
    sf.write(wav_buf, _tone(1.2, 210), SR, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()

    alpha_wav = voices_dir / "Alpha.wav"
    alpha_wav.write_bytes(wav_bytes)
    eng._gpu_lock = threading.RLock()
    eng.voices["Alpha"] = srv.VoiceEntry(
        name="Alpha", wav_path=alpha_wav, prompt_text="xin chào", kind="custom"
    )

    def worker(idx: int):
        if idx % 2 == 0:
            r = c.post(
                "/v1/voices/Alpha/emotions",
                data={"emotion": "tram", "transcript": f"mẫu {idx}"},
                files={"audio": ("tram.wav", wav_bytes, "audio/wav")},
            )
            return ("POST", r.status_code, r.text)
        r = c.delete("/v1/voices/Alpha/emotions/tram")
        return ("DELETE", r.status_code, r.text)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(80)))

    bad = [item for item in results if item[1] not in {200, 201, 404}]
    assert bad == [], f"unexpected status codes under concurrent emotion CRUD: {bad}"


def test_concurrent_delete_voice_barrier_returns_200_404_never_403(env, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    c, eng, _ = env
    voices_dir = tmp_path / "voices_del_race"
    voices_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)

    wav_buf = io.BytesIO()
    sf.write(wav_buf, _tone(0.8, 220), SR, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()

    eng._gpu_lock = threading.RLock()
    eng.alias_map = {}
    eng.delete_voice = lambda name: srv.ViZipVoiceEngine.delete_voice(eng, name)

    unexpected = []
    for trial in range(40):
        vname = f"DelRace_{trial}"
        wav_p = voices_dir / f"{vname}.wav"
        wav_p.write_bytes(wav_bytes)
        entry = srv.VoiceEntry(name=vname, wav_path=wav_p, prompt_text="mẫu", kind="custom")
        eng.voices[vname] = entry
        eng.alias_map[vname.casefold()] = vname

        barrier = threading.Barrier(2)

        def _del():
            barrier.wait(5)
            r = c.delete(f"/v1/voices/{vname}")
            return (r.status_code, r.text)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_del)
            f2 = pool.submit(_del)
            pair = [f1.result(10), f2.result(10)]
        if sorted(code for code, _ in pair) != [200, 404]:
            unexpected.append((trial, pair))

    assert unexpected == [], f"delete_voice barrier race produced non-[200, 404]: {unexpected}"


def test_lexicon_backslash_literals_and_empty_key(env):
    c, eng, _ = env
    orig_synth = eng.synthesize_tensor
    captured = []

    def realistic_synth(*, text, entry, speed=None, style="auto", preset=None, emotion=None, intensity=0.7, **kw):
        eff_style = emotion.strip() if (emotion and emotion.strip()) else style
        clauses = srv.parse_expressive_script(
            text,
            default_style=eff_style,
            preset=preset,
            intensity=float(intensity),
        )
        captured.append([cl.text for cl in clauses])
        return orig_synth(
            text=text,
            entry=entry,
            speed=speed,
            style=style,
            preset=preset,
            emotion=emotion,
            intensity=intensity,
            **kw,
        )

    eng.synthesize_tensor = realistic_synth

    # Empty key must be rejected cleanly with 400 (not corrupting word boundaries)
    r_empty = c.put("/v1/lexicon", json={"entries": {"": "BAD"}})
    assert r_empty.status_code == 400, r_empty.text

    # Backreference/backslash replacement values must be accepted and applied literally (never 500)
    entries = {"testone": r"\1", "testgrp": r"\g<1>", "testslash": "\\"}
    r_put = c.put("/v1/lexicon", json={"entries": entries})
    assert r_put.status_code == 200, r_put.text

    assert srv.lexicon.apply("Xin chào testone nhé.") == r"Xin chào \1 nhé."
    assert srv.lexicon.apply("Xin chào testgrp nhé.") == r"Xin chào \g<1> nhé."
    assert srv.lexicon.apply("Xin chào testslash nhé.") == "Xin chào \\ nhé."

    for word in ("testone", "testgrp", "testslash"):
        r_sp = c.post(
            "/v1/audio/speech",
            json={
                "input": f"Xin chào {word} nhé.",
                "voice": "Alpha",
                "response_format": "wav",
                "sample_rate": 24000,
                "cache": False,
            },
        )
        assert r_sp.status_code == 200, (word, r_sp.status_code, r_sp.text)
    assert len(captured) == 3


