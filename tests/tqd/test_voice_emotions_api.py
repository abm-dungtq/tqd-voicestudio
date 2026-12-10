"""Model-free API & cache tests for Emotion Bank, Auto-Miner, and M1 validation fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import io
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import vizipvoice_openai_server as srv
from tqd_voicestudio import config, jobs as tqd_jobs
from vizipvoice_addons import asr as qc_asr
from vizipvoice_addons import audio_formats, pauses, voice_meta

SR = 24000


def _speech_wav(seconds: float = 1.6, f0: float = 180.0, amp: float = 0.14) -> np.ndarray:
    n = max(int(round(seconds * SR)), 1200)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(4.0 * np.pi * f0 * t) + 0.25 * np.sin(6.0 * np.pi * f0 * t)
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.8 * t)
    return (amp * env * sig / 1.8).astype(np.float32)


def _wav_bytes(seconds: float = 1.6, f0: float = 180.0, amp: float = 0.14, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    n = max(int(round(seconds * sr)), 800)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(4.0 * np.pi * f0 * t)
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.8 * t)
    wav = (amp * env * sig / 1.5).astype(np.float32)
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _multi_segment_wav_bytes() -> bytes:
    segs = [
        (2.4, 130.0, 0.10),
        (2.4, 240.0, 0.30),
        (2.4, 300.0, 0.22),
        (2.4, 165.0, 0.06),
    ]
    sil = np.zeros(int(0.8 * SR), dtype=np.float32)
    parts = []
    for sec, f0, amp in segs:
        parts.append(_speech_wav(sec, f0=f0, amp=amp))
        parts.append(sil)
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(parts), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _DummyTokenizer:
    def texts_to_tokens(self, texts):
        return [[ch for ch in (t or "").strip() if not ch.isspace()] or ["a"] for t in texts]

    def tokens_to_token_ids(self, tok_lists):
        return [[(ord(c) % 80) + 1 for c in toks] for toks in tok_lists]


class _DummyFeatureExtractor:
    def extract(self, wav, sampling_rate=SR):
        # Distinct signature from mean abs + duration + energy distribution
        arr = wav.detach().float().cpu().numpy().reshape(-1)
        tag = float(np.mean(np.abs(arr))) * 10.0 + float(arr.size) / float(SR) + float(np.std(arr)) * 3.0
        return torch.full((40, 8), tag, dtype=torch.float32)


class _RecordingModel:
    def __init__(self, calls):
        self.calls = calls

    def sample(
        self,
        tokens,
        prompt_tokens,
        prompt_features,
        prompt_features_lens,
        speed=1.0,
        t_shift=0.5,
        duration="predict",
        num_step=16,
        guidance_scale=1.0,
    ):
        prompt_sig = round(float(prompt_features[0, 0, 0].item()), 6)
        tok_len = max(len(tokens[0]), 4)
        frames = max(int(round(tok_len * 3.0 / max(speed, 0.3))), 24)
        self.calls.append(
            {
                "prompt_sig": prompt_sig,
                "prompt_tokens": [list(pt) for pt in prompt_tokens],
                "speed": float(speed),
                "tok_len": tok_len,
            }
        )
        feats = torch.full((len(tokens), frames, 100), prompt_sig, dtype=torch.float32)
        lens = torch.full((len(tokens),), frames, dtype=torch.long)
        return feats, lens, None, None


class _DummyVocoder:
    def decode(self, feat):
        frames = int(feat.shape[-1])
        sig_val = float(feat[0, 0, 0].item())
        n_samples = max(frames * 256, 2400)
        t = np.arange(n_samples, dtype=np.float64) / SR
        f0 = 150.0 + (abs(sig_val) * 37.0) % 120.0
        wav = 0.14 * (0.65 + 0.35 * np.sin(2.0 * np.pi * 4.0 * t)) * np.sin(2.0 * np.pi * f0 * t)
        return torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)


class _ShellEngine(srv.ViZipVoiceEngine):
    def __init__(self, voices_dir: Path, studio_dir: Path):
        self.max_streams = 1
        self.queue_timeout = 10.0
        self._gate = threading.BoundedSemaphore(1)
        self._gpu_lock = threading.RLock()
        self._counter_lock = threading.Lock()
        self.active = 0
        self.waiting = 0
        self.model_calls = []
        self.tts = SimpleNamespace(
            device="cpu",
            use_fp16=False,
            tokenizer=_DummyTokenizer(),
            feature_extractor=_DummyFeatureExtractor(),
            model=_RecordingModel(self.model_calls),
            vocoder=_DummyVocoder(),
        )
        alpha_wav = studio_dir / "Alpha.wav"
        beta_wav = voices_dir / "Beta.wav"
        sf.write(str(alpha_wav), _speech_wav(1.5, f0=170.0, amp=0.12), SR, subtype="PCM_16")
        sf.write(str(beta_wav), _speech_wav(1.5, f0=210.0, amp=0.12), SR, subtype="PCM_16")
        # Read-only studio emotion file on Alpha
        sf.write(str(studio_dir / "Alpha__hoi.wav"), _speech_wav(1.4, f0=240.0, amp=0.15), SR, subtype="PCM_16")
        (studio_dir / "Alpha__hoi.txt").write_text("Bạn có nghe thấy không?", encoding="utf-8")

        self.voices = {
            "Alpha": srv.VoiceEntry(
                name="Alpha",
                wav_path=alpha_wav,
                prompt_text="Xin chào, đây là giọng Alpha.",
                kind="preset",
                recommended_speed=1.0,
            ),
            "Beta": srv.VoiceEntry(
                name="Beta",
                wav_path=beta_wav,
                prompt_text="Xin chào, đây là giọng Beta.",
                kind="custom",
                recommended_speed=1.0,
            ),
        }
        self.alias_map = {"alpha": "Alpha", "beta": "Beta"}

    def enroll_voice(
        self,
        name: str,
        wav_bytes: bytes,
        prompt_text: str = "",
        description: str = "",
        force: bool = False,
        gender=None,
        region=None,
        auto_transcribe: bool = True,
    ):
        name = srv.nfc(name)
        if not name:
            raise ValueError("voice name must not be empty")
        if any(c in name for c in '/\\:*?"<>|[]') or ".." in name:
            raise ValueError("invalid voice name")
        if name in self.voices and not force:
            raise FileExistsError(name)
        data, sr = audio_formats.decode_audio(wav_bytes)
        if sr != SR:
            t = torch.from_numpy(data).unsqueeze(0)
            data = srv.torchaudio.functional.resample(t, sr, SR).squeeze(0).numpy()
        resolved_text = srv.nfc(prompt_text) if prompt_text and prompt_text.strip() else "Mẫu giọng mới."
        srv.CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        wav_p = srv.CUSTOM_VOICES_DIR / f"{name}.wav"
        txt_p = srv.CUSTOM_VOICES_DIR / f"{name}.txt"
        json_p = srv.CUSTOM_VOICES_DIR / f"{name}.json"
        tmp_wav = wav_p.with_name(f".{wav_p.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_txt = txt_p.with_name(f".{txt_p.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_json = json_p.with_name(f".{json_p.name}.{uuid.uuid4().hex[:8]}.tmp")
        gen = uuid.uuid4().hex
        sidecar_payload = {
            "gen": gen,
            "gender": gender,
            "region": region,
            "description": description or "Custom voice",
            "duration_s": round(len(data) / float(SR), 3),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        entry = srv.VoiceEntry(
            name=name,
            wav_path=wav_p,
            prompt_text=resolved_text,
            kind="custom",
            voice_gen=gen,
            description=description or "Custom voice",
            recommended_speed=1.0,
        )
        try:
            sf.write(str(tmp_wav), data, SR, format="WAV", subtype="PCM_16")
            tmp_txt.write_text(resolved_text, encoding="utf-8")
            import json as _json
            tmp_json.write_text(
                _json.dumps(sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self._gpu_lock:
                with srv._EMOTION_IO_LOCK:
                    srv._replace_with_retry(tmp_wav, wav_p)
                    srv._replace_with_retry(tmp_txt, txt_p)
                    srv._replace_with_retry(tmp_json, json_p)
                    self.voices[name] = entry
                    self.alias_map[name.lower()] = name
                self._ensure_cached_prompt(entry)
        finally:
            for tp in (tmp_wav, tmp_txt, tmp_json):
                try:
                    srv._unlink_with_retry(tp, missing_ok=True)
                except OSError:
                    pass
        return entry


@pytest.fixture
def emo_env(monkeypatch, tmp_path):
    voices_dir = tmp_path / "voices"
    studio_dir = tmp_path / "studio"
    home_dir = tmp_path / "home"
    voices_dir.mkdir(parents=True, exist_ok=True)
    studio_dir.mkdir(parents=True, exist_ok=True)
    home_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(home_dir))
    monkeypatch.setenv("VIZIPVOICE_LEXICON_PATH", str(tmp_path / "lex.json"))
    monkeypatch.delenv("VIZIPVOICE_API_KEY", raising=False)
    monkeypatch.setattr(srv, "API_KEY", "")
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "STUDIO_AUDIO_DIR", studio_dir)
    monkeypatch.setattr(srv, "LIBRARY_DIR", None)
    monkeypatch.setattr(srv, "_STORE", None)
    monkeypatch.setattr(srv, "_JOBS", None)
    monkeypatch.setattr(srv, "_MINED_CANDIDATES", srv._MinedCandidateStore(max_entries=16, ttl_s=600.0))

    # Avoid torchaudio.save torchcodec backend surprises on Windows test env if called directly
    eng = _ShellEngine(voices_dir, studio_dir)
    monkeypatch.setattr(srv, "engine", eng)
    monkeypatch.setattr(qc_asr, "is_available", lambda: False)

    store = srv.get_store()
    mgr = tqd_jobs.JobManager(
        store,
        home_dir / "jobs",
        render=srv._job_render,
        assemble=srv._job_assemble,
        webhook_secret=config.ensure_webhook_secret,
        backoff=(0, 0, 0),
        jobs_max=lambda: config.load().jobs_max,
    )
    monkeypatch.setattr(srv, "_JOBS", mgr)
    client = TestClient(srv.app)
    yield client, eng, voices_dir, studio_dir, home_dir
    mgr.stop()
    store.close()


def test_crud_and_list_voices_sync(emo_env, monkeypatch):
    c, eng, voices_dir, _studio_dir, _home = emo_env

    # Unknown voice -> 404
    assert c.get("/v1/voices/NoSuchVoice999/emotions").status_code == 404

    # Fresh custom voice Beta -> empty emotions list
    r0 = c.get("/v1/voices/Beta/emotions")
    assert r0.status_code == 200
    assert r0.json() == {"voice": "Beta", "emotions": []}

    # Alias resolution ("beta")
    assert c.get("/v1/voices/beta/emotions").status_code == 200

    # Multipart POST with Vietnamese alias ("trầm" -> "tram") and omitted transcript (ASR off -> fallback)
    r_post = c.post(
        "/v1/voices/Beta/emotions",
        data={"emotion": "trầm"},
        files={"audio": ("tram.wav", _wav_bytes(14.0, f0=135.0, sr=16000), "audio/wav")},
    )
    assert r_post.status_code == 201
    body = r_post.json()
    assert body["emotion"] == "tram"
    assert body["duration_s"] == 12.0  # trimmed to 12s max at 24 kHz
    assert (voices_dir / "Beta__tram.wav").is_file()
    assert (voices_dir / "Beta__tram.txt").is_file()

    # Auto-transcribe when ASR is available and transcript is omitted
    monkeypatch.setattr(qc_asr, "is_available", lambda: True)
    monkeypatch.setattr(qc_asr, "transcribe", lambda chunks, sr=SR: ["Câu cao trào mẫu." for _ in chunks])
    r_post2 = c.post(
        "/v1/voices/Beta/emotions",
        data={"emotion": "cao trào"},
        files={"audio": ("nhan.wav", _wav_bytes(2.0, f0=270.0), "audio/wav")},
    )
    assert r_post2.status_code == 201
    assert r_post2.json()["emotion"] == "nhan"
    assert r_post2.json()["transcript"] == "Câu cao trào mẫu."

    # GET /v1/voices reflects sorted emotions
    voices = {v["name"]: v for v in c.get("/v1/voices").json()["data"]}
    assert voices["Beta"]["emotions"] == ["nhan", "tram"]
    assert "hoi" in voices["Alpha"]["emotions"]

    # DELETE emotion removes files, updates voices, evicts style_prompts
    eng.resolve_voice("Beta").style_prompts["tram"] = "dummy"
    r_del = c.delete("/v1/voices/Beta/emotions/tram")
    assert r_del.status_code == 200
    assert not (voices_dir / "Beta__tram.wav").exists()
    assert not (voices_dir / "Beta__tram.txt").exists()
    assert "tram" not in eng.resolve_voice("Beta").style_prompts

    voices2 = {v["name"]: v for v in c.get("/v1/voices").json()["data"]}
    assert voices2["Beta"]["emotions"] == ["nhan"]

    # Deleting nonexistent emotion -> 404; deleting read-only studio emotion -> 403
    assert c.delete("/v1/voices/Beta/emotions/nhe").status_code == 404
    assert c.delete("/v1/voices/Alpha/emotions/hoi").status_code == 403


def test_validation_consent_security_and_auth(emo_env, tmp_path):
    c, _eng, _voices_dir, _studio_dir, home_dir = emo_env

    # Invalid emotions & path traversal rejected with 400
    for bad_emo in ("angry", "auto", "../evil", "tram/../../etc", ""):
        r = c.post(
            "/v1/voices/Beta/emotions",
            data={"emotion": bad_emo, "transcript": "test"},
            files={"audio": ("x.wav", _wav_bytes(1.2), "audio/wav")},
        )
        assert r.status_code == 400, f"bad_emo={bad_emo!r} gave {r.status_code}"

    # Empty & corrupt audio -> 400
    for payload in (b"", b"not-a-valid-audio-file"):
        r = c.post(
            "/v1/voices/Beta/emotions",
            data={"emotion": "tram", "transcript": "test"},
            files={"audio": ("bad.wav", payload, "audio/wav")},
        )
        assert r.status_code == 400

    # Explicit consent=false rejected with 400 on emotions, omitted consent allowed
    r_noconsent = c.post(
        "/v1/voices/Beta/emotions",
        data={"emotion": "tram", "transcript": "test", "consent": "false"},
        files={"audio": ("ok.wav", _wav_bytes(1.2), "audio/wav")},
    )
    assert r_noconsent.status_code == 400

    # POST /v1/voices still enforces consent=true
    r_voice_nc = c.post(
        "/v1/voices",
        data={"name": "NoConsentVoice", "ref_text": "Xin chào"},
        files={"file": ("v.wav", _wav_bytes(1.2), "audio/wav")},
    )
    assert r_voice_nc.status_code == 400

    # JSON source_path containment check
    outside_wav = tmp_path / "outside.wav"
    outside_wav.write_bytes(_wav_bytes(1.2))
    r_out = c.post(
        "/v1/voices/Beta/emotions",
        json={"emotion": "tram", "source_path": str(outside_wav), "transcript": "ngoài"},
    )
    assert r_out.status_code in (400, 403)
    assert c.post(
        "/v1/voices/Beta/emotions",
        json={"emotion": "tram", "source_path": "../outside.wav"},
    ).status_code == 400

    inside_wav = home_dir / "allowed.wav"
    inside_wav.write_bytes(_wav_bytes(1.2))
    r_in = c.post(
        "/v1/voices/Beta/emotions",
        json={"emotion": "tram", "source_path": str(inside_wav), "transcript": "hợp lệ"},
    )
    assert r_in.status_code == 201

    # Malformed & missing candidate_id
    assert c.post("/v1/voices/Beta/emotions", json={"emotion": "tram", "candidate_id": "../bad"}).status_code == 400
    assert c.post("/v1/voices/Beta/emotions", json={"emotion": "tram", "candidate_id": "cand_missing_999"}).status_code == 404

    # Bearer auth enforcement across all emotion bank routes
    try:
        srv.API_KEY = "secret-emo-key"
        assert c.get("/v1/voices/Beta/emotions").status_code == 401
        assert c.post("/v1/voices/Beta/emotions", data={"emotion": "tram"}).status_code == 401
        assert c.delete("/v1/voices/Beta/emotions/tram").status_code == 401
        assert c.post("/v1/voices/Beta/emotions/mine").status_code == 401
        h = {"Authorization": "Bearer secret-emo-key"}
        assert c.get("/v1/voices/Beta/emotions", headers=h).status_code == 200
    finally:
        srv.API_KEY = ""


def test_mine_and_candidate_id_promotion_flow(emo_env, monkeypatch):
    c, _eng, voices_dir, _studio_dir, _home = emo_env

    monkeypatch.setattr(qc_asr, "is_available", lambda: True)
    monkeypatch.setattr(qc_asr, "transcribe", lambda chunks, sr=SR: [f"đoạn nháp {i + 1}" for i in range(len(chunks))])

    # 1. Dry-run mine with top=2
    r_mine = c.post(
        "/v1/voices/Beta/emotions/mine?top=2",
        files={"audio": ("long.wav", _multi_segment_wav_bytes(), "audio/wav")},
    )
    assert r_mine.status_code == 200
    cands = r_mine.json()["candidates"]
    assert len(cands) > 0
    by_emo: dict[str, list[float]] = {}
    for item in cands:
        assert item["candidate_id"]
        assert item["transcript"].startswith("đoạn nháp ")
        assert 0.0 <= item["start_s"] < item["end_s"]
        assert "f0_hz" in item and "rms_db" in item
        by_emo.setdefault(item["emotion"], []).append(item["score"])
    for scores in by_emo.values():
        assert len(scores) <= 2
        assert scores == sorted(scores, reverse=True)
    # Dry-run must not write Emotion Bank files
    assert list(voices_dir.glob("Beta__*")) == []

    # Preview audio endpoint works for mined candidate
    chosen = cands[0]
    r_aud = c.get(f"/v1/voices/Beta/emotions/candidates/{chosen['candidate_id']}/audio")
    assert r_aud.status_code == 200 and r_aud.content[:4] == b"RIFF"

    # 2. Promote candidate_id via JSON POST
    r_save = c.post(
        "/v1/voices/Beta/emotions",
        json={
            "emotion": chosen["emotion"],
            "candidate_id": chosen["candidate_id"],
            "transcript": chosen["transcript"],
        },
    )
    assert r_save.status_code == 201
    assert (voices_dir / f"Beta__{chosen['emotion']}.wav").is_file()

    # 3. auto_save=true saves top-1 per mined emotion
    r_auto = c.post(
        "/v1/voices/Alpha/emotions/mine?top=1&auto_save=true",
        files={"audio": ("long.wav", _multi_segment_wav_bytes(), "audio/wav")},
    )
    assert r_auto.status_code == 200
    assert len(r_auto.json()["saved"]) > 0
    assert (voices_dir / "Alpha__tram.wav").is_file()

    # 4. Silent / too-short -> 200 with candidates=[]; corrupt -> 400; missing voice -> 404
    sil_buf = io.BytesIO()
    sf.write(sil_buf, np.zeros(SR * 4, dtype=np.float32), SR, format="WAV", subtype="PCM_16")
    r_sil = c.post("/v1/voices/Beta/emotions/mine", files={"audio": ("s.wav", sil_buf.getvalue(), "audio/wav")})
    assert r_sil.status_code == 200 and r_sil.json()["candidates"] == []

    r_tiny = c.post("/v1/voices/Beta/emotions/mine", files={"audio": ("t.wav", _wav_bytes(0.3), "audio/wav")})
    assert r_tiny.status_code == 200 and r_tiny.json()["candidates"] == []

    r_bad = c.post("/v1/voices/Beta/emotions/mine", files={"audio": ("bad.wav", b"bad", "audio/wav")})
    assert r_bad.status_code == 400

    r_nf = c.post("/v1/voices/NoSuch/emotions/mine", files={"audio": ("ok.wav", _wav_bytes(2.0), "audio/wav")})
    assert r_nf.status_code == 404


def test_fingerprint_cache_invalidation_with_sidecar_gen_and_ke_override(emo_env):
    c, eng, voices_dir, _studio_dir, _home = emo_env

    # Enroll custom voice with real sidecar["gen"]
    r_enr = c.post(
        "/v1/voices",
        data={"name": "GenVoice", "consent": "true", "ref_text": "Giọng gốc ban đầu."},
        files={"file": ("base.wav", _wav_bytes(1.6, f0=175.0, amp=0.12), "audio/wav")},
    )
    assert r_enr.status_code == 201
    entry = eng.resolve_voice("GenVoice")
    assert entry.voice_gen

    req = {"input": "[emo:tram] Xin chào các bạn.", "voice": "GenVoice", "response_format": "wav", "sample_rate": 24000}
    r1 = c.post("/v1/audio/speech", json=req)
    r2 = c.post("/v1/audio/speech", json=req)
    assert r1.headers["X-TQD-Cache"] == "miss"
    assert r2.headers["X-TQD-Cache"] == "hit"
    fp_base = srv._voice_content_fingerprint(entry)

    # 1. Add tram clip -> fingerprint changes -> cache miss & different audio
    c.post(
        "/v1/voices/GenVoice/emotions",
        data={"emotion": "tram", "transcript": "Mẫu trầm một."},
        files={"audio": ("t1.wav", _wav_bytes(1.8, f0=130.0, amp=0.20), "audio/wav")},
    )
    fp_t1 = srv._voice_content_fingerprint(entry)
    assert fp_t1 != fp_base
    r3 = c.post("/v1/audio/speech", json=req)
    assert r3.headers["X-TQD-Cache"] == "miss"
    assert r3.content != r1.content

    # 2. Replace tram clip with SAME-LENGTH different audio -> fingerprint changes -> cache miss
    c.post(
        "/v1/voices/GenVoice/emotions",
        data={"emotion": "tram", "transcript": "Mẫu trầm một."},
        files={"audio": ("t2.wav", _wav_bytes(1.8, f0=115.0, amp=0.35), "audio/wav")},
    )
    fp_t2 = srv._voice_content_fingerprint(entry)
    assert fp_t2 != fp_t1
    r4 = c.post("/v1/audio/speech", json=req)
    assert r4.headers["X-TQD-Cache"] == "miss"
    assert r4.content != r3.content

    # 3. Edit tram.txt on disk -> fingerprint changes -> cache miss AND prompt_tokens actually updated
    pt_before_txt = eng.model_calls[-1]["prompt_tokens"]
    (voices_dir / "GenVoice__tram.txt").write_text("Nội dung trầm đã chỉnh sửa rất khác trước.", encoding="utf-8")
    fp_txt = srv._voice_content_fingerprint(entry)
    assert fp_txt != fp_t2
    r5 = c.post("/v1/audio/speech", json=req)
    assert r5.headers["X-TQD-Cache"] == "miss"
    assert eng.model_calls[-1]["prompt_tokens"] != pt_before_txt

    # 3b. Direct disk overwrite of GenVoice__tram.wav with SAME byte length -> miss AND prompt_sig updated
    sig_before_wav = eng.model_calls[-1]["prompt_sig"]
    old_wav_bytes = (voices_dir / "GenVoice__tram.wav").read_bytes()
    same_len_wav = _wav_bytes(1.8, f0=95.0, amp=0.55)
    assert len(same_len_wav) == len(old_wav_bytes)
    (voices_dir / "GenVoice__tram.wav").write_bytes(same_len_wav)
    fp_wav_disk = srv._voice_content_fingerprint(entry)
    assert fp_wav_disk != fp_txt
    r5b = c.post("/v1/audio/speech", json=req)
    assert r5b.headers["X-TQD-Cache"] == "miss"
    assert eng.model_calls[-1]["prompt_sig"] != sig_before_wav
    assert r5b.content != r5.content

    # 4. Delete tram -> fingerprint reverts to base -> no longer serves deleted tram audio
    assert c.delete("/v1/voices/GenVoice/emotions/tram").status_code == 200
    fp_del = srv._voice_content_fingerprint(entry)
    assert fp_del != fp_wav_disk
    assert fp_del == fp_base
    r6 = c.post("/v1/audio/speech", json=req)
    assert r6.status_code == 200
    assert r6.content == r1.content and r6.content != r4.content

    # 5. Upload __ke.wav overrides base "ke" prompt AND refreshes previously cached fallback styles ("nhe")
    nhe_req = {"input": "[emo:nhe] Xin chào nhẹ nhàng.", "voice": "GenVoice", "response_format": "wav", "sample_rate": 24000}
    r_nhe_base = c.post("/v1/audio/speech", json=nhe_req)
    assert r_nhe_base.status_code == 200
    nhe_base_sig = eng.model_calls[-1]["prompt_sig"]

    base_ke_sig = float(eng._ensure_cached_prompt_style(entry, "ke").prompt_features[0, 0, 0].item())
    c.post(
        "/v1/voices/GenVoice/emotions",
        data={"emotion": "ke", "transcript": "Giọng kể chuyên biệt."},
        files={"audio": ("ke.wav", _wav_bytes(2.6, f0=195.0, amp=0.32), "audio/wav")},
    )
    custom_ke_sig = float(eng._ensure_cached_prompt_style(entry, "ke").prompt_features[0, 0, 0].item())
    assert custom_ke_sig != base_ke_sig

    r_nhe_ke = c.post("/v1/audio/speech", json=nhe_req)
    assert r_nhe_ke.headers["X-TQD-Cache"] == "miss"
    assert eng.model_calls[-1]["prompt_sig"] != nhe_base_sig
    assert eng.model_calls[-1]["prompt_sig"] == pytest.approx(round(custom_ke_sig, 6))

    assert c.delete("/v1/voices/GenVoice/emotions/ke").status_code == 200
    restored_ke_sig = float(eng._ensure_cached_prompt_style(entry, "ke").prompt_features[0, 0, 0].item())
    assert restored_ke_sig == pytest.approx(base_ke_sig)

    r_nhe_restored = c.post("/v1/audio/speech", json=nhe_req)
    assert r_nhe_restored.status_code == 200
    assert r_nhe_restored.content == r_nhe_base.content

    r_nhe_restored_miss = c.post(
        "/v1/audio/speech",
        json={"input": "[emo:nhe] Xin chào nhẹ nhàng lần hai.", "voice": "GenVoice", "response_format": "wav", "sample_rate": 24000},
    )
    assert r_nhe_restored_miss.status_code == 200
    assert r_nhe_restored_miss.headers["X-TQD-Cache"] == "miss"
    assert eng.model_calls[-1]["prompt_sig"] == pytest.approx(nhe_base_sig)


def test_delete_voice_cleanup_and_m1_validation_fixes(emo_env):
    c, _eng, voices_dir, _studio_dir, _home = emo_env

    # Enroll custom voice + emotion clips, then DELETE /v1/voices/{name}
    assert c.post(
        "/v1/voices",
        data={"name": "PurgeVoice", "consent": "true", "ref_text": "Mẫu gốc"},
        files={"file": ("v.wav", _wav_bytes(1.5), "audio/wav")},
    ).status_code == 201
    assert c.post(
        "/v1/voices/PurgeVoice/emotions",
        data={"emotion": "tram", "transcript": "Trầm"},
        files={"audio": ("t.wav", _wav_bytes(1.2), "audio/wav")},
    ).status_code == 201
    assert c.post(
        "/v1/voices/PurgeVoice/emotions",
        data={"emotion": "nhan", "transcript": "Nhấn"},
        files={"audio": ("n.wav", _wav_bytes(1.2), "audio/wav")},
    ).status_code == 201

    assert c.delete("/v1/voices/PurgeVoice").status_code == 200
    assert list(voices_dir.glob("PurgeVoice*")) == []
    assert c.get("/v1/voices/PurgeVoice/emotions").status_code == 404

    # Preset voice cannot be deleted (403)
    assert c.delete("/v1/voices/Alpha").status_code == 403

    # M1-Fix-1: unknown emotion on /v1/audio/speech -> 422; valid aliases & "auto" ok
    r_bad_emo = c.post("/v1/audio/speech", json={"input": "Xin chào", "voice": "Alpha", "emotion": "angry_bird"})
    assert r_bad_emo.status_code == 422
    assert c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "emotion": "trầm", "response_format": "wav", "sample_rate": 24000},
    ).status_code == 200
    assert c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "emotion": "auto", "response_format": "wav", "sample_rate": 24000},
    ).status_code == 200

    # M1-Fix-2: [pause:-1], [pause:-0.5], [pause:0] -> PauseError / HTTP 400
    for bad_pause in ("Một [pause:0] hai", "Một [pause:-1] hai", "Một [pause:-0.5] hai"):
        with pytest.raises(pauses.PauseError):
            pauses.split_pauses(bad_pause)
        r_bp = c.post("/v1/audio/speech", json={"input": bad_pause, "voice": "Alpha"})
        assert r_bp.status_code == 400

    # Null byte in source_path -> HTTP 400 (not 500) on /emotions and /emotions/mine
    r_nul_emo = c.post(
        "/v1/voices/Beta/emotions",
        json={"emotion": "tram", "source_path": str(_home / "bad\x00.wav")},
    )
    assert r_nul_emo.status_code == 400
    r_nul_mine = c.post(
        "/v1/voices/Beta/emotions/mine",
        json={"source_path": str(_home / "bad\x00.wav")},
    )
    assert r_nul_mine.status_code == 400

    # /emotions/mine?auto_save=true with consent=false -> HTTP 400 (both form & JSON)
    r_mine_nc_form = c.post(
        "/v1/voices/Beta/emotions/mine?auto_save=true",
        data={"consent": "false"},
        files={"audio": ("long.wav", _multi_segment_wav_bytes(), "audio/wav")},
    )
    assert r_mine_nc_form.status_code == 400
    src_ok = _home / "mine_ok.wav"
    src_ok.write_bytes(_multi_segment_wav_bytes())
    r_mine_nc_json = c.post(
        "/v1/voices/Beta/emotions/mine",
        json={"source_path": str(src_ok), "auto_save": True, "consent": False},
    )
    assert r_mine_nc_json.status_code == 400

    # Candidate missing WAV on disk -> 404 (not 500) on audio preview and promotion
    rec = srv._MINED_CANDIDATES.register(
        candidate_id="cand_gone_12345",
        voice_name="Beta",
        emotion="tram",
        wav_bytes=_wav_bytes(1.2),
        transcript="Tạm thời",
    )
    Path(rec["wav_path"]).unlink()
    assert c.get("/v1/voices/Beta/emotions/candidates/cand_gone_12345/audio").status_code == 404
    assert c.post(
        "/v1/voices/Beta/emotions",
        json={"emotion": "tram", "candidate_id": "cand_gone_12345"},
    ).status_code == 404


def test_concurrent_speech_and_emotion_bank_mutations(emo_env):
    """Regression: concurrent synthesis + Emotion Bank upsert/delete must not raise PermissionError/FileNotFoundError or leak .tmp files."""
    c, eng, voices_dir, _studio_dir, _home = emo_env
    # Allow 2 concurrent synthesis streams to maximize lock/file contention
    eng.max_streams = 2
    eng._gate = threading.BoundedSemaphore(2)

    r_enr = c.post(
        "/v1/voices",
        data={"name": "ConcVoice", "consent": "true", "ref_text": "Giọng kiểm thử đồng thời."},
        files={"file": ("base.wav", _wav_bytes(1.5, f0=175.0, amp=0.12), "audio/wav")},
    )
    assert r_enr.status_code == 201

    wav_a = _wav_bytes(1.6, f0=130.0, amp=0.18)
    wav_b = _wav_bytes(1.6, f0=115.0, amp=0.28)
    barrier = threading.Barrier(4)
    errors = []
    err_lock = threading.Lock()

    def _record_error(label: str, exc_or_status) -> None:
        with err_lock:
            errors.append((label, exc_or_status))

    def _synth_worker(worker_idx: int) -> None:
        try:
            barrier.wait(timeout=10.0)
            for i in range(15):
                resp = c.post(
                    "/v1/audio/speech",
                    json={
                        "input": f"[emo:tram] Xin chào kiểm thử đồng thời lần {worker_idx}-{i}.",
                        "voice": "ConcVoice",
                        "response_format": "wav",
                        "sample_rate": 24000,
                        "cache": (i % 2 == 0),
                    },
                )
                if resp.status_code != 200 or resp.content[:4] != b"RIFF":
                    _record_error(f"synth-{worker_idx}-{i}", f"status={resp.status_code}")
        except Exception as exc:
            _record_error(f"synth-{worker_idx}", repr(exc))

    def _mutator_worker() -> None:
        try:
            barrier.wait(timeout=10.0)
            for i in range(12):
                payload = wav_a if (i % 2 == 0) else wav_b
                r_put = c.post(
                    "/v1/voices/ConcVoice/emotions",
                    data={"emotion": "tram", "transcript": f"Mẫu trầm vòng {i}."},
                    files={"audio": (f"tram_{i}.wav", payload, "audio/wav")},
                )
                if r_put.status_code != 201:
                    _record_error(f"post-{i}", f"status={r_put.status_code}")

                r_list = c.get("/v1/voices/ConcVoice/emotions")
                if r_list.status_code != 200:
                    _record_error(f"get-emo-{i}", f"status={r_list.status_code}")

                r_voices = c.get("/v1/voices")
                if r_voices.status_code != 200:
                    _record_error(f"get-voices-{i}", f"status={r_voices.status_code}")

                r_del = c.delete("/v1/voices/ConcVoice/emotions/tram")
                if r_del.status_code != 200:
                    _record_error(f"del-{i}", f"status={r_del.status_code}")
        except Exception as exc:
            _record_error("mutator", repr(exc))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_synth_worker, idx) for idx in range(3)]
        futs.append(pool.submit(_mutator_worker))
        for fut in futs:
            fut.result()

    assert errors == [], f"concurrent stress errors: {errors}"
    leftover_tmps = list(voices_dir.glob("*.tmp")) + list(voices_dir.glob(".*tmp*"))
    assert leftover_tmps == [], f"leftover temp files: {leftover_tmps}"


def test_ntfs_retry_helpers_and_mined_candidate_store_concurrency(emo_env, monkeypatch, tmp_path):
    """Verify bounded NTFS retry helpers recover transient PermissionError/WinError 5/32 and MinedCandidateStore serializes register()."""
    _c, _eng, _voices_dir, _studio_dir, _home = emo_env
    monkeypatch.setattr(srv.time, "sleep", lambda _s: None)

    class _FlakyPath:
        def __init__(self, fail_times: int, exc_factory):
            self.fail_times = fail_times
            self.exc_factory = exc_factory
            self.calls = 0

        def replace(self, _dst):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise self.exc_factory()

        def unlink(self, missing_ok=True):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise self.exc_factory()

    def _win_perm_5():
        err = PermissionError(13, "Access is denied")
        err.winerror = 5
        return err

    def _win_sharing_32():
        err = OSError(32, "Sharing violation")
        err.winerror = 32
        return err

    p_rep = _FlakyPath(3, _win_perm_5)
    srv._replace_with_retry(p_rep, tmp_path / "dst.wav")
    assert p_rep.calls == 4

    p_unl = _FlakyPath(2, _win_sharing_32)
    srv._unlink_with_retry(p_unl, missing_ok=True)
    assert p_unl.calls == 3

    p_exhaust = _FlakyPath(20, _win_perm_5)
    with pytest.raises(PermissionError):
        srv._replace_with_retry(p_exhaust, tmp_path / "dst.wav", attempts=4)
    assert p_exhaust.calls == 4

    p_fnf = _FlakyPath(3, lambda: FileNotFoundError(2, "missing"))
    with pytest.raises(FileNotFoundError):
        srv._unlink_with_retry(p_fnf, missing_ok=False, attempts=5)
    assert p_fnf.calls == 1

    # Concurrent _MinedCandidateStore.register with deterministic identical candidate_id
    wav_payload_a = _wav_bytes(1.2, f0=150.0, amp=0.14)
    wav_payload_b = _wav_bytes(1.2, f0=220.0, amp=0.22)
    barrier = threading.Barrier(6)
    errs = []

    def _reg_worker(idx: int) -> None:
        try:
            barrier.wait(timeout=10.0)
            for j in range(10):
                payload = wav_payload_a if ((idx + j) % 2 == 0) else wav_payload_b
                srv._MINED_CANDIDATES.register(
                    candidate_id="cand_same_race_01",
                    voice_name="Beta",
                    emotion="tram",
                    wav_bytes=payload,
                    transcript=f"v-{idx}-{j}",
                )
                got = srv._MINED_CANDIDATES.read_bytes("cand_same_race_01", voice_name="Beta")
                assert got is not None and got[1][:4] == b"RIFF"
        except Exception as exc:
            errs.append((idx, repr(exc)))

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_reg_worker, i) for i in range(6)]
        for f in futs:
            f.result()

    assert errs == []
    miner_tmps = list(srv._miner_tmp_dir().glob("*.tmp")) + list(srv._miner_tmp_dir().glob(".*tmp*"))
    assert miner_tmps == []


def test_delete_voice_race_during_unwarmed_synthesis_returns_404(emo_env, monkeypatch):
    """Regression: DELETE /v1/voices/{name} between resolve_voice and _ensure_cached_prompt returns 404 (not 500 LibsndfileError)."""
    c, eng, voices_dir, _studio_dir, _home = emo_env
    wav_p = voices_dir / "RaceUnwarmed.wav"
    sf.write(str(wav_p), _speech_wav(1.5, f0=185.0, amp=0.14), SR, subtype="PCM_16")
    entry = srv.VoiceEntry(
        name="RaceUnwarmed",
        wav_path=wav_p,
        prompt_text="Giọng chưa nạp bộ đệm.",
        kind="custom",
        recommended_speed=1.0,
    )
    assert entry.prompt_features is None and entry.prompt_tokens is None
    eng.voices["RaceUnwarmed"] = entry
    eng.alias_map["raceunwarmed"] = "RaceUnwarmed"

    orig_synth = eng.synthesize_tensor
    deleted_status = []

    def _racing_synth(*args, **kwargs):
        if not deleted_status:
            # Delete on another thread after resolve_voice succeeded, before _ensure_cached_prompt runs
            with ThreadPoolExecutor(max_workers=1) as pool:
                r_del = pool.submit(c.delete, "/v1/voices/RaceUnwarmed").result(timeout=10.0)
            deleted_status.append(r_del.status_code)
        return orig_synth(*args, **kwargs)

    monkeypatch.setattr(eng, "synthesize_tensor", _racing_synth)

    r_synth = c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào kiểm tra tranh chấp xóa giọng.", "voice": "RaceUnwarmed", "response_format": "wav"},
    )
    assert deleted_status == [200]
    assert r_synth.status_code == 404
    assert "not found" in r_synth.json()["detail"].lower()

    # Direct _ensure_cached_prompt on deleted entry also raises KeyError (not LibsndfileError)
    with pytest.raises(KeyError):
        eng._ensure_cached_prompt(entry)


def test_delete_voice_race_during_emotion_upload_and_mine_prevents_orphans(emo_env, monkeypatch):
    """Regression: DELETE /v1/voices/{name} during POST /emotions or /emotions/mine returns 404 and leaves zero orphan/tmp files."""
    c, _eng, voices_dir, _studio_dir, _home = emo_env

    # 1. Race during POST /v1/voices/{name}/emotions
    assert c.post(
        "/v1/voices",
        data={"name": "OrphanVoice", "consent": "true", "ref_text": "Mẫu gốc"},
        files={"file": ("base.wav", _wav_bytes(1.5), "audio/wav")},
    ).status_code == 201

    orig_decode = srv.audio_formats.decode_audio
    raced_upload = []

    def _racing_decode(raw_bytes):
        data = orig_decode(raw_bytes)
        if not raced_upload:
            with ThreadPoolExecutor(max_workers=1) as pool:
                r_del = pool.submit(c.delete, "/v1/voices/OrphanVoice").result(timeout=10.0)
            raced_upload.append(r_del.status_code)
        return data

    monkeypatch.setattr(srv.audio_formats, "decode_audio", _racing_decode)
    r_emo = c.post(
        "/v1/voices/OrphanVoice/emotions",
        data={"emotion": "tram", "transcript": "Trầm mồ côi"},
        files={"audio": ("tram.wav", _wav_bytes(1.4), "audio/wav")},
    )
    monkeypatch.setattr(srv.audio_formats, "decode_audio", orig_decode)
    assert raced_upload == [200]
    assert r_emo.status_code == 404
    assert list(voices_dir.glob("OrphanVoice*")) == []
    assert list(voices_dir.glob("*.tmp")) + list(voices_dir.glob(".*tmp*")) == []

    # 2. Race during POST /v1/voices/{name}/emotions/mine?auto_save=true&consent=true
    assert c.post(
        "/v1/voices",
        data={"name": "OrphanMine", "consent": "true", "ref_text": "Mẫu gốc mine"},
        files={"file": ("base.wav", _wav_bytes(1.5), "audio/wav")},
    ).status_code == 201

    orig_mine = srv.emotion_miner.mine_emotions_from_array
    raced_mine = []

    def _racing_mine(*args, **kwargs):
        res = orig_mine(*args, **kwargs)
        if not raced_mine:
            with ThreadPoolExecutor(max_workers=1) as pool:
                r_del = pool.submit(c.delete, "/v1/voices/OrphanMine").result(timeout=10.0)
            raced_mine.append(r_del.status_code)
        return res

    monkeypatch.setattr(srv.emotion_miner, "mine_emotions_from_array", _racing_mine)
    r_mine = c.post(
        "/v1/voices/OrphanMine/emotions/mine?top=1&auto_save=true&consent=true",
        files={"audio": ("long.wav", _multi_segment_wav_bytes(), "audio/wav")},
    )
    monkeypatch.setattr(srv.emotion_miner, "mine_emotions_from_array", orig_mine)
    assert raced_mine == [200]
    assert r_mine.status_code == 404
    assert list(voices_dir.glob("OrphanMine*")) == []
    assert list(voices_dir.glob("*.tmp")) + list(voices_dir.glob(".*tmp*")) == []


def test_concurrent_speech_emotion_bank_and_miner_auto_save(emo_env):
    """Multi-thread stress: speech + POST /emotions + POST /emotions/mine?auto_save=true + DELETE /emotions + GET + force re-enroll -> 0 errors, 0 .tmp."""
    c, eng, voices_dir, _studio_dir, _home = emo_env
    eng.max_streams = 2
    eng._gate = threading.BoundedSemaphore(2)

    assert c.post(
        "/v1/voices",
        data={"name": "ConcMineVoice", "consent": "true", "ref_text": "Giọng stress đa luồng."},
        files={"file": ("base.wav", _wav_bytes(1.5, f0=175.0, amp=0.12), "audio/wav")},
    ).status_code == 201

    wav_a = _wav_bytes(1.4, f0=130.0, amp=0.18)
    wav_b = _wav_bytes(1.4, f0=115.0, amp=0.28)
    mine_wav = _multi_segment_wav_bytes()
    barrier = threading.Barrier(7)
    errors = []
    err_lock = threading.Lock()

    def _rec(label: str, detail: str) -> None:
        with err_lock:
            errors.append((label, detail))

    def _synth_worker(idx: int) -> None:
        try:
            barrier.wait(timeout=15.0)
            for i in range(18):
                r = c.post(
                    "/v1/audio/speech",
                    json={
                        "input": f"[emo:tram] Kiểm thử tổng hợp song song {idx}-{i}.",
                        "voice": "ConcMineVoice",
                        "response_format": "wav",
                        "sample_rate": 24000,
                        "cache": (i % 2 == 0),
                    },
                )
                if r.status_code != 200 or r.content[:4] != b"RIFF":
                    _rec(f"synth-{idx}-{i}", f"status={r.status_code}")
        except Exception as exc:
            _rec(f"synth-{idx}", repr(exc))

    def _bank_mutator() -> None:
        try:
            barrier.wait(timeout=15.0)
            for i in range(12):
                payload = wav_a if (i % 2 == 0) else wav_b
                r_p = c.post(
                    "/v1/voices/ConcMineVoice/emotions",
                    data={"emotion": "tram", "transcript": f"Trầm {i}"},
                    files={"audio": (f"t_{i}.wav", payload, "audio/wav")},
                )
                if r_p.status_code != 201:
                    _rec(f"bank-post-{i}", f"status={r_p.status_code}")
                r_d = c.delete("/v1/voices/ConcMineVoice/emotions/tram")
                if r_d.status_code not in (200, 404):
                    _rec(f"bank-del-{i}", f"status={r_d.status_code}")
        except Exception as exc:
            _rec("bank-mutator", repr(exc))

    def _mine_worker(idx: int) -> None:
        try:
            barrier.wait(timeout=15.0)
            for i in range(6):
                r_m = c.post(
                    "/v1/voices/ConcMineVoice/emotions/mine?top=1&auto_save=true&consent=true",
                    files={"audio": (f"mine_{idx}_{i}.wav", mine_wav, "audio/wav")},
                )
                if r_m.status_code != 200:
                    _rec(f"mine-{idx}-{i}", f"status={r_m.status_code}")
        except Exception as exc:
            _rec(f"mine-{idx}", repr(exc))

    def _reader_worker() -> None:
        try:
            barrier.wait(timeout=15.0)
            for i in range(20):
                r1 = c.get("/v1/voices/ConcMineVoice/emotions")
                if r1.status_code != 200:
                    _rec(f"get-emo-{i}", f"status={r1.status_code}")
                r2 = c.get("/v1/voices")
                if r2.status_code != 200:
                    _rec(f"get-voices-{i}", f"status={r2.status_code}")
        except Exception as exc:
            _rec("reader", repr(exc))

    def _reenroll_worker() -> None:
        try:
            barrier.wait(timeout=15.0)
            for i in range(4):
                r_f = c.post(
                    "/v1/voices",
                    data={
                        "name": "ConcMineVoice",
                        "consent": "true",
                        "force": "true",
                        "ref_text": f"Mẫu ghi đè {i}",
                    },
                    files={"file": (f"re_{i}.wav", _wav_bytes(1.5, f0=170.0 + i * 5), "audio/wav")},
                )
                if r_f.status_code != 201:
                    _rec(f"reenroll-{i}", f"status={r_f.status_code}")
        except Exception as exc:
            _rec("reenroll", repr(exc))

    with ThreadPoolExecutor(max_workers=7) as pool:
        futs = [pool.submit(_synth_worker, i) for i in range(2)]
        futs.append(pool.submit(_bank_mutator))
        futs.extend(pool.submit(_mine_worker, i) for i in range(2))
        futs.append(pool.submit(_reader_worker))
        futs.append(pool.submit(_reenroll_worker))
        for fut in futs:
            fut.result()

    assert errors == [], f"concurrent errors: {errors}"
    leftover_tmps = (
        list(voices_dir.glob("*.tmp"))
        + list(voices_dir.glob(".*tmp*"))
        + list(srv._miner_tmp_dir().glob("*.tmp"))
        + list(srv._miner_tmp_dir().glob(".*tmp*"))
    )
    assert leftover_tmps == [], f"leftover temp files: {leftover_tmps}"


def test_enroll_voice_rejects_double_underscore_and_leaves_no_files(emo_env):
    c, eng, voices_dir, _studio_dir, _home = emo_env
    r = c.post(
        "/v1/voices",
        data={"name": "Host__tram", "consent": "true", "ref_text": "Mẫu không hợp lệ."},
        files={"file": ("bad.wav", _wav_bytes(1.4), "audio/wav")},
    )
    assert r.status_code == 400
    assert not (voices_dir / "Host__tram.wav").exists()
    assert not (voices_dir / "Host__tram.txt").exists()

    with pytest.raises(ValueError, match="__"):
        srv.ViZipVoiceEngine.enroll_voice(eng, "A__B", _wav_bytes(1.4), prompt_text="Không hợp lệ.")


def test_mine_rejects_explicit_empty_emotions_before_decoding(emo_env, monkeypatch):
    c, _eng, _voices_dir, _studio_dir, _home = emo_env
    wav_path = srv.paths.home() / "mine_src.wav"
    wav_path.write_bytes(_multi_segment_wav_bytes())

    def boom(*a, **kw):
        raise AssertionError("decode_media must not be called when emotions is explicitly empty")

    monkeypatch.setattr(srv.emotion_miner, "decode_media", boom)

    for json_body in (
        {"source_path": str(wav_path), "emotions": []},
        {"source_path": str(wav_path), "emotions": [" ", ""]},
        {"source_path": str(wav_path), "emotions": ","},
        {"source_path": str(wav_path), "emotions": ""},
    ):
        r = c.post("/v1/voices/Beta/emotions/mine", json=json_body)
        assert r.status_code == 400, f"expected 400 for {json_body!r}, got {r.status_code}: {r.text}"

    for query in ("?emotions=,", "?emotions="):
        r = c.post(
            f"/v1/voices/Beta/emotions/mine{query}",
            files={"audio": ("src.wav", _multi_segment_wav_bytes(), "audio/wav")},
        )
        assert r.status_code == 400, f"expected 400 for {query!r}, got {r.status_code}: {r.text}"


def test_mine_rejects_bool_and_float_top_in_json(emo_env):
    c, _eng, _voices_dir, _studio_dir, _home = emo_env
    wav_path = srv.paths.home() / "mine_top_src.wav"
    wav_path.write_bytes(_multi_segment_wav_bytes())

    for bad_top in (True, False, 2.5, 2.0, "2.5", "true"):
        r = c.post(
            "/v1/voices/Beta/emotions/mine",
            json={"source_path": str(wav_path), "top": bad_top},
        )
        assert r.status_code == 400, f"expected 400 for top={bad_top!r}, got {r.status_code}: {r.text}"

    for ok_top in (2, "2"):
        r_ok = c.post(
            "/v1/voices/Beta/emotions/mine",
            json={"source_path": str(wav_path), "top": ok_top},
        )
        assert r_ok.status_code == 200, f"expected 200 for top={ok_top!r}, got {r_ok.status_code}: {r_ok.text}"
