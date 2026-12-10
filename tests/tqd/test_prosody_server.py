import base64
import hashlib
import io
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyloudnorm
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import vizipvoice_openai_server as srv
from tqd_voicestudio import config, jobs as tqd_jobs
from vizipvoice_addons import asr as qc_asr
from vizipvoice_addons import prosody, script_voices, voice_meta

SR = 24000


def _speech_like_wav(seconds: float = 1.2, f0: float = 180.0, amp: float = 0.15, bright: bool = False) -> np.ndarray:
    n = max(int(seconds * SR), 2400)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(4.0 * np.pi * f0 * t) + 0.25 * np.sin(6.0 * np.pi * f0 * t)
    if bright:
        sig += 0.45 * np.sin(2.0 * np.pi * 2900.0 * t)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.0 * t)
    return (amp * env * sig / 2.0).astype(np.float32)


class _DummyTokenizer:
    def texts_to_tokens(self, texts):
        return [[ch for ch in (t or "").strip() if not ch.isspace()] or ["a"] for t in texts]

    def tokens_to_token_ids(self, tok_lists):
        return [[(ord(c) % 80) + 1 for c in toks] for toks in tok_lists]


class _DummyFeatureExtractor:
    def extract(self, wav, sampling_rate=SR):
        tag = float(torch.mean(torch.abs(wav)).item()) * 10.0 + float(wav.shape[-1]) / float(SR)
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
        prompt_sig = round(float(prompt_features[0, 0, 0].item()), 5)
        tok_len = max(len(tokens[0]), 4)
        frames = max(int(round(tok_len * 3.0 / max(speed, 0.3))), 24)
        seed_val = int(torch.randint(0, 100000, (1,)).item())
        self.calls.append(
            {
                "prompt_sig": prompt_sig,
                "speed": float(speed),
                "guidance_scale": float(guidance_scale),
                "tok_len": tok_len,
                "seed_probe": seed_val,
            }
        )
        feats = torch.full((len(tokens), frames, 100), prompt_sig, dtype=torch.float32)
        feats[:, :, 1] = float(seed_val % 17)
        lens = torch.full((len(tokens),), frames, dtype=torch.long)
        return feats, lens, None, None


class _DummyVocoder:
    def decode(self, feat):
        # feat: (1, 100, frames)
        frames = int(feat.shape[-1])
        seed_mod = int(round(float(feat[0, 1, 0].item())))
        n_samples = max(frames * 256, 2400)
        t = np.arange(n_samples, dtype=np.float64) / SR
        f0 = 160.0 + (seed_mod % 5) * 15.0
        wav = 0.14 * (0.65 + 0.35 * np.sin(2.0 * np.pi * 4.0 * t)) * np.sin(2.0 * np.pi * f0 * t)
        return torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)


def _make_real_shell_engine(voices_dir: Path):
    eng = srv.ViZipVoiceEngine.__new__(srv.ViZipVoiceEngine)
    eng.max_streams = 1
    eng.queue_timeout = 10.0
    eng._gate = threading.BoundedSemaphore(1)
    eng._gpu_lock = threading.RLock()
    eng._counter_lock = threading.Lock()
    eng.active = 0
    eng.waiting = 0
    eng.model_calls = []
    eng.tts = SimpleNamespace(
        device="cpu",
        use_fp16=False,
        tokenizer=_DummyTokenizer(),
        feature_extractor=_DummyFeatureExtractor(),
        model=_RecordingModel(eng.model_calls),
        vocoder=_DummyVocoder(),
    )

    alpha_wav = voices_dir / "Alpha.wav"
    beta_wav = voices_dir / "Beta.wav"
    sf.write(str(alpha_wav), _speech_like_wav(1.5, f0=170.0, amp=0.12), SR)
    sf.write(str(beta_wav), _speech_like_wav(1.2, f0=210.0, amp=0.12), SR)

    eng.voices = {
        "Alpha": srv.VoiceEntry(
            name="Alpha",
            wav_path=alpha_wav,
            prompt_text="Xin chào, đây là giọng mẫu Alpha.",
            kind="custom",
            recommended_speed=1.0,
        ),
        "Beta": srv.VoiceEntry(
            name="Beta",
            wav_path=beta_wav,
            prompt_text="Xin chào, đây là giọng mẫu Beta.",
            kind="preset",
            recommended_speed=1.0,
        ),
    }
    eng.alias_map = {"alpha": "Alpha", "beta": "Beta"}
    return eng


@pytest.fixture
def prosody_env(monkeypatch, tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(home_dir))
    monkeypatch.setenv("VIZIPVOICE_LEXICON_PATH", str(tmp_path / "lex.json"))
    monkeypatch.delenv("VIZIPVOICE_API_KEY", raising=False)
    monkeypatch.setattr(srv, "API_KEY", "")
    monkeypatch.setattr(srv, "CUSTOM_VOICES_DIR", voices_dir)
    monkeypatch.setattr(srv, "_STORE", None)
    monkeypatch.setattr(srv, "_JOBS", None)

    eng = _make_real_shell_engine(voices_dir)
    monkeypatch.setattr(srv, "engine", eng)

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
    yield client, eng, voices_dir
    mgr.stop()
    store.close()


def _wav_from_bytes(data: bytes):
    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    return wav, sr


def test_schema_validation_and_backward_compat(prosody_env):
    c, _eng, _ = prosody_env
    # v0.3 payload omitting all v0.4 fields
    r = c.post(
        "/v1/audio/speech",
        json={"input": "Xin chào các bạn.", "voice": "Alpha", "response_format": "wav", "sample_rate": 24000},
    )
    assert r.status_code == 200

    # Validation checks
    assert c.post("/v1/audio/speech", json={"input": "x", "voice": "Alpha", "preset": "bogus"}).status_code == 422
    assert c.post("/v1/audio/speech", json={"input": "x", "voice": "Alpha", "intensity": 1.5}).status_code == 422
    assert c.post("/v1/audio/speech", json={"input": "x", "voice": "Alpha", "expressive_takes": 5}).status_code == 422


def test_cache_key_differentiates_all_v04_fields(prosody_env):
    c, eng, _ = prosody_env
    base = {
        "input": "Đây là câu kiểm tra bộ nhớ đệm.",
        "voice": "Alpha",
        "response_format": "wav",
        "sample_rate": 24000,
    }
    r1 = c.post("/v1/audio/speech", json=base)
    assert r1.status_code == 200 and r1.headers["X-TQD-Cache"] == "miss"

    r2 = c.post("/v1/audio/speech", json=base)
    assert r2.status_code == 200 and r2.headers["X-TQD-Cache"] == "hit"

    for extra in (
        {"preset": "youtube"},
        {"emotion": "tram"},
        {"intensity": 0.95},
        {"seed": 777},
        {"expressive_takes": 2},
    ):
        before = len(eng.model_calls)
        rx = c.post("/v1/audio/speech", json={**base, **extra})
        assert rx.status_code == 200
        assert rx.headers["X-TQD-Cache"] == "miss", f"expected cache miss for {extra}"
        assert len(eng.model_calls) > before


def test_per_clause_spans_and_nhanh_prompt_bank_loading(prosody_env):
    c, eng, voices_dir = prosody_env
    # Create distinct emotion clips including __nhanh.wav (different length/amp -> distinct prompt_sig)
    sf.write(str(voices_dir / "Alpha__tram.wav"), _speech_like_wav(2.4, f0=140.0, amp=0.18), SR)
    (voices_dir / "Alpha__tram.txt").write_text("Giọng trầm ấm chậm rãi.", encoding="utf-8")
    sf.write(str(voices_dir / "Alpha__nhanh.wav"), _speech_like_wav(3.6, f0=195.0, amp=0.25), SR)
    (voices_dir / "Alpha__nhanh.txt").write_text("Giọng hào hứng nhanh gọn!", encoding="utf-8")

    # Verify _ensure_cached_prompt did NOT pre-populate "nhanh"
    entry = eng.resolve_voice("Alpha")
    eng._ensure_cached_prompt(entry)
    assert "nhanh" not in entry.style_prompts

    r = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[trầm] Đoạn mở đầu chậm rãi. [nhanh] Đúng! [nhẹ] Kết thúc nhẹ nhàng.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["segments"]) == 3
    assert len(eng.model_calls) == 3

    # Distinct prompt_sigs: tram != base(nhe fallback), nhanh != base
    sigs = [call["prompt_sig"] for call in eng.model_calls]
    assert sigs[0] != sigs[2]  # Alpha__tram.wav vs Alpha base
    assert sigs[1] != sigs[2]  # Alpha__nhanh.wav vs Alpha base (proves "nhanh" pre-fill bug fixed!)

    # Short 1-word span ("Đúng!") must NOT drop to 0.6x/0.8x; should use ~1.21x
    assert eng.model_calls[1]["speed"] >= 1.03


def test_post_eq_preserves_f0_and_shapes_spectrum():
    x = torch.from_numpy(_speech_like_wav(1.5, f0=180.0, amp=0.12, bright=True)).unsqueeze(0)
    f0_before = voice_meta.estimate_median_f0(x, SR)
    assert f0_before is not None

    warm_out = srv._apply_clause_post_eq(x, SR, prosody.EQProfile(warm_db=3.0, presence_db=-1.0, air_cut_db=2.0))
    bright_out = srv._apply_clause_post_eq(x, SR, prosody.EQProfile(warm_db=0.0, presence_db=3.0, air_cut_db=0.0))
    assert warm_out.shape == x.shape and torch.isfinite(warm_out).all()
    assert bright_out.shape == x.shape and torch.isfinite(bright_out).all()

    f0_warm = voice_meta.estimate_median_f0(warm_out, SR)
    f0_bright = voice_meta.estimate_median_f0(bright_out, SR)
    assert abs(f0_warm - f0_before) / f0_before < 0.01
    assert abs(f0_bright - f0_before) / f0_before < 0.01

    # Verify spectral effect: bright_out has higher ~2.9kHz energy than warm_out
    freqs = np.fft.rfftfreq(x.shape[-1], 1.0 / SR)
    pw_warm = np.abs(np.fft.rfft(warm_out.squeeze(0).numpy())) ** 2
    pw_bright = np.abs(np.fft.rfft(bright_out.squeeze(0).numpy())) ** 2
    mask_3k = (freqs >= 2400) & (freqs <= 3500)
    assert np.sum(pw_bright[mask_3k]) > np.sum(pw_warm[mask_3k])


def test_relative_gain_preserved_under_normalize_lufs(prosody_env):
    c, _eng, _ = prosody_env
    r = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[nhấn] Câu nhấn mạnh rất rõ ràng và chắc chắn! [nhẹ] Câu nhẹ nhàng thủ thỉ bên tai.",
            "voice": "Alpha",
            "preset": "manual",
            "intensity": 1.0,
            "normalize": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    body = r.json()
    segs = body["segments"]
    assert len(segs) == 2

    wav, sr = _wav_from_bytes(base64.b64decode(body["audio_base64"]))
    lufs = pyloudnorm.Meter(sr).integrated_loudness(wav.astype(np.float64))
    assert abs(lufs - (-16.0)) < 1.0

    s0, e0 = int(segs[0]["start"] * sr), int(segs[0]["end"] * sr)
    s1, e1 = int(segs[1]["start"] * sr), int(segs[1]["end"] * sr)
    rms_nhan = 20.0 * np.log10(np.sqrt(np.mean(wav[s0:e0] ** 2)) + 1e-9)
    rms_nhe = 20.0 * np.log10(np.sqrt(np.mean(wav[s1:e1] ** 2)) + 1e-9)
    assert rms_nhan - rms_nhe > 3.5


def test_unified_pauses_protected_from_trim_and_emotion_carries_over(prosody_env, monkeypatch):
    c, eng, _ = prosody_env
    seen_texts = []
    orig_synth = eng.synthesize_tensor

    def _spy_synth(*args, **kwargs):
        seen_texts.append(kwargs.get("text", args[0] if args else ""))
        return orig_synth(*args, **kwargs)

    monkeypatch.setattr(eng, "synthesize_tensor", _spy_synth)

    r = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:tram:0.85] Câu một [ngắt=1500] câu hai [pause:1.5] [nhấn] câu ba [/emo]",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    body = r.json()
    segs = body["segments"]
    assert len(segs) == 3
    # Both pauses (~1.5s) survived trim_silence!
    assert segs[1]["start"] - segs[0]["end"] >= 1.35
    assert segs[2]["start"] - segs[1]["end"] >= 1.35
    # Open emotion carried across [ngắt=1500]
    assert seen_texts[1].startswith("[emo:tram:0.85]")
    # No tag/pause leakage in subtitles
    assert "[ngắt" not in body["srt"] and "[pause" not in body["srt"] and "[emo:" not in body["srt"]

    # Tag-only chunk before pause must not crash
    r_tag_only = c.post(
        "/v1/audio/speech",
        json={
            "input": "[trầm] [pause:1.0] Nội dung sau khoảng nghỉ.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_tag_only.status_code == 200


def test_list_voices_reports_emotions(prosody_env):
    c, _eng, voices_dir = prosody_env
    sf.write(str(voices_dir / "Alpha__tram.wav"), _speech_like_wav(1.0), SR)
    sf.write(str(voices_dir / "Alpha__nhan.wav"), _speech_like_wav(1.0), SR)

    r = c.get("/v1/voices")
    assert r.status_code == 200
    by_name = {v["name"]: v for v in r.json()["data"]}
    assert by_name["Alpha"]["emotions"] == ["nhan", "tram"]
    assert by_name["Beta"]["emotions"] == []


def test_expressive_takes_reranks_deterministic_seeds(prosody_env, monkeypatch):
    c, eng, _ = prosody_env
    seen_seeds = []

    def _fake_cached(sentence, entry, num_step=16, guidance_scale=1.0, speed=1.0, seed=666, prompt=None, **kw):
        seen_seeds.append(seed)
        # Make seed 101 score highest for "hoi" (rising f0)
        if seed == 101:
            t = np.arange(int(1.2 * SR), dtype=np.float64) / SR
            f0 = np.linspace(130.0, 230.0, len(t))
            w = 0.16 * np.sin(2.0 * np.pi * np.cumsum(f0) / SR)
            return torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
        return torch.from_numpy(_speech_like_wav(1.2, f0=170.0, amp=0.14)).unsqueeze(0)

    monkeypatch.setattr(eng, "_synthesize_sentence_cached", _fake_cached)
    monkeypatch.setattr(qc_asr, "is_available", lambda: True)
    monkeypatch.setattr(qc_asr, "transcribe", lambda wavs, sr: ["câu hỏi kiểm tra"])

    r = c.post(
        "/v1/audio/speech",
        json={
            "input": "[hỏi] Câu hỏi kiểm tra?",
            "voice": "Alpha",
            "preset": "manual",
            "seed": 100,
            "expressive_takes": 3,
            "quality_check": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    assert seen_seeds == [100, 101, 102]
    assert "X-QC-Max-CER" in r.headers


def test_v03_seven_arg_fake_engine_still_compatible(prosody_env, monkeypatch):
    c, _eng, _ = prosody_env

    class LegacyFakeEngine:
        max_streams = 1
        active = 0
        waiting = 0

        def list_voices(self):
            return [{"id": "Alpha", "name": "Alpha", "kind": "preset"}]

        def resolve_voice(self, name):
            return SimpleNamespace(name=name, kind="preset")

        def acquire(self):
            pass

        def release(self):
            pass

        def synthesize_tensor(self, text, entry, speed=None, style="auto", quality_check=None, segments_out=None, qc_out=None):
            wav = _speech_like_wav(0.6)
            if segments_out is not None:
                segments_out.append({"start": 0.0, "end": 0.6, "text": text})
            return torch.from_numpy(wav).unsqueeze(0)

    monkeypatch.setattr(srv, "engine", LegacyFakeEngine())
    r = c.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào.",
            "voice": "Alpha",
            "preset": "youtube",
            "emotion": "nhan",
            "intensity": 0.8,
            "seed": 42,
            "expressive_takes": 2,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200


def test_emo_close_and_nested_emo_across_pauses_no_leak(prosody_env, monkeypatch):
    c, eng, _ = prosody_env
    seen_texts = []
    clause_styles = []
    orig_synth = eng.synthesize_tensor
    orig_parse = prosody.parse_expressive_script

    def _spy_synth(*args, **kwargs):
        txt = kwargs.get("text", args[0] if args else "")
        seen_texts.append(txt)
        return orig_synth(*args, **kwargs)

    def _spy_parse(*args, **kwargs):
        res = orig_parse(*args, **kwargs)
        clause_styles.extend((cl.text, cl.style, round(cl.intensity, 2)) for cl in res)
        return res

    monkeypatch.setattr(eng, "synthesize_tensor", _spy_synth)
    monkeypatch.setattr(prosody, "parse_expressive_script", _spy_parse)

    # 1. Closing [/emo] before another [pause:1.0] must NOT leak into câu bốn
    r1 = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:tram:0.85] Câu một. [pause:1.0] Câu hai. [/emo] Câu ba. [pause:1.0] Câu bốn.",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1.status_code == 200
    assert not seen_texts[-1].lstrip().startswith("[emo:tram")
    assert clause_styles[-1][1] == "ke"

    # 2. Nested [emo:tram:0.9] -> [emo:nhan:0.5] across [pause:1.0] restores tram then ke
    seen_texts.clear()
    clause_styles.clear()
    r2 = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:tram:0.9] A đầu. [emo:nhan:0.5] B giữa. [pause:1.0] C tiếp. [/emo] D về trầm. [/emo] E kết thúc.",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r2.status_code == 200
    assert [(st, inten) for _, st, inten in clause_styles] == [
        ("tram", 0.9),
        ("nhan", 0.5),
        ("nhan", 0.5),
        ("tram", 0.9),
        ("ke", 0.7),
    ]


def test_empty_or_whitespace_emotion_txt_falls_back_without_crash(prosody_env):
    c, eng, voices_dir = prosody_env
    sf.write(str(voices_dir / "Alpha__nhanh.wav"), _speech_like_wav(2.2, f0=195.0, amp=0.22), SR)
    (voices_dir / "Alpha__nhanh.txt").write_text("   \n\t ", encoding="utf-8")

    entry = eng.resolve_voice("Alpha")
    pv = eng._ensure_cached_prompt_style(entry, "nhanh")
    assert pv.style == "nhanh"
    assert pv.prompt_tokens is not None

    r = c.post(
        "/v1/audio/speech",
        json={
            "input": "[nhanh] Bắt đầu ngay thôi!",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200


@pytest.mark.parametrize("emo_txt_content", ["...", "!?."])
def test_punctuation_only_emotion_txt_falls_back_to_base_prompt_text(prosody_env, emo_txt_content):
    c, eng, voices_dir = prosody_env
    sf.write(str(voices_dir / "Alpha__nhanh.wav"), _speech_like_wav(2.5, f0=195.0, amp=0.24), SR)
    (voices_dir / "Alpha__nhanh.txt").write_text(emo_txt_content, encoding="utf-8")

    entry = eng.resolve_voice("Alpha")
    pv = eng._ensure_cached_prompt_style(entry, "nhanh")
    assert pv.style == "nhanh"
    assert pv.prompt_tokens == entry.style_prompts["ke"].prompt_tokens
    assert pv.prompt_tokens_str == entry.style_prompts["ke"].prompt_tokens_str
    assert not torch.equal(pv.prompt_features, entry.style_prompts["ke"].prompt_features)

    r = c.post(
        "/v1/audio/speech",
        json={
            "input": "[nhanh] Bắt đầu ngay thôi!",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200


@pytest.mark.parametrize("base_prompt_text", ["", "   \n"])
@pytest.mark.parametrize("emo_txt_content", ["", "   \n", "..."])
def test_uncached_empty_base_prompt_text_falls_back_to_ke_without_index_error(
    prosody_env, base_prompt_text, emo_txt_content
):
    _c, eng, voices_dir = prosody_env
    sf.write(str(voices_dir / "Alpha__nhanh.wav"), _speech_like_wav(2.2, f0=195.0, amp=0.22), SR)
    (voices_dir / "Alpha__nhanh.txt").write_text(emo_txt_content, encoding="utf-8")

    uncached = srv.VoiceEntry(
        name="Alpha",
        wav_path=voices_dir / "Alpha.wav",
        prompt_text=base_prompt_text,
        kind="custom",
        recommended_speed=1.0,
    )
    pv = eng._ensure_cached_prompt_style(uncached, "nhanh")
    assert "ke" in uncached.style_prompts
    assert pv is uncached.style_prompts["ke"]
    assert uncached.style_prompts["nhanh"] is uncached.style_prompts["ke"]
    assert pv.prompt_tokens is not None


def test_ensure_cached_prompt_empty_base_text_does_not_raise_index_error(prosody_env):
    _c, eng, voices_dir = prosody_env
    for raw_text in ("", "   \n", "..."):
        uncached = srv.VoiceEntry(
            name=f"EmptyBase",
            wav_path=voices_dir / "Alpha.wav",
            prompt_text=raw_text,
            kind="custom",
            recommended_speed=1.0,
        )
        eng._ensure_cached_prompt(uncached)
        assert "ke" in uncached.style_prompts
        assert uncached.prompt_tokens is not None


@pytest.mark.parametrize("payload_text", ["[pause:2.0]", "[ngắt=500]", "[trầm] [pause:1.0] [nhấn]"])
def test_pause_only_input_returns_400(prosody_env, payload_text):
    c, _eng, _ = prosody_env
    r = c.post(
        "/v1/audio/speech",
        json={
            "input": payload_text,
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 400
    assert "no speakable text" in r.json()["detail"].lower()


@pytest.mark.parametrize("payload_text", ["___", "[trầm] ___", "[pause:1.0] ___"])
@pytest.mark.parametrize("endpoint", ["/v1/audio/speech", "/v1/audio/speech/timed"])
def test_underscore_only_input_returns_400(prosody_env, endpoint, payload_text):
    c, _eng, _ = prosody_env
    r = c.post(
        endpoint,
        json={
            "input": payload_text,
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 400
    assert "no speakable text" in r.json()["detail"].lower()


def test_multiline_and_pause_split_role_continuation_and_speaker_switch_reset(prosody_env, monkeypatch):
    c, _eng, _ = prosody_env
    clause_styles = []
    orig_parse = prosody.parse_expressive_script

    def _spy_parse(*args, **kwargs):
        res = orig_parse(*args, **kwargs)
        clause_styles.extend((cl.text, cl.style, round(cl.intensity, 2)) for cl in res)
        return res

    monkeypatch.setattr(prosody, "parse_expressive_script", _spy_parse)

    # 1. Multi-line role continuation keeps open [emo:tram:0.8] across lines; Nam switches voice cleanly
    r_multi = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Dòng một của Lan.\nDòng hai tiếp nối của Lan. [/emo]\nNam: [nhấn] Chào chị.",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Beta"},
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_multi.status_code == 200
    assert clause_styles == [
        ("Dòng một của Lan.", "tram", 0.8),
        ("Dòng hai tiếp nối của Lan.", "tram", 0.8),
        ("Chào chị!", "nhan", 0.7),
    ]
    assert [seg["voice"] for seg in r_multi.json()["segments"]] == ["Alpha", "Alpha", "Beta"]

    # 2. Pause-split role continuation keeps open [emo:tram:0.8] across [pause:1.0]
    clause_styles.clear()
    r_pause = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Dòng một của Lan.\n[pause:1.0]\nDòng hai tiếp nối của Lan. [/emo]",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha"},
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_pause.status_code == 200
    assert clause_styles == [
        ("Dòng một của Lan.", "tram", 0.8),
        ("Dòng hai tiếp nối của Lan.", "tram", 0.8),
    ]
    segs_pause = r_pause.json()["segments"]
    assert len(segs_pause) == 2
    assert segs_pause[1]["start"] - segs_pause[0]["end"] >= 0.9

    # 3. Speaker-switch reset: Lan -> Nam -> Lan resets short emotion tag cleanly
    clause_styles.clear()
    r_switch = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [trầm] Câu một của Lan.\nNam: Câu của Nam.\nLan: Câu sau của Lan.",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Beta"},
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_switch.status_code == 200
    assert clause_styles == [
        ("Câu một của Lan.", "tram", 0.7),
        ("Câu của Nam.", "ke", 0.7),
        ("Câu sau của Lan.", "ke", 0.7),
    ]


def test_tag_only_leading_newline_after_pause_keeps_exact_pause_gap(prosody_env, monkeypatch):
    c, _eng, _ = prosody_env
    clause_styles = []
    orig_parse = prosody.parse_expressive_script

    def _spy_parse(*args, **kwargs):
        res = orig_parse(*args, **kwargs)
        clause_styles.extend((cl.text, cl.style, cl.pause_before_ms) for cl in res)
        return res

    monkeypatch.setattr(prosody, "parse_expressive_script", _spy_parse)

    r = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:tram:0.8] Câu 1.\n[pause:1.0]\nCâu 2.",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    segs = r.json()["segments"]
    assert len(segs) == 2
    gap = segs[1]["start"] - segs[0]["end"]
    assert 0.9 <= gap <= 1.2
    assert clause_styles == [("Câu một.", "tram", 0), ("Câu hai.", "tram", 0)]


def test_same_voice_multi_role_and_direct_voice_tag_isolation(prosody_env, monkeypatch):
    c, _eng, _ = prosody_env
    clause_styles = []
    orig_parse = prosody.parse_expressive_script

    def _spy_parse(*args, **kwargs):
        res = orig_parse(*args, **kwargs)
        clause_styles.extend((cl.text, cl.style, round(cl.intensity, 2)) for cl in res)
        return res

    monkeypatch.setattr(prosody, "parse_expressive_script", _spy_parse)

    cast_same = {"Lan": "Alpha", "Nam": "Alpha"}

    # 1a. Unclosed [emo:tram:0.8] does not leak across same-voice role boundary
    r1a = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Dòng một của Lan.\nNam: Dòng của Nam.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1a.status_code == 200
    assert clause_styles == [
        ("Dòng một của Lan.", "tram", 0.8),
        ("Dòng của Nam.", "ke", 0.7),
    ]
    body_1a = r1a.json()
    assert [s["voice"] for s in body_1a["segments"]] == ["Alpha", "Alpha"]
    assert all("[" not in s["text"] and "]" not in s["text"] for s in body_1a["segments"])
    assert "[emo" not in body_1a["srt"]

    # 1b. Short tag [trầm] does not leak across same-voice role boundary
    clause_styles.clear()
    r1b = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [trầm] Dòng một của Lan.\nNam: Dòng của Nam.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1b.status_code == 200
    assert clause_styles == [
        ("Dòng một của Lan.", "tram", 0.7),
        ("Dòng của Nam.", "ke", 0.7),
    ]

    # 1c. req.emotion="nhan" + Nam: [pause:1.0] + Nam: Câu hai! + Lan: Câu ba.
    clause_styles.clear()
    r1c = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.9] Câu một.\nNam: [pause:1.0]\nNam: Câu hai!\nLan: Câu ba.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "emotion": "nhan",
            "intensity": 0.8,
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1c.status_code == 200
    assert clause_styles == [
        ("Câu một.", "tram", 0.9),
        ("Câu hai!", "nhan", 0.8),
        ("Câu ba!", "nhan", 0.8),
    ]
    segs_1c = r1c.json()["segments"]
    assert 0.9 <= segs_1c[1]["start"] - segs_1c[0]["end"] <= 1.2

    # 1d. Empty role header + blank lines + continuation
    clause_styles.clear()
    r1d = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Câu một.\nNam:\n\nDòng của Nam.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1d.status_code == 200
    assert clause_styles == [
        ("Câu một.", "tram", 0.8),
        ("Dòng của Nam.", "ke", 0.7),
    ]

    # 1e. Empty role header before switching back to Lan
    clause_styles.clear()
    r1e = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Câu một.\nNam:\nLan: Câu hai.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1e.status_code == 200
    assert clause_styles == [
        ("Câu một.", "tram", 0.8),
        ("Câu hai.", "ke", 0.7),
    ]

    # 1f. Same-role multi-line + [pause:1.0] continuation preserves open_stack, [/emo] closes before Nam
    clause_styles.clear()
    r1f = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [emo:tram:0.8] Dòng một.\nDòng hai tiếp nối.\n[pause:1.0]\nDòng ba sau nghỉ. [/emo]\nNam: Câu kết.",
            "voice": "Alpha",
            "cast": cast_same,
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1f.status_code == 200
    assert clause_styles == [
        ("Dòng một.", "tram", 0.8),
        ("Dòng hai tiếp nối.", "tram", 0.8),
        ("Dòng ba sau nghỉ.", "tram", 0.8),
        ("Câu kết.", "ke", 0.7),
    ]
    segs_1f = r1f.json()["segments"]
    assert 0.9 <= segs_1f[2]["start"] - segs_1f[1]["end"] <= 1.2

    # 1g. Direct [voice=Alpha] ... [voice=Alpha] (cast=None) resets open_stack across tags,
    #     even with an empty intermediate [voice=Beta], while [pause:1.0] inside one run preserves it
    clause_styles.clear()
    r1g = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[voice=Alpha] [emo:tram:0.8] Câu một.\n[voice=Beta]\n[voice=Alpha] Câu hai.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1g.status_code == 200
    assert clause_styles == [
        ("Câu một.", "tram", 0.8),
        ("Câu hai.", "ke", 0.7),
    ]

    clause_styles.clear()
    r1g_pause = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[voice=Alpha] [emo:tram:0.8] Câu một.\n[pause:1.0]\nCâu hai.",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r1g_pause.status_code == 200
    assert clause_styles == [
        ("Câu một.", "tram", 0.8),
        ("Câu hai.", "tram", 0.8),
    ]
    segs_1g = r1g_pause.json()["segments"]
    assert 0.9 <= segs_1g[1]["start"] - segs_1g[0]["end"] <= 1.2

    # 1h. Run-plan parity with script_voices.split_voice_runs(_prepare_text(...), ...)
    for sample_script in (
        "Lan: [emo:tram:0.8] Dòng một.\nNam:\n\nDòng của Nam.",
        "Lan: [emo:tram:0.8] Dòng một.\nNam:\nLan: Câu hai.",
        "Lan: [emo:tram:0.8] Câu một.\nNam: [pause:1.0]\nNam: Câu hai!\nLan: Câu ba.",
    ):
        plan = srv._build_role_run_plan(sample_script, "Alpha", cast_same)
        flat_plan = [(v, t.strip()) for _, br in plan for v, t in br]
        ref_runs = [
            (v, t.strip())
            for v, t in script_voices.split_voice_runs(srv._prepare_text(sample_script, cast_same), "Alpha")
        ]
        assert flat_plan == ref_runs


class _OOVTokenizer:
    # Mimics SimpleTokenizer on ViZipvoice tokens.txt: ASCII/Vietnamese + "." in vocab;
    # CJK/Greek letters and fullwidth punctuation ("。", "！", "？", "，", "；", "：") are OOV.
    _ASCII_PUNCT = set(";:, .!?")

    def texts_to_tokens(self, texts):
        return [list((t or "").strip()) for t in texts]

    def tokens_to_token_ids(self, tok_lists):
        out = []
        for toks in tok_lists:
            ids = []
            for ch in toks:
                if (
                    ("a" <= ch.lower() <= "z")
                    or ("0" <= ch <= "9")
                    or ch in self._ASCII_PUNCT
                    or ("\u00c0" <= ch <= "\u024f")
                    or ("\u1e00" <= ch <= "\u1eff")
                ):
                    ids.append((ord(ch) % 80) + 1)
            out.append(ids)
        return out


def test_oov_cjk_punctuation_prompt_falls_back_without_empty_tokens(prosody_env, monkeypatch):
    c, eng, voices_dir = prosody_env
    monkeypatch.setattr(eng.tts, "tokenizer", _OOVTokenizer())

    recorded_prompt_tokens = []
    orig_sample = eng.tts.model.sample

    def _spy_sample(*args, **kwargs):
        pt = kwargs.get("prompt_tokens") if "prompt_tokens" in kwargs else args[1]
        recorded_prompt_tokens.append(pt)
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(eng.tts.model, "sample", _spy_sample)

    # 2a. _ensure_cached_prompt with OOV + fullwidth punctuation
    for raw_text in ("你好。", "αβγ。", "你好！"):
        uncached = srv.VoiceEntry(
            name="OOVBase",
            wav_path=voices_dir / "Alpha.wav",
            prompt_text=raw_text,
            kind="custom",
            recommended_speed=1.0,
        )
        eng._ensure_cached_prompt(uncached)
        assert uncached.prompt_tokens_str == ["."]
        assert len(uncached.prompt_tokens) == 1 and len(uncached.prompt_tokens[0]) == 1
        assert uncached.style_prompts["ke"].prompt_tokens == uncached.prompt_tokens
        assert uncached.style_prompts["ke"].prompt_tokens_str == ["."]

    # 2b. _ensure_cached_prompt_style with OOV emo_txt + valid base prompt_text preserves custom_emo_wav
    sf.write(str(voices_dir / "Alpha__nhanh.wav"), _speech_like_wav(2.4, f0=195.0, amp=0.22), SR)
    (voices_dir / "Alpha__nhanh.txt").write_text("你好。", encoding="utf-8")

    entry = eng.resolve_voice("Alpha")
    pv = eng._ensure_cached_prompt_style(entry, "nhanh")
    assert pv.style == "nhanh"
    assert pv.prompt_tokens == entry.style_prompts["ke"].prompt_tokens
    assert pv.prompt_tokens_str == entry.style_prompts["ke"].prompt_tokens_str
    assert len(pv.prompt_tokens[0]) > 1
    assert not torch.equal(pv.prompt_features, entry.style_prompts["ke"].prompt_features)

    r = c.post(
        "/v1/audio/speech",
        json={
            "input": "[nhanh] Xin chào mọi người!",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r.status_code == 200
    assert recorded_prompt_tokens
    assert all(len(pt) > 0 for batch in recorded_prompt_tokens for pt in batch)

    # 2c. _ensure_cached_prompt_style with OOV emo_txt + OOV/empty base prompt_text falls back to ke (".")
    (voices_dir / "Alpha__nhanh.txt").write_text("αβγ。", encoding="utf-8")
    for base_raw in ("", "...", "你好。"):
        uncached = srv.VoiceEntry(
            name="Alpha",
            wav_path=voices_dir / "Alpha.wav",
            prompt_text=base_raw,
            kind="custom",
            recommended_speed=1.0,
        )
        pv_bad = eng._ensure_cached_prompt_style(uncached, "nhanh")
        assert pv_bad is uncached.style_prompts["ke"]
        assert pv_bad.prompt_tokens_str == ["."]
        assert len(pv_bad.prompt_tokens[0]) == 1


def test_negative_pause_eq_rejected_and_leading_decimal_accepted(prosody_env):
    c, _, _ = prosody_env
    for bad in ("a [ngắt=-100] b", "a [ngat=-100] b", "a [pause=-100] b"):
        r1 = c.post("/v1/audio/speech", json={"input": bad, "voice": "Alpha", "response_format": "wav", "sample_rate": 24000})
        assert r1.status_code == 400, f"speech {bad!r} -> {r1.status_code}"
        r2 = c.post("/v1/jobs", json={"input": bad, "voice": "Alpha"})
        assert r2.status_code == 400, f"jobs {bad!r} -> {r2.status_code}"

    for ok in ("a [pause:.5] b", "a [pause:,5] b", "a [ngắt=.5] b"):
        r_ok = c.post("/v1/audio/speech", json={"input": ok, "voice": "Alpha", "response_format": "wav", "sample_rate": 24000})
        assert r_ok.status_code == 200, f"speech {ok!r} -> {r_ok.status_code}: {r_ok.text}"


def test_speech_timed_and_jobs_reject_bool_numeric_fields_and_allow_valid_numbers(prosody_env):
    c, _, _ = prosody_env
    for ep in ("/v1/audio/speech", "/v1/audio/speech/timed", "/v1/jobs"):
        for bad_field in (
            {"intensity": True},
            {"intensity": False},
            {"speed": True},
            {"speed": False},
            {"seed": True},
            {"seed": False},
            {"expressive_takes": True},
            {"expressive_takes": False},
        ):
            r = c.post(ep, json={"input": "Xin chào mọi người.", "voice": "Alpha", **bad_field})
            assert r.status_code == 422, f"{ep} {bad_field!r} -> {r.status_code}"

    r_ok_speech = c.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào mọi người.",
            "voice": "Alpha",
            "intensity": 0,
            "speed": 1,
            "seed": 0,
            "expressive_takes": 1,
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_ok_speech.status_code == 200
    r_ok_job = c.post(
        "/v1/jobs",
        json={"input": "Xin chào mọi người.", "voice": "Alpha", "intensity": 0.7, "seed": 1, "expressive_takes": 1},
    )
    assert r_ok_job.status_code == 202


def test_qc_asr_transcribe_exception_degrades_gracefully_without_500(prosody_env, monkeypatch):
    c, _, _ = prosody_env
    monkeypatch.setattr(qc_asr, "is_available", lambda: True)

    def exploded(*a, **kw):
        raise RuntimeError("ASR exploded")

    monkeypatch.setattr(qc_asr, "transcribe", exploded)

    for takes in (1, 2):
        r = c.post(
            "/v1/audio/speech",
            json={
                "input": "[nhan] Xin chào mọi người.",
                "voice": "Alpha",
                "expressive_takes": takes,
                "quality_check": True,
                "response_format": "wav",
                "sample_rate": 24000,
                "cache": False,
            },
        )
        assert r.status_code == 200, f"takes={takes} failed: {r.status_code} {r.text}"
        assert r.content[:4] == b"RIFF"


def test_nfd_pause_and_giong_tags_across_speech_timed_and_jobs(prosody_env):
    import unicodedata

    c, _eng, _ = prosody_env

    for tag in ("[ngắt=1500]", "[pause:1.5giây]"):
        nfd_input = unicodedata.normalize("NFD", f"Câu một. {tag} Câu hai.")
        r = c.post(
            "/v1/audio/speech/timed",
            json={
                "input": nfd_input,
                "voice": "Alpha",
                "preset": "manual",
                "trim_silence": True,
                "response_format": "wav",
                "sample_rate": 24000,
            },
        )
        assert r.status_code == 200, f"{tag} failed: {r.text}"
        segs = r.json()["segments"]
        assert len(segs) == 2
        assert segs[1]["start"] - segs[0]["end"] >= 1.35

    for bad_tag in ("[ngắt=-100]", "[pause:20giây]"):
        bad_nfd = unicodedata.normalize("NFD", f"Một {bad_tag} hai")
        r_speech = c.post(
            "/v1/audio/speech",
            json={"input": bad_nfd, "voice": "Alpha", "response_format": "wav", "sample_rate": 24000},
        )
        assert r_speech.status_code == 400, f"speech {bad_tag} -> {r_speech.status_code}"
        r_jobs = c.post("/v1/jobs", json={"input": bad_nfd, "voice": "Alpha"})
        assert r_jobs.status_code == 400, f"jobs {bad_tag} -> {r_jobs.status_code}"

    nfd_giong = unicodedata.normalize("NFD", "[giọng=Beta] Xin chào mọi người.")
    r_voice = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": nfd_giong,
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_voice.status_code == 200
    assert r_voice.json()["segments"][0]["voice"] == "Beta"


def test_nfd_vietnamese_roles_round_trip_speech_timed_and_jobs(prosody_env):
    import time as _time
    import unicodedata

    c, _eng, _ = prosody_env
    nfd_script = unicodedata.normalize("NFD", "Hùng: [trầm] Xin chào.\nThảo: [nhấn] Chào anh!")

    r_roles = c.post("/v1/script/roles", json={"input": nfd_script})
    assert r_roles.status_code == 200
    assert r_roles.json()["roles"] == ["Hùng", "Thảo"]

    nfd_cast = {
        unicodedata.normalize("NFD", "Hùng"): "Alpha",
        unicodedata.normalize("NFD", "Thảo"): "Beta",
    }

    r_timed = c.post(
        "/v1/audio/speech/timed",
        json={
            "input": nfd_script,
            "voice": "Alpha",
            "cast": nfd_cast,
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
    )
    assert r_timed.status_code == 200, r_timed.text
    assert [s["voice"] for s in r_timed.json()["segments"]] == ["Alpha", "Beta"]

    r_job = c.post(
        "/v1/jobs",
        json={"input": nfd_script, "voice": "Alpha", "cast": nfd_cast, "preset": "manual"},
    )
    assert r_job.status_code == 202, r_job.text
    jid = r_job.json()["id"]
    end = _time.time() + 10
    while _time.time() < end:
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "canceled"):
            break
        _time.sleep(0.05)
    assert j["status"] == "done"
    assert [(s["voice"], s["emotion"]) for s in j["segments"]] == [("Alpha", "tram"), ("Beta", "nhan")]


def test_seed_upper_bound_rejected_and_32bit_wrap_with_takes_and_qc(prosody_env, monkeypatch):
    import time as _time

    c, eng, _ = prosody_env

    # Reject seed >= 2**32 cleanly with 422
    for ep in ("/v1/audio/speech", "/v1/audio/speech/timed", "/v1/jobs"):
        r = c.post(ep, json={"input": "Xin chào.", "voice": "Alpha", "seed": 2**32})
        assert r.status_code == 422, f"{ep} -> {r.status_code}"

    # Create a job to verify SegmentRerenderRequest.seed upper bound as well
    r_job = c.post("/v1/jobs", json={"input": "Đoạn một.", "voice": "Alpha"})
    assert r_job.status_code == 202
    jid = r_job.json()["id"]
    end = _time.time() + 10
    while _time.time() < end:
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "canceled"):
            break
        _time.sleep(0.05)
    assert j["status"] == "done"
    assert c.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"seed": 2**32}).status_code == 422

    # seed = 2**32 - 1 with expressive_takes=4 and quality_check=True retries wraps modulo 2**32 cleanly
    seen_seeds = []
    from lhotse.utils import fix_random_seed

    def _fake_cached(sentence, entry, num_step=16, guidance_scale=1.0, speed=1.0, seed=666, prompt=None, **kw):
        fix_random_seed(seed)
        seen_seeds.append(seed)
        return torch.from_numpy(_speech_like_wav(1.0, f0=175.0, amp=0.14)).unsqueeze(0)

    monkeypatch.setattr(eng, "_synthesize_sentence_cached", _fake_cached)
    monkeypatch.setattr(qc_asr, "is_available", lambda: True)
    monkeypatch.setattr(qc_asr, "transcribe", lambda wavs, sr: ["sai hoàn toàn"])

    r_ok = c.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào mọi người.",
            "voice": "Alpha",
            "seed": 2**32 - 1,
            "expressive_takes": 4,
            "quality_check": True,
            "response_format": "wav",
            "sample_rate": 24000,
            "cache": False,
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    assert seen_seeds == [4294967295, 0, 1, 2, 3, 4]


def test_oversized_ngat_pause_tag_returns_400_not_500(prosody_env):
    c, _, _ = prosody_env
    bad = f"a [ngắt={'9' * 310}] b"
    r1 = c.post("/v1/audio/speech", json={"input": bad, "voice": "Alpha", "response_format": "wav", "sample_rate": 24000})
    assert r1.status_code == 400
    r2 = c.post("/v1/jobs", json={"input": bad, "voice": "Alpha"})
    assert r2.status_code == 400
