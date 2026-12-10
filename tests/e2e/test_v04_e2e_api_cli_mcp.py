"""Opaque-box Tiers 1–4 E2E suite for tqd-voicestudio v0.4 (REST API, CLI, MCP).

Runs against an isolated live fake_server.py subprocess on an ephemeral port >= 8014
(never port 8001, never port 8013, never modifying D:\\TTS\\ViZipvoice).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import httpx2
import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

try:
    import pyloudnorm as pyln
except ImportError:  # pragma: no cover
    pyln = None

ROOT = Path(__file__).resolve().parents[2]
FAKE_SERVER_PATH = Path(__file__).resolve().parent / "fake_server.py"
MCP_SERVER_PATH = ROOT / "mcp_server.py"
API_KEY = "test-key"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

RAW_TAG_TOKENS = (
    "[pause",
    "[ngắt",
    "[ngat",
    "[emo",
    "[/emo",
    "[trầm",
    "[tram",
    "[ấm",
    "[nhấn",
    "[nhan",
    "[cao trào",
    "[hỏi",
    "[hoi",
    "[nhanh",
    "[hào hứng",
    "[sôi nổi",
    "[nhẹ",
    "[nhe",
    "[thì thầm",
    "[buồn",
    "[kể",
    "[ke",
    "[voice=",
)


# ---------------------------------------------------------------------------
# Opaque-box audio, subtitle, CLI & MCP helpers
# ---------------------------------------------------------------------------
def _pick_free_port(min_port: int = 8014) -> int:
    for _ in range(40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port >= min_port and port not in (8001, 8013):
            return port
    # Fallback explicit scan from min_port upward
    for candidate in range(min_port, 9000):
        if candidate in (8001, 8013):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    raise RuntimeError("Could not allocate free ephemeral port >= 8014")


def make_wav_bytes(
    seconds: float = 1.5,
    freq: float = 220.0,
    sr: int = 24000,
    amp: float = 0.2,
) -> bytes:
    n = max(int(round(seconds * sr)), 1)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_multi_segment_wav_bytes(sr: int = 24000) -> bytes:
    """18s multi-segment WAV with silence gaps and distinct F0/RMS regions for Auto-Miner."""
    segments = [
        (3.2, 130.0, 0.08),   # calm / low F0 / quiet
        (0.9, 0.0, 0.0),      # silence
        (3.2, 310.0, 0.42),   # emphasis / high RMS
        (0.9, 0.0, 0.0),      # silence
        (3.2, 390.0, 0.30),   # fast / bright
        (0.9, 0.0, 0.0),      # silence
        (3.2, 175.0, 0.045),  # soft / whisper
        (2.5, 220.0, 0.18),   # neutral ke
    ]
    chunks: List[np.ndarray] = []
    for sec, freq, amp in segments:
        n = int(round(sec * sr))
        if amp == 0.0:
            chunks.append(np.zeros(n, dtype=np.float32))
        else:
            t = np.arange(n, dtype=np.float32) / sr
            chunks.append((amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32))
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(chunks), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def assert_valid_wav(
    raw_bytes: bytes,
    expected_sr: Optional[int] = None,
    min_dur_s: float = 0.1,
) -> Tuple[np.ndarray, int]:
    assert len(raw_bytes) > 44, "WAV output too small"
    assert raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE", "Invalid RIFF/WAVE header"
    samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    assert samples.ndim == 1, f"Expected mono WAV, got shape {samples.shape}"
    assert np.all(np.isfinite(samples)), "WAV contains NaN or Inf"
    if expected_sr is not None:
        assert sr == expected_sr, f"Expected sample_rate={expected_sr}, got {sr}"
    dur_s = len(samples) / float(sr)
    assert dur_s >= min_dur_s, f"WAV duration {dur_s:.3f}s < {min_dur_s}s"
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    assert peak <= 0.892, f"WAV peak {peak:.4f} exceeds -1.0 dBFS ceiling"
    rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
    assert rms > 1e-4, f"WAV appears silent (rms={rms:.6f})"
    return samples, sr


def wav_duration_s(raw_bytes: bytes) -> float:
    samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    return len(samples) / float(sr)


def wav_rms_db(
    raw_bytes: bytes,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> float:
    samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    lo = int(round((start_s or 0.0) * sr))
    hi = int(round(end_s * sr)) if end_s is not None else len(samples)
    seg = samples[max(0, lo) : min(len(samples), hi)]
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-9))


def wav_lufs(raw_bytes: bytes) -> float:
    samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if pyln is not None and len(samples) >= int(0.4 * sr):
        meter = pyln.Meter(sr)
        return float(meter.integrated_loudness(samples))
    return wav_rms_db(raw_bytes)


def _ts_to_seconds(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    raise AssertionError(f"Unrecognized timestamp {ts!r}")


def _assert_no_raw_tags(text: str) -> None:
    low = unicodedata.normalize("NFC", text).lower()
    for tok in RAW_TAG_TOKENS:
        assert tok not in low, f"Raw tag token {tok!r} leaked into subtitle/segment: {text!r}"


def parse_srt_blocks(srt: str) -> List[dict]:
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", srt.strip()) if b.strip()]
    assert blocks, "SRT is empty"
    parsed: List[dict] = []
    prev_start = -1.0
    for expected_idx, block in enumerate(blocks, start=1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        assert len(lines) >= 3, f"Malformed SRT block: {block!r}"
        assert int(lines[0]) == expected_idx, f"Expected SRT index {expected_idx}, got {lines[0]!r}"
        m = re.match(r"^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})$", lines[1])
        assert m, f"Malformed SRT timing line: {lines[1]!r}"
        start_s = _ts_to_seconds(m.group(1))
        end_s = _ts_to_seconds(m.group(2))
        assert 0.0 <= start_s <= end_s, f"Non-monotonic SRT block times: {start_s} -> {end_s}"
        assert start_s >= prev_start - 1e-3, f"SRT timestamps went backwards: {prev_start} -> {start_s}"
        prev_start = start_s
        caption = " ".join(lines[2:])
        _assert_no_raw_tags(caption)
        parsed.append({"idx": expected_idx, "start": start_s, "end": end_s, "text": caption})
    return parsed


def parse_vtt_blocks(vtt: str) -> List[dict]:
    assert vtt.lstrip().startswith("WEBVTT"), "Missing WEBVTT header"
    body = re.sub(r"^\ufeff?WEBVTT[^\n]*\n+", "", vtt.strip())
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", body) if b.strip()]
    assert blocks, "VTT has no cue blocks"
    parsed: List[dict] = []
    prev_start = -1.0
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        ts_idx = 0 if "-->" in lines[0] else 1
        m = re.match(
            r"^((?:\d{2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{2}:)?\d{2}:\d{2}[.,]\d{3})",
            lines[ts_idx],
        )
        assert m, f"Malformed VTT timing line: {lines[ts_idx]!r}"
        start_s = _ts_to_seconds(m.group(1))
        end_s = _ts_to_seconds(m.group(2))
        assert 0.0 <= start_s <= end_s
        assert start_s >= prev_start - 1e-3
        prev_start = start_s
        caption = " ".join(lines[ts_idx + 1 :])
        _assert_no_raw_tags(caption)
        parsed.append({"start": start_s, "end": end_s, "text": caption})
    return parsed


def submit_and_wait_job(
    client: httpx.Client,
    payload: dict,
    timeout_s: float = 30.0,
) -> dict:
    r = client.post("/v1/jobs", json=payload, headers=HEADERS)
    assert r.status_code == 202, f"Expected 202 from /v1/jobs, got {r.status_code}: {r.text}"
    jid = r.json()["id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = client.get(f"/v1/jobs/{jid}", headers=HEADERS)
        assert st.status_code == 200
        data = st.json()
        if data["status"] in ("done", "failed", "canceled"):
            return data
        time.sleep(0.12)
    raise AssertionError(f"Job {jid} did not complete within {timeout_s}s")


@contextlib.contextmanager
def temporary_emotion(
    client: httpx.Client,
    voice: str,
    emotion: str,
    wav_bytes: Optional[bytes] = None,
    transcript: str = "Mẫu cảm xúc thử nghiệm.",
):
    data = {"emotion": emotion, "transcript": transcript}
    files = {"audio": (f"{voice}__{emotion}.wav", wav_bytes or make_wav_bytes(1.6, 150.0), "audio/wav")}
    resp = client.post(f"/v1/voices/{voice}/emotions", data=data, files=files, headers=HEADERS)
    assert resp.status_code in (200, 201), f"Upload emotion failed: {resp.status_code} {resp.text}"
    try:
        yield resp.json()
    finally:
        client.delete(f"/v1/voices/{voice}/emotions/{emotion}", headers=HEADERS)


def enroll_temp_voice(
    client: httpx.Client,
    prefix: str = "vi-e2e",
    wav_bytes: Optional[bytes] = None,
    ref_text: str = "Xin chào, đây là mẫu giọng kiểm thử.",
) -> str:
    name = f"{prefix}-{uuid.uuid4().hex[:8]}"
    r = client.post(
        "/v1/voices",
        data={
            "name": name,
            "consent": "true",
            "ref_text": ref_text,
            "gender": "female",
            "region": "Bắc",
        },
        files={"file": (f"{name}.wav", wav_bytes or make_wav_bytes(1.4, 240.0), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 201, f"Enroll failed: {r.status_code} {r.text}"
    return name


def run_cli(
    srv_info: dict,
    args: List[str],
    stdin_text: Optional[str] = None,
    env_overrides: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTHONUTF8": "1",
            "HF_HOME": "D:/TTS/.hf-cache",
            "TQD_VOICESTUDIO_HOME": str(srv_info["cli_home"]),
        }
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "tqd_voicestudio", *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        timeout=60,
    )


async def _run_mcp_stdio(
    srv_info: dict,
    fn,
    env_overrides: Optional[Dict[str, str]] = None,
):
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTHONUTF8": "1",
            "HF_HOME": "D:/TTS/.hf-cache",
            "TQD_VOICESTUDIO_HOME": str(srv_info["cli_home"]),
            "VIZIPVOICE_API_URL": srv_info["base_url"],
            "VIZIPVOICE_API_KEY": srv_info["api_key"],
            "VIZIPVOICE_OUTPUT_DIR": str(srv_info["mcp_out_dir"]),
        }
    )
    if env_overrides:
        env.update(env_overrides)
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        env=env,
    )
    async with Client(params) as client:
        return await fn(client)


async def _run_mcp_http(srv_info: dict, fn, api_key: str = API_KEY):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx2.AsyncClient(headers=headers, timeout=60) as http:
        async with Client(
            streamable_http_client(f"{srv_info['base_url']}/mcp", http_client=http)
        ) as client:
            return await fn(client)


# ---------------------------------------------------------------------------
# Session-scoped live server fixture (port >= 8014, isolated tmp_path)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def live_v04_server(tmp_path_factory):
    base_dir = tmp_path_factory.mktemp("tqd_v04_e2e")
    server_home = base_dir / "server_home"
    cli_home = base_dir / "cli_home"
    mcp_out_dir = base_dir / "mcp_out"
    cli_home.mkdir(parents=True, exist_ok=True)
    mcp_out_dir.mkdir(parents=True, exist_ok=True)

    port = _pick_free_port(8014)
    (cli_home / "config.toml").write_text(
        f'host = "127.0.0.1"\nport = {port}\napi_key = "{API_KEY}"\ndefault_voice = "Alpha"\n',
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update(
        {
            "PORT": str(port),
            "TQD_E2E_HOME": str(server_home),
            "TQD_E2E_ENABLE_MCP": "1",
            "VIZIPVOICE_API_KEY": API_KEY,
            "PYTHONPATH": str(ROOT),
            "PYTHONUTF8": "1",
            "HF_HOME": "D:/TTS/.hf-cache",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, str(FAKE_SERVER_PATH)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30.0
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(
                f"fake_server.py exited prematurely ({proc.returncode}):\n{err.decode('utf-8', 'ignore')}"
            )
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                healthy = True
                break
        except Exception:
            pass
        time.sleep(0.15)
    if not healthy:
        proc.terminate()
        raise RuntimeError(f"Timed out waiting for fake_server.py on {base_url}")

    yield {
        "base_url": base_url,
        "port": port,
        "server_home": server_home,
        "voices_dir": server_home / "voices",
        "cli_home": cli_home,
        "mcp_out_dir": mcp_out_dir,
        "api_key": API_KEY,
    }

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


@pytest.fixture()
def api(live_v04_server) -> httpx.Client:
    with httpx.Client(base_url=live_v04_server["base_url"], timeout=60.0) as client:
        yield client


# ===========================================================================
# TIER 1 — FEATURE COVERAGE (Happy Paths across F1–F8, F10, F11)
# ===========================================================================

# ---- F1: prosody.py & 5 Genre Presets -------------------------------------
def test_T1_F1_01_story_preset_default_narrative(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Ngày xưa có một ngôi làng nhỏ ven sông... Chuyện gì đã xảy ra? Hãy cùng lắng nghe nhé!",
            "voice": "Alpha",
            "preset": "story",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    raw = base64.b64decode(body["audio_base64"])
    assert_valid_wav(raw, expected_sr=24000)
    assert body["duration_s"] > 0
    parse_srt_blocks(body["srt"])
    parse_vtt_blocks(body["vtt"])


def test_T1_F1_02_youtube_preset_crisp_hook_vs_story(api: httpx.Client):
    text = "Chào mừng bạn đến với bản tin phân tích thị trường hôm nay. Đây là ba điểm nhấn quan trọng."
    r_yt = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "youtube", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_st = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "story", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_yt.status_code == 200 and r_st.status_code == 200
    assert_valid_wav(r_yt.content, expected_sr=24000)
    assert wav_duration_s(r_yt.content) <= wav_duration_s(r_st.content) + 0.05
    assert r_yt.content != r_st.content


def test_T1_F1_03_podcast_preset_conversational_pace(api: httpx.Client):
    text = "Đêm khuya rồi, chúng ta hãy ngồi xuống cùng chia sẻ vài câu chuyện nhẹ nhàng về cuộc sống."
    r_pod = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "podcast", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_news = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "news", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_pod.status_code == 200 and r_news.status_code == 200
    assert_valid_wav(r_pod.content, expected_sr=24000)
    assert r_pod.content != r_news.content


def test_T1_F1_04_news_preset_brisk_vs_podcast(api: httpx.Client):
    text = "Theo số liệu mới công bố sáng nay, chỉ số sản xuất công nghiệp tiếp tục tăng trưởng ổn định."
    r_news = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "news", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_pod = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "podcast", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_news.status_code == 200 and r_pod.status_code == 200
    assert_valid_wav(r_news.content, expected_sr=24000)
    assert wav_duration_s(r_news.content) < wav_duration_s(r_pod.content)


def test_T1_F1_05_manual_preset_disables_auto_heuristics(api: httpx.Client):
    text = "Trong đông y học cổ truyền, đó chính là quy luật cốt lõi! Bạn có thấy đúng không?"
    r_manual = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000, "cache": False},
        headers=HEADERS,
    )
    r_ke = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "manual", "emotion": "ke", "response_format": "wav", "sample_rate": 24000, "cache": False},
        headers=HEADERS,
    )
    assert r_manual.status_code == 200 and r_ke.status_code == 200
    assert_valid_wav(r_manual.content, expected_sr=24000)
    assert abs(wav_duration_s(r_manual.content) - wav_duration_s(r_ke.content)) <= 0.05


def test_T1_F1_06_backward_compatible_omitted_preset_and_emotion(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "Kiểm tra tương thích ngược với phiên bản trước.", "voice": "Alpha", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    assert r.headers.get("x-tqd-history-id")
    assert_valid_wav(r.content, expected_sr=24000)


# ---- F2: 6 Core Emotions & Unified Tag Syntax -----------------------------
def test_T1_F2_01_all_six_core_emotions_via_emotion_param(api: httpx.Client):
    text = "Đây là một đoạn văn bản tiếng Việt đủ dài để so sánh rõ sự khác biệt nhịp điệu."
    results: Dict[str, bytes] = {}
    for emo in ("ke", "tram", "nhan", "hoi", "nhanh", "nhe"):
        r = api.post(
            "/v1/audio/speech",
            json={
                "input": text,
                "voice": "Alpha",
                "preset": "manual",
                "emotion": emo,
                "normalize": False,
                "response_format": "wav",
                "sample_rate": 24000,
                "cache": False,
            },
            headers=HEADERS,
        )
        assert r.status_code == 200, f"emotion={emo} failed: {r.text}"
        assert_valid_wav(r.content, expected_sr=24000)
        results[emo] = r.content
    assert wav_duration_s(results["nhanh"]) < wav_duration_s(results["ke"]) < wav_duration_s(results["nhe"])
    assert wav_rms_db(results["nhan"]) > wav_rms_db(results["nhe"])


def test_T1_F2_02_vietnamese_short_tags_and_aliases(api: httpx.Client):
    text = (
        "[trầm] Câu một rất trầm lắng. [nhấn] Câu hai thật rõ ràng! [hỏi] Câu ba đang hỏi sao? "
        "[nhanh] Câu bốn đọc thật nhanh. [nhẹ] Câu năm thật dịu dàng. [kể] Câu sáu kể lại chuyện. "
        "[ấm] Câu bảy thật ấm áp. [cao trào] Câu tám rất cao trào! [thì thầm] Câu chín đang thì thầm. "
        "[buồn] Câu mười man mác buồn. [hào hứng] Câu mười một hào hứng."
    )
    r = api.post(
        "/v1/audio/speech/timed",
        json={"input": text, "voice": "Alpha", "preset": "manual", "normalize": False, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    raw = base64.b64decode(body["audio_base64"])
    assert_valid_wav(raw, expected_sr=24000)
    parse_srt_blocks(body["srt"])
    parse_vtt_blocks(body["vtt"])
    segs = body["segments"]
    assert len(segs) >= 5
    for seg in segs:
        _assert_no_raw_tags(seg["text"])

    seg_tram = next(s for s in segs if "Câu một" in s["text"])
    seg_nhan = next(s for s in segs if "Câu hai" in s["text"])
    seg_nhanh = next(s for s in segs if "Câu bốn" in s["text"])
    seg_nhe = next(s for s in segs if "Câu năm" in s["text"])
    assert (seg_nhanh["end"] - seg_nhanh["start"]) < (seg_tram["end"] - seg_tram["start"])
    assert (seg_nhanh["end"] - seg_nhanh["start"]) < (seg_nhe["end"] - seg_nhe["start"])
    assert wav_rms_db(raw, seg_nhan["start"], seg_nhan["end"]) > wav_rms_db(raw, seg_nhe["start"], seg_nhe["end"]) + 1.5


def test_T1_F2_03_standard_emo_tag_with_intensity(api: httpx.Client):
    text = "[emo:tram] Đoạn một trầm lắng. [emo:nhan:0.95] Đoạn hai nhấn mạnh! [emo:nhe:0.4] Đoạn ba nhẹ nhàng."
    r = api.post(
        "/v1/audio/speech/timed",
        json={"input": text, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    parse_srt_blocks(body["srt"])
    parse_vtt_blocks(body["vtt"])

    # Intensity 0.95 yields greater deviation from neutral ke than intensity 0.3
    base_txt = "Đây là câu kiểm tra mức độ cường độ cảm xúc khi đọc."
    r_hi = api.post(
        "/v1/audio/speech",
        json={"input": f"[emo:nhan:0.95] {base_txt}", "voice": "Alpha", "preset": "manual", "normalize": False, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_lo = api.post(
        "/v1/audio/speech",
        json={"input": f"[emo:nhan:0.3] {base_txt}", "voice": "Alpha", "preset": "manual", "normalize": False, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_hi.status_code == 200 and r_lo.status_code == 200
    assert wav_rms_db(r_hi.content) > wav_rms_db(r_lo.content)


def test_T1_F2_04_closing_emo_tag_resets_style(api: httpx.Client):
    r_closed = api.post(
        "/v1/audio/speech",
        json={
            "input": "[emo:nhanh:1.0] Đoạn nhanh rất dài này cần đọc nhanh. [/emo] Đoạn trở về bình thường rất dài này cần đọc vừa phải thôi.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    r_all_fast = api.post(
        "/v1/audio/speech",
        json={
            "input": "[emo:nhanh:1.0] Đoạn nhanh rất dài này cần đọc nhanh. Đoạn trở về bình thường rất dài này cần đọc vừa phải thôi.",
            "voice": "Alpha",
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r_closed.status_code == 200 and r_all_fast.status_code == 200
    assert wav_duration_s(r_closed.content) > wav_duration_s(r_all_fast.content)


def test_T1_F2_05_multi_role_with_inline_emotion_tags(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Lan: [trầm] Chào anh buổi tối.\nNam: [nhanh] Chào Lan nhé, hôm nay vui quá!",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Beta"},
            "preset": "manual",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    voices = [seg["voice"] for seg in body["segments"]]
    assert voices == ["Alpha", "Beta"]
    assert "Lan:" not in body["srt"] and "Nam:" not in body["srt"]
    parse_srt_blocks(body["srt"])


def test_T1_F2_06_unicode_nfd_and_case_insensitive_tags(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[Trâ\u0300m] Xin chào cả nhà hôm nay nhé. [NHẤN] Mọi người khỏe không nào!",
            "voice": "Alpha",
            "preset": "manual",
            "normalize": False,
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    r_ke = api.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào cả nhà hôm nay nhé. Mọi người khỏe không nào!",
            "voice": "Alpha",
            "preset": "manual",
            "emotion": "ke",
            "normalize": False,
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200 and r_ke.status_code == 200
    body = r.json()
    raw = base64.b64decode(body["audio_base64"])
    assert_valid_wav(raw, expected_sr=24000)
    assert len(body["segments"]) >= 2
    parse_srt_blocks(body["srt"])
    assert raw != r_ke.content
    assert body["duration_s"] > wav_duration_s(r_ke.content)
    seg0_rms = wav_rms_db(raw, body["segments"][0]["start"], body["segments"][0]["end"])
    seg1_rms = wav_rms_db(raw, body["segments"][1]["start"], body["segments"][1]["end"])
    assert seg1_rms > seg0_rms + 0.5


def test_T1_F2_07_backward_compat_style_and_emotion_override_precedence(api: httpx.Client):
    text = "Đây là một câu văn bản đủ dài để kiểm tra độ ưu tiên giữa style và emotion."
    r_ke = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "manual", "style": "ke", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_style_tram = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "manual", "style": "tram", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_emo_override = api.post(
        "/v1/audio/speech",
        json={"input": text, "voice": "Alpha", "preset": "manual", "style": "tram", "emotion": "nhanh", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_ke.status_code == 200 and r_style_tram.status_code == 200 and r_emo_override.status_code == 200
    assert_valid_wav(r_style_tram.content, expected_sr=24000)
    assert_valid_wav(r_emo_override.content, expected_sr=24000)
    assert wav_duration_s(r_style_tram.content) > wav_duration_s(r_ke.content)
    assert wav_duration_s(r_emo_override.content) < wav_duration_s(r_style_tram.content)


# ---- F3: Unified Pause Protection -----------------------------------------
def test_T1_F3_01_primary_pause_seconds_protected_from_trim_silence(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech/timed",
        json={"input": "Câu một mở đầu. Câu hai kết thúc.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_pause = api.post(
        "/v1/audio/speech/timed",
        json={"input": "Câu một mở đầu. [pause:2.0] Câu hai kết thúc.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_base.status_code == 200 and r_pause.status_code == 200
    b_pause = r_pause.json()
    assert len(b_pause["segments"]) >= 2
    gap = b_pause["segments"][1]["start"] - b_pause["segments"][0]["end"]
    assert 1.85 <= gap <= 2.15, f"Expected ~2.0s pause gap, got {gap:.3f}s"
    dur_delta = b_pause["duration_s"] - r_base.json()["duration_s"]
    assert 1.75 <= dur_delta <= 2.25


def test_T1_F3_02_legacy_ngat_ms_protected_from_trim_silence(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "Câu thứ nhất. Câu thứ hai.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_ngat = api.post(
        "/v1/audio/speech",
        json={"input": "Câu thứ nhất. [ngắt=1500] Câu thứ hai.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_base.status_code == 200 and r_ngat.status_code == 200
    delta = wav_duration_s(r_ngat.content) - wav_duration_s(r_base.content)
    assert 1.25 <= delta <= 1.75, f"Expected ~1.5s protected silence from [ngắt=1500], got {delta:.3f}s"


def test_T1_F3_03_pause_eq_ms_protected_and_stripped_from_srt(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={"input": "Câu một [pause=1200] Câu hai", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["segments"]) >= 2
    gap = body["segments"][1]["start"] - body["segments"][0]["end"]
    assert 1.05 <= gap <= 1.35
    parse_srt_blocks(body["srt"])
    parse_vtt_blocks(body["vtt"])


def test_T1_F3_04_pause_inside_emotion_span_preserves_emotion(api: httpx.Client):
    r_inside = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:nhanh:0.9] Câu một thật nhanh [pause:1.0] Câu hai vẫn tiếp tục đọc nhanh nhé [/emo]",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    r_plain = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Câu một thật nhanh [pause:1.0] Câu hai vẫn tiếp tục đọc nhanh nhé",
            "voice": "Alpha",
            "preset": "manual",
            "trim_silence": True,
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r_inside.status_code == 200 and r_plain.status_code == 200
    b_in = r_inside.json()
    assert b_in["duration_s"] < r_plain.json()["duration_s"]
    gap = b_in["segments"][1]["start"] - b_in["segments"][0]["end"]
    assert 0.85 <= gap <= 1.15
    parse_srt_blocks(b_in["srt"])


def test_T1_F3_05_multiple_mixed_pauses_in_one_utterance(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba bốn năm sáu bảy tám chín.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_mix = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba [pause:0.5] bốn năm sáu [ngắt=800] bảy tám chín.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_base.status_code == 200 and r_mix.status_code == 200
    assert_valid_wav(r_mix.content, expected_sr=24000)
    delta = wav_duration_s(r_mix.content) - wav_duration_s(r_base.content)
    assert 1.10 <= delta <= 1.50


# ---- F4: Per-Clause Synthesis & expressive_takes --------------------------
def test_T1_F4_01_per_clause_span_splitting_on_style_change(api: httpx.Client):
    text_mix = "[trầm] Câu một đọc chậm rãi sâu lắng. [nhanh] Câu hai chuyển sang nhịp điệu thật nhanh!"
    text_tram = "[trầm] Câu một đọc chậm rãi sâu lắng. Câu hai chuyển sang nhịp điệu thật nhanh!"
    text_nhanh = "[nhanh] Câu một đọc chậm rãi sâu lắng. Câu hai chuyển sang nhịp điệu thật nhanh!"
    r_mix = api.post(
        "/v1/audio/speech/timed",
        json={"input": text_mix, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_tram = api.post(
        "/v1/audio/speech",
        json={"input": text_tram, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_nhanh = api.post(
        "/v1/audio/speech",
        json={"input": text_nhanh, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_mix.status_code == 200
    body = r_mix.json()
    assert len(body["segments"]) >= 2
    d_mix = body["duration_s"]
    assert wav_duration_s(r_nhanh.content) < d_mix < wav_duration_s(r_tram.content)


def test_T1_F4_02_nhanh_distinct_from_ke_and_tram(api: httpx.Client):
    txt = "Một hai ba bốn năm sáu bảy tám chín mười mười một mười hai mười ba mười bốn mười lăm."
    d = {}
    for emo in ("nhanh", "ke", "tram"):
        r = api.post(
            "/v1/audio/speech",
            json={"input": txt, "voice": "Alpha", "preset": "manual", "emotion": emo, "response_format": "wav", "sample_rate": 24000},
            headers=HEADERS,
        )
        assert r.status_code == 200
        d[emo] = wav_duration_s(r.content)
    assert d["nhanh"] < d["ke"] < d["tram"]


def test_T1_F4_03_relative_gain_before_minus_16_lufs_normalize(api: httpx.Client):
    text = (
        "[nhấn] Câu nhấn mạnh dài vừa phải để kiểm tra biên độ âm thanh rõ ràng. "
        "[nhẹ] Câu nói nhẹ nhàng dài tương đương để so sánh mức năng lượng tương đối."
    )
    r = api.post(
        "/v1/audio/speech/timed",
        json={"input": text, "voice": "Alpha", "preset": "manual", "normalize": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    raw = base64.b64decode(body["audio_base64"])
    assert_valid_wav(raw, expected_sr=24000)
    lufs = wav_lufs(raw)
    assert -17.5 <= lufs <= -14.5, f"Expected ~-16 LUFS, got {lufs:.2f}"
    segs = body["segments"]
    assert len(segs) >= 2
    rms_first = wav_rms_db(raw, segs[0]["start"], segs[0]["end"])
    rms_second = wav_rms_db(raw, segs[-1]["start"], segs[-1]["end"])
    assert rms_first - rms_second >= 1.5


def test_T1_F4_04_short_clause_not_penalized_to_06x(api: httpx.Client):
    r_short = api.post(
        "/v1/audio/speech",
        json={"input": "[nhấn] Tuyệt vời quá!", "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "[nhấn] Câu này thật tuyệt vời quá!", "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_short.status_code == 200 and r_base.status_code == 200
    assert_valid_wav(r_short.content, expected_sr=24000)
    dur_short = wav_duration_s(r_short.content)
    dur_base = wav_duration_s(r_base.content)
    assert dur_short < dur_base
    assert (dur_short / 3.0) <= (dur_base / 6.0) * 1.25


def test_T1_F4_05_expressive_takes_deterministic_and_distinct_cache(api: httpx.Client):
    base_req = {
        "input": "[emo:nhan:0.8] Kiểm tra chọn take biểu cảm tốt nhất.",
        "voice": "Alpha",
        "preset": "story",
        "seed": 666,
        "response_format": "wav",
        "sample_rate": 24000,
    }
    r1 = api.post("/v1/audio/speech", json={**base_req, "expressive_takes": 1}, headers=HEADERS)
    r2 = api.post("/v1/audio/speech", json={**base_req, "expressive_takes": 2}, headers=HEADERS)
    r2_repeat = api.post("/v1/audio/speech", json={**base_req, "expressive_takes": 2, "cache": False}, headers=HEADERS)
    r3 = api.post("/v1/audio/speech", json={**base_req, "expressive_takes": 3}, headers=HEADERS)
    assert r1.status_code == 200 and r2.status_code == 200 and r2_repeat.status_code == 200 and r3.status_code == 200
    assert r2.headers.get("x-tqd-cache") == "miss"
    assert_valid_wav(r2.content, expected_sr=24000)
    assert_valid_wav(r3.content, expected_sr=24000)
    assert r2.content == r2_repeat.content


# ---- F5: emotion_miner.py (Auto-Miner) ------------------------------------
def test_T1_F5_01_mine_candidates_from_multi_segment_wav(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    cands = body.get("candidates", [])
    assert len(cands) > 0
    for c in cands:
        assert c["candidate_id"]
        assert c["emotion"] in ("ke", "tram", "nhan", "hoi", "nhanh", "nhe")
        assert 0.0 <= c["start_s"] < c["end_s"]
        assert isinstance(c["score"], (int, float))
        assert "f0_hz" in c and "rms_db" in c


def test_T1_F5_02_mine_includes_draft_phowhisper_transcript(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 200
    cands = r.json()["candidates"]
    assert cands and all(isinstance(c.get("transcript"), str) and c["transcript"].strip() for c in cands)


def test_T1_F5_03_mine_respects_top_and_descending_score(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        params={"top": 2},
        files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 200
    cands = r.json()["candidates"]
    assert len(cands) > 0
    by_emo: Dict[str, List[float]] = {}
    for c in cands:
        by_emo.setdefault(c["emotion"], []).append(float(c["score"]))
    for emo, scores in by_emo.items():
        assert len(scores) <= 2, f"Too many candidates for {emo}: {len(scores)}"
        assert scores == sorted(scores, reverse=True)


def test_T1_F5_04_mine_supports_custom_enrolled_voice(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-miner-custom")
    try:
        r = api.post(
            f"/v1/voices/{vname}/emotions/mine",
            files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
            headers=HEADERS,
        )
        assert r.status_code == 200
        assert len(r.json()["candidates"]) > 0
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F5_05_save_mined_candidate_to_emotion_bank(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-miner-save")
    try:
        r_mine = api.post(
            f"/v1/voices/{vname}/emotions/mine",
            files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
            headers=HEADERS,
        )
        assert r_mine.status_code == 200
        cand = r_mine.json()["candidates"][0]
        r_save = api.post(
            f"/v1/voices/{vname}/emotions",
            json={
                "emotion": cand["emotion"],
                "candidate_id": cand["candidate_id"],
                "transcript": cand["transcript"],
            },
            headers=HEADERS,
        )
        assert r_save.status_code in (200, 201), r_save.text
        r_list = api.get(f"/v1/voices/{vname}/emotions", headers=HEADERS)
        assert r_list.status_code == 200
        emos = r_list.json()["emotions"]
        assert any(e["emotion"] == cand["emotion"] and e["duration_s"] > 0 for e in emos)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


# ---- F6: Emotion Bank API & Fingerprint -----------------------------------
def test_T1_F6_01_get_emotions_empty_then_populated(api: httpx.Client):
    r0 = api.get("/v1/voices/Alpha/emotions", headers=HEADERS)
    assert r0.status_code == 200
    assert r0.json() == {"voice": "Alpha", "emotions": []}

    with temporary_emotion(api, "Alpha", "tram", transcript="Câu trầm ấm."):
        r1 = api.get("/v1/voices/Alpha/emotions", headers=HEADERS)
        assert r1.status_code == 200
        items = r1.json()["emotions"]
        assert len(items) == 1
        assert items[0]["emotion"] == "tram"
        assert items[0]["transcript"] == "Câu trầm ấm."
        assert items[0]["duration_s"] > 0
        assert items[0]["wav_path"]


def test_T1_F6_02_post_emotion_multipart_creates_files_and_surfaces_in_voices(api: httpx.Client, live_v04_server):
    with temporary_emotion(api, "Alpha", "nhan", make_wav_bytes(2.0, 280.0), "Đây là câu nhấn mạnh."):
        vdir = live_v04_server["voices_dir"]
        assert (vdir / "Alpha__nhan.wav").is_file()
        assert (vdir / "Alpha__nhan.txt").is_file()
        voices = {v["name"]: v for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
        assert "nhan" in voices["Alpha"]["emotions"]


def test_T1_F6_03_list_voices_surfaces_sorted_emotions_on_all_voices(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-bank-list")
    try:
        with temporary_emotion(api, vname, "tram"), temporary_emotion(api, vname, "nhe"):
            voices = {v["name"]: v for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
            assert voices[vname]["emotions"] == ["nhe", "tram"]
            assert isinstance(voices["Beta"]["emotions"], list)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F6_04_delete_emotion_removes_clip_and_updates_voices(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-bank-del-emo")
    try:
        api.post(
            f"/v1/voices/{vname}/emotions",
            data={"emotion": "nhan", "transcript": "Nhấn"},
            files={"audio": ("nhan.wav", make_wav_bytes(1.5, 290.0), "audio/wav")},
            headers=HEADERS,
        )
        r_del = api.delete(f"/v1/voices/{vname}/emotions/nhan", headers=HEADERS)
        assert r_del.status_code == 200
        assert api.get(f"/v1/voices/{vname}/emotions", headers=HEADERS).json()["emotions"] == []
        voices = {v["name"]: v for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
        assert "nhan" not in voices[vname]["emotions"]
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F6_05_voice_fingerprint_invalidates_cache_on_emotion_bank_change(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-bank-fp")
    try:
        req = {"input": "[emo:tram] Xin chào các bạn.", "voice": vname, "response_format": "wav", "sample_rate": 24000}
        r1 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r1.status_code == 200 and r1.headers.get("x-tqd-cache") == "miss"
        r2 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r2.status_code == 200 and r2.headers.get("x-tqd-cache") == "hit"

        with temporary_emotion(api, vname, "tram", make_wav_bytes(2.0, 135.0), "Mẫu trầm mới."):
            r3 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
            assert r3.status_code == 200
            assert r3.headers.get("x-tqd-cache") == "miss"
            assert r3.content != r1.content
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F6_06_delete_voice_cleans_up_emotion_files(api: httpx.Client, live_v04_server):
    vname = enroll_temp_voice(api, "vi-bank-purge")
    api.post(
        f"/v1/voices/{vname}/emotions",
        data={"emotion": "tram", "transcript": "Trầm"},
        files={"audio": ("t.wav", make_wav_bytes(1.2, 140.0), "audio/wav")},
        headers=HEADERS,
    )
    api.post(
        f"/v1/voices/{vname}/emotions",
        data={"emotion": "hoi", "transcript": "Hỏi"},
        files={"audio": ("h.wav", make_wav_bytes(1.2, 260.0), "audio/wav")},
        headers=HEADERS,
    )
    r_del = api.delete(f"/v1/voices/{vname}", headers=HEADERS)
    assert r_del.status_code == 200
    vdir = live_v04_server["voices_dir"]
    assert list(vdir.glob(f"{vname}__*")) == []
    voices = {v["name"] for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
    assert vname not in voices


# ---- F7: Long-Form plan_segments() Open-Emotion Propagation ----------------
def test_T1_F7_01_open_short_tag_propagates_across_paragraph_breaks(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "[trầm] Đoạn một ngắn gọn.\n\nĐoạn hai kế tiếp vẫn trầm.",
            "voice": "Alpha",
            "preset": "manual",
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) == 2
    assert segs[0]["join"] is None
    assert segs[1]["join"] == "paragraph"
    assert segs[0]["emotion"] == "tram"
    assert segs[1]["emotion"] == "tram"


def test_T1_F7_02_open_emo_tag_propagates_across_400_word_chunk_split(api: httpx.Client):
    sentence = "Đây là một câu kể chuyện tiếng Việt dài mười chữ để kiểm tra."
    long_para = "[emo:nhan:0.85] " + " ".join([sentence] * 42)  # > 450 words
    job = submit_and_wait_job(
        api,
        {"input": long_para, "voice": "Alpha", "preset": "manual", "subtitles": True},
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) >= 2
    assert segs[1]["join"] == "sentence"
    assert all(s["emotion"] == "nhan" for s in segs)
    assert all(abs(float(s.get("intensity", 0.7)) - 0.85) < 0.05 for s in segs)


def test_T1_F7_03_closing_emo_tag_stops_propagation_to_next_paragraph(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "[emo:nhanh:0.9] Đoạn một rất nhanh. [/emo]\n\nĐoạn hai trở về bình thường.",
            "voice": "Alpha",
            "preset": "manual",
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) == 2
    assert segs[0]["emotion"] == "nhanh"
    assert segs[1]["emotion"] != "nhanh"


def test_T1_F7_04_multi_role_open_emotion_scoped_per_role(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "Lan: [trầm] Lời một của Lan.\n\nNam: Lời hai của Nam.",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Beta"},
            "preset": "manual",
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) == 2
    assert segs[0]["voice"] == "Alpha" and segs[0]["emotion"] == "tram"
    assert segs[1]["voice"] == "Beta" and segs[1]["emotion"] != "tram"


def test_T1_F7_05_job_preset_and_intensity_propagated(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "Đoạn mở đầu podcast.\n\nĐoạn thứ hai tiếp nối.",
            "voice": "Alpha",
            "preset": "podcast",
            "emotion": "tram",
            "intensity": 0.8,
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    assert len(job["segments"]) == 2
    assert all(s["emotion"] == "tram" for s in job["segments"])
    r_aud = api.get(job["audio_url"], headers=HEADERS)
    assert r_aud.status_code == 200
    assert_valid_wav(r_aud.content, expected_sr=48000)


# ---- F8: Job Segment Retake -----------------------------------------------
def test_T1_F8_01_done_job_exposes_segments_and_retains_artifacts(api: httpx.Client, live_v04_server):
    job = submit_and_wait_job(
        api,
        {"input": "Đoạn một giữ lại file.\n\nĐoạn hai giữ lại file.", "voice": "Alpha", "subtitles": True},
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) == 2
    for idx, seg in enumerate(segs):
        for key in ("idx", "voice", "text", "join", "emotion", "speed", "seed", "duration_s", "start_s", "end_s"):
            assert key in seg, f"Missing segment key {key}"
        assert seg["idx"] == idx
        assert seg["end_s"] > seg["start_s"]
    seg_wav = live_v04_server["server_home"] / "jobs" / job["id"] / "seg-0000.wav"
    assert seg_wav.is_file()


def test_T1_F8_02_rerender_segment_with_new_emotion(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "[trầm] Đoạn một ban đầu.\n\nĐoạn hai giữ nguyên.", "voice": "Alpha", "preset": "manual", "subtitles": True},
    )
    old_hid = job["history_id"]
    r = api.post(f"/v1/jobs/{job['id']}/segments/0/rerender", json={"emotion": "nhanh"}, headers=HEADERS)
    assert r.status_code == 200, r.text
    updated = r.json()
    assert updated["segments"][0]["emotion"] == "nhanh"
    assert updated["history_id"] != old_hid
    aud = api.get(updated["audio_url"], headers=HEADERS)
    assert aud.status_code == 200
    assert_valid_wav(aud.content, expected_sr=48000)


def test_T1_F8_03_rerender_segment_speed_shifts_subsequent_srt_vtt(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "Đoạn một gồm khá nhiều chữ để thay đổi thời lượng rõ rệt khi đọc lại.\n\nĐoạn hai nằm phía sau.",
            "voice": "Alpha",
            "subtitles": True,
        },
    )
    seg0_dur_before = job["segments"][0]["duration_s"]
    seg1_start_before = job["segments"][1]["start_s"]
    total_before = wav_duration_s(api.get(job["audio_url"], headers=HEADERS).content)

    r = api.post(f"/v1/jobs/{job['id']}/segments/0/rerender", json={"speed": 0.75}, headers=HEADERS)
    assert r.status_code == 200
    upd = r.json()
    seg0_dur_after = upd["segments"][0]["duration_s"]
    seg1_start_after = upd["segments"][1]["start_s"]
    total_after = wav_duration_s(api.get(upd["audio_url"], headers=HEADERS).content)

    delta = seg0_dur_after - seg0_dur_before
    assert delta > 0.25
    assert abs((seg1_start_after - seg1_start_before) - delta) <= 0.08
    assert abs((total_after - total_before) - delta) <= 0.08

    srt_blocks = parse_srt_blocks(api.get(upd["srt_url"], headers=HEADERS).text)
    vtt_blocks = parse_vtt_blocks(api.get(upd["vtt_url"], headers=HEADERS).text)
    assert srt_blocks[-1]["start"] > seg1_start_before + 0.2
    assert vtt_blocks[-1]["start"] > seg1_start_before + 0.2


def test_T1_F8_04_rerender_segment_with_new_seed_updates_audio(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "Đoạn một giữ nguyên.\n\nĐoạn hai đổi seed.", "voice": "Alpha", "subtitles": True},
    )
    old_hid = job["history_id"]
    old_audio = api.get(job["audio_url"], headers=HEADERS).content

    r = api.post(f"/v1/jobs/{job['id']}/segments/1/rerender", json={"seed": 999}, headers=HEADERS)
    assert r.status_code == 200
    upd = r.json()
    assert upd["segments"][1]["seed"] == 999
    assert upd["history_id"] != old_hid
    new_audio = api.get(upd["audio_url"], headers=HEADERS).content
    assert_valid_wav(new_audio, expected_sr=48000)
    assert new_audio != old_audio


def test_T1_F8_05_rerender_segment_with_edited_text_and_preset_updates_subtitles(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "Câu gốc ban đầu.\n\nĐoạn hai bình thường.", "voice": "Alpha", "subtitles": True},
    )
    r = api.post(
        f"/v1/jobs/{job['id']}/segments/0/rerender",
        json={"text": "Câu đã sửa hoàn toàn mới.", "preset": "news"},
        headers=HEADERS,
    )
    assert r.status_code == 200
    upd = r.json()
    srt = api.get(upd["srt_url"], headers=HEADERS).text
    vtt = api.get(upd["vtt_url"], headers=HEADERS).text
    assert "Câu đã sửa hoàn toàn mới." in srt
    assert "Câu đã sửa hoàn toàn mới." in vtt
    parse_srt_blocks(srt)
    parse_vtt_blocks(vtt)


def test_T1_F8_06_rerender_segment_with_intensity_override(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "Đoạn một đủ dài để cảm nhận rõ cường độ khi đọc lại.\n\nĐoạn hai giữ nguyên.", "voice": "Alpha", "preset": "manual", "subtitles": True},
    )
    r_lo = api.post(
        f"/v1/jobs/{job['id']}/segments/0/rerender",
        json={"emotion": "nhan", "intensity": 0.2},
        headers=HEADERS,
    )
    assert r_lo.status_code == 200, r_lo.text
    upd_lo = r_lo.json()
    assert upd_lo["segments"][0]["emotion"] == "nhan"
    wav_lo = api.get(upd_lo["audio_url"], headers=HEADERS).content
    assert_valid_wav(wav_lo, expected_sr=48000)

    r_hi = api.post(
        f"/v1/jobs/{job['id']}/segments/0/rerender",
        json={"emotion": "nhan", "intensity": 0.95},
        headers=HEADERS,
    )
    assert r_hi.status_code == 200, r_hi.text
    upd_hi = r_hi.json()
    assert upd_hi["segments"][0]["emotion"] == "nhan"
    wav_hi = api.get(upd_hi["audio_url"], headers=HEADERS).content
    assert_valid_wav(wav_hi, expected_sr=48000)
    assert wav_hi != wav_lo


# ---- F10: CLI v0.4 --------------------------------------------------------
def test_T1_F10_01_cli_say_preset_emotion_intensity(live_v04_server, tmp_path: Path):
    out_wav = tmp_path / "cli_say.wav"
    res = run_cli(
        live_v04_server,
        [
            "say",
            "Xin chào mọi người từ dòng lệnh.",
            "-v",
            "Alpha",
            "--preset",
            "youtube",
            "--emotion",
            "nhan",
            "--intensity",
            "0.85",
            "-o",
            str(out_wav),
        ],
    )
    assert res.returncode == 0, res.stderr
    assert out_wav.is_file()
    assert_valid_wav(out_wav.read_bytes(), expected_sr=48000)

    sample = "Đây là một đoạn văn bản tiếng Việt đủ dài để so sánh nhịp đọc nhanh và trầm."
    nhanh_wav = tmp_path / "cli_nhanh.wav"
    tram_wav = tmp_path / "cli_tram.wav"
    r_nhanh = run_cli(
        live_v04_server,
        ["say", sample, "-v", "Alpha", "--preset", "manual", "--emotion", "nhanh", "--intensity", "0.9", "-o", str(nhanh_wav)],
    )
    r_tram = run_cli(
        live_v04_server,
        ["say", sample, "-v", "Alpha", "--preset", "manual", "--emotion", "tram", "--intensity", "0.9", "-o", str(tram_wav)],
    )
    assert r_nhanh.returncode == 0, r_nhanh.stderr
    assert r_tram.returncode == 0, r_tram.stderr
    assert wav_duration_s(nhanh_wav.read_bytes()) < wav_duration_s(tram_wav.read_bytes())


def test_T1_F10_02_cli_voice_emotions_add_and_list_json(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-emo")
    clip = tmp_path / "tram.wav"
    clip.write_bytes(make_wav_bytes(1.6, 145.0))
    try:
        r_add = run_cli(
            live_v04_server,
            ["voice", "emotions", "add", vname, "--emotion", "tram", "--file", str(clip), "--transcript", "Câu trầm CLI"],
        )
        assert r_add.returncode == 0, r_add.stderr
        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        assert r_list.returncode == 0, r_list.stderr
        payload = json.loads(r_list.stdout)
        emos = payload["emotions"] if isinstance(payload, dict) else payload
        assert any(e["emotion"] == "tram" and "Câu trầm CLI" in e.get("transcript", "") for e in emos)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F10_03_cli_voice_emotions_mine_top_and_save(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-mine")
    long_wav = tmp_path / "long_cli.wav"
    long_wav.write_bytes(make_multi_segment_wav_bytes())
    try:
        r_mine = run_cli(
            live_v04_server,
            ["voice", "emotions", "mine", vname, "--file", str(long_wav), "--top", "2", "--save"],
        )
        assert r_mine.returncode == 0, r_mine.stderr
        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        assert r_list.returncode == 0, r_list.stderr
        payload = json.loads(r_list.stdout)
        emos = payload["emotions"] if isinstance(payload, dict) else payload
        assert len(emos) > 0
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F10_04_cli_voice_emotions_rm(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-rm")
    clip = tmp_path / "tram.wav"
    clip.write_bytes(make_wav_bytes(1.5, 140.0))
    try:
        assert run_cli(live_v04_server, ["voice", "emotions", "add", vname, "--emotion", "tram", "--file", str(clip), "--transcript", "Trầm"]).returncode == 0
        r_rm = run_cli(live_v04_server, ["voice", "emotions", "rm", vname, "--emotion", "tram"])
        assert r_rm.returncode == 0, r_rm.stderr
        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        payload = json.loads(r_list.stdout)
        emos = payload["emotions"] if isinstance(payload, dict) else payload
        assert emos == []
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F10_05_cli_preserves_voices_and_clone_consent(live_v04_server, api: httpx.Client, tmp_path: Path):
    ref = tmp_path / "ref_cli.wav"
    ref.write_bytes(make_wav_bytes(1.5, 210.0))
    vname = f"vi-cli-clone-{uuid.uuid4().hex[:6]}"
    try:
        r_clone = run_cli(
            live_v04_server,
            ["clone", vname, str(ref), "--text", "Mẫu clone CLI", "--consent"],
        )
        assert r_clone.returncode == 0, r_clone.stderr
        assert vname in r_clone.stdout

        clip = tmp_path / "nhe.wav"
        clip.write_bytes(make_wav_bytes(1.4, 190.0))
        assert run_cli(live_v04_server, ["voice", "emotions", "add", vname, "--emotion", "nhe", "--file", str(clip), "--transcript", "Nhẹ"]).returncode == 0

        r_voices = run_cli(live_v04_server, ["voices", "--json"])
        assert r_voices.returncode == 0, r_voices.stderr
        voices = {v["name"]: v for v in json.loads(r_voices.stdout)["data"]}
        assert "nhe" in voices[vname]["emotions"]
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F10_06_cli_voice_emotions_mine_dry_run_no_save_and_top(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-mine-dry")
    long_wav = tmp_path / "long_dry.wav"
    long_wav.write_bytes(make_multi_segment_wav_bytes())
    try:
        r_top1 = run_cli(
            live_v04_server,
            ["voice", "emotions", "mine", vname, "--file", str(long_wav), "--top", "1"],
        )
        r_top2 = run_cli(
            live_v04_server,
            ["voice", "emotions", "mine", vname, "--file", str(long_wav), "--top", "2"],
        )
        assert r_top1.returncode == 0, r_top1.stderr
        assert r_top2.returncode == 0, r_top2.stderr
        assert r_top1.stdout.strip()
        assert len(r_top1.stdout.splitlines()) <= len(r_top2.stdout.splitlines())

        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        assert r_list.returncode == 0, r_list.stderr
        payload = json.loads(r_list.stdout)
        emos = payload["emotions"] if isinstance(payload, dict) else payload
        assert emos == []
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


# ---- F11: MCP Director (real stdio & Streamable HTTP) ---------------------
def test_T1_F11_01_mcp_list_voices_and_resource_expose_emotions(live_v04_server, api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-mcp-list")
    try:
        with temporary_emotion(api, vname, "tram", transcript="Trầm MCP"):
            async def check(client):
                res_tool = await client.call_tool("list_voices", {})
                assert not res_tool.is_error
                voices_t = {v["name"]: v for v in json.loads(res_tool.content[0].text)["data"]}
                assert "tram" in voices_t[vname]["emotions"]

                res_rsc = await client.read_resource("vizipvoice://voices")
                voices_r = {v["name"]: v for v in json.loads(res_rsc.contents[0].text)["data"]}
                assert "tram" in voices_r[vname]["emotions"]

            asyncio.run(_run_mcp_stdio(live_v04_server, check))
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T1_F11_02_mcp_stdio_synthesize_speech_with_preset_emotion_intensity(live_v04_server):
    async def run(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        props = tools["synthesize_speech"].input_schema.get("properties", {})
        for param in ("preset", "emotion", "intensity"):
            assert param in props, f"synthesize_speech missing v0.4 param {param!r} in schema"

        res_tram = await client.call_tool(
            "synthesize_speech",
            {
                "text": "Xin chào từ MCP stdio director với câu chuyện dài.",
                "voice_id": "Alpha",
                "preset": "manual",
                "emotion": "tram",
                "intensity": 0.85,
                "sample_rate": 24000,
            },
        )
        res_nhanh = await client.call_tool(
            "synthesize_speech",
            {
                "text": "Xin chào từ MCP stdio director với câu chuyện dài.",
                "voice_id": "Alpha",
                "preset": "manual",
                "emotion": "nhanh",
                "intensity": 0.85,
                "sample_rate": 24000,
            },
        )
        assert not res_tram.is_error and not res_nhanh.is_error
        return json.loads(res_tram.content[0].text), json.loads(res_nhanh.content[0].text)

    info_tram, info_nhanh = asyncio.run(_run_mcp_stdio(live_v04_server, run))
    assert info_tram["status"] == "success"
    assert info_tram["duration_seconds"] > 0
    assert Path(info_tram["path"]).is_file()
    raw_tram = Path(info_tram["path"]).read_bytes()
    raw_nhanh = Path(info_nhanh["path"]).read_bytes()
    assert_valid_wav(raw_tram, expected_sr=24000)
    assert_valid_wav(raw_nhanh, expected_sr=24000)
    assert wav_duration_s(raw_nhanh) < wav_duration_s(raw_tram)


def test_T1_F11_03_mcp_http_synthesize_speech_inline_audio_with_prosody(live_v04_server):
    async def run(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        props = tools["synthesize_speech"].input_schema.get("properties", {})
        for param in ("preset", "emotion", "intensity"):
            assert param in props, f"synthesize_speech missing v0.4 param {param!r} in schema"

        res = await client.call_tool(
            "synthesize_speech",
            {
                "text": "Xin chào từ MCP Streamable HTTP!",
                "voice_id": "Alpha",
                "preset": "youtube",
                "emotion": "nhan",
                "intensity": 0.9,
                "sample_rate": 24000,
            },
        )
        assert not res.is_error, res.content
        return res

    res = asyncio.run(_run_mcp_http(live_v04_server, run))
    audio_blocks = [b for b in res.content if b.type == "audio"]
    text_blocks = [json.loads(b.text) for b in res.content if b.type == "text"]
    assert len(audio_blocks) == 1 and audio_blocks[0].mime_type == "audio/wav"
    assert_valid_wav(base64.b64decode(audio_blocks[0].data), expected_sr=24000)
    assert text_blocks[0]["status"] == "success"


def test_T1_F11_04_mcp_create_job_with_prosody_and_job_status_save_audio(live_v04_server):
    async def run(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        props = tools["create_job"].input_schema.get("properties", {})
        for param in ("preset", "emotion", "intensity"):
            assert param in props, f"create_job missing v0.4 param {param!r} in schema"

        created = await client.call_tool(
            "create_job",
            {
                "text": "Đoạn một qua MCP.\n\nĐoạn hai qua MCP.",
                "voice_id": "Alpha",
                "preset": "podcast",
                "emotion": "nhe",
                "intensity": 0.75,
            },
        )
        assert not created.is_error, created.content
        jid = json.loads(created.content[0].text)["id"]
        for _ in range(100):
            st_res = await client.call_tool("job_status", {"job_id": jid, "save_audio": True})
            assert not st_res.is_error
            st = json.loads(st_res.content[0].text)
            if st["status"] in ("done", "failed", "canceled"):
                return st
            await asyncio.sleep(0.15)
        raise AssertionError("MCP job timed out")

    st = asyncio.run(_run_mcp_stdio(live_v04_server, run))
    assert st["status"] == "done"
    assert len(st["segments"]) == 2
    assert st["segments"][0]["emotion"] == "nhe"
    assert Path(st["path"]).is_file()
    assert_valid_wav(Path(st["path"]).read_bytes(), expected_sr=48000)


def test_T1_F11_05_mcp_create_voice_consent_compat(live_v04_server, api: httpx.Client, tmp_path: Path):
    ref = tmp_path / "mcp_voice.wav"
    ref.write_bytes(make_wav_bytes(1.5, 215.0))
    vname = f"vi-mcp-voice-{uuid.uuid4().hex[:6]}"
    try:
        async def run(client):
            res = await client.call_tool(
                "create_voice",
                {"name": vname, "reference_audio_path": str(ref), "ref_text": "Xin chào MCP", "consent": True},
            )
            assert not res.is_error, res.content
            voices = json.loads((await client.call_tool("list_voices", {})).content[0].text)["data"]
            return json.loads(res.content[0].text), voices

        created, voices = asyncio.run(_run_mcp_stdio(live_v04_server, run))
        assert created["status"] == "success"
        match = [v for v in voices if v["name"] == vname]
        assert match and match[0]["emotions"] == []
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


# ===========================================================================
# TIER 2 — BOUNDARY & CORNER CASES (Negative / Edge / Validation)
# ===========================================================================

# ---- F1 Boundaries --------------------------------------------------------
def test_T2_F1_01_invalid_preset_rejected_or_never_500(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "preset": "opera_soprano"},
        headers=HEADERS,
    )
    assert r.status_code in (400, 422), f"Expected 400/422 on invalid preset, got {r.status_code}"


def test_T2_F1_02_empty_whitespace_preset_handled_cleanly(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "preset": "   ", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code in (200, 400, 422)
    if r.status_code == 200:
        assert_valid_wav(r.content, expected_sr=24000)


def test_T2_F1_03_case_whitespace_preset_normalized_or_rejected(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "preset": " YouTube ", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code in (200, 400, 422) and r.status_code != 500
    if r.status_code == 200:
        assert_valid_wav(r.content, expected_sr=24000)


def test_T2_F1_04_manual_preset_with_only_punctuation_markers_stays_neutral(api: httpx.Client):
    txt = "Điều này có đúng không? Quá bất ngờ luôn! Hãy suy nghĩ kỹ nhé..."
    r_man = api.post(
        "/v1/audio/speech",
        json={"input": txt, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_ke = api.post(
        "/v1/audio/speech",
        json={"input": txt, "voice": "Alpha", "preset": "manual", "emotion": "ke", "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_man.status_code == 200 and r_ke.status_code == 200
    assert abs(wav_duration_s(r_man.content) - wav_duration_s(r_ke.content)) <= 0.05


def test_T2_F1_05_story_preset_with_english_finance_acronyms(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "Chỉ số VN-Index tăng nhẹ trong khi GDP và ROE của doanh nghiệp vẫn ổn định.",
            "voice": "Alpha",
            "preset": "story",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200
    assert_valid_wav(base64.b64decode(r.json()["audio_base64"]), expected_sr=24000)


# ---- F2 Boundaries --------------------------------------------------------
def test_T2_F2_01_invalid_emotion_param_rejected_cleanly(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "voice": "Alpha", "emotion": "angry_bird"},
        headers=HEADERS,
    )
    assert r.status_code in (400, 422), f"Expected 400/422 on invalid emotion, got {r.status_code}"


def test_T2_F2_02_intensity_bounds_0_and_1_ok_out_of_range_422(api: httpx.Client):
    for valid_int in (0.0, 1.0):
        r = api.post(
            "/v1/audio/speech",
            json={"input": "Kiểm tra biên cường độ", "voice": "Alpha", "emotion": "nhan", "intensity": valid_int, "response_format": "wav", "sample_rate": 24000},
            headers=HEADERS,
        )
        assert r.status_code == 200
        assert_valid_wav(r.content, expected_sr=24000)

    for invalid_int in (-0.1, 1.1, "NaN"):
        r_bad = api.post(
            "/v1/audio/speech",
            json={"input": "Kiểm tra biên lỗi", "voice": "Alpha", "intensity": invalid_int},
            headers=HEADERS,
        )
        assert r_bad.status_code == 422, f"intensity={invalid_int!r} gave {r_bad.status_code}"


def test_T2_F2_03_unclosed_and_orphaned_emo_tags_handled_cleanly(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[/emo] Câu mở đầu bình thường. [emo:tram] Câu kết thúc chưa đóng thẻ.",
            "voice": "Alpha",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    assert_valid_wav(base64.b64decode(body["audio_base64"]), expected_sr=24000)
    parse_srt_blocks(body["srt"])
    parse_vtt_blocks(body["vtt"])


def test_T2_F2_04_nested_and_malformed_emo_tags_never_500_or_leak(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech/timed",
        json={
            "input": "[emo:tram] Một câu [emo:nhan:0.9] hai câu [/emo] ba câu [emo:] bốn câu [emo:tram:abc] năm.",
            "voice": "Alpha",
            "response_format": "wav",
            "sample_rate": 24000,
        },
        headers=HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    assert_valid_wav(base64.b64decode(body["audio_base64"]), expected_sr=24000)
    parse_srt_blocks(body["srt"])


def test_T2_F2_05_tag_only_or_punctuation_only_input_returns_400(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "[trầm] [/emo] ...", "voice": "Alpha"},
        headers=HEADERS,
    )
    assert r.status_code == 400


# ---- F3 Boundaries --------------------------------------------------------
def test_T2_F3_01_pause_zero_and_negative_return_400(api: httpx.Client):
    for bad in ("Một [pause:0] hai", "Một [pause:-1] hai"):
        r = api.post("/v1/audio/speech", json={"input": bad, "voice": "Alpha"}, headers=HEADERS)
        assert r.status_code == 400


def test_T2_F3_02_pause_10_max_ok_and_10_1_400(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_max = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba [pause:10.0] bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_max.status_code == 200
    delta = wav_duration_s(r_max.content) - wav_duration_s(r_base.content)
    assert 9.7 <= delta <= 10.3

    r_over = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba [pause:10.1] bốn năm sáu.", "voice": "Alpha"},
        headers=HEADERS,
    )
    assert r_over.status_code == 400


def test_T2_F3_03_ngat_ms_bounds_clamped_or_rejected_never_500(api: httpx.Client):
    r_lo = api.post(
        "/v1/audio/speech/timed",
        json={"input": "Một hai ba [ngắt=50] bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_lo.status_code in (200, 400)
    if r_lo.status_code == 200:
        b_lo = r_lo.json()
        assert_valid_wav(base64.b64decode(b_lo["audio_base64"]), expected_sr=24000)
        segs_lo = b_lo["segments"]
        assert len(segs_lo) >= 2
        gap_lo = segs_lo[1]["start"] - segs_lo[0]["end"]
        assert 0.06 <= gap_lo <= 0.15, f"Expected [ngắt=50] clamped >= 0.08s, got {gap_lo:.3f}s"

    r_hi = api.post(
        "/v1/audio/speech/timed",
        json={"input": "Một hai ba [ngắt=10001] bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_hi.status_code in (200, 400)
    if r_hi.status_code == 200:
        b_hi = r_hi.json()
        assert_valid_wav(base64.b64decode(b_hi["audio_base64"]), expected_sr=24000)
        segs_hi = b_hi["segments"]
        assert len(segs_hi) >= 2
        gap_hi = segs_hi[1]["start"] - segs_hi[0]["end"]
        assert 9.75 <= gap_hi <= 10.15, f"Expected [ngắt=10001] clamped <= 10.0s, got {gap_hi:.3f}s"


def test_T2_F3_04_comma_decimal_pause_adds_silence(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_comma = api.post(
        "/v1/audio/speech",
        json={"input": "Một hai ba [pause:1,5] bốn năm sáu.", "voice": "Alpha", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_comma.status_code == 200
    assert_valid_wav(r_comma.content, expected_sr=24000)
    delta = wav_duration_s(r_comma.content) - wav_duration_s(r_base.content)
    assert 1.25 <= delta <= 1.75


def test_T2_F3_05_pause_only_input_returns_400(api: httpx.Client):
    for bad in ("[pause:2.0]", "[ngắt=500]"):
        r = api.post("/v1/audio/speech", json={"input": bad, "voice": "Alpha"}, headers=HEADERS)
        assert r.status_code == 400


# ---- F4 Boundaries --------------------------------------------------------
def test_T2_F4_01_one_to_four_word_expressive_utterances_valid(api: httpx.Client):
    for txt in ("[nhấn] Tuyệt!", "[hỏi] Thật vậy sao?", "[nhanh] Xin chào các bạn."):
        r = api.post(
            "/v1/audio/speech",
            json={"input": txt, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000},
            headers=HEADERS,
        )
        assert r.status_code == 200
        assert_valid_wav(r.content, expected_sr=24000, min_dur_s=0.25)


def test_T2_F4_02_expressive_takes_out_of_range_returns_422(api: httpx.Client):
    for bad_takes in (0, 5):
        r = api.post(
            "/v1/audio/speech",
            json={"input": "Xin chào", "voice": "Alpha", "expressive_takes": bad_takes},
            headers=HEADERS,
        )
        assert r.status_code == 422


def test_T2_F4_03_expressive_takes_max_4_succeeds(api: httpx.Client):
    r = api.post(
        "/v1/audio/speech",
        json={"input": "[nhấn] Kiểm tra tối đa bốn take.", "voice": "Alpha", "expressive_takes": 4, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r.status_code == 200
    assert_valid_wav(r.content, expected_sr=24000)


def test_T2_F4_04_extreme_speed_and_emotion_combinations_clamped_safely(api: httpx.Client):
    for spd, emo in ((0.5, "nhe"), (2.0, "nhanh")):
        r = api.post(
            "/v1/audio/speech",
            json={"input": "Kiểm tra biên tốc độ kết hợp cảm xúc.", "voice": "Alpha", "speed": spd, "emotion": emo, "response_format": "wav", "sample_rate": 24000},
            headers=HEADERS,
        )
        assert r.status_code == 200
        assert_valid_wav(r.content, expected_sr=24000)


def test_T2_F4_05_seed_bounds_deterministic_without_cache(api: httpx.Client):
    for seed_val in (0, 2**31 - 1):
        req = {"input": "Kiểm tra seed biên.", "voice": "Alpha", "seed": seed_val, "cache": False, "response_format": "wav", "sample_rate": 24000}
        r1 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        r2 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r1.status_code == 200 and r2.status_code == 200
        assert_valid_wav(r1.content, expected_sr=24000)
        assert r1.content == r2.content


# ---- F5 Boundaries --------------------------------------------------------
def test_T2_F5_01_mine_all_zero_silent_wav_safe(api: httpx.Client):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(24000 * 8, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("silent.wav", buf.getvalue(), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code in (200, 400) and r.status_code != 500
    if r.status_code == 200:
        assert r.json().get("candidates", []) == []


def test_T2_F5_02_mine_too_short_wav_safe(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("tiny.wav", make_wav_bytes(0.3, 220.0), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code in (200, 400) and r.status_code != 500
    if r.status_code == 200:
        assert r.json().get("candidates", []) == []


def test_T2_F5_03_mine_corrupt_bytes_returns_400(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("bad.wav", b"not a wav file at all", "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 400


def test_T2_F5_04_mine_missing_voice_returns_404(api: httpx.Client):
    r = api.post(
        "/v1/voices/NoSuchVoice999/emotions/mine",
        files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
        headers=HEADERS,
    )
    assert r.status_code == 404


def test_T2_F5_05_mine_unauthorized_returns_401(api: httpx.Client):
    r = api.post(
        "/v1/voices/Alpha/emotions/mine",
        files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
    )
    assert r.status_code == 401


# ---- F6 Boundaries --------------------------------------------------------
def test_T2_F6_01_get_emotions_missing_voice_404(api: httpx.Client):
    assert api.get("/v1/voices/NoSuchVoice999/emotions", headers=HEADERS).status_code == 404


def test_T2_F6_02_delete_nonexistent_emotion_404(api: httpx.Client):
    assert api.delete("/v1/voices/Alpha/emotions/nonexistent_emo", headers=HEADERS).status_code == 404


def test_T2_F6_03_post_invalid_emotion_or_path_traversal_rejected(api: httpx.Client):
    for bad_emo in ("angry", "../evil", "tram/../../etc"):
        r = api.post(
            "/v1/voices/Alpha/emotions",
            data={"emotion": bad_emo, "transcript": "test"},
            files={"audio": ("x.wav", make_wav_bytes(1.5, 220.0), "audio/wav")},
            headers=HEADERS,
        )
        assert r.status_code in (400, 422), f"bad_emo={bad_emo!r} gave {r.status_code}"


def test_T2_F6_04_post_corrupt_or_empty_audio_400(api: httpx.Client):
    for payload in (b"", b"corrupt-audio-data"):
        r = api.post(
            "/v1/voices/Alpha/emotions",
            data={"emotion": "tram", "transcript": "test"},
            files={"audio": ("bad.wav", payload, "audio/wav")},
            headers=HEADERS,
        )
        assert r.status_code == 400


def test_T2_F6_05_all_emotion_bank_routes_require_bearer_auth(api: httpx.Client):
    assert api.get("/v1/voices/Alpha/emotions").status_code == 401
    assert api.post("/v1/voices/Alpha/emotions", data={"emotion": "tram"}).status_code == 401
    assert api.delete("/v1/voices/Alpha/emotions/tram").status_code == 401
    assert api.post("/v1/voices/Alpha/emotions/mine").status_code == 401


def test_T2_F6_06_post_voices_without_consent_returns_400(api: httpx.Client):
    vname = f"vi-no-consent-{uuid.uuid4().hex[:6]}"
    for data_payload in (
        {"name": vname, "consent": "false", "ref_text": "Xin chào."},
        {"name": vname, "ref_text": "Xin chào."},
    ):
        r = api.post(
            "/v1/voices",
            data=data_payload,
            files={"file": (f"{vname}.wav", make_wav_bytes(1.2, 220.0), "audio/wav")},
            headers=HEADERS,
        )
        assert r.status_code == 400, f"Expected 400 without consent, got {r.status_code}: {r.text}"
        assert "consent" in r.text.lower() or "đồng ý" in r.text.lower()
    voices = {v["name"] for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
    assert vname not in voices


# ---- F7 Boundaries --------------------------------------------------------
def test_T2_F7_01_tag_only_paragraph_skipped_cleanly(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "[trầm]\n\nCâu thật sự cần đọc ở đoạn sau.", "voice": "Alpha", "preset": "manual", "subtitles": True},
    )
    assert job["status"] == "done"
    assert len(job["segments"]) >= 1


def test_T2_F7_02_exact_400_vs_401_word_split_propagates_open_emotion(api: httpx.Client):
    words_400 = " ".join(["chữ"] * 399) + "."
    j400 = submit_and_wait_job(
        api,
        {"input": f"[emo:tram:0.8] {words_400}", "voice": "Alpha", "preset": "manual", "subtitles": False},
    )
    assert j400["status"] == "done"
    assert len(j400["segments"]) == 1

    words_401 = " ".join(["chữ"] * 200) + ". " + " ".join(["chữ"] * 202) + "."
    j401 = submit_and_wait_job(
        api,
        {"input": f"[emo:tram:0.8] {words_401}", "voice": "Alpha", "preset": "manual", "subtitles": False},
    )
    assert j401["status"] == "done"
    assert len(j401["segments"]) >= 2
    assert all(s["emotion"] == "tram" for s in j401["segments"])


def test_T2_F7_03_unclosed_emo_at_eof_across_3_paragraphs_completes(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "[emo:nhan:0.9] Đoạn một.\n\nĐoạn hai.\n\nĐoạn ba chưa đóng.", "voice": "Alpha", "preset": "manual"},
    )
    assert job["status"] == "done"
    assert len(job["segments"]) == 3
    assert all(s["emotion"] == "nhan" for s in job["segments"])


def test_T2_F7_04_multi_role_missing_cast_with_emotion_tags_400(api: httpx.Client):
    r = api.post(
        "/v1/jobs",
        json={
            "input": "Lan: [trầm] Chào anh.\nMinh: [nhanh] Chào Lan.",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha"},
        },
        headers=HEADERS,
    )
    assert r.status_code == 400
    assert "Minh" in r.text


def test_T2_F7_05_short_one_word_paragraphs_complete_with_valid_subtitles(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {"input": "Một.\n\nHai?\n\nBa!", "voice": "Alpha", "subtitles": True},
    )
    assert job["status"] == "done"
    assert len(job["segments"]) == 3
    parse_srt_blocks(api.get(job["srt_url"], headers=HEADERS).text)
    parse_vtt_blocks(api.get(job["vtt_url"], headers=HEADERS).text)


# ---- F8 Boundaries --------------------------------------------------------
def test_T2_F8_01_rerender_on_canceled_or_non_done_job_returns_409(api: httpx.Client):
    r = api.post(
        "/v1/jobs",
        json={"input": "\n\n".join([f"Đoạn số {i}." for i in range(6)]), "voice": "Alpha"},
        headers=HEADERS,
    )
    assert r.status_code == 202
    jid = r.json()["id"]
    api.post(f"/v1/jobs/{jid}/cancel", headers=HEADERS)
    r_retake = api.post(f"/v1/jobs/{jid}/segments/0/rerender", json={"emotion": "nhanh"}, headers=HEADERS)
    assert r_retake.status_code == 409


def test_T2_F8_02_rerender_out_of_range_idx_returns_400_or_404(api: httpx.Client):
    job = submit_and_wait_job(api, {"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"})
    r_neg = api.post(f"/v1/jobs/{job['id']}/segments/-1/rerender", json={"emotion": "tram"}, headers=HEADERS)
    assert r_neg.status_code in (400, 404, 422)
    r_high = api.post(f"/v1/jobs/{job['id']}/segments/999/rerender", json={"emotion": "tram"}, headers=HEADERS)
    assert r_high.status_code in (400, 404)


def test_T2_F8_03_rerender_unknown_job_id_returns_404(api: httpx.Client):
    r = api.post("/v1/jobs/nonexistent-job-id/segments/0/rerender", json={"emotion": "tram"}, headers=HEADERS)
    assert r.status_code == 404


def test_T2_F8_04_rerender_invalid_speed_or_intensity_returns_422(api: httpx.Client):
    job = submit_and_wait_job(api, {"input": "Đoạn một.\n\nĐoạn hai.", "voice": "Alpha"})
    for body in ({"speed": 0.4}, {"speed": 2.1}, {"intensity": -0.5}, {"intensity": 1.5}):
        r = api.post(f"/v1/jobs/{job['id']}/segments/0/rerender", json=body, headers=HEADERS)
        assert r.status_code == 422, f"body={body} gave {r.status_code}"


def test_T2_F8_05_rerender_requires_bearer_auth_401(api: httpx.Client):
    r = api.post("/v1/jobs/any/segments/0/rerender", json={"emotion": "tram"})
    assert r.status_code == 401


# ---- F10 Boundaries (CLI) -------------------------------------------------
def test_T2_F10_01_cli_clone_without_consent_exits_2(live_v04_server, tmp_path: Path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(make_wav_bytes(1.0, 220.0))
    res = run_cli(live_v04_server, ["clone", "TestNoConsent", str(ref), "--text", "Xin chào"])
    assert res.returncode == 2
    assert "--consent" in res.stderr


def test_T2_F10_02_cli_say_invalid_preset_exits_2(live_v04_server):
    res = run_cli(live_v04_server, ["say", "Xin chào", "--preset", "invalid_preset"])
    assert res.returncode == 2


def test_T2_F10_03_cli_say_out_of_range_intensity_nonzero(live_v04_server, tmp_path: Path):
    for bad in ("1.5", "-0.2"):
        res = run_cli(
            live_v04_server,
            ["say", "Xin chào", "-v", "Alpha", "--intensity", bad, "-o", str(tmp_path / "x.wav")],
        )
        assert res.returncode != 0


def test_T2_F10_04_cli_voice_emotions_add_missing_file_nonzero(live_v04_server, tmp_path: Path):
    res = run_cli(
        live_v04_server,
        ["voice", "emotions", "add", "Alpha", "--emotion", "tram", "--file", str(tmp_path / "missing.wav")],
    )
    assert res.returncode != 0


def test_T2_F10_05_cli_voice_emotions_rm_or_list_404_exits_1(live_v04_server):
    r1 = run_cli(live_v04_server, ["voice", "emotions", "rm", "Alpha", "--emotion", "nope"])
    r2 = run_cli(live_v04_server, ["voice", "emotions", "list", "NoSuchVoice999"])
    assert r1.returncode == 1 and r2.returncode == 1


def test_T2_F10_06_cli_voice_emotions_list_401_exits_1(live_v04_server, tmp_path: Path):
    bad_home = tmp_path / "bad_cli_home"
    bad_home.mkdir()
    (bad_home / "config.toml").write_text(
        f'host = "127.0.0.1"\nport = {live_v04_server["port"]}\napi_key = "wrong-key"\ndefault_voice = "Alpha"\n',
        encoding="utf-8",
    )
    res = run_cli(
        live_v04_server,
        ["voice", "emotions", "list", "Alpha"],
        env_overrides={"TQD_VOICESTUDIO_HOME": str(bad_home)},
    )
    assert res.returncode == 1


# ---- F11 Boundaries (MCP) -------------------------------------------------
def test_T2_F11_01_mcp_create_voice_without_consent_errors(live_v04_server, tmp_path: Path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(make_wav_bytes(1.0, 220.0))

    async def run(client):
        res = await client.call_tool(
            "create_voice",
            {"name": "NoConsentMcp", "reference_audio_path": str(ref), "consent": False},
        )
        assert res.is_error is True
        voices = json.loads((await client.call_tool("list_voices", {})).content[0].text)["data"]
        assert all(v["name"] != "NoConsentMcp" for v in voices)

    asyncio.run(_run_mcp_stdio(live_v04_server, run))


def test_T2_F11_02_mcp_synthesize_empty_text_errors(live_v04_server):
    async def run(client):
        res = await client.call_tool("synthesize_speech", {"text": "", "preset": "story"})
        assert res.is_error

    asyncio.run(_run_mcp_stdio(live_v04_server, run))


def test_T2_F11_03_mcp_synthesize_invalid_intensity_or_speed_errors(live_v04_server):
    async def run(client):
        r1 = await client.call_tool("synthesize_speech", {"text": "Xin chào", "intensity": 1.8})
        r2 = await client.call_tool("synthesize_speech", {"text": "Xin chào", "speed": 2.5})
        assert r1.is_error and r2.is_error

    asyncio.run(_run_mcp_stdio(live_v04_server, run))


def test_T2_F11_04_mcp_create_job_whitespace_text_errors(live_v04_server):
    async def run(client):
        res = await client.call_tool("create_job", {"text": "   ", "preset": "podcast"})
        assert res.is_error

    asyncio.run(_run_mcp_stdio(live_v04_server, run))


def test_T2_F11_05_mcp_job_status_unknown_id_errors(live_v04_server):
    async def run(client):
        res = await client.call_tool("job_status", {"job_id": "unknown-job-id"})
        assert res.is_error

    asyncio.run(_run_mcp_stdio(live_v04_server, run))


def test_T2_F11_06_mcp_wrong_api_key_rejected_on_http_and_stdio(live_v04_server):
    r = httpx.post(
        f"{live_v04_server['base_url']}/mcp",
        json={},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert r.status_code == 401

    async def run(client):
        res = await client.call_tool("list_voices", {})
        assert res.is_error

    asyncio.run(_run_mcp_stdio(live_v04_server, run, env_overrides={"VIZIPVOICE_API_KEY": "wrong-key"}))


# ===========================================================================
# TIER 3 — CROSS-FEATURE PAIRWISE COMBINATIONS
# ===========================================================================

def test_T3_01_preset_manual_vs_youtube_with_and_without_tags(api: httpx.Client):
    plain = "Liệu điều này có thành công hay không? Đây chắc chắn là điểm mấu chốt!"
    tagged = "[hỏi] Liệu điều này có thành công hay không? [nhấn] Đây chắc chắn là điểm mấu chốt!"
    r_man_plain = api.post("/v1/audio/speech", json={"input": plain, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000}, headers=HEADERS)
    r_yt_plain = api.post("/v1/audio/speech", json={"input": plain, "voice": "Alpha", "preset": "youtube", "response_format": "wav", "sample_rate": 24000}, headers=HEADERS)
    r_man_tagged = api.post("/v1/audio/speech", json={"input": tagged, "voice": "Alpha", "preset": "manual", "response_format": "wav", "sample_rate": 24000}, headers=HEADERS)
    assert r_man_plain.status_code == 200 and r_yt_plain.status_code == 200 and r_man_tagged.status_code == 200
    assert r_man_plain.content != r_yt_plain.content
    assert r_man_plain.content != r_man_tagged.content


def test_T3_02_mix_short_vietnamese_tags_and_emo_intensity_with_closing(api: httpx.Client):
    txt = "[trầm] Đoạn một trầm lắng. [emo:nhan:0.95] Đoạn hai nhấn mạnh! [/emo] Đoạn ba trở lại kể."
    r_mix = api.post("/v1/audio/speech/timed", json={"input": txt, "voice": "Alpha", "preset": "manual", "normalize": False, "response_format": "wav", "sample_rate": 24000}, headers=HEADERS)
    r_ke = api.post("/v1/audio/speech", json={"input": "Đoạn một trầm lắng. Đoạn hai nhấn mạnh! Đoạn ba trở lại kể.", "voice": "Alpha", "preset": "manual", "emotion": "ke", "normalize": False, "response_format": "wav", "sample_rate": 24000}, headers=HEADERS)
    assert r_mix.status_code == 200 and r_ke.status_code == 200
    b = r_mix.json()
    raw = base64.b64decode(b["audio_base64"])
    assert_valid_wav(raw, expected_sr=24000)
    parse_srt_blocks(b["srt"])
    parse_vtt_blocks(b["vtt"])
    assert raw != r_ke.content


def test_T3_03_emotions_with_mixed_pauses_under_trim_silence(api: httpx.Client):
    r_base = api.post(
        "/v1/audio/speech",
        json={"input": "[emo:tram:0.8] Câu một Câu hai Câu ba [/emo]", "voice": "Alpha", "preset": "manual", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    r_pauses = api.post(
        "/v1/audio/speech",
        json={"input": "[emo:tram:0.8] Câu một [pause:1.5] Câu hai [ngắt=700] Câu ba [/emo]", "voice": "Alpha", "preset": "manual", "trim_silence": True, "response_format": "wav", "sample_rate": 24000},
        headers=HEADERS,
    )
    assert r_base.status_code == 200 and r_pauses.status_code == 200
    delta = wav_duration_s(r_pauses.content) - wav_duration_s(r_base.content)
    assert 1.95 <= delta <= 2.45


def test_T3_04_multi_role_cast_with_open_emotion_propagation(api: httpx.Client):
    job = submit_and_wait_job(
        api,
        {
            "input": "Lan: [trầm] Đoạn một của Lan.\n\nTiếp tục lời của Lan.\nNam: [nhanh] Lời của Nam rất nhanh!",
            "voice": "Alpha",
            "cast": {"Lan": "Alpha", "Nam": "Beta"},
            "preset": "manual",
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    segs = job["segments"]
    assert len(segs) == 3
    assert (segs[0]["voice"], segs[0]["emotion"]) == ("Alpha", "tram")
    assert (segs[1]["voice"], segs[1]["emotion"]) == ("Alpha", "tram")
    assert (segs[2]["voice"], segs[2]["emotion"]) == ("Beta", "nhanh")


def test_T3_05_emotion_bank_synthesis_and_cache_invalidation(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-pair-bank-cache")
    try:
        req = {"input": "[trầm] Xin chào quý thính giả.", "voice": vname, "preset": "manual", "response_format": "wav", "sample_rate": 24000}
        r1 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        r2 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r1.headers.get("x-tqd-cache") == "miss" and r2.headers.get("x-tqd-cache") == "hit"
        with temporary_emotion(api, vname, "tram", make_wav_bytes(1.7, 132.0)):
            r3 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
            assert r3.headers.get("x-tqd-cache") == "miss"
            assert r3.content != r1.content
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T3_06_auto_miner_to_emotion_bank_to_job(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-pair-mine-job")
    try:
        cands = api.post(
            f"/v1/voices/{vname}/emotions/mine",
            files={"audio": ("long.wav", make_multi_segment_wav_bytes(), "audio/wav")},
            headers=HEADERS,
        ).json()["candidates"]
        chosen = cands[0]
        api.post(
            f"/v1/voices/{vname}/emotions",
            json={"emotion": chosen["emotion"], "candidate_id": chosen["candidate_id"], "transcript": chosen["transcript"]},
            headers=HEADERS,
        )
        voices = {v["name"]: v for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
        assert chosen["emotion"] in voices[vname]["emotions"]
        job = submit_and_wait_job(
            api,
            {"input": "Đoạn một.\n\nĐoạn hai.", "voice": vname, "emotion": chosen["emotion"]},
        )
        assert job["status"] == "done"
        assert job["segments"][0]["emotion"] == chosen["emotion"]
        assert_valid_wav(api.get(job["audio_url"], headers=HEADERS).content, expected_sr=48000)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T3_07_job_retake_with_normalize_music_and_subtitles(api: httpx.Client):
    music_list = api.get("/v1/music", headers=HEADERS).json()["data"]
    assert music_list, "Seeded music track Nhạc thử missing"
    mid = music_list[0]["id"]
    job = submit_and_wait_job(
        api,
        {
            "input": "Đoạn một có nhạc nền để kiểm tra chuẩn hóa.\n\nĐoạn hai tiếp theo.",
            "voice": "Alpha",
            "normalize": True,
            "music": {"id": mid, "volume_db": -22, "duck_db": -12, "fade_s": 1.0},
            "subtitles": True,
        },
    )
    seg1_before = job["segments"][1]["start_s"]
    dur_before = wav_duration_s(api.get(job["audio_url"], headers=HEADERS).content)

    r = api.post(
        f"/v1/jobs/{job['id']}/segments/0/rerender",
        json={"emotion": "tram", "speed": 0.7},
        headers=HEADERS,
    )
    assert r.status_code == 200
    upd = r.json()
    raw = api.get(upd["audio_url"], headers=HEADERS).content
    assert_valid_wav(raw, expected_sr=48000)
    assert -17.5 <= wav_lufs(raw) <= -14.5
    assert wav_duration_s(raw) > dur_before
    assert upd["segments"][1]["start_s"] > seg1_before
    parse_srt_blocks(api.get(upd["srt_url"], headers=HEADERS).text)


def test_T3_08_400_word_split_with_middle_segment_retake(api: httpx.Client):
    sentence = "Đây là một câu tiếng Việt đủ mười chữ để tách đoạn."
    text = "[emo:tram:0.8] " + " ".join([sentence] * 42)
    job = submit_and_wait_job(api, {"input": text, "voice": "Alpha", "preset": "manual", "subtitles": True})
    assert len(job["segments"]) >= 2
    seg1_start_before = job["segments"][1]["start_s"]

    r = api.post(
        f"/v1/jobs/{job['id']}/segments/0/rerender",
        json={"emotion": "nhanh", "speed": 1.25},
        headers=HEADERS,
    )
    assert r.status_code == 200
    upd = r.json()
    assert upd["segments"][0]["emotion"] == "nhanh"
    assert upd["segments"][1]["emotion"] == "tram"
    assert upd["segments"][1]["start_s"] < seg1_start_before


def test_T3_09_expressive_takes_with_quality_check_and_cache(api: httpx.Client):
    req = {
        "input": "[nhấn] Kiểm tra chất lượng ASR kết hợp multi take.",
        "voice": "Alpha",
        "expressive_takes": 2,
        "quality_check": True,
        "response_format": "wav",
        "sample_rate": 24000,
    }
    r1 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
    assert r1.status_code == 200
    assert_valid_wav(r1.content, expected_sr=24000)
    assert "x-qc-max-cer" in r1.headers and "x-qc-retries" in r1.headers
    assert r1.headers.get("x-tqd-cache") == "miss"

    r2 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
    assert r2.status_code == 200 and r2.headers.get("x-tqd-cache") == "hit"


def test_T3_12_cli_say_preset_emotion_job_normalize(live_v04_server, tmp_path: Path):
    script = tmp_path / "script.txt"
    script.write_text("Đoạn một kịch bản dài.\n\nĐoạn hai kịch bản dài.", encoding="utf-8")
    out_wav = tmp_path / "job_out.wav"
    res = run_cli(
        live_v04_server,
        [
            "say",
            "-f",
            str(script),
            "-v",
            "Alpha",
            "--preset",
            "story",
            "--emotion",
            "tram",
            "--intensity",
            "0.85",
            "--job",
            "--normalize",
            "-o",
            str(out_wav),
        ],
    )
    assert res.returncode == 0, res.stderr
    raw = out_wav.read_bytes()
    assert_valid_wav(raw, expected_sr=48000)
    assert -17.5 <= wav_lufs(raw) <= -14.5


def test_T3_13_cli_mine_save_then_list_then_say(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-pair")
    long_wav = tmp_path / "long_pair.wav"
    long_wav.write_bytes(make_multi_segment_wav_bytes())
    out_wav = tmp_path / "mined_say.wav"
    try:
        assert run_cli(live_v04_server, ["voice", "emotions", "mine", vname, "--file", str(long_wav), "--top", "1", "--save"]).returncode == 0
        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        payload = json.loads(r_list.stdout)
        emos = payload["emotions"] if isinstance(payload, dict) else payload
        mined_emo = emos[0]["emotion"]
        r_say = run_cli(
            live_v04_server,
            ["say", "Thử nghiệm giọng vừa mine.", "-v", vname, "--emotion", mined_emo, "-o", str(out_wav)],
        )
        assert r_say.returncode == 0, r_say.stderr
        assert_valid_wav(out_wav.read_bytes(), expected_sr=48000)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T3_14_mcp_list_voices_emotions_synth_and_create_job(live_v04_server, api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-mcp-pair")
    try:
        with temporary_emotion(api, vname, "tram"):
            async def run(client):
                voices = json.loads((await client.call_tool("list_voices", {})).content[0].text)["data"]
                found = [v for v in voices if v["name"] == vname][0]
                assert "tram" in found["emotions"]

                syn = await client.call_tool(
                    "synthesize_speech",
                    {"text": "Kiểm tra cặp đôi MCP.", "voice_id": vname, "preset": "story", "emotion": "tram", "intensity": 0.8},
                )
                assert not syn.is_error
                syn_info = json.loads(syn.content[0].text)
                assert_valid_wav(Path(syn_info["path"]).read_bytes(), expected_sr=48000)

                job = await client.call_tool(
                    "create_job",
                    {"text": "Đoạn một.\n\nĐoạn hai.", "voice_id": vname, "preset": "story", "emotion": "tram"},
                )
                jid = json.loads(job.content[0].text)["id"]
                for _ in range(100):
                    st = json.loads((await client.call_tool("job_status", {"job_id": jid, "save_audio": True})).content[0].text)
                    if st["status"] in ("done", "failed"):
                        return st
                    await asyncio.sleep(0.15)
                raise AssertionError("MCP job timed out")

            st = asyncio.run(_run_mcp_stdio(live_v04_server, run))
            assert st["status"] == "done"
            assert_valid_wav(Path(st["path"]).read_bytes(), expected_sr=48000)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


# ===========================================================================
# TIER 4 — REAL-WORLD APPLICATION SCENARIOS
# ===========================================================================

def test_T4_01_storytelling_audiobook_job_pause_and_retake(api: httpx.Client):
    script = (
        "[emo:tram:0.8] Đêm ấy mưa rơi rả rích trên mái ngói cũ kỹ.\n\n"
        "[kể] Ông lão ngồi bên bếp lửa [pause:1.2] nhớ lại thuở thiếu thời.\n\n"
        "[cao trào] Bỗng nhiên cánh cửa bật mở tung! [nhẹ] Nhưng ngoài kia chỉ có gió."
    )
    job = submit_and_wait_job(
        api,
        {
            "input": script,
            "voice": "Alpha",
            "preset": "story",
            "normalize": True,
            "trim_silence": True,
            "subtitles": True,
        },
    )
    assert job["status"] == "done"
    assert job["segments_total"] >= 3
    raw = api.get(job["audio_url"], headers=HEADERS).content
    assert_valid_wav(raw, expected_sr=48000)
    assert -17.5 <= wav_lufs(raw) <= -14.5
    parse_srt_blocks(api.get(job["srt_url"], headers=HEADERS).text)
    parse_vtt_blocks(api.get(job["vtt_url"], headers=HEADERS).text)

    old_hid = job["history_id"]
    seg2_before = job["segments"][2]["start_s"]
    r_retake = api.post(
        f"/v1/jobs/{job['id']}/segments/1/rerender",
        json={"emotion": "nhan", "speed": 0.92},
        headers=HEADERS,
    )
    assert r_retake.status_code == 200
    upd = r_retake.json()
    assert upd["history_id"] != old_hid
    assert upd["segments"][1]["emotion"] == "nhan"
    assert upd["segments"][2]["start_s"] != seg2_before
    assert_valid_wav(api.get(upd["audio_url"], headers=HEADERS).content, expected_sr=48000)


def test_T4_02_youtube_knowledge_finance_review_with_lexicon_and_rating(api: httpx.Client):
    try:
        r_lex = api.put("/v1/lexicon", json={"entries": {"AI": "ây ai"}}, headers=HEADERS)
        assert r_lex.status_code == 200
        script = (
            "[nhanh] Top ba xu hướng AI làm thay đổi ngành tài chính năm nay! "
            "[emo:nhan:0.9] Đây chính là điểm bùng nổ của dữ liệu lớn. "
            "[ngắt=500] [hỏi] Bạn đã sẵn sàng thích nghi chưa?"
        )
        r = api.post(
            "/v1/audio/speech/timed",
            json={
                "input": script,
                "voice": "Alpha",
                "preset": "youtube",
                "normalize": True,
                "trim_silence": True,
                "subtitle_format": "both",
                "response_format": "wav",
                "sample_rate": 24000,
            },
            headers=HEADERS,
        )
        assert r.status_code == 200
        hid = r.headers.get("x-tqd-history-id")
        assert hid
        body = r.json()
        raw = base64.b64decode(body["audio_base64"])
        assert_valid_wav(raw, expected_sr=24000)
        assert -17.5 <= wav_lufs(raw) <= -14.5
        parse_srt_blocks(body["srt"])
        parse_vtt_blocks(body["vtt"])

        r_rate = api.post(
            "/v1/ratings",
            json={"history_id": hid, "rating": 1, "note": "YouTube preset hay"},
            headers=HEADERS,
        )
        assert r_rate.status_code == 201
    finally:
        api.put("/v1/lexicon", json={"entries": {}}, headers=HEADERS)


def test_T4_03_podcast_multi_role_dialogue_music_and_retake_srt_shift(api: httpx.Client):
    script = (
        "Host: [trầm] Chào mừng các bạn quay lại với podcast đêm khuya.\n\n"
        "Khách mời: Cảm ơn bạn đã mời mình [pause:0.8] hôm nay tâm trạng rất nhẹ nhàng.\n\n"
        "Host: Chúng ta bắt đầu câu hỏi đầu tiên nhé.\n\n"
        "Khách mời: Vâng, mình sẵn sàng rồi."
    )
    roles = api.post("/v1/script/roles", json={"input": script}, headers=HEADERS).json()["roles"]
    assert roles == ["Host", "Khách mời"]
    mid = api.get("/v1/music", headers=HEADERS).json()["data"][0]["id"]

    job = submit_and_wait_job(
        api,
        {
            "input": script,
            "voice": "Alpha",
            "cast": {"Host": "Alpha", "Khách mời": "Beta"},
            "preset": "podcast",
            "music": {"id": mid, "volume_db": -22, "duck_db": -12, "fade_s": 1.0},
            "subtitles": True,
        },
    )
    assert job["status"] == "done" and len(job["segments"]) == 4
    seg1_dur_before = job["segments"][1]["duration_s"]
    seg2_start_before = job["segments"][2]["start_s"]

    r_retake = api.post(
        f"/v1/jobs/{job['id']}/segments/1/rerender",
        json={"emotion": "nhe", "speed": 0.78},
        headers=HEADERS,
    )
    assert r_retake.status_code == 200
    upd = r_retake.json()
    delta = upd["segments"][1]["duration_s"] - seg1_dur_before
    assert delta > 0.2
    assert abs((upd["segments"][2]["start_s"] - seg2_start_before) - delta) <= 0.08
    assert_valid_wav(api.get(upd["audio_url"], headers=HEADERS).content, expected_sr=48000)
    parse_srt_blocks(api.get(upd["srt_url"], headers=HEADERS).text)
    parse_vtt_blocks(api.get(upd["vtt_url"], headers=HEADERS).text)


def test_T4_04_custom_voice_clone_mine_bank_cache_and_cleanup(api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-bac-nu-linh-tunhien-v1")
    try:
        cands = api.post(
            f"/v1/voices/{vname}/emotions/mine",
            files={"audio": ("studio.wav", make_multi_segment_wav_bytes(), "audio/wav")},
            headers=HEADERS,
        ).json()["candidates"]
        assert len(cands) >= 2

        api.post(
            f"/v1/voices/{vname}/emotions",
            data={"emotion": "tram", "transcript": "Câu trầm mới."},
            files={"audio": ("tram.wav", make_wav_bytes(1.5, 140.0), "audio/wav")},
            headers=HEADERS,
        )
        api.post(
            f"/v1/voices/{vname}/emotions",
            data={"emotion": "nhan", "transcript": "Câu nhấn mới."},
            files={"audio": ("nhan.wav", make_wav_bytes(1.5, 310.0), "audio/wav")},
            headers=HEADERS,
        )
        voices = {v["name"]: v for v in api.get("/v1/voices", headers=HEADERS).json()["data"]}
        assert voices[vname]["emotions"] == ["nhan", "tram"]

        req = {"input": "[emo:tram] Mở đầu. [emo:nhan:0.9] Cao trào!", "voice": vname, "response_format": "wav", "sample_rate": 24000}
        r1 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        r2 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r1.headers.get("x-tqd-cache") == "miss" and r2.headers.get("x-tqd-cache") == "hit"

        api.post(
            f"/v1/voices/{vname}/emotions",
            data={"emotion": "tram", "transcript": "Câu trầm thay thế."},
            files={"audio": ("tram2.wav", make_wav_bytes(1.8, 125.0), "audio/wav")},
            headers=HEADERS,
        )
        r3 = api.post("/v1/audio/speech", json=req, headers=HEADERS)
        assert r3.headers.get("x-tqd-cache") == "miss" and r3.content != r1.content

        assert api.delete(f"/v1/voices/{vname}/emotions/tram", headers=HEADERS).status_code == 200
    finally:
        assert api.delete(f"/v1/voices/{vname}", headers=HEADERS).status_code == 200
        assert api.get(f"/v1/voices/{vname}/emotions", headers=HEADERS).status_code == 404


def test_T4_05_cli_batch_production_workflow(live_v04_server, api: httpx.Client, tmp_path: Path):
    vname = enroll_temp_voice(api, "vi-cli-prod")
    long_wav = tmp_path / "prod_long.wav"
    long_wav.write_bytes(make_multi_segment_wav_bytes())
    chapter_txt = tmp_path / "chapter.txt"
    chapter_txt.write_text("Chương một mở màn.\n\nChương một cao trào.", encoding="utf-8")
    chapter_wav = tmp_path / "chapter.wav"
    try:
        assert run_cli(live_v04_server, ["voice", "emotions", "mine", vname, "--file", str(long_wav), "--top", "2", "--save"]).returncode == 0
        r_list = run_cli(live_v04_server, ["voice", "emotions", "list", vname, "--json"])
        assert r_list.returncode == 0 and len(json.loads(r_list.stdout)["emotions"]) > 0

        r_say = run_cli(
            live_v04_server,
            ["say", "-f", str(chapter_txt), "--voice", vname, "--preset", "story", "--emotion", "tram", "--intensity", "0.8", "--job", "--normalize", "-o", str(chapter_wav)],
        )
        assert r_say.returncode == 0, r_say.stderr
        raw = chapter_wav.read_bytes()
        assert_valid_wav(raw, expected_sr=48000)
        assert -17.5 <= wav_lufs(raw) <= -14.5

        r_jobs = run_cli(live_v04_server, ["jobs", "list"])
        assert r_jobs.returncode == 0 and r_jobs.stdout.strip()
        jid = r_jobs.stdout.strip().splitlines()[0].split()[0]
        r_show = run_cli(live_v04_server, ["jobs", "show", jid])
        assert r_show.returncode == 0
        assert len(json.loads(r_show.stdout)["segments"]) == 2
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T4_06_mcp_ai_director_end_to_end_workflow(live_v04_server, api: httpx.Client):
    vname = enroll_temp_voice(api, "vi-mcp-director")
    try:
        with temporary_emotion(api, vname, "nhan", make_wav_bytes(1.6, 300.0), "Nhấn mạnh MCP."):
            async def run(client):
                rsc = await client.read_resource("vizipvoice://voices")
                voices = {v["name"]: v for v in json.loads(rsc.contents[0].text)["data"]}
                assert "nhan" in voices[vname]["emotions"]

                intro = await client.call_tool(
                    "synthesize_speech",
                    {"text": "Xin chào, đây là phần mở đầu.", "voice_id": vname, "preset": "youtube", "emotion": "nhan", "intensity": 0.9},
                )
                assert not intro.is_error
                intro_info = json.loads(intro.content[0].text)
                assert_valid_wav(Path(intro_info["path"]).read_bytes(), expected_sr=48000)

                job = await client.call_tool(
                    "create_job",
                    {"text": "Đoạn một chương truyện.\n\nĐoạn hai chương truyện.", "voice_id": vname, "preset": "story", "emotion": "tram", "intensity": 0.75},
                )
                jid = json.loads(job.content[0].text)["id"]
                for _ in range(100):
                    st = json.loads((await client.call_tool("job_status", {"job_id": jid, "save_audio": True})).content[0].text)
                    if st["status"] in ("done", "failed"):
                        return st
                    await asyncio.sleep(0.15)
                raise AssertionError("MCP director job timed out")

            st = asyncio.run(_run_mcp_stdio(live_v04_server, run))
            assert st["status"] == "done"
            assert len(st["segments"]) == 2
            assert st["segments"][0]["emotion"] == "tram"
            assert_valid_wav(Path(st["path"]).read_bytes(), expected_sr=48000)
    finally:
        api.delete(f"/v1/voices/{vname}", headers=HEADERS)


def test_T5_cli_invalid_emotion_and_missing_mine_file_exit_1(live_v04_server, tmp_path: Path):
    r_bad_emo = run_cli(
        live_v04_server,
        ["say", "Xin chào", "-v", "Alpha", "--emotion", "angry_bird", "-o", str(tmp_path / "x.wav")],
    )
    assert r_bad_emo.returncode == 1
    assert not (tmp_path / "x.wav").exists()

    r_missing = run_cli(
        live_v04_server,
        ["voice", "emotions", "mine", "Alpha", "--file", str(tmp_path / "missing.wav")],
    )
    assert r_missing.returncode == 1


def test_T5_mcp_rerender_job_segment_live_happy_and_error_paths(live_v04_server, api: httpx.Client):
    async def run(client):
        created = await client.call_tool(
            "create_job",
            {
                "text": "Đoạn một MCP retake.\n\nĐoạn hai MCP retake.",
                "voice_id": "Alpha",
                "preset": "manual",
                "emotion": "tram",
            },
        )
        assert not created.is_error, created.content
        jid = json.loads(created.content[0].text)["id"]
        done_st = None
        for _ in range(100):
            st = json.loads((await client.call_tool("job_status", {"job_id": jid})).content[0].text)
            if st["status"] == "done":
                done_st = st
                break
            if st["status"] in ("failed", "canceled"):
                raise AssertionError(f"Job failed unexpectedly: {st}")
            await asyncio.sleep(0.15)
        assert done_st is not None

        retake_res = await client.call_tool(
            "rerender_job_segment",
            {"job_id": jid, "segment_index": 0, "emotion": "nhan", "intensity": 0.9},
        )
        assert not retake_res.is_error, retake_res.content
        upd = json.loads(retake_res.content[0].text)

        bad_idx = await client.call_tool(
            "rerender_job_segment",
            {"job_id": jid, "segment_index": 99, "emotion": "nhan"},
        )
        assert bad_idx.is_error

        canceled_job = await client.call_tool(
            "create_job",
            {
                "text": "\n\n".join(f"Đoạn hủy MCP số {i} với nội dung dài để giữ trạng thái chưa xong." for i in range(1, 16)),
                "voice_id": "Alpha",
            },
        )
        cjid = json.loads(canceled_job.content[0].text)["id"]
        api.post(f"/v1/jobs/{cjid}/cancel", headers=HEADERS)
        for _ in range(50):
            cst = json.loads((await client.call_tool("job_status", {"job_id": cjid})).content[0].text)
            if cst["status"] in ("canceled", "done", "failed"):
                break
            await asyncio.sleep(0.1)
        assert cst["status"] == "canceled", f"expected canceled job for 409 test, got {cst['status']}"
        conflict_res = await client.call_tool(
            "rerender_job_segment",
            {"job_id": cjid, "segment_index": 0, "emotion": "nhan"},
        )
        return done_st, upd, conflict_res

    done_st, upd, conflict_res = asyncio.run(_run_mcp_stdio(live_v04_server, run))
    assert upd["history_id"] != done_st["history_id"]
    assert upd["segments"][0]["emotion"] == "nhan"
    assert upd["segments"][0]["intensity"] == pytest.approx(0.9)
    assert_valid_wav(api.get(upd["audio_url"], headers=HEADERS).content, expected_sr=48000)
    assert conflict_res.is_error
