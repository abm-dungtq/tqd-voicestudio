"""Playwright & E2E fake-engine server: real FastAPI app, deterministic tone synthesis."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOME = Path(os.environ.get("TQD_E2E_HOME", str(ROOT / "tests" / "e2e" / ".home")))
if HOME.exists():
    shutil.rmtree(HOME, ignore_errors=True)
HOME.mkdir(parents=True, exist_ok=True)
(HOME / "voices").mkdir(parents=True, exist_ok=True)
(HOME / "studio_audio").mkdir(parents=True, exist_ok=True)
(HOME / "outputs").mkdir(parents=True, exist_ok=True)

PORT = int(os.environ.get("PORT", "8013"))
os.environ["PORT"] = str(PORT)
os.environ["TQD_VOICESTUDIO_HOME"] = str(HOME)
os.environ["VIZIPVOICE_VOICES_DIR"] = str(HOME / "voices")
os.environ["VIZIPVOICE_MODEL_DIR"] = str(HOME / "models" / "ViZipvoice")
os.environ["VIZIPVOICE_OUTPUT_DIR"] = str(HOME / "outputs")
os.environ.pop("VIZIPVOICE_LIBRARY_DIR", None)
os.environ["VIZIPVOICE_LEXICON_PATH"] = str(HOME / "lexicon.json")
API_KEY = (os.environ.get("VIZIPVOICE_API_KEY") or "").strip() or "test-key"
os.environ["VIZIPVOICE_API_KEY"] = API_KEY
os.environ["VIZIPVOICE_QUALITY_CHECK"] = os.environ.get("VIZIPVOICE_QUALITY_CHECK", "0")
os.environ.setdefault("PYTHONUTF8", "1")
(HOME / "config.toml").write_text(
    f'host = "127.0.0.1"\nport = {PORT}\napi_key = "{API_KEY}"\ndefault_voice = "Alpha"\n',
    encoding="utf-8",
)

import numpy as np
import soundfile as sf
import torch
import uvicorn

import vizipvoice_openai_server as srv

try:
    from vizipvoice_addons import prosody as _prosody_mod
except ImportError:  # pre-M1 fallback
    _prosody_mod = None

SR = 24000

_FALLBACK_STYLE_SPECS = {
    "ke": (1.00, 0.0, 0, 200),
    "tram": (0.92, 0.0, 160, 330),
    "nhan": (0.94, 1.5, 220, 350),
    "hoi": (0.97, 0.0, 120, 420),
    "nhanh": (1.06, 0.8, 0, 140),
    "nhe": (0.90, -2.5, 140, 360),
}

_FALLBACK_ALIASES = {
    "kể": "ke",
    "ke": "ke",
    "neutral": "ke",
    "story": "ke",
    "trầm": "tram",
    "tram": "tram",
    "ấm": "tram",
    "am": "tram",
    "calm": "tram",
    "warm": "tram",
    "nhấn": "nhan",
    "nhan": "nhan",
    "cao trào": "nhan",
    "cao_trao": "nhan",
    "emphasis": "nhan",
    "dramatic": "nhan",
    "hỏi": "hoi",
    "hoi": "hoi",
    "question": "hoi",
    "nhanh": "nhanh",
    "hào hứng": "nhanh",
    "sôi nổi": "nhanh",
    "excited": "nhanh",
    "brisk": "nhanh",
    "nhẹ": "nhe",
    "nhe": "nhe",
    "thì thầm": "nhe",
    "buồn": "nhe",
    "soft": "nhe",
    "sad": "nhe",
    "whisper": "nhe",
}

_FALLBACK_TAG_RE = re.compile(
    r"(\[\s*(?:/?emo(?::[^\]\s]+)*|trầm|tram|ấm|nhấn|nhan|cao trào|cao_trao|hỏi|hoi|nhanh|hào hứng|sôi nổi|nhẹ|nhe|thì thầm|buồn|kể|ke|(?:ngắt|ngat|pause)(?:\s*=\s*\d+)?)\s*\])",
    flags=re.IGNORECASE,
)


def tone(seconds: float, freq: float, amp: float = 0.12) -> np.ndarray:
    n = max(int(round(seconds * SR)), 1)
    t = np.arange(n, dtype=np.float32) / SR
    wav = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    fade = min(int(0.01 * SR), n // 4)
    if fade > 1:
        env = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wav[:fade] *= env
        wav[-fade:] *= env[::-1]
    return wav


def _seed_studio_preset(name: str, freq: float, prompt_text: str) -> Path:
    wav_path = HOME / "studio_audio" / f"{name}.wav"
    txt_path = HOME / "studio_audio" / f"{name}.txt"
    sf.write(str(wav_path), tone(1.5, freq), SR, subtype="PCM_16")
    txt_path.write_text(prompt_text, encoding="utf-8")
    return wav_path


def _fallback_parse_clauses(text: str, default_style: str = "auto", intensity: float = 0.7):
    cur_style = _FALLBACK_ALIASES.get((default_style or "auto").lower(), "ke")
    cur_intensity = float(intensity if intensity is not None else 0.7)
    clauses = []
    for part in _FALLBACK_TAG_RE.split(text):
        tok = part.strip()
        if not tok:
            continue
        if tok.startswith("[") and tok.endswith("]"):
            inner = tok[1:-1].strip()
            low = inner.lower()
            if low == "/emo":
                cur_style = _FALLBACK_ALIASES.get((default_style or "auto").lower(), "ke")
                cur_intensity = float(intensity if intensity is not None else 0.7)
            elif low.startswith("emo:"):
                segs = low.split(":")
                cur_style = _FALLBACK_ALIASES.get(segs[1].strip(), "ke") if len(segs) > 1 else "ke"
                if len(segs) > 2:
                    try:
                        cur_intensity = max(0.0, min(1.0, float(segs[2])))
                    except ValueError:
                        pass
            elif low in _FALLBACK_ALIASES:
                cur_style = _FALLBACK_ALIASES[low]
            continue
        base_speed, base_gain, p_before, p_after = _FALLBACK_STYLE_SPECS.get(
            cur_style, _FALLBACK_STYLE_SPECS["ke"]
        )
        scale = 0.5 + 0.7 * cur_intensity
        speed_mult = 1.0 + (base_speed - 1.0) * scale
        gain_db = base_gain * scale
        clauses.append(
            SimpleNamespace(
                text=tok,
                style=cur_style,
                intensity=cur_intensity,
                speed_mult=speed_mult,
                gain_db=gain_db,
                pause_before_ms=p_before,
                pause_after_ms=p_after,
            )
        )
    return clauses


class FakeEngine(srv.ViZipVoiceEngine):
    def __init__(self, *args, **kwargs):
        # Deliberately skip super().__init__() so no ViZipVoice model weights are loaded.
        self._gate = threading.BoundedSemaphore(2)
        self._gpu_lock = threading.RLock()
        self._counter_lock = threading.Lock()
        self.max_streams = 2
        self.queue_timeout = float(getattr(srv, "QUEUE_TIMEOUT", 180.0))
        self.active = 0
        self.waiting = 0
        self.default_voice = "Alpha"
        self.tts = SimpleNamespace(device="cpu", use_fp16=False)

        alpha_wav = _seed_studio_preset("Alpha", 220.0, "Xin chào, đây là giọng mẫu Alpha.")
        beta_wav = _seed_studio_preset("Beta", 140.0, "Xin chào, đây là giọng mẫu Beta.")
        self.voices = {
            "Alpha": srv.VoiceEntry(
                name="Alpha",
                wav_path=alpha_wav,
                prompt_text="Xin chào, đây là giọng mẫu Alpha.",
                kind="preset",
                gender="female",
                region="Bắc",
                transcript_source="preset",
                featured=True,
                recommended_speed=1.0,
                description="Giọng thử Alpha",
                median_f0_hz=210.0,
                prompt_duration=1.5,
            ),
            "Beta": srv.VoiceEntry(
                name="Beta",
                wav_path=beta_wav,
                prompt_text="Xin chào, đây là giọng mẫu Beta.",
                kind="preset",
                gender="male",
                region="Nam",
                transcript_source="preset",
                featured=False,
                recommended_speed=1.0,
                description="Giọng thử Beta",
                median_f0_hz=130.0,
                prompt_duration=1.5,
            ),
        }
        self.alias_map = {"alpha": "Alpha", "beta": "Beta"}

    @staticmethod
    def _emotion_bank_hash(voice_name: str) -> str:
        h = hashlib.sha256()
        vdir = srv.CUSTOM_VOICES_DIR
        if vdir.is_dir():
            files = sorted(
                list(vdir.glob(f"{voice_name}__*.wav")) + list(vdir.glob(f"{voice_name}__*.txt")),
                key=lambda p: p.name,
            )
            for path in files:
                h.update(path.name.encode("utf-8"))
                h.update(path.read_bytes())
        return h.hexdigest()

    def _ensure_cached_prompt(self, entry) -> None:
        if getattr(entry, "prompt_features", None) is None:
            entry.prompt_features = torch.zeros((1, 1, 1), dtype=torch.float32)
        if getattr(entry, "prompt_tokens", None) is None:
            entry.prompt_tokens = [[1]]
        if getattr(entry, "prompt_tokens_str", None) is None:
            entry.prompt_tokens_str = ["a"]
        if not getattr(entry, "prompt_duration", 0.0):
            entry.prompt_duration = 1.5
        if not hasattr(entry, "style_prompts") or entry.style_prompts is None:
            entry.style_prompts = {}
        if "ke" not in entry.style_prompts:
            entry.style_prompts["ke"] = srv.PromptVariant(
                style="ke",
                prompt_features=entry.prompt_features,
                prompt_rms=float(getattr(entry, "prompt_rms", 0.1)),
                prompt_duration=float(entry.prompt_duration),
                prompt_tokens_str=entry.prompt_tokens_str,
                prompt_tokens=entry.prompt_tokens,
            )

    def _ensure_cached_prompt_style(self, entry, style: str):
        self._ensure_cached_prompt(entry)
        style_key = style or "ke"
        if style_key not in entry.style_prompts:
            entry.style_prompts[style_key] = srv.PromptVariant(
                style=style_key,
                prompt_features=entry.prompt_features,
                prompt_rms=float(getattr(entry, "prompt_rms", 0.1)),
                prompt_duration=float(entry.prompt_duration),
                prompt_tokens_str=entry.prompt_tokens_str,
                prompt_tokens=entry.prompt_tokens,
            )
        return entry.style_prompts[style_key]

    def synthesize_tensor(
        self,
        text: str,
        entry,
        speed: Optional[float] = None,
        style: Optional[str] = "auto",
        preset: Optional[str] = None,
        emotion: Optional[str] = None,
        intensity: float = 0.7,
        seed: Optional[int] = None,
        expressive_takes: int = 1,
        num_step: int = 8,
        crossfade_ms: int = 75,
        silence_ms: int = 190,
        fade_in_ms: int = 20,
        fade_out_ms: int = 80,
        quality_check: Optional[bool] = None,
        segments_out: Optional[List[dict]] = None,
        qc_out: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        time.sleep(0.15)
        self._ensure_cached_prompt(entry)

        eff_default_style = emotion.strip() if (emotion and emotion.strip()) else (style or "auto")
        eff_intensity = max(0.0, min(float(0.7 if intensity is None else intensity), 1.0))

        if hasattr(srv, "parse_expressive_script"):
            clauses = srv.parse_expressive_script(
                text,
                default_style=eff_default_style,
                preset=preset,
                intensity=eff_intensity,
            )
        elif _prosody_mod is not None:
            clauses = _prosody_mod.parse_expressive_script(
                text,
                default_style=eff_default_style,
                preset=preset or "story",
                intensity=eff_intensity,
            )
        else:
            clauses = _fallback_parse_clauses(text, default_style=eff_default_style, intensity=eff_intensity)

        if not clauses:
            raise ValueError("input produced no pronounceable clauses")

        base_speed = float(speed) if speed is not None else float(getattr(entry, "recommended_speed", 1.0))
        digest = int(hashlib.md5(entry.name.encode("utf-8")).hexdigest(), 16)
        bank_hash = self._emotion_bank_hash(entry.name)
        bank_shift = (int(bank_hash[:8], 16) % 997) * 0.05
        seed_val = (int(seed) & 0xFFFFFFFF) if seed is not None else 666
        seed_shift = ((seed_val % 97) - 48) * 0.75
        preset_shift = (int(hashlib.md5((preset or "story").encode("utf-8")).hexdigest()[:6], 16) % 11) * 1.1
        takes_shift = max(int(expressive_takes or 1) - 1, 0) * 3.5

        style_freq_map = {
            "ke": 0.0,
            "tram": -30.0,
            "nhe": -20.0,
            "hoi": 25.0,
            "nhan": 45.0,
            "nhanh": 60.0,
        }

        pieces: List[np.ndarray] = []
        cur_samples = 0
        for idx, clause in enumerate(clauses):
            c_style = getattr(clause, "style", "ke") or "ke"
            c_int = float(getattr(clause, "intensity", eff_intensity))
            c_speed_mult = float(getattr(clause, "speed_mult", 1.0))
            c_gain_db = float(getattr(clause, "gain_db", 0.0))
            c_text = str(getattr(clause, "text", "") or "").strip() or text
            c_pause_before_ms = int(getattr(clause, "pause_before_ms", 0) or 0)
            c_pause_after_ms = int(getattr(clause, "pause_after_ms", 0) or 0)

            self._ensure_cached_prompt_style(entry, c_style)

            if idx == 0 and c_pause_before_ms > 0:
                lead_samples = int(SR * c_pause_before_ms / 1000)
                if lead_samples > 0:
                    pieces.append(np.zeros(lead_samples, dtype=np.float32))
                    cur_samples += lead_samples

            words = max(len(c_text.split()), 1)
            eff_speed = max(0.35, min(2.5, base_speed * c_speed_mult))
            # Proportional duration without artificial 0.6x short-phrase penalty or low cap
            seconds = max(0.30, min(12.0, (0.16 * words) / eff_speed))
            freq = max(
                80.0,
                220.0
                + (digest % 5) * 55.0
                + style_freq_map.get(c_style, 0.0) * max(c_int, 0.1)
                + seed_shift
                + preset_shift
                + takes_shift
                + bank_shift,
            )
            amp = min(0.45, max(0.03, 0.12 * (10.0 ** (c_gain_db / 20.0))))
            seg_wav = tone(seconds, freq, amp=amp)

            start_s = round(cur_samples / SR, 3)
            end_s = round((cur_samples + len(seg_wav)) / SR, 3)
            pieces.append(seg_wav)
            cur_samples += len(seg_wav)

            if segments_out is not None:
                segments_out.append({"start": start_s, "end": end_s, "text": c_text})

            if idx < len(clauses) - 1:
                next_pause_before = int(getattr(clauses[idx + 1], "pause_before_ms", 0) or 0)
                raw_pause = max(c_pause_after_ms, next_pause_before)
                gap_ms = raw_pause if raw_pause > 0 else silence_ms
                gap_samples = int(SR * max(gap_ms, 0) / 1000)
                if gap_samples > 0:
                    pieces.append(np.zeros(gap_samples, dtype=np.float32))
                    cur_samples += gap_samples

        wav = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        if quality_check and qc_out is not None:
            qc_out["ran"] = True
            qc_out["max_cer"] = 0.01
            qc_out["retries"] = 0
        return torch.from_numpy(wav).unsqueeze(0)

    def enroll_voice(
        self,
        name: str,
        wav_bytes: bytes,
        prompt_text: str = "",
        description: str = "",
        force: bool = False,
        gender: Optional[str] = None,
        region: Optional[str] = None,
        auto_transcribe: bool = True,
        **kwargs,
    ):
        name = srv._validate_new_voice_name(name)
        srv._validate_enrollment_target(
            self.voices, getattr(self, "alias_map", None), name, force=force
        )

        data, sr = srv.audio_formats.decode_audio(wav_bytes)
        if sr != SR:
            t = torch.from_numpy(data).unsqueeze(0)
            data = srv.torchaudio.functional.resample(t, sr, SR).squeeze(0).numpy()

        resolved_text = srv.nfc(prompt_text) if prompt_text and prompt_text.strip() else ""
        transcript_source = "user" if resolved_text else ""
        if not resolved_text:
            if not auto_transcribe or not srv.qc_asr.is_available():
                raise ValueError("no transcript available")
            hyps = srv.qc_asr.transcribe([data], SR)
            resolved_text = srv.nfc(hyps[0]) if hyps and hyps[0].strip() else "lời thoại thử"
            transcript_source = "asr"

        srv.CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        out = srv.CUSTOM_VOICES_DIR / f"{name}.wav"
        txt_out = srv.CUSTOM_VOICES_DIR / f"{name}.txt"
        json_out = srv.CUSTOM_VOICES_DIR / f"{name}.json"
        tmp_wav = out.with_name(f".{out.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_txt = txt_out.with_name(f".{txt_out.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_json = json_out.with_name(f".{json_out.name}.{uuid.uuid4().hex[:8]}.tmp")
        generation = uuid.uuid4().hex
        sidecar_payload = {
            "gen": generation,
            "gender": gender or None,
            "region": region or None,
            "description": description or "Giọng clone thử",
            "transcript_source": transcript_source,
            "duration_s": round(len(data) / float(SR), 3),
        }
        entry = srv.VoiceEntry(
            name=name,
            wav_path=out,
            prompt_text=resolved_text,
            kind="custom",
            gender=gender or None,
            region=region or None,
            transcript_source=transcript_source,
            voice_gen=generation,
            description=description or "Giọng clone thử",
            recommended_speed=1.0,
            prompt_duration=round(len(data) / float(SR), 3),
        )
        try:
            sf.write(str(tmp_wav), data, SR, format="WAV", subtype="PCM_16")
            tmp_txt.write_text(resolved_text, encoding="utf-8")
            tmp_json.write_text(
                json.dumps(sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self._gpu_lock, srv._EMOTION_IO_LOCK:
                existing_locked = srv._validate_enrollment_target(
                    self.voices, getattr(self, "alias_map", None), name, force=force
                )
                if existing_locked is not None and existing_locked != name:
                    popped = self.voices.pop(existing_locked, None)
                    if popped is not None:
                        popped._deleted = True
                        popped.prompt_features = None
                        popped.prompt_tokens = None
                        if isinstance(getattr(popped, "style_prompts", None), dict):
                            popped.style_prompts.clear()
                    protected_keys = srv._protected_alias_keys(self.voices)
                    for k in [
                        k
                        for k, v in self.alias_map.items()
                        if (v == existing_locked or srv.nfc(k).casefold() == srv.nfc(existing_locked).casefold())
                        and srv.nfc(k).casefold() not in protected_keys
                    ]:
                        self.alias_map.pop(k, None)
                    srv._cleanup_cross_case_voice_files(existing_locked, name)
                srv._replace_with_retry(tmp_wav, out)
                srv._replace_with_retry(tmp_txt, txt_out)
                srv._replace_with_retry(tmp_json, json_out)
                self._ensure_cached_prompt(entry)
                self.voices[name] = entry
                self.alias_map[name.casefold()] = name
        finally:
            for tmp_p in (tmp_wav, tmp_txt, tmp_json):
                try:
                    srv._unlink_with_retry(tmp_p, missing_ok=True)
                except OSError:
                    pass
        return entry


async def _noop_async():
    return None


# Stub PhoWhisper ASR so Auto-Miner and quality_check run model-free.
srv.qc_asr.is_available = lambda: True
srv.qc_asr.transcribe = lambda chunks, sr=SR, batch_size=8, **kwargs: [
    f"lời thoại thử nghiệm {i + 1}" for i, _ in enumerate(chunks)
]

srv.ViZipVoiceEngine = FakeEngine
if os.environ.get("TQD_E2E_ENABLE_MCP", "0") != "1":
    srv.mcp_gateway.start = _noop_async
    srv.mcp_gateway.stop = _noop_async

# Seed one music track so the Đọc tab and jobs can exercise the music payload controls.
music_dir = srv._music_dir()
music_path = music_dir / "nhac-thu.wav"
sf.write(str(music_path), tone(3.0, 110.0), SR, subtype="PCM_16")
srv.get_store().add_music("Nhạc thử", 3.0, str(music_path))


def main():
    try:
        uvicorn.run(srv.app, host="127.0.0.1", port=PORT, log_level="warning")
    finally:
        if srv._JOBS is not None:
            srv._JOBS.stop()
        if srv._STORE is not None:
            srv._STORE.close()
        shutil.rmtree(HOME, ignore_errors=True)


if __name__ == "__main__":
    main()
