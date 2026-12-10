"""Background job queue: segment planning, resumable rendering, concatenation, webhook."""

from __future__ import annotations

import json
import logging
import queue
import re
import shutil
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from tqd_voicestudio import webhook as webhook_mod
from tqd_voicestudio.store import Store
from vizipvoice_addons import pauses, prosody, script_roles, script_voices

NATIVE_SR = 24000
JOIN_MS = {"voice": 250, "paragraph": 480, "sentence": 190}
MAX_PARAGRAPH_WORDS = 400
_MIN_SPEAKABLE_CHUNK_WORDS = 20
_PAUSE_COALESCE_WORD_THRESHOLD = 40
_SENT_END = re.compile(r"(?<=[.!?…])\s+")
_INLINE_EMO_VAL_RE = re.compile(
    r"\[\s*emo\s*:([^:\[\]]+):\s*[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)\s*\]",
    re.IGNORECASE,
)


def _strip_inline_emo_intensity(text: str) -> str:
    def _repl(m: re.Match) -> str:
        raw_name = m.group(1)
        if prosody.normalize_emotion_name(raw_name) is not None:
            return f"[emo:{raw_name.strip()}]"
        return m.group(0)

    return _INLINE_EMO_VAL_RE.sub(_repl, text)

Pauses = List[Tuple[int, int]]
log = logging.getLogger("tqd.jobs")
TERMINAL_STATUSES = ("done", "failed", "canceled")


def _is_transient_ntfs_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)


def _replace_with_retry(src: Path, dst: Path, attempts: int = 10) -> None:
    for attempt in range(attempts):
        try:
            src.replace(dst)
            return
        except OSError as exc:
            if attempt < attempts - 1 and _is_transient_ntfs_error(exc):
                time.sleep(0.005 * (attempt + 1))
                continue
            raise


def _unlink_with_retry(path: Path, missing_ok: bool = True, attempts: int = 10) -> None:
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=missing_ok)
            return
        except OSError as exc:
            if attempt < attempts - 1 and _is_transient_ntfs_error(exc):
                time.sleep(0.005 * (attempt + 1))
                continue
            raise


def _split_overlong_sentence(sent: str, max_words: int) -> List[str]:
    tokens = re.findall(r"\[[^\[\]\n]+\]|\S+", sent)
    if not tokens:
        return []
    parts: List[str] = []
    cur: List[str] = []
    count = 0
    for tok in tokens:
        w = len(tok.split())
        if cur and count + w > max_words:
            parts.append(" ".join(cur))
            cur, count = [], 0
        cur.append(tok)
        count += w
    if cur:
        parts.append(" ".join(cur))
    return parts


def _split_long_paragraph(text: str, max_words: int = MAX_PARAGRAPH_WORDS) -> List[str]:
    max_words = max(1, int(max_words))
    if len(text.split()) <= max_words:
        return [text]
    chunks: List[str] = []
    cur: List[str] = []
    count = 0
    for sent in _SENT_END.split(text):
        if not sent.strip():
            continue
        w = len(sent.split())
        if w > max_words:
            if cur:
                chunks.append(" ".join(cur))
                cur, count = [], 0
            chunks.extend(_split_overlong_sentence(sent, max_words))
            continue
        if cur and count + w > max_words:
            chunks.append(" ".join(cur))
            cur, count = [], 0
        cur.append(sent)
        count += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_role_run_plan(
    req_input: str,
    default_voice: str,
    split_runs: Callable[[str, str], List[Tuple[str, str]]],
    cast: Optional[Dict[str, str]] = None,
) -> List[Tuple[bool, List[Tuple[str, str]]]]:
    """Build ``[(reset_on_entry, [(voice, run_text), ...]), ...]`` preserving role boundaries."""
    stripped = unicodedata.normalize("NFC", req_input or "").strip()
    if not stripped:
        return []
    if not cast:
        return [(True, [r]) for r in split_runs(stripped, default_voice)]

    norm_cast = script_roles.normalize_cast(cast)
    roles = script_roles.parse_roles(stripped)
    missing = [r for r in roles if r not in norm_cast]
    if missing:
        raise KeyError(missing)

    blocks: List[Tuple[Tuple[str, Optional[str]], List[str]]] = []
    current_role: Optional[str] = None
    current_key: Tuple[str, Optional[str]] = ("default", None)
    current_lines: List[str] = []
    inline_voice_active = False

    for line in stripped.splitlines():
        r = script_roles._role_of(line)
        if r:
            current_role = r[0]
            role_key: Tuple[str, Optional[str]] = ("role", current_role)
            if role_key != current_key:
                if current_lines:
                    blocks.append((current_key, current_lines))
                    current_lines = []
                current_key = role_key
            current_lines.append(f"[voice={norm_cast[current_role]}] {r[1]}".rstrip())
            inline_voice_active = bool(script_voices._VOICE_TAG_RE.search(r[1]))
        elif line.strip() == "":
            current_lines.append(line)
        elif current_role is not None:
            stripped_line = line.strip()
            if inline_voice_active:
                current_lines.append(f"[voice={norm_cast[current_role]}] {stripped_line}")
                inline_voice_active = bool(script_voices._VOICE_TAG_RE.search(stripped_line))
            else:
                current_lines.append(stripped_line)
                if script_voices._VOICE_TAG_RE.search(stripped_line):
                    inline_voice_active = True
        else:
            current_lines.append(line)
    if current_lines:
        blocks.append((current_key, current_lines))

    run_plan: List[Tuple[bool, List[Tuple[str, str]]]] = []
    _unset = object()
    prev_role_key: object = _unset
    for role_key, block_lines in blocks:
        block_runs = split_runs("\n".join(block_lines), default_voice)
        reset_on_entry = role_key != prev_role_key
        prev_role_key = role_key
        run_plan.append((reset_on_entry, block_runs))
    return run_plan


def _coalesce_pause_tags(pause_tags: List[str]) -> List[str]:
    if len(pause_tags) <= 1:
        return list(pause_tags)
    total_ms = 0
    for tag in pause_tags:
        for kind, val in pauses.split_pauses(tag):
            if kind == "pause":
                total_ms += int(round(float(val) * 1000.0))
    if total_ms <= 0:
        return []
    max_ms = int(round(pauses.MAX_PAUSE_S * 1000.0))
    out: List[str] = []
    full, rem = divmod(total_ms, max_ms)
    out.extend([f"[pause:{int(pauses.MAX_PAUSE_S)}]"] * full)
    if rem > 0:
        sec_str = f"{rem / 1000.0:.3f}".rstrip("0").rstrip(".")
        out.append(f"[pause:{sec_str}]")
    return out


_TRAILING_TOKEN_RE = re.compile(r"\[[^\[\]\n]+\]|[^\s\[\]]+|\S")


def _extract_trailing_pauses(text: str) -> Tuple[str, List[str]]:
    """Split trailing unspeakable pause tail (after the last speakable token) from ``text``."""
    matches = list(_TRAILING_TOKEN_RE.finditer(text))
    last_speakable_idx = -1
    for idx in range(len(matches) - 1, -1, -1):
        if prosody.has_speakable_text(matches[idx].group(0)):
            last_speakable_idx = idx
            break
    if last_speakable_idx < 0:
        return text, []
    tail_start = matches[last_speakable_idx].end()
    tail = text[tail_start:]
    tail_pauses = pauses.find_pause_tags(tail)
    if not tail_pauses:
        return text, []
    head = text[:tail_start].rstrip()
    cleaned_tail = pauses._ANY_PAUSE_RE.sub(" ", tail)
    cleaned_tail = re.sub(r"\s+", " ", cleaned_tail).rstrip()
    cleaned_tail = re.sub(r"^\s+([?!.,;:…]+)", r"\1", cleaned_tail)
    speakable_head = f"{head}{cleaned_tail}".rstrip()
    return speakable_head, tail_pauses


def _fit_pending_pauses(
    pending_pauses: List[str],
    prefix_words: int,
    text_words: int,
    *,
    allow_split: bool,
) -> Tuple[List[str], int]:
    """Coalesce excessive consecutive pauses and verify they fit within MAX_PARAGRAPH_WORDS."""
    if not pending_pauses:
        return pending_pauses, 0
    pause_words = sum(len(p.split()) for p in pending_pauses)
    avail = MAX_PARAGRAPH_WORDS - prefix_words - pause_words
    need_coalesce = len(pending_pauses) > 1 and (
        pause_words > _PAUSE_COALESCE_WORD_THRESHOLD
        or avail < min(text_words, _MIN_SPEAKABLE_CHUNK_WORDS)
    )
    if need_coalesce:
        pending_pauses = _coalesce_pause_tags(pending_pauses)
        pause_words = sum(len(p.split()) for p in pending_pauses)
        avail = MAX_PARAGRAPH_WORDS - prefix_words - pause_words
    if avail < 1 or (
        text_words > avail and (not allow_split or avail < _MIN_SPEAKABLE_CHUNK_WORDS)
    ):
        raise ValueError(
            "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
        )
    return pending_pauses, pause_words


def plan_segments(
    text: str,
    default_voice: str,
    split_runs: Callable[[str, str], List[Tuple[str, str]]],
    preset: Optional[str] = None,
    default_emotion: Optional[str] = None,
    default_intensity: float = prosody.DEFAULT_INTENSITY,
    cast: Optional[Dict[str, str]] = None,
    raw_input: Optional[str] = None,
    role_run_plan: Optional[List[Tuple[bool, List[Tuple[str, str]]]]] = None,
) -> List[dict]:
    """Segments split at voice-run and paragraph (blank line) boundaries.

    Each segment is ``{"voice", "text", "join", "emotion", "intensity"}``; ``join`` names
    the silence that precedes it (``voice`` 250 ms, ``paragraph`` 480 ms, ``sentence`` 190 ms;
    ``None`` for the first). Paragraphs over 400 words are split at sentence ends, and open
    emotion tags are propagated across paragraph and chunk boundaries while staying isolated
    across role turns and voice changes.
    """
    text = unicodedata.normalize("NFC", text or "")
    if raw_input is not None:
        raw_input = unicodedata.normalize("NFC", raw_input)
    preset_key = prosody.normalize_preset_name(preset)
    base_style = prosody.normalize_style_name(default_emotion)
    base_intensity = prosody._clamp_intensity(default_intensity)

    if role_run_plan is not None:
        run_plan = role_run_plan
    elif cast:
        src_text = raw_input if raw_input is not None else text
        run_plan = build_role_run_plan(src_text, default_voice, split_runs, cast=cast)
    else:
        run_plan = [(True, [r]) for r in split_runs(text, default_voice)]

    plan: List[dict] = []
    open_stack: List[Tuple[str, str, float]] = []
    pending_pauses: List[str] = []
    prev_voice: Optional[str] = None

    for reset_on_entry, block_runs in run_plan:
        if reset_on_entry:
            open_stack = []
        if not block_runs:
            continue
        for voice, run_text in block_runs:
            if voice != prev_voice:
                open_stack = []
                prev_voice = voice
            emitted_in_run = 0
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", run_text) if p.strip()]
            for para in paragraphs:
                if not prosody.has_speakable_text(para):
                    open_stack = prosody.extract_open_emotion_stack(
                        para, open_stack, default_intensity=base_intensity
                    )
                    pending_pauses.extend(pauses.find_pause_tags(para))
                    continue

                prefix_words = (
                    len(prosody.prepend_emotion_stack("", open_stack).strip().split())
                    if open_stack
                    else 0
                )
                pending_pauses, pause_words = _fit_pending_pauses(
                    pending_pauses, prefix_words, len(para.split()), allow_split=True
                )
                initial_budget = MAX_PARAGRAPH_WORDS - prefix_words - pause_words
                emitted_in_para = 0
                pending_chunks = deque(_split_long_paragraph(para, max_words=initial_budget))
                while pending_chunks:
                    chunk = pending_chunks.popleft()
                    if not prosody.has_speakable_text(chunk):
                        open_stack = prosody.extract_open_emotion_stack(
                            chunk, open_stack, default_intensity=base_intensity
                        )
                        pending_pauses.extend(pauses.find_pause_tags(chunk))
                        continue

                    cur_prefix_words = (
                        len(prosody.prepend_emotion_stack("", open_stack).strip().split())
                        if open_stack
                        else 0
                    )
                    pending_pauses, pause_words = _fit_pending_pauses(
                        pending_pauses,
                        cur_prefix_words,
                        len(chunk.split()),
                        allow_split=True,
                    )
                    cur_budget = MAX_PARAGRAPH_WORDS - cur_prefix_words - pause_words
                    if len(chunk.split()) > cur_budget:
                        sub_chunks = _split_long_paragraph(chunk, max_words=cur_budget)
                        if len(sub_chunks) > 1 or (sub_chunks and sub_chunks[0] != chunk):
                            pending_chunks.extendleft(reversed(sub_chunks))
                            continue
                        raise ValueError(
                            "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                        )

                    chunk_with_pauses = (
                        f"{' '.join(pending_pauses)} {chunk}".strip()
                        if pending_pauses
                        else chunk
                    )
                    pending_pauses.clear()

                    effective_chunk = prosody.prepend_emotion_stack(chunk_with_pauses, open_stack)
                    open_stack = prosody.extract_open_emotion_stack(
                        chunk_with_pauses, open_stack, default_intensity=base_intensity
                    )

                    clauses = prosody.parse_expressive_script(
                        effective_chunk,
                        default_style=base_style,
                        preset=preset_key,
                        intensity=base_intensity,
                    )
                    if not clauses:
                        continue
                    seg_emotion = clauses[0].style
                    seg_intensity = round(float(clauses[0].intensity), 4)

                    if not plan:
                        join = None
                    elif emitted_in_run == 0:
                        join = "voice"
                    elif emitted_in_para == 0:
                        join = "paragraph"
                    else:
                        join = "sentence"

                    plan.append({
                        "voice": voice,
                        "text": effective_chunk,
                        "join": join,
                        "emotion": seg_emotion,
                        "intensity": seg_intensity,
                    })
                    emitted_in_run += 1
                    emitted_in_para += 1

    if pending_pauses and plan:
        last_seg = plan[-1]
        last_text = last_seg["text"]
        speakable_head, tail_pauses = _extract_trailing_pauses(last_text)
        base_text = speakable_head if tail_pauses else last_text
        combined_pauses = (tail_pauses + pending_pauses) if tail_pauses else pending_pauses
        combined_pauses, pause_words = _fit_pending_pauses(
            combined_pauses, 0, len(base_text.split()), allow_split=True
        )
        pause_str = " ".join(combined_pauses).strip()
        if len(base_text.split()) + pause_words <= MAX_PARAGRAPH_WORDS:
            last_seg["text"] = f"{base_text} {pause_str}".strip()
        else:
            last_voice = last_seg["voice"]
            last_join = last_seg["join"]
            head_budget = MAX_PARAGRAPH_WORDS - pause_words
            if head_budget < _MIN_SPEAKABLE_CHUNK_WORDS:
                raise ValueError(
                    "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                )
            re_chunks = deque(_split_long_paragraph(base_text, max_words=head_budget))
            st: List[Tuple[str, str, float]] = []
            re_pending_pauses: List[str] = []
            re_segs: List[dict] = []
            while re_chunks:
                c = re_chunks.popleft()
                if not prosody.has_speakable_text(c):
                    st = prosody.extract_open_emotion_stack(
                        c, st, default_intensity=base_intensity
                    )
                    re_pending_pauses.extend(pauses.find_pause_tags(c))
                    continue
                is_last_speakable = not any(
                    prosody.has_speakable_text(rem) for rem in re_chunks
                )
                cur_prefix_words = (
                    len(prosody.prepend_emotion_stack("", st).strip().split())
                    if st
                    else 0
                )
                if is_last_speakable and len(combined_pauses) > 1:
                    tentative_avail = MAX_PARAGRAPH_WORDS - cur_prefix_words - pause_words
                    if tentative_avail < _MIN_SPEAKABLE_CHUNK_WORDS or (
                        re_pending_pauses
                        and sum(len(p.split()) for p in re_pending_pauses) + len(c.split()) > tentative_avail
                    ):
                        coalesced_tail = _coalesce_pause_tags(combined_pauses)
                        coalesced_words = sum(len(p.split()) for p in coalesced_tail)
                        if coalesced_words < pause_words:
                            combined_pauses = coalesced_tail
                            pause_words = coalesced_words
                            pause_str = " ".join(combined_pauses).strip()
                re_pending_pauses, re_pause_words = _fit_pending_pauses(
                    re_pending_pauses,
                    cur_prefix_words + (pause_words if is_last_speakable else 0),
                    len(c.split()),
                    allow_split=True,
                )
                extra_tail_words = pause_words if is_last_speakable else 0
                cur_budget = MAX_PARAGRAPH_WORDS - cur_prefix_words - re_pause_words - extra_tail_words
                if len(c.split()) > cur_budget:
                    if cur_budget < _MIN_SPEAKABLE_CHUNK_WORDS:
                        raise ValueError(
                            "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                        )
                    sub_chunks = _split_long_paragraph(c, max_words=cur_budget)
                    if len(sub_chunks) > 1 or (sub_chunks and sub_chunks[0] != c):
                        re_chunks.extendleft(reversed(sub_chunks))
                        continue
                    raise ValueError(
                        "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                    )
                c_with_pauses = (
                    f"{' '.join(re_pending_pauses)} {c}".strip()
                    if re_pending_pauses
                    else c
                )
                re_pending_pauses.clear()
                if is_last_speakable:
                    avail = MAX_PARAGRAPH_WORDS - cur_prefix_words - len(c_with_pauses.split())
                    if pause_words > avail:
                        raise ValueError(
                            "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                        )
                    c_with_pauses = f"{c_with_pauses} {pause_str}".strip()
                eff_c = prosody.prepend_emotion_stack(c_with_pauses, st)
                st = prosody.extract_open_emotion_stack(
                    c_with_pauses, st, default_intensity=base_intensity
                )
                clauses = prosody.parse_expressive_script(
                    eff_c,
                    default_style=base_style,
                    preset=preset_key,
                    intensity=base_intensity,
                )
                seg_emo = clauses[0].style if clauses else last_seg["emotion"]
                seg_int = (
                    round(float(clauses[0].intensity), 4)
                    if clauses
                    else last_seg["intensity"]
                )
                re_segs.append({
                    "voice": last_voice,
                    "text": eff_c,
                    "join": last_join if not re_segs else "sentence",
                    "emotion": seg_emo,
                    "intensity": seg_int,
                })
            if re_pending_pauses:
                raise ValueError(
                    "khoảng nghỉ liên tiếp quá dài, không thể ghép vào đoạn thoại trong giới hạn 400 từ"
                )
            if re_segs:
                plan[-1:] = re_segs

    return plan


class JobCanceled(Exception):
    pass


class JobNotFoundError(KeyError):
    pass


class JobStateError(RuntimeError):
    pass


class SegmentIndexError(IndexError):
    def __init__(self, idx: int, negative: bool = False):
        super().__init__(idx)
        self.idx = idx
        self.negative = negative


class JobManager:
    """One worker thread, FIFO.

    ``render(request, segment) -> (wav float32 [n] @24k, segments, pause_ranges)`` renders one segment.
    ``assemble(request, wav, segments, pauses, subtitles) -> history_id`` post-processes, encodes and
    stores the finished job output.
    """

    def __init__(
        self,
        store: Store,
        jobs_dir: Path,
        render: Callable[[dict, dict], Tuple[np.ndarray, List[dict], Pauses]],
        assemble: Callable[[dict, np.ndarray, List[dict], Pauses, bool], str],
        webhook_secret: Callable[[], str],
        backoff=webhook_mod.BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
        post=None,
        jobs_max=100,
        start: bool = True,
    ):
        self.store = store
        self.jobs_dir = Path(jobs_dir)
        self.render = render
        self.assemble = assemble
        self.webhook_secret = webhook_secret
        self.backoff = backoff
        self.sleep = sleep
        self.post = post
        self.jobs_max = jobs_max
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._cancel: set = set()
        self._active: set = set()
        self._job_locks: Dict[str, threading.Lock] = {}
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        for row in store.jobs_with_status("running"):
            store.update_job(row["id"], status="queued")
        for row in store.jobs_with_status("queued"):
            self._q.put(row["id"])
        self.prune_jobs()
        if start:
            self.start()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="tqd-jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=5)

    def submit(self, request: dict, plan: List[dict], webhook_url: Optional[str], subtitles: bool) -> str:
        jid = self.store.add_job(request, plan, webhook_url, subtitles)
        self._q.put(jid)
        return jid

    def cancel(self, jid: str) -> Optional[str]:
        row = self.store.get_job(jid)
        if not row:
            return None
        if row["status"] in ("queued", "running"):
            # The in-memory set is only a fast worker hint; the conditional SQL update
            # is authoritative. Add it only when cancellation actually wins so a late
            # cancel cannot retroactively poison a job that has already completed.
            if self.store.cancel_job(jid):
                self._cancel.add(jid)
                self._notify(jid)
            # Pruning is deliberately not done here: it is worker/startup-only so a
            # cancel call can never synchronously delete rows or files.
        current = self.store.get_job(jid)
        return current["status"] if current else None

    def _active_add(self, jid: str) -> None:
        with self._state_lock:
            self._active.add(jid)

    def _active_discard(self, jid: str) -> None:
        with self._state_lock:
            self._active.discard(jid)

    def _active_ids(self) -> set:
        with self._state_lock:
            return set(self._active)

    def _job_lock(self, jid: str) -> threading.Lock:
        with self._state_lock:
            lock = self._job_locks.get(jid)
            if lock is None:
                lock = threading.Lock()
                self._job_locks[jid] = lock
            return lock

    def _is_canceled(self, jid: str) -> bool:
        current = self.store.get_job(jid) or {}
        return bool(
            jid in self._cancel
            or current.get("cancel_requested")
            or current.get("status") == "canceled"
        )

    def _build_view_segments(self, row: dict) -> List[dict]:
        jid = row["id"]
        try:
            plan = json.loads(row.get("plan_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            plan = []
        try:
            request = json.loads(row.get("request_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            request = {}
        if not isinstance(plan, list):
            return []
        if not isinstance(request, dict):
            request = {}

        req_emo = request.get("emotion")
        req_emo_norm = req_emo if (isinstance(req_emo, str) and req_emo and req_emo != "auto") else None
        req_int = request.get("intensity", prosody.DEFAULT_INTENSITY)
        req_speed = request.get("speed")
        req_seed = request.get("seed")

        out: List[dict] = []
        offset = 0
        canceled = row.get("status") == "canceled"
        for idx, seg in enumerate(plan):
            if not isinstance(seg, dict):
                continue
            samples = 0
            if not canceled:
                _, meta_p = self.seg_paths(jid, idx)
                if meta_p.is_file():
                    try:
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        samples = max(0, int(meta.get("samples", 0)))
                    except (OSError, json.JSONDecodeError, ValueError, TypeError):
                        samples = 0

            join_key = seg.get("join")
            if samples > 0:
                if join_key in JOIN_MS:
                    offset += int(NATIVE_SR * JOIN_MS[join_key] / 1000)
                start_s = round(offset / NATIVE_SR, 3)
                offset += samples
                end_s = round(offset / NATIVE_SR, 3)
                dur_s = round(samples / NATIVE_SR, 3)
            else:
                start_s = 0.0
                end_s = 0.0
                dur_s = 0.0

            seg_emo = seg.get("emotion_override") or seg.get("emotion") or req_emo_norm or "ke"
            raw_int = (
                seg["intensity_override"]
                if seg.get("intensity_override") is not None
                else (seg["intensity"] if seg.get("intensity") is not None else req_int)
            )
            try:
                seg_int = round(float(raw_int), 4)
            except (TypeError, ValueError):
                seg_int = prosody.DEFAULT_INTENSITY
            seg_speed = seg["speed"] if seg.get("speed") is not None else req_speed
            seg_seed = seg["seed"] if "seed" in seg else req_seed

            out.append({
                "idx": idx,
                "voice": seg.get("voice") or request.get("voice", ""),
                "text": seg.get("text", ""),
                "join": join_key,
                "emotion": seg_emo,
                "intensity": seg_int,
                "speed": seg_speed,
                "seed": seg_seed,
                "duration_s": dur_s,
                "start_s": start_s,
                "end_s": end_s,
            })
        return out

    def view(self, row: dict) -> dict:
        jid = row["id"]
        done = row["status"] == "done"
        total = row["segments_total"]
        return {
            "id": jid,
            "status": row["status"],
            "progress": 1.0 if done else (round(row["segments_done"] / total, 3) if total else 0.0),
            "segments_done": row["segments_done"],
            "segments_total": total,
            "error": row["error"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
            "audio_url": f"/v1/jobs/{jid}/audio" if done else None,
            "srt_url": f"/v1/jobs/{jid}/subtitles.srt" if done and row["subtitles"] else None,
            "vtt_url": f"/v1/jobs/{jid}/subtitles.vtt" if done and row["subtitles"] else None,
            "history_id": row["history_id"],
            "webhook_attempts": json.loads(row["webhook_attempts"] or "[]"),
            "segments": self._build_view_segments(row),
        }

    def seg_paths(self, jid: str, idx: int) -> Tuple[Path, Path]:
        d = self.jobs_dir / jid
        return d / f"seg-{idx:04d}.wav", d / f"seg-{idx:04d}.json"

    def _write_segment_atomic(self, jid: str, idx: int, wav: np.ndarray, meta: dict) -> None:
        job_dir = self.jobs_dir / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        wav_p, meta_p = self.seg_paths(jid, idx)
        tid = threading.get_ident()
        tmp_wav = wav_p.with_name(f".{wav_p.name}.{tid}.tmp.wav")
        tmp_meta = meta_p.with_name(f".{meta_p.name}.{tid}.tmp")
        try:
            sf.write(str(tmp_wav), wav, NATIVE_SR, subtype="FLOAT")
            _replace_with_retry(tmp_wav, wav_p)
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            _replace_with_retry(tmp_meta, meta_p)
        finally:
            _unlink_with_retry(tmp_wav, missing_ok=True)
            _unlink_with_retry(tmp_meta, missing_ok=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            jid = self._q.get()
            if jid is None:
                break
            self._active_add(jid)
            try:
                self._run(jid)
            except Exception as exc:
                # Never strand a job because an infrastructure/store exception escaped
                # _run. In particular, failures before the normal failure handler can
                # otherwise leave the row permanently queued/running. The update is
                # still conditional on a live state so it cannot overwrite cancellation.
                logging.exception("job worker failed while processing %s", jid)
                try:
                    self.store._exec(
                        "UPDATE jobs SET status='failed', error=?, finished_at=? "
                        "WHERE id=? AND status IN ('queued','running')",
                        (f"{type(exc).__name__}: {exc}", time.time(), jid),
                    )
                except Exception:
                    logging.exception("could not mark escaped job failure for %s", jid)
                self._finish_safely(jid)
            finally:
                self._active_discard(jid)

    def _finish_safely(self, jid: str) -> None:
        try:
            self._finish(jid)
        except Exception:
            logging.exception("job finish housekeeping failed for %s", jid)

    def _run(self, jid: str) -> None:
        row = self.store.get_job(jid)
        if not row or row["status"] not in ("queued", "running"):
            return
        if not self.store.claim_job(jid):
            # Lost the atomic claim race (commonly because cancel won first).
            self._cancel.discard(jid)
            return
        request = json.loads(row["request_json"])
        plan = json.loads(row["plan_json"])
        try:
            (self.jobs_dir / jid).mkdir(parents=True, exist_ok=True)
            pieces: List[np.ndarray] = []
            segments: List[dict] = []
            pauses: Pauses = []
            offset = 0
            for idx, seg in enumerate(plan):
                if self._is_canceled(jid):
                    raise JobCanceled()
                wav_p, meta_p = self.seg_paths(jid, idx)
                if wav_p.is_file() and meta_p.is_file():
                    wav, _sr = sf.read(str(wav_p), dtype="float32")
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                else:
                    wav, segs, seg_pauses = self.render(request, seg)
                    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                    meta = {"segments": segs, "pauses": [list(p) for p in seg_pauses], "samples": int(len(wav))}
                    self._write_segment_atomic(jid, idx, wav, meta)
                self.store.update_job(jid, segments_done=idx + 1)
                join_key = seg.get("join")
                if join_key:
                    n = int(NATIVE_SR * JOIN_MS[join_key] / 1000)
                    pieces.append(np.zeros(n, dtype=np.float32))
                    offset += n
                for s in meta["segments"]:
                    segments.append({
                        **s,
                        "start": round(s["start"] + offset / NATIVE_SR, 3),
                        "end": round(s["end"] + offset / NATIVE_SR, 3),
                    })
                for a, b in meta["pauses"]:
                    pauses.append((a + offset, b + offset))
                pieces.append(np.asarray(wav, dtype=np.float32))
                offset += len(wav)
            if self._is_canceled(jid):
                raise JobCanceled()
            combined = np.concatenate(pieces) if pieces else np.zeros(NATIVE_SR // 10, dtype=np.float32)
            hid = self.assemble(request, combined, segments, pauses, bool(row["subtitles"]))
            # Cancellation can arrive while assemble() is doing finalization/encoding.
            # Because assemble() owns output creation, the history row may already exist;
            # remove it immediately rather than leaving an orphaned output behind.
            if self._is_canceled(jid):
                self._discard_assembled_history(hid)
                raise JobCanceled()
            if not self.store.complete_job(jid, hid, time.time()):
                # Cancellation won the atomic completion race after assembly.
                self._discard_assembled_history(hid)
                raise JobCanceled()
        except JobCanceled:
            self.store.update_job(jid, status="canceled", finished_at=time.time())
        except Exception as exc:
            self.store.fail_job(jid, f"{type(exc).__name__}: {exc}", time.time())
        self._finish(jid)

    def _discard_assembled_history(self, hid: Optional[str]) -> None:
        if not hid:
            return
        try:
            self.store.delete_history(hid)
        except Exception:
            log.exception("could not discard assembled output %s for canceled job", hid)

    def rerender_segment(
        self,
        jid: str,
        idx: int,
        *,
        emotion: Optional[str] = None,
        intensity: Optional[float] = None,
        speed: Optional[float] = None,
        seed: Optional[int] = None,
        preset: Optional[str] = None,
        text: Optional[str] = None,
        expressive_takes: Optional[int] = None,
        strip_emotion_tags: Optional[Callable[[str], str]] = None,
    ) -> dict:
        self._active_add(jid)
        try:
            with self._job_lock(jid):
                row = self.store.get_job(jid)
                if not row:
                    raise JobNotFoundError(jid)
                if row["status"] != "done":
                    raise JobStateError(row["status"])
                request = json.loads(row["request_json"])
                plan = json.loads(row["plan_json"])
                if idx < 0:
                    raise SegmentIndexError(idx, negative=True)
                if idx >= len(plan):
                    raise SegmentIndexError(idx, negative=False)

                new_seg = dict(plan[idx])
                eff_preset = (
                    preset
                    if preset is not None
                    else (new_seg.get("preset") if new_seg.get("preset") is not None else request.get("preset"))
                )

                if text is not None:
                    candidate_txt = text.strip()
                    if emotion is not None and strip_emotion_tags is not None:
                        stripped_txt = strip_emotion_tags(candidate_txt)
                        if prosody.has_speakable_text(stripped_txt):
                            candidate_txt = stripped_txt
                    new_seg["text"] = candidate_txt
                    if emotion is None:
                        new_seg.pop("emotion_override", None)
                    if intensity is None:
                        new_seg.pop("intensity_override", None)
                elif emotion is not None and strip_emotion_tags is not None:
                    stripped_txt = strip_emotion_tags(new_seg.get("text", ""))
                    if prosody.has_speakable_text(stripped_txt):
                        new_seg["text"] = stripped_txt

                if intensity is not None and emotion is None:
                    new_seg["text"] = _strip_inline_emo_intensity(new_seg.get("text", ""))

                if intensity is not None:
                    eff_intensity = float(intensity)
                elif new_seg.get("intensity_override") is not None:
                    eff_intensity = float(new_seg["intensity_override"])
                else:
                    eff_intensity = float(request.get("intensity", prosody.DEFAULT_INTENSITY))

                if emotion is not None:
                    new_seg["emotion"] = emotion
                    new_seg["emotion_override"] = emotion
                    if intensity is None and new_seg.get("intensity_override") is None:
                        new_seg["intensity"] = round(eff_intensity, 4)
                if intensity is not None:
                    new_seg["intensity"] = round(float(intensity), 4)
                    new_seg["intensity_override"] = float(intensity)
                if speed is not None:
                    new_seg["speed"] = float(speed)
                if seed is not None:
                    new_seg["seed"] = int(seed)
                if preset is not None:
                    new_seg["preset"] = preset
                if expressive_takes is not None:
                    new_seg["expressive_takes"] = int(expressive_takes)

                if emotion is None:
                    req_emo = request.get("emotion")
                    req_style = (
                        new_seg.get("emotion_override")
                        or (req_emo if isinstance(req_emo, str) and req_emo and req_emo != "auto" else None)
                        or request.get("style")
                        or "auto"
                    )
                    clauses = prosody.parse_expressive_script(
                        new_seg["text"],
                        default_style=req_style,
                        preset=eff_preset,
                        intensity=eff_intensity,
                    )
                    if clauses:
                        new_seg["emotion"] = clauses[0].style
                        if intensity is None and new_seg.get("intensity_override") is None:
                            new_seg["intensity"] = round(float(clauses[0].intensity), 4)

                new_wav, new_segs, new_pauses = self.render(request, new_seg)
                new_wav = np.asarray(new_wav, dtype=np.float32).reshape(-1)
                new_meta = {
                    "segments": new_segs,
                    "pauses": [list(p) for p in new_pauses],
                    "samples": int(len(new_wav)),
                }

                pieces: List[np.ndarray] = []
                segments: List[dict] = []
                pauses_acc: Pauses = []
                offset = 0
                for i, s in enumerate(plan):
                    if i == idx:
                        wav_i, meta_i, seg_obj = new_wav, new_meta, new_seg
                    else:
                        seg_obj = s
                        wav_p, meta_p = self.seg_paths(jid, i)
                        if wav_p.is_file() and meta_p.is_file():
                            wav_i, _sr = sf.read(str(wav_p), dtype="float32")
                            wav_i = np.asarray(wav_i, dtype=np.float32).reshape(-1)
                            meta_i = json.loads(meta_p.read_text(encoding="utf-8"))
                        else:
                            fb_wav, fb_segs, fb_pauses = self.render(request, seg_obj)
                            wav_i = np.asarray(fb_wav, dtype=np.float32).reshape(-1)
                            meta_i = {
                                "segments": fb_segs,
                                "pauses": [list(p) for p in fb_pauses],
                                "samples": int(len(wav_i)),
                            }
                            self._write_segment_atomic(jid, i, wav_i, meta_i)

                    join_key = seg_obj.get("join")
                    if join_key:
                        n = int(NATIVE_SR * JOIN_MS[join_key] / 1000)
                        pieces.append(np.zeros(n, dtype=np.float32))
                        offset += n
                    for sub in meta_i["segments"]:
                        segments.append({
                            **sub,
                            "start": round(sub["start"] + offset / NATIVE_SR, 3),
                            "end": round(sub["end"] + offset / NATIVE_SR, 3),
                        })
                    for a, b in meta_i["pauses"]:
                        pauses_acc.append((a + offset, b + offset))
                    pieces.append(wav_i)
                    offset += len(wav_i)

                combined = np.concatenate(pieces) if pieces else np.zeros(NATIVE_SR // 10, dtype=np.float32)
                hid = self.assemble(request, combined, segments, pauses_acc, bool(row["subtitles"]))

                self._write_segment_atomic(jid, idx, new_wav, new_meta)
                plan[idx] = new_seg
                self.store.update_job(
                    jid,
                    plan_json=json.dumps(plan, ensure_ascii=False),
                    history_id=hid,
                )
                refreshed = self.store.get_job(jid)
                if not refreshed:
                    raise JobNotFoundError(jid)
                return self.view(refreshed)
        finally:
            self._active_discard(jid)

    def _finish(self, jid: str) -> None:
        row = self.store.get_job(jid)
        if not row or row["status"] not in TERMINAL_STATUSES:
            return
        if row["status"] == "canceled":
            self._cleanup_segment_files(jid)
        self._cancel.discard(jid)
        self.prune_jobs()
        self._notify(jid)

    def _cleanup_segment_files(self, jid: str) -> None:
        d = self.jobs_dir / jid
        if not d.is_dir():
            return
        for pattern in ("seg-*.wav", "seg-*.json"):
            for path in d.glob(pattern):
                _unlink_with_retry(path, missing_ok=True)
        try:
            d.rmdir()  # only succeeds when nothing but segment artifacts was present
        except OSError:
            pass

    def _jobs_limit(self) -> int:
        value = self.jobs_max() if callable(self.jobs_max) else self.jobs_max
        return max(0, int(value))

    def prune_jobs(self) -> int:
        """Keep the most recently finished ``jobs_max`` terminal jobs.

        Active worker jobs count toward retention but are never deleted while claimed.
        The directory is removed before the row: when removal fails, keeping the row
        lets the next startup/worker prune pass retry the cleanup.
        """
        active = self._active_ids()
        terminal = self.store.terminal_jobs_by_finish()
        removed = 0
        for row in terminal[self._jobs_limit():]:
            jid = row["id"]
            if jid in active:
                continue
            lock = self._job_lock(jid)
            if not lock.acquire(blocking=False):
                continue
            deleted = False
            try:
                if jid in self._active_ids():
                    continue
                job_dir = self.jobs_dir / jid
                try:
                    if job_dir.exists():
                        shutil.rmtree(job_dir)
                except Exception as exc:
                    log.warning("could not remove job directory %s; keeping job row for retry: %s", job_dir, exc)
                    continue
                if self.store.delete_job(jid):
                    deleted = True
                    removed += 1
            finally:
                lock.release()
                if deleted:
                    with self._state_lock:
                        if jid not in self._active and self._job_locks.get(jid) is lock:
                            self._job_locks.pop(jid, None)
        return removed

    def _notify(self, jid: str) -> None:
        row = self.store.get_job(jid)
        if not row or not row["webhook_url"] or row["status"] not in TERMINAL_STATUSES:
            return
        if not self.store.claim_notification(jid):
            return
        payload = {"event": f"job.{row['status']}", "job": self.view(row)}
        url = row["webhook_url"]
        thread = threading.Thread(
            target=self._deliver_webhook,
            args=(jid, url, payload),
            name=f"tqd-webhook-{jid}",
            daemon=True,
        )
        thread.start()

    def _deliver_webhook(self, jid: str, url: str, payload: dict) -> None:
        try:
            attempts = webhook_mod.deliver(
                url, payload, self.webhook_secret(),
                backoff=self.backoff, sleep=self.sleep, post=self.post,
            )
            self.store.update_job(jid, webhook_attempts=json.dumps(attempts))
        except Exception:
            logging.exception("webhook delivery failed for job %s", jid)
