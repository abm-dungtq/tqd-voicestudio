import json
import time
from argparse import Namespace
from dataclasses import replace

import huggingface_hub
import numpy as np
import pytest
import soundfile as sf

from tqd_voicestudio import config, install, jobs, webhook
from tqd_voicestudio.doctor import Facts
from tqd_voicestudio.store import Store

SR = 24000


def split_runs(text, default):
    return [(default, text)]


def test_plan_segments_voice_paragraph_sentence_joins():
    def runs(text, default):
        return [("A", "một hai\n\nba bốn"), ("B", "năm sáu")]

    plan = jobs.plan_segments("x", "A", runs)
    assert [(p["voice"], p["join"]) for p in plan] == [("A", None), ("A", "paragraph"), ("B", "voice")]
    long_para = " ".join(["Câu số một."] * 300)
    plan = jobs.plan_segments(long_para, "A", split_runs)
    assert len(plan) > 1 and plan[0]["join"] is None and all(p["join"] == "sentence" for p in plan[1:])
    assert all(len(p["text"].split()) <= 400 for p in plan)


def test_plan_segments_propagates_open_short_and_emo_tags_across_paragraphs_and_400_word_splits():
    plan = jobs.plan_segments(
        "[trầm] Đoạn một.\n\nĐoạn hai.",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert [(p["join"], p["emotion"]) for p in plan] == [(None, "tram"), ("paragraph", "tram")]

    long_para = "[emo:nhan:0.85] " + " ".join(["Đây là câu mười chữ để kiểm tra tách đoạn."] * 42)
    long_plan = jobs.plan_segments(long_para, "Alpha", split_runs, preset="manual")
    assert len(long_plan) >= 2
    assert long_plan[1]["join"] == "sentence"
    assert all(p["emotion"] == "nhan" and abs(p["intensity"] - 0.85) < 1e-3 for p in long_plan)
    assert all(len(p["text"].split()) <= 400 for p in long_plan)

    closed = jobs.plan_segments(
        "[emo:nhanh:0.9] Đoạn một. [/emo]\n\nĐoạn hai.",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert [p["emotion"] for p in closed] == ["nhanh", "ke"]

    nested = jobs.plan_segments(
        "[emo:tram:0.9] Đoạn A.\n\n[emo:nhan:0.5] Đoạn B. [/emo]\n\nĐoạn C.",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert [(p["emotion"], p["intensity"]) for p in nested] == [
        ("tram", 0.9),
        ("nhan", 0.5),
        ("tram", 0.9),
    ]

    tag_only = jobs.plan_segments(
        "[trầm]\n\nĐoạn một.\n\n[/emo]\n\nĐoạn hai.",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(tag_only) == 2
    assert [(p["join"], p["emotion"]) for p in tag_only] == [(None, "tram"), ("paragraph", "ke")]

    with_pause = jobs.plan_segments(
        "Đoạn một.\n\n[pause:1.5]\n\nĐoạn hai.",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(with_pause) == 2
    assert "[pause:1.5]" in with_pause[1]["text"]

    import unicodedata

    nfd_pause_para = jobs.plan_segments(
        unicodedata.normalize("NFD", "Đoạn một.\n\n[ngắt=1500]\n\nĐoạn hai."),
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(nfd_pause_para) == 2
    assert "[ngắt=1500]" in nfd_pause_para[1]["text"]


def test_plan_segments_multi_role_same_voice_resets_emotion_on_role_turn():
    from vizipvoice_addons import script_voices

    cast = {"Lan": "Alpha", "Nam": "Alpha"}
    cont = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Đoạn một.\n\nTiếp tục lời Lan.",
    )
    assert [(p["voice"], p["emotion"]) for p in cont] == [("Alpha", "tram"), ("Alpha", "tram")]

    switched = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Đoạn một.\n\nNam: Lời của Nam.",
    )
    assert [(p["voice"], p["emotion"]) for p in switched] == [("Alpha", "tram"), ("Alpha", "ke")]

    empty_turn = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Đoạn một.\nNam:\nLan: Đoạn hai.",
    )
    assert [(p["voice"], p["emotion"]) for p in empty_turn] == [("Alpha", "tram"), ("Alpha", "ke")]

    explicit_voice = jobs.plan_segments(
        "[voice=Alpha] [trầm] Đoạn một.\n\n[voice=Alpha] Đoạn hai.",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert [p["emotion"] for p in explicit_voice] == ["tram", "ke"]


def test_plan_segments_role_continuations_preserve_paragraph_join_and_pauses():
    from vizipvoice_addons import script_voices

    cast = {"Lan": "Alpha", "Nam": "Alpha"}
    cont = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Lời một.\n\nTiếp tục lời Lan.",
    )
    assert [(p["voice"], p["emotion"], p["join"]) for p in cont] == [
        ("Alpha", "tram", None),
        ("Alpha", "tram", "paragraph"),
    ]

    cont_with_pause = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Lời một.\n\n[pause:1.5]\n\nTiếp tục lời Lan.",
    )
    assert len(cont_with_pause) == 2
    assert cont_with_pause[1]["join"] == "paragraph"
    assert "[pause:1.5]" in cont_with_pause[1]["text"]

    r1f = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input=(
            "Lan: [emo:tram:0.8] Dòng một.\n"
            "Dòng hai tiếp nối.\n"
            "[pause:1.0]\n"
            "Dòng ba sau nghỉ. [/emo]\n"
            "Nam: Câu kết."
        ),
    )
    assert len(r1f) == 2
    assert "[pause:1.0]" in r1f[0]["text"]
    assert [(p["emotion"], p["intensity"], p["join"]) for p in r1f] == [
        ("tram", 0.8, None),
        ("ke", 0.7, "voice"),
    ]


def test_plan_segments_preserves_pauses_in_pause_only_runs_and_role_turns():
    from vizipvoice_addons import script_voices

    cast = {"Lan": "Alpha", "Nam": "Alpha"}
    role_pause = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=cast,
        raw_input="Lan: [trầm] Lời một.\nNam: [pause:1.5]\nLan: Lời hai.",
    )
    assert [(p["voice"], p["emotion"], p["join"]) for p in role_pause] == [
        ("Alpha", "tram", None),
        ("Alpha", "ke", "voice"),
    ]
    assert "[pause:1.5]" in role_pause[1]["text"]

    leading_pause = jobs.plan_segments(
        "[voice=Alpha] [pause:1.5] [voice=Beta] Câu 1.",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert len(leading_pause) == 1
    assert leading_pause[0]["voice"] == "Beta"
    assert "[pause:1.5]" in leading_pause[0]["text"]

    trailing_pause = jobs.plan_segments(
        "[voice=Alpha] Xin chào. [voice=Beta] [pause:1.5]",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert len(trailing_pause) == 1
    assert trailing_pause[0]["voice"] == "Alpha"
    assert "[pause:1.5]" in trailing_pause[0]["text"]


def test_plan_segments_never_exceeds_400_words_with_mid_paragraph_tags_or_pauses():
    p_pause = jobs.plan_segments(
        "[pause:1.5]\n\n" + " ".join(["chữ"] * 400) + ".",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(p_pause) >= 2
    assert "[pause:1.5]" in p_pause[0]["text"]
    assert all(len(p["text"].split()) <= 400 for p in p_pause)

    p_mid = jobs.plan_segments(
        "[emo:tram:0.9] " + " ".join(["từ"] * 398) + ". " + " ".join(["chữ"] * 400) + ".",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(p_mid) >= 3
    assert all(p["emotion"] == "tram" and abs(p["intensity"] - 0.9) < 1e-3 for p in p_mid)
    assert all(len(p["text"].split()) <= 400 for p in p_mid)

    p_nested = jobs.plan_segments(
        "[emo:tram:0.9] [emo:nhan:0.5] [emo:hoi:0.6] "
        + " ".join(["từ"] * 395)
        + ". "
        + " ".join(["chữ"] * 400)
        + ".",
        "Alpha",
        split_runs,
        preset="manual",
    )
    assert len(p_nested) >= 3
    assert all(p["emotion"] == "hoi" for p in p_nested)
    assert all(len(p["text"].split()) <= 400 for p in p_nested)


def test_done_job_retains_segments_and_canceled_cleans_up_until_prune(tmp_path):
    def render(request, seg):
        return tone(SR // 2), [{"start": 0.0, "end": 0.5, "text": seg["text"], "voice": seg["voice"]}], []

    store, mgr, _ = make_manager(tmp_path, render, jobs_max=1)
    plan = [
        {"voice": "A", "text": "một", "join": None, "emotion": "ke", "intensity": 0.7},
        {"voice": "A", "text": "hai", "join": "paragraph", "emotion": "tram", "intensity": 0.8},
    ]
    jid1 = mgr.submit({"input": "một\n\nhai", "voice": "A"}, plan, None, True)
    mgr.start()
    end = time.time() + 5
    while store.get_job(jid1)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    assert store.get_job(jid1)["status"] == "done"
    assert (tmp_path / "jobs" / jid1 / "seg-0000.wav").is_file()
    assert (tmp_path / "jobs" / jid1 / "seg-0001.json").is_file()

    jid2 = mgr.submit({"input": "ba", "voice": "A"}, [plan[0]], None, True)
    end = time.time() + 5
    while store.get_job(jid2)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr.stop()
    assert not (tmp_path / "jobs" / jid1).exists()
    assert (tmp_path / "jobs" / jid2 / "seg-0000.wav").is_file()
    store.close()


def test_job_manager_view_exposes_segments_with_timings(tmp_path):
    def render(request, seg):
        dur = 1.0 if seg["text"] == "một" else 0.5
        n = int(SR * dur)
        return tone(n), [{"start": 0.0, "end": dur, "text": seg["text"], "voice": seg["voice"]}], []

    store, mgr, _ = make_manager(tmp_path, render)
    plan = [
        {"voice": "A", "text": "một", "join": None, "emotion": "tram", "intensity": 0.8},
        {"voice": "A", "text": "hai", "join": "paragraph", "emotion": "nhanh", "intensity": 0.7},
    ]
    jid = mgr.submit({"input": "x", "voice": "A", "seed": 42, "speed": 1.0}, plan, None, True)
    mgr.start()
    end = time.time() + 5
    while store.get_job(jid)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr.stop()

    v = mgr.view(store.get_job(jid))
    assert len(v["segments"]) == 2
    s0, s1 = v["segments"]
    assert s0["idx"] == 0 and s0["start_s"] == 0.0 and s0["end_s"] == 1.0 and s0["duration_s"] == 1.0
    assert s0["emotion"] == "tram" and s0["intensity"] == 0.8 and s0["seed"] == 42 and s0["speed"] == 1.0
    assert s1["idx"] == 1 and s1["start_s"] == 1.48 and s1["end_s"] == 1.98 and s1["duration_s"] == 0.5
    assert s1["emotion"] == "nhanh"
    store.close()


def test_rerender_segment_renders_only_target_and_preserves_state_on_assemble_error(tmp_path):
    render_calls = []
    state = {"fail_assemble": False, "hid_n": 0}

    def render(request, seg):
        render_calls.append((seg["text"], seg.get("emotion_override"), seg.get("seed"), seg.get("speed")))
        n = SR if seg.get("speed") is None else int(SR / seg["speed"])
        val = 0.25 if seg.get("seed") == 77 else 0.1
        return np.full(n, val, dtype=np.float32), [{"start": 0.0, "end": round(n / SR, 3), "text": seg["text"], "voice": seg["voice"]}], []

    def assemble(request, wav, segments, pauses, subs):
        if state["fail_assemble"]:
            raise RuntimeError("assemble boom")
        state["hid_n"] += 1
        return f"hist-{state['hid_n']}"

    store, mgr, _ = make_manager(tmp_path, render, assemble=assemble)
    plan = [
        {"voice": "A", "text": "đầu", "join": None, "emotion": "ke", "intensity": 0.7},
        {"voice": "A", "text": "cuối", "join": "paragraph", "emotion": "ke", "intensity": 0.7},
    ]
    jid = mgr.submit({"input": "đầu\n\ncuối", "voice": "A"}, plan, None, True)
    mgr.start()
    end = time.time() + 5
    while store.get_job(jid)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr.stop()
    assert len(render_calls) == 2

    state["fail_assemble"] = True
    with pytest.raises(RuntimeError, match="assemble boom"):
        mgr.rerender_segment(jid, 0, emotion="nhanh", seed=77)
    row_after_err = store.get_job(jid)
    assert row_after_err["history_id"] == "hist-1"
    wav0_err, _ = sf.read(str(tmp_path / "jobs" / jid / "seg-0000.wav"), dtype="float32")
    assert np.allclose(wav0_err, 0.1)

    state["fail_assemble"] = False
    upd = mgr.rerender_segment(jid, 0, emotion="nhanh", speed=0.5, seed=77)
    assert len(render_calls) == 4  # 2 initial + 1 failed rerender + 1 succeeded rerender; seg 1 untouched
    assert [c[0] for c in render_calls].count("cuối") == 1
    assert upd["history_id"] == "hist-2"
    assert upd["segments"][0]["emotion"] == "nhanh"
    assert upd["segments"][0]["seed"] == 77
    assert upd["segments"][0]["duration_s"] == 2.0
    assert upd["segments"][1]["start_s"] == 2.48
    wav0_ok, _ = sf.read(str(tmp_path / "jobs" / jid / "seg-0000.wav"), dtype="float32")
    assert np.allclose(wav0_ok, 0.25)
    store.close()


def make_manager(tmp_path, render, assemble=None, **kw):
    store = Store(tmp_path / "studio.db")
    assembled = {}

    def default_assemble(request, wav, segments, pauses, subs):
        assembled["wav"], assembled["segments"] = wav, segments
        return "hist"

    mgr = jobs.JobManager(store, tmp_path / "jobs", render=render, assemble=assemble or default_assemble,
                          webhook_secret=lambda: "s", backoff=(0, 0, 0), start=False, **kw)
    return store, mgr, assembled


def tone(n):
    return np.full(n, 0.1, dtype=np.float32)


def test_resume_skips_existing_segment_files(tmp_path):
    calls = []

    def render(request, seg):
        calls.append(seg["text"])
        return tone(SR), [{"start": 0.0, "end": 1.0, "text": seg["text"], "voice": "A"}], []

    store, mgr, assembled = make_manager(tmp_path, render)
    plan = [{"voice": "A", "text": t, "join": None if i == 0 else "paragraph"} for i, t in enumerate(["a", "b", "c"])]
    jid = store.add_job({"input": "x"}, plan, None, True)
    store.update_job(jid, status="running", segments_done=1)
    d = tmp_path / "jobs" / jid
    d.mkdir(parents=True)
    sf.write(str(d / "seg-0000.wav"), tone(SR), SR, subtype="FLOAT")
    (d / "seg-0000.json").write_text(json.dumps({"segments": [{"start": 0.0, "end": 1.0, "text": "a", "voice": "A"}],
                                                 "pauses": [], "samples": SR}), encoding="utf-8")
    mgr2 = jobs.JobManager(store, tmp_path / "jobs", render=render,
                           assemble=lambda *a: assembled.update(n=len(a[1])) or "hist",
                           webhook_secret=lambda: "s", backoff=(0, 0, 0))
    end = time.time() + 5
    while store.get_job(jid)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr2.stop()
    assert store.get_job(jid)["status"] == "done"
    assert calls == ["b", "c"]
    expected = SR * 3 + 2 * int(SR * 0.48)
    assert assembled["n"] == expected


def test_prune_jobs_keeps_exact_cap_and_removes_old_dirs(tmp_path):
    store, mgr, _ = make_manager(tmp_path, lambda r, s: (tone(10), [], []), jobs_max=2)
    ids = []
    for i in range(4):
        jid = store.add_job({"input": "x"}, [{"voice": "A", "text": "a", "join": None}], None, True)
        store.update_job(jid, status="done", finished_at=time.time() + i)
        d = tmp_path / "jobs" / jid
        d.mkdir(parents=True)
        (d / "leftover.txt").write_text("x")
        ids.append(jid)
    assert mgr.prune_jobs() == 2
    assert [r["id"] for r in store.list_jobs()] == ids[-2:][::-1]
    assert not (tmp_path / "jobs" / ids[0]).exists() and not (tmp_path / "jobs" / ids[1]).exists()
    assert (tmp_path / "jobs" / ids[2]).exists() and (tmp_path / "jobs" / ids[3]).exists()
    store.close()


def test_prune_jobs_skips_active_or_locked_rerender_across_snapshot_race(tmp_path):
    import threading

    render_entered = threading.Event()
    release_render = threading.Event()
    snap_taken = threading.Event()
    phase = {"hook_active": False, "snap_calls": 0}

    def render(request, seg):
        if phase["hook_active"]:
            render_entered.set()
            release_render.wait(5)
        return tone(SR // 2), [{"start": 0.0, "end": 0.5, "text": seg["text"], "voice": seg["voice"]}], []

    store, mgr, _ = make_manager(tmp_path, render, jobs_max=1)
    j1 = mgr.submit({"input": "một", "voice": "A"}, [{"voice": "A", "text": "một", "join": None}], None, True)
    mgr.start()
    end = time.time() + 5
    while store.get_job(j1)["status"] != "done" and time.time() < end:
        time.sleep(0.05)

    j2 = mgr.submit({"input": "hai", "voice": "A"}, [{"voice": "A", "text": "hai", "join": None}], None, True)
    end = time.time() + 5
    while store.get_job(j2)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr.stop()

    # Re-create j1 as an older done job alongside j2 so j1 is past jobs_max=1
    j1_b = store.add_job({"input": "cũ", "voice": "A"}, [{"voice": "A", "text": "cũ", "join": None}], None, True)
    store.update_job(j1_b, status="done", finished_at=store.get_job(j2)["finished_at"] - 10, history_id="hist-old")
    (tmp_path / "jobs" / j1_b).mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp_path / "jobs" / j1_b / "seg-0000.wav"), tone(SR // 2), SR, subtype="FLOAT")
    (tmp_path / "jobs" / j1_b / "seg-0000.json").write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 0.5, "text": "cũ", "voice": "A"}], "pauses": [], "samples": SR // 2}),
        encoding="utf-8",
    )

    orig_active_ids = mgr._active_ids

    def hooked_active_ids():
        ids = orig_active_ids()
        if phase["hook_active"]:
            phase["snap_calls"] += 1
            if phase["snap_calls"] == 1:
                snap_taken.set()
                assert render_entered.wait(5)
        return ids

    mgr._active_ids = hooked_active_ids
    phase["hook_active"] = True

    prune_out = {}

    def run_prune():
        prune_out["removed"] = mgr.prune_jobs()

    t_prune = threading.Thread(target=run_prune)
    t_prune.start()
    assert snap_taken.wait(5)
    rr_out = {}

    def run_rerender():
        rr_out["view"] = mgr.rerender_segment(j1_b, 0, emotion="nhanh")

    t_rr = threading.Thread(target=run_rerender)
    t_rr.start()
    assert render_entered.wait(5)
    release_render.set()
    t_prune.join(5)
    t_rr.join(5)

    assert prune_out["removed"] == 0
    assert rr_out["view"]["id"] == j1_b
    assert rr_out["view"]["segments"][0]["emotion"] == "nhanh"
    assert store.get_job(j1_b) is not None
    assert (tmp_path / "jobs" / j1_b / "seg-0000.wav").is_file()
    store.close()


def test_store_update_failure_in_failure_handler_marks_job_failed(tmp_path, caplog, monkeypatch):
    def render(request, seg):
        raise RuntimeError("render exploded")

    store, mgr, _ = make_manager(tmp_path, render)
    orig_fail = store.fail_job
    raised = {"done": False}

    def flaky_fail(jid, error, finished_at):
        if not raised["done"]:
            raised["done"] = True
            raise RuntimeError("sqlite write failed")
        return orig_fail(jid, error, finished_at)

    monkeypatch.setattr(store, "fail_job", flaky_fail)
    jid = mgr.submit({"input": "x"}, [{"voice": "A", "text": "a", "join": None}], None, True)
    mgr.start()
    end = time.time() + 5
    while time.time() < end:
        row = store.get_job(jid)
        if row["status"] == "failed":
            break
        time.sleep(0.05)
    mgr.stop()
    row = store.get_job(jid)
    assert row["status"] == "failed" and row["finished_at"] is not None
    assert raised["done"] and "job worker failed" in caplog.text
    store.close()


def test_cancel_during_single_segment_render_cannot_be_overwritten_by_done(tmp_path):
    import threading

    started = threading.Event()
    release = threading.Event()

    def render(request, seg):
        started.set()
        release.wait(5)
        return tone(10), [], []

    store, mgr, assembled = make_manager(tmp_path, render)
    jid = mgr.submit({"input": "x"}, [{"voice": "A", "text": "a", "join": None}], None, True)
    mgr.start()
    assert started.wait(5)
    assert mgr.cancel(jid) == "canceled"
    release.set()
    end = time.time() + 5
    while time.time() < end and store.get_job(jid)["status"] != "canceled":
        time.sleep(0.05)
    time.sleep(0.1)  # allow any erroneous late done transition to appear
    mgr.stop()
    assert store.get_job(jid)["status"] == "canceled"
    assert "wav" not in assembled
    store.close()


def test_canceled_queued_job_never_renders_when_worker_claims(tmp_path):
    calls = []

    def render(request, seg):
        calls.append(seg["text"])
        return tone(10), [], []

    store, mgr, _ = make_manager(tmp_path, render)
    jid = mgr.submit({"input": "x"}, [{"voice": "A", "text": "a", "join": None}], None, True)
    assert mgr.cancel(jid) == "canceled"
    mgr.start()
    time.sleep(0.3)
    mgr.stop()
    assert calls == []
    row = store.get_job(jid)
    assert row["status"] == "canceled"
    assert not store.claim_job(jid), "a canceled row must fail the atomic queued-only claim"
    store.close()


def test_restart_requeues_running_jobs(tmp_path):
    store, mgr, _ = make_manager(tmp_path, lambda r, s: (tone(10), [], []))
    jid = store.add_job({"input": "x"}, [{"voice": "A", "text": "a", "join": None}], None, True)
    store.update_job(jid, status="running")
    jobs.JobManager(store, tmp_path / "jobs", render=lambda r, s: (tone(10), [], []),
                    assemble=lambda *a: "h", webhook_secret=lambda: "s", start=False)
    assert store.get_job(jid)["status"] == "queued"


def test_webhook_sign_and_retry_logic():
    body = b'{"a":1}'
    assert webhook.sign("k", body).startswith("sha256=") and len(webhook.sign("k", body)) == 7 + 64
    sent, slept = [], []

    def post(url, data, headers, timeout):
        sent.append((url, data, headers))
        return 500 if len(sent) < 3 else 200

    rec = webhook.deliver("http://x", {"event": "job.done"}, "k", backoff=(1, 4, 16), sleep=slept.append, post=post)
    assert [r["status"] for r in rec] == [500, 500, 200] and slept == [1, 4]
    assert sent[0][2]["X-TQD-Signature"] == webhook.sign("k", sent[0][1])

    def always_down(*a):
        raise ConnectionError("down")

    rec = webhook.deliver("http://x", {}, "k", backoff=(0, 0, 0), sleep=lambda s: None, post=always_down)
    assert len(rec) == 3 and all(r["error"] for r in rec)


# ---- config ----
def test_webhook_secret_generated_once_and_persisted(monkeypatch, tmp_path):
    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    s1 = config.ensure_webhook_secret()
    assert len(s1) >= 32 and config.ensure_webhook_secret() == s1 and config.load().webhook_secret == s1
    assert config.load().history_max == 500 and config.load().jobs_max == 100


def _facts(**kw):
    base = Facts(
        os="Windows", arch="AMD64", python="3.12.0", torch_version="2.8.0", torch_cuda="12.8",
        cuda_available=True, gpu_name="RTX 3060", vram_total_gb=12.0, nvidia_smi=True,
        driver_version="570.0", ram_total_gb=32.0, ram_avail_gb=20.0, disk_free_gb=100.0,
        ffmpeg="ffmpeg", port=8765, port_state="free", model_present=True,
    )
    return replace(base, **kw)


def test_install_merges_user_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("TQD_VOICESTUDIO_HOME", str(tmp_path))
    for name in ("HF_HOME", "VIZIPVOICE_MODEL_DIR", "VIZIPVOICE_VOICES_DIR"):
        monkeypatch.delenv(name, raising=False)
    config.save(config.Config(default_voice="Nhã-Uyên", library_dir="X:/lib", webhook_secret="sec",
                              history_max=7, device="cpu", fp16=False, max_streams=1, num_step=24, port=9000))
    monkeypatch.setattr(install.doctor, "collect", lambda cfg: _facts())
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "")
    assert install.run(Namespace(no_asr=True, no_smoke=True, voices=None, yes=False)) == 0
    cfg = config.load()
    assert (cfg.default_voice, cfg.library_dir, cfg.webhook_secret, cfg.history_max) == ("Nhã-Uyên", "X:/lib", "sec", 7)
    assert (cfg.num_step, cfg.port) == (24, 9000)
    assert (cfg.device, cfg.fp16, cfg.max_streams) == ("cuda", True, 4)


def test_merge_recommended_only_touches_doctor_fields():
    cur = config.Config(default_voice="X", library_dir="L", webhook_secret="S", history_max=3, port=1)
    rec = config.Config(device="cuda", fp16=True, max_streams=4, default_voice="DEFAULT")
    out = config.merge_recommended(cur, rec)
    assert (out.default_voice, out.library_dir, out.webhook_secret, out.history_max, out.port) == ("X", "L", "S", 3, 1)
    assert (out.device, out.max_streams) == ("cuda", 4)


def test_rerender_segment_intensity_override_and_inline_emo_tag_sync(tmp_path):
    from vizipvoice_addons import prosody

    seen_calls = []

    def render(request, seg):
        req_emo = request.get("emotion")
        style = (
            seg.get("emotion_override")
            or (req_emo if isinstance(req_emo, str) and req_emo and req_emo != "auto" else None)
            or request.get("style")
            or "auto"
        )
        eff_int = float(
            seg["intensity_override"]
            if seg.get("intensity_override") is not None
            else request.get("intensity", prosody.DEFAULT_INTENSITY)
        )
        clauses = prosody.parse_expressive_script(
            seg["text"],
            default_style=style,
            preset=seg.get("preset") if seg.get("preset") is not None else request.get("preset"),
            intensity=eff_int,
        )
        seen_calls.append(
            {
                "text": seg["text"],
                "clauses": [(cl.text, cl.style, cl.intensity) for cl in clauses],
            }
        )
        n = SR // 2
        return tone(n), [{"start": 0.0, "end": 0.5, "text": seg["text"], "voice": seg["voice"]}], []

    store, mgr, _ = make_manager(tmp_path, render)
    plan = [
        {"voice": "A", "text": "[emo:tram:0.85] Đoạn một.", "join": None, "emotion": "tram", "intensity": 0.85},
        {"voice": "A", "text": "Đoạn hai.", "join": "paragraph", "emotion": "ke", "intensity": 0.7},
    ]
    jid = mgr.submit({"input": "[emo:tram:0.85] Đoạn một.\n\nĐoạn hai.", "voice": "A", "preset": "manual"}, plan, None, True)
    mgr.start()
    end = time.time() + 5
    while store.get_job(jid)["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    mgr.stop()

    # 1. Intensity-only rerender must override inline [emo:tram:0.85] in both rendered prosody and view()
    upd1 = mgr.rerender_segment(jid, 0, intensity=0.25)
    assert upd1["segments"][0]["emotion"] == "tram"
    assert upd1["segments"][0]["intensity"] == pytest.approx(0.25)
    assert seen_calls[-1]["clauses"] == [("Đoạn một.", "tram", 0.25)]

    # 2. Subsequent text-only rerender with new inline intensity pops stale intensity_override
    upd2 = mgr.rerender_segment(jid, 0, text="[emo:nhan:0.95] Đoạn mới.")
    assert upd2["segments"][0]["emotion"] == "nhan"
    assert upd2["segments"][0]["intensity"] == pytest.approx(0.95)
    assert seen_calls[-1]["clauses"] == [("Đoạn mới!", "nhan", 0.95)]

    # 3. Text-only rerender after explicit intensity_override resets back to request default intensity
    mgr.rerender_segment(jid, 0, intensity=0.3)
    upd3 = mgr.rerender_segment(jid, 0, text="Đoạn thuần túy.")
    assert upd3["segments"][0]["intensity"] == pytest.approx(0.7)
    assert seen_calls[-1]["clauses"] == [("Đoạn thuần túy.", "ke", 0.7)]
    store.close()


def test_build_role_run_plan_and_plan_segments_nfd_vietnamese_roles():
    import unicodedata
    from vizipvoice_addons import script_voices

    nfd_script = unicodedata.normalize("NFD", "Hùng: [trầm] Xin chào.\nThảo: [nhấn] Chào anh!")
    nfd_cast = {
        unicodedata.normalize("NFD", "Hùng"): "Alpha",
        unicodedata.normalize("NFD", "Thảo"): "Beta",
    }

    run_plan = jobs.build_role_run_plan(nfd_script, "Alpha", script_voices.split_voice_runs, cast=nfd_cast)
    assert len(run_plan) == 2
    assert run_plan[0][1][0][0] == "Alpha"
    assert run_plan[1][1][0][0] == "Beta"

    plan = jobs.plan_segments(
        "",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
        cast=nfd_cast,
        raw_input=nfd_script,
    )
    assert [(p["voice"], p["emotion"]) for p in plan] == [("Alpha", "tram"), ("Beta", "nhan")]


def test_plan_segments_spaced_pause_tag_respects_400_word_budget():
    from vizipvoice_addons import script_voices

    plan = jobs.plan_segments(
        "[ngắt = 500]\n\n" + " ".join(["từ"] * 399) + ".",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert len(plan) >= 2
    assert "[ngắt = 500]" in plan[0]["text"]
    assert all(len(p["text"].split()) <= 400 for p in plan)


def test_plan_segments_trailing_pause_after_400_word_paragraph_respects_budget():
    from vizipvoice_addons import prosody, script_voices

    plan = jobs.plan_segments(
        " ".join(["từ"] * 400) + ".\n\n[pause:1.5]",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert len(plan) == 2
    assert all(len(p["text"].split()) <= 400 for p in plan)
    assert all(prosody.has_speakable_text(p["text"]) for p in plan)
    assert "[pause:1.5]" in plan[-1]["text"]

    plan_emo = jobs.plan_segments(
        "[emo:tram:0.9] " + " ".join(["từ"] * 399) + ".\n\n[ngắt = 500]",
        "Alpha",
        script_voices.split_voice_runs,
        preset="manual",
    )
    assert len(plan_emo) == 2
    assert all(len(p["text"].split()) <= 400 for p in plan_emo)
    assert all(p["emotion"] == "tram" and abs(p["intensity"] - 0.9) < 1e-3 for p in plan_emo)
    assert "[ngắt = 500]" in plan_emo[-1]["text"]


def test_plan_segments_huge_pauses_coalesced_no_shattering_or_unspeakable():
    from vizipvoice_addons import pauses, prosody, script_voices

    def _total_pause_s(plan_items):
        total = 0.0
        for item in plan_items:
            for kind, val in pauses.split_pauses(item["text"]):
                if kind == "pause":
                    total += float(val)
        return round(total, 3)

    # Trailing 134 x [ngắt = 500] (402 words) after 400-word sentence: no 1-word shattering, no unspeakable segment
    trailing_script = " ".join(["từ"] * 400) + ".\n\n" + " ".join(["[ngắt = 500]"] * 134)
    plan_trail = jobs.plan_segments(
        trailing_script, "Alpha", script_voices.split_voice_runs, preset="manual"
    )
    assert len(plan_trail) == 2
    assert all(len(p["text"].split()) <= 400 for p in plan_trail)
    assert all(prosody.has_speakable_text(p["text"]) for p in plan_trail)
    assert _total_pause_s(plan_trail) == pytest.approx(67.0)

    # Leading 150 x [ngắt = 500] (450 words) before short sentence: stays 1 speakable segment <= 400 words
    lead_short = " ".join(["[ngắt = 500]"] * 150) + "\n\nXin chào mọi người."
    plan_lead_short = jobs.plan_segments(
        lead_short, "Alpha", script_voices.split_voice_runs, preset="manual"
    )
    assert len(plan_lead_short) == 1
    assert len(plan_lead_short[0]["text"].split()) <= 400
    assert prosody.has_speakable_text(plan_lead_short[0]["text"])
    assert _total_pause_s(plan_lead_short) == pytest.approx(75.0)

    # Leading 150 x [ngắt = 500] before 400-word paragraph: 2 segments, no 1-word shattering
    lead_long = " ".join(["[ngắt = 500]"] * 150) + "\n\n" + " ".join(["từ"] * 400) + "."
    plan_lead_long = jobs.plan_segments(
        lead_long, "Alpha", script_voices.split_voice_runs, preset="manual"
    )
    assert len(plan_lead_long) == 2
    assert all(len(p["text"].split()) <= 400 for p in plan_lead_long)
    assert all(prosody.has_speakable_text(p["text"]) for p in plan_lead_long)
    assert _total_pause_s(plan_lead_long) == pytest.approx(75.0)

    # Truly unplaceable consecutive pauses (>400 words even after coalescing) raise ValueError cleanly
    with pytest.raises(ValueError):
        jobs.plan_segments(
            " ".join(["[pause:10]"] * 450) + "\n\nXin chào mọi người.",
            "Alpha",
            script_voices.split_voice_runs,
            preset="manual",
        )
    with pytest.raises(ValueError):
        jobs.plan_segments(
            " ".join(["từ"] * 400) + ".\n\n" + " ".join(["[pause:10]"] * 450),
            "Alpha",
            script_voices.split_voice_runs,
            preset="manual",
        )
    # 395 x [pause:10] leaving < 20 words for a 400-word paragraph raises ValueError instead of shattering
    with pytest.raises(ValueError):
        jobs.plan_segments(
            " ".join(["[pause:10]"] * 395) + "\n\n" + " ".join(["từ"] * 400) + ".",
            "Alpha",
            script_voices.split_voice_runs,
            preset="manual",
        )


def test_plan_segments_resplit_preserves_trailing_pauses_in_last_segment():
    from vizipvoice_addons import pauses, prosody, script_voices

    def _total_pause_s(plan_items):
        total = 0.0
        for item in plan_items:
            for kind, val in pauses.split_pauses(item["text"]):
                if kind == "pause":
                    total += float(val)
        return round(total, 3)

    # Reproducer 1: 380w + 20x[pause:2]\n\n[pause:3] must preserve all 43.0s
    s_380 = " ".join(["từ"] * 380) + ". " + " ".join(["[pause:2]"] * 20) + "\n\n[pause:3]"
    p_380 = jobs.plan_segments(s_380, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert _total_pause_s(p_380) == pytest.approx(43.0)
    assert all(len(seg["text"].split()) <= 400 for seg in p_380)
    assert all(prosody.has_speakable_text(seg["text"]) for seg in p_380)

    # Reproducer 2: 200w + 200x[pause:2]\n\n[pause:3] [pause:3] must preserve all 406.0s
    s_200 = " ".join(["từ"] * 200) + ". " + " ".join(["[pause:2]"] * 200) + "\n\n[pause:3] [pause:3]"
    p_200 = jobs.plan_segments(s_200, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert _total_pause_s(p_200) == pytest.approx(406.0)
    assert all(len(seg["text"].split()) <= 400 for seg in p_200)
    assert all(prosody.has_speakable_text(seg["text"]) for seg in p_200)

    # Open emotion state preserved across re-split alongside trailing pauses
    s_emo = "[emo:tram:0.9] " + " ".join(["từ"] * 379) + ". " + " ".join(["[pause:2]"] * 20) + "\n\n[pause:3]"
    p_emo = jobs.plan_segments(s_emo, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert _total_pause_s(p_emo) == pytest.approx(43.0)
    assert all(seg["emotion"] == "tram" and seg["intensity"] == pytest.approx(0.9) for seg in p_emo)
    assert all(len(seg["text"].split()) <= 400 and prosody.has_speakable_text(seg["text"]) for seg in p_emo)

    # Trailing [/emo] + trailing pauses forcing re-split keeps per-sentence emotions and pauses
    s_close = (
        "[emo:tram:0.9] "
        + " ".join(["từ"] * 200)
        + ". [emo:nhan:0.8] "
        + " ".join(["chữ"] * 180)
        + ". [/emo] "
        + " ".join(["[pause:2]"] * 17)
        + "\n\n[pause:3] [pause:3]"
    )
    p_close = jobs.plan_segments(s_close, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert _total_pause_s(p_close) == pytest.approx(40.0)
    assert [(seg["emotion"], seg["intensity"]) for seg in p_close] == [("tram", 0.9), ("nhan", 0.8)]
    assert all(len(seg["text"].split()) <= 400 and prosody.has_speakable_text(seg["text"]) for seg in p_close)

    # Non-coalesceable [pause:10] spanning last_seg + trailing paragraph forces re-split of 390w
    s_p10 = " ".join(["từ"] * 390) + ". " + " ".join(["[pause:10]"] * 10) + "\n\n" + " ".join(["[pause:10]"] * 5)
    p_p10 = jobs.plan_segments(s_p10, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert _total_pause_s(p_p10) == pytest.approx(150.0)
    assert all(len(seg["text"].split()) <= 400 and prosody.has_speakable_text(seg["text"]) for seg in p_p10)

    # Combined trailing pauses exceeding 400-word limit after coalescing raise ValueError
    with pytest.raises(ValueError):
        jobs.plan_segments(
            " ".join(["từ"] * 20) + ". " + " ".join(["[pause:10]"] * 380) + "\n\n" + " ".join(["[pause:10]"] * 5),
            "Alpha",
            script_voices.split_voice_runs,
            preset="manual",
        )


def test_strip_inline_emo_intensity_semantics_and_redos_linear_time():
    assert jobs._strip_inline_emo_intensity("[emo: tram : 0.85 ] Xin chào.") == "[emo:tram] Xin chào."
    assert jobs._strip_inline_emo_intensity("[emo: cao trào : .9 ] Chốt!") == "[emo:cao trào] Chốt!"
    assert jobs._strip_inline_emo_intensity("[emo:unknown:0.8] [emo:  :0.5]") == "[emo:unknown:0.8] [emo:  :0.5]"

    n = 24000
    for payload in (
        "[emo:" + " " * n + ":1",
        "[emo:a" + " " * n + ":1",
        "[emo:tram:1" + " " * n + "x]",
        "[emo:a" + ":1" * (n // 2),
        "[emo: a : " * 2400,
    ):
        t0 = time.perf_counter()
        out = jobs._strip_inline_emo_intensity(payload)
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in _strip_inline_emo_intensity: {dt:.4f}s"
        assert out == payload


def test_plan_segments_trailing_pause_preserves_punctuation_and_resplit():
    from vizipvoice_addons import pauses, prosody, script_voices

    def _total_pause_s(plan_items):
        total = 0.0
        for item in plan_items:
            for kind, val in pauses.split_pauses(item["text"]):
                if kind == "pause":
                    total += float(val)
        return round(total, 3)

    for script in (
        "Bạn khỏe không [pause:2.0]?\n\n[pause:1.0]",
        "Bạn khỏe không [pause:2.0]?   \n\n[pause:1.0]",
    ):
        plan = jobs.plan_segments(script, "Alpha", script_voices.split_voice_runs)
        assert len(plan) == 1
        assert "?" in plan[0]["text"], plan
        assert _total_pause_s(plan) == pytest.approx(3.0)

    # 380w + [pause:2.0]?\n\n[pause:3.0] preserves "?" and total 5.0s
    s_380_q = " ".join(["từ"] * 380) + " [pause:2.0]?\n\n[pause:3.0]"
    p_380_q = jobs.plan_segments(s_380_q, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert len(p_380_q) == 1
    assert "?" in p_380_q[-1]["text"]
    assert _total_pause_s(p_380_q) == pytest.approx(5.0)
    assert all(len(seg["text"].split()) <= 400 for seg in p_380_q)

    # 380w + 20x[pause:2]?\n\n[pause:3] forces re-split across 400w boundary while keeping "?" & 43.0s
    s_resplit_q = " ".join(["từ"] * 380) + " " + " ".join(["[pause:2]"] * 20) + "?\n\n[pause:3]"
    p_resplit_q = jobs.plan_segments(s_resplit_q, "Alpha", script_voices.split_voice_runs, preset="manual")
    assert len(p_resplit_q) == 2
    assert "?" in p_resplit_q[-1]["text"]
    assert _total_pause_s(p_resplit_q) == pytest.approx(43.0)
    assert all(len(seg["text"].split()) <= 400 and prosody.has_speakable_text(seg["text"]) for seg in p_resplit_q)

    # Linear-time ReDoS check on _extract_trailing_pauses at N=24000
    n = 24000
    for payload in (
        "Xin chào " + "[" + " " * n + "?",
        "Xin chào " + "[a" * (n // 2) + "?",
        "Xin chào [pause:1.0]" + " " * n + "?",
    ):
        t0 = time.perf_counter()
        jobs._extract_trailing_pauses(payload)
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in _extract_trailing_pauses: {dt:.4f}s"


