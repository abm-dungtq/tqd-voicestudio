from dataclasses import replace
import io
import json
from types import SimpleNamespace

from tqd_voicestudio.config import Config
from tqd_voicestudio.doctor import Facts, analyze_hardware, print_report, recommend


def facts(**kw) -> Facts:
    base = Facts(
        os="Windows", arch="AMD64", python="3.12.0", torch_version="2.8.0", torch_cuda="12.8",
        cuda_available=True, gpu_name="RTX 3060", vram_total_gb=12.0, nvidia_smi=True,
        driver_version="570.0", ram_total_gb=32.0, ram_avail_gb=20.0, disk_free_gb=100.0,
        ffmpeg="ffmpeg", port=8765, port_state="free", model_present=True,
    )
    return replace(base, **kw)


def levels(checks):
    return {c.level for c in checks}


def test_12gb_gpu():
    cfg, checks = recommend(facts(), Config())
    assert cfg.device == "cuda" and cfg.max_streams == 4
    assert "error" not in levels(checks)


def test_8gb_gpu():
    cfg, _ = recommend(facts(vram_total_gb=8.0), Config())
    assert cfg.max_streams == 2


def test_5gb_gpu():
    cfg, checks = recommend(facts(vram_total_gb=5.0), Config())
    assert cfg.max_streams == 1 and "warn" in levels(checks)


def test_3gb_gpu_falls_back_to_cpu():
    cfg, _ = recommend(facts(vram_total_gb=3.0), Config())
    assert cfg.device == "cpu"


def test_cpu_torch_on_nvidia_machine():
    _, checks = recommend(
        facts(cuda_available=False, torch_cuda=None, gpu_name=None, vram_total_gb=None), Config()
    )
    errs = [c for c in checks if c.level == "error"]
    assert errs and "--torch-backend=auto" in errs[0].fix


def test_no_gpu():
    cfg, checks = recommend(
        facts(cuda_available=False, nvidia_smi=False, torch_cuda=None, gpu_name=None, vram_total_gb=None),
        Config(),
    )
    assert cfg.device == "cpu" and cfg.fp16 is False and "warn" in levels(checks)


def test_low_disk():
    _, checks = recommend(facts(disk_free_gb=2.0), Config())
    assert "error" in levels(checks)


def test_missing_ffmpeg_fix_per_os():
    _, win = recommend(facts(ffmpeg=None, os="Windows"), Config())
    _, lin = recommend(facts(ffmpeg=None, os="Linux"), Config())
    assert any("winget" in c.fix for c in win)
    assert any("apt" in c.fix for c in lin)


def test_macos_arm64_mps_recommends_mps():
    f = facts(
        os="Darwin", arch="arm64", cuda_available=False, gpu_name=None, vram_total_gb=None,
        nvidia_smi=False, torch_cuda=None, mps_available=True,
    )
    cfg, checks = recommend(f, Config())
    assert cfg.device == "mps" and cfg.fp16 is False and cfg.max_streams == 1
    warns = [c for c in checks if c.level == "warn"]
    assert any("THỬ NGHIỆM" in c.message and 'device = "cpu"' in c.message for c in warns)
    assert not any("NVIDIA" in c.message or "cuda" in c.message.lower() for c in checks)


def test_macos_intel_or_no_mps_recommends_cpu():
    f = facts(
        os="Darwin", arch="x86_64", cuda_available=False, gpu_name=None, vram_total_gb=None,
        nvidia_smi=False, torch_cuda=None, mps_available=False,
    )
    cfg, checks = recommend(f, Config())
    assert cfg.device == "cpu" and cfg.fp16 is False and cfg.max_streams == 1
    assert not any(c.level == "error" for c in checks)
    assert not any("NVIDIA" in c.message for c in checks)


def test_macos_arm64_without_mps_recommends_cpu():
    f = facts(
        os="Darwin", arch="arm64", cuda_available=False, gpu_name=None, vram_total_gb=None,
        nvidia_smi=False, torch_cuda=None, mps_available=False,
    )
    cfg, _ = recommend(f, Config())
    assert cfg.device == "cpu"


def test_missing_ffmpeg_fix_macos():
    _, mac = recommend(facts(ffmpeg=None, os="Darwin"), Config())
    assert any("brew install ffmpeg" in c.fix for c in mac)


def test_collect_includes_mps(monkeypatch):
    import tqd_voicestudio.doctor as doctor

    monkeypatch.setattr(doctor, "_driver_version", lambda: (False, None))
    monkeypatch.setattr(doctor, "_port_state", lambda cfg: "free")
    monkeypatch.setattr(doctor, "_disk_free_gb", lambda: 100.0)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    f = doctor.collect(Config())
    assert f.mps_available is True


def test_env_device_override_cpu_on_macos(monkeypatch):
    monkeypatch.setenv("VIZIPVOICE_DEVICE", "cpu")
    f = facts(
        os="Darwin", arch="arm64", cuda_available=False, gpu_name=None, vram_total_gb=None,
        nvidia_smi=False, torch_cuda=None, mps_available=True,
    )
    cfg, checks = recommend(f, Config())
    assert cfg.device == "cpu" and cfg.fp16 is False
    assert any("VIZIPVOICE_DEVICE" in c.message for c in checks)


def test_env_device_override_mps(monkeypatch):
    monkeypatch.setenv("VIZIPVOICE_DEVICE", "mps")
    cfg, _ = recommend(facts(cuda_available=True), Config())
    assert cfg.device == "mps" and cfg.fp16 is False and cfg.max_streams == 1


def test_no_env_override_by_default(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    cfg, _ = recommend(facts(), Config())
    assert cfg.device == "cuda"


def test_analyze_hardware_cuda_tiers(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    for vram, expected_tier, want_asr, no_asr_flag in [
        (12.0, "cuda-high", True, False),
        (8.0, "cuda-mid", True, False),
        (5.0, "cuda-low", False, True),
    ]:
        f = facts(vram_total_gb=vram)
        cfg, checks = recommend(f, Config())
        prof = analyze_hardware(f, cfg, checks)
        assert prof.tier == expected_tier
        assert prof.asr_recommended is want_asr
        assert prof.remote_recommended is False
        assert "--torch-backend=auto" in prof.install_package_cmd
        assert "@v1.0.0" in prof.install_package_cmd
        assert ("--no-asr" in prof.install_models_cmd) is no_asr_flag


def test_analyze_hardware_apple_mps_ram_tiers(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    for ram_gb, want_asr in [(16.0, True), (8.0, False)]:
        f = facts(
            os="Darwin", arch="arm64", cuda_available=False, gpu_name=None, vram_total_gb=None,
            nvidia_smi=False, torch_cuda=None, mps_available=True, ram_total_gb=ram_gb,
        )
        cfg, checks = recommend(f, Config())
        prof = analyze_hardware(f, cfg, checks)
        assert prof.tier == "apple-mps"
        assert prof.asr_recommended is want_asr
        assert ("--no-asr" in prof.install_models_cmd) is (not want_asr)
        joined = " ".join([prof.summary, *prof.recommended_steps, *prof.notes]).lower()
        assert "nvidia" not in joined and "cuda" not in joined


def test_analyze_hardware_cpu_only(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    f = facts(
        os="Linux", arch="x86_64", cuda_available=False, nvidia_smi=False,
        torch_cuda=None, gpu_name=None, vram_total_gb=None, ram_total_gb=16.0, cpu_cores=8,
    )
    cfg, checks = recommend(f, Config())
    prof = analyze_hardware(f, cfg, checks)
    assert prof.tier == "cpu-only"
    assert prof.asr_recommended is False
    assert prof.remote_recommended is True
    assert "--torch-backend=cpu" in prof.install_package_cmd
    assert "--no-asr" in prof.install_models_cmd


def test_analyze_hardware_remote_client_on_low_ram_or_disk(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    f_low_ram = facts(
        cuda_available=False, nvidia_smi=False, torch_cuda=None,
        gpu_name=None, vram_total_gb=None, ram_total_gb=4.0, disk_free_gb=50.0,
    )
    cfg_r, checks_r = recommend(f_low_ram, Config())
    prof_r = analyze_hardware(f_low_ram, cfg_r, checks_r)
    assert prof_r.tier == "remote-client"
    assert prof_r.remote_recommended is True
    assert prof_r.install_package_cmd == ""
    assert prof_r.install_models_cmd == ""

    f_low_disk = facts(disk_free_gb=1.5)
    cfg_d, checks_d = recommend(f_low_disk, Config())
    prof_d = analyze_hardware(f_low_disk, cfg_d, checks_d)
    assert prof_d.tier == "remote-client"
    assert prof_d.remote_recommended is True


def test_analyze_hardware_cuda_mismatch(monkeypatch):
    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    f = facts(cuda_available=False, torch_cuda=None, gpu_name=None, vram_total_gb=None, nvidia_smi=True)
    cfg, checks = recommend(f, Config())
    prof = analyze_hardware(f, cfg, checks)
    assert prof.tier == "cuda-mismatch"
    assert "--reinstall" in prof.install_package_cmd
    assert "@v1.0.0" in prof.install_package_cmd


def test_doctor_run_json_and_report_include_profile(monkeypatch, capsys):
    import tqd_voicestudio.doctor as doctor

    monkeypatch.delenv("VIZIPVOICE_DEVICE", raising=False)
    f = facts(vram_total_gb=12.0, cpu_cores=16)
    monkeypatch.setattr(doctor, "collect", lambda cfg: f)
    rc = doctor.run(SimpleNamespace(json=True, bench=False), Config())
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["facts"]["cpu_cores"] == 16
    assert payload["profile"]["tier"] == "cuda-high"
    assert payload["profile"]["recommended_steps"]
    assert "@v1.0.0" in payload["profile"]["install_package_cmd"]

    buf = io.StringIO()
    cfg, checks = recommend(f, Config())
    print_report(f, checks, cfg, file=buf)
    text = buf.getvalue()
    assert "Phân tích phần cứng & Quy trình setup phù hợp" in text
    assert "cuda-high" in text
