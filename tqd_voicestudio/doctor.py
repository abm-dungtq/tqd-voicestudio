"""Machine analysis (doctor): collect facts, recommend a config, print a report."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace

from tqd_voicestudio import daemon, paths
from tqd_voicestudio.config import Config

_PKG_SPEC = "tqd-voicestudio[import] @ git+https://github.com/abm-dungtq/tqd-voicestudio@v1.0.0"

BENCH_TEXT = (
    "Đọc sách là một thói quen tốt, nhưng ngày càng ít người duy trì được trong "
    "nhịp sống hiện đại, khi điện thoại chiếm gần hết thời gian rảnh."
)


@dataclass
class Facts:
    os: str
    arch: str
    python: str
    torch_version: str
    torch_cuda: str | None
    cuda_available: bool
    gpu_name: str | None
    vram_total_gb: float | None
    nvidia_smi: bool
    driver_version: str | None
    ram_total_gb: float
    ram_avail_gb: float
    disk_free_gb: float
    ffmpeg: str | None
    port: int
    port_state: str  # "free" | "tqd" | "other"
    model_present: bool
    mps_available: bool = False
    cpu_cores: int = 0


@dataclass
class Check:
    level: str  # ok | warn | error
    message: str
    fix: str = ""


@dataclass
class SetupProfile:
    tier: str  # cuda-mismatch | remote-client | cuda-high | cuda-mid | cuda-low | apple-mps | cpu-only
    label: str
    summary: str
    install_package_cmd: str
    install_models_cmd: str
    recommended_steps: list[str]
    asr_recommended: bool
    remote_recommended: bool
    expected_speed: str
    notes: list[str]


def _driver_version() -> tuple[bool, str | None]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        line = out.stdout.strip().splitlines()
        return True, (line[0].strip() if out.returncode == 0 and line else None)
    except (subprocess.SubprocessError, OSError):
        return True, None


def _disk_free_gb() -> float:
    target = paths.home()
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free / 1024**3


def _port_state(cfg: Config) -> str:
    info = daemon.health(cfg)
    if info is not None and "voices" in info:
        return "tqd"
    if info is not None:
        return "other"
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", cfg.port))
        return "free"
    except OSError:
        return "other"


def collect(cfg: Config) -> Facts:
    import psutil
    import torch

    cuda = bool(torch.cuda.is_available())
    gpu_name = vram = None
    if cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    smi, driver = _driver_version()
    mem = psutil.virtual_memory()
    return Facts(
        os=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        torch_version=torch.__version__,
        torch_cuda=torch.version.cuda,
        cuda_available=cuda,
        gpu_name=gpu_name,
        vram_total_gb=vram,
        nvidia_smi=smi,
        driver_version=driver,
        ram_total_gb=mem.total / 1024**3,
        ram_avail_gb=mem.available / 1024**3,
        disk_free_gb=_disk_free_gb(),
        ffmpeg=shutil.which("ffmpeg"),
        port=cfg.port,
        port_state=_port_state(cfg),
        model_present=(paths.model_dir() / "checkpoint-1860000.pt").is_file(),
        mps_available=bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        cpu_cores=os.cpu_count() or 0,
    )


def recommend(f: Facts, base: Config) -> tuple[Config, list[Check]]:
    cfg = replace(base)
    checks: list[Check] = []
    forced = os.environ.get("VIZIPVOICE_DEVICE", "").strip().lower()
    if forced in {"cpu", "cuda", "mps"}:
        # Explicit env override wins over auto-detection (useful on CI/VMs where
        # a GPU is visible but not usable, e.g. MPS in virtualized macOS runners).
        cfg.device = forced
        cfg.fp16 = forced == "cuda" and bool(f.cuda_available)
        if forced == "cuda":
            cfg.max_streams = 4 if (f.vram_total_gb or 0) >= 10 else 2
        else:
            cfg.max_streams = 1
        checks.append(Check("ok", f"VIZIPVOICE_DEVICE={forced}: ép thiết bị theo biến môi trường"))
    elif f.os == "Darwin":
        # macOS: never CUDA/NVIDIA advice. Apple Silicon with MPS → experimental mps.
        if f.arch == "arm64" and f.mps_available:
            cfg.device, cfg.fp16, cfg.max_streams = "mps", False, 1
            checks.append(Check(
                "warn",
                "Apple Silicon: dùng MPS (GPU) — TÍNH NĂNG THỬ NGHIỆM. "
                'MPS lỗi thì đặt device = "cpu" trong config.toml',
            ))
        else:
            cfg.device, cfg.fp16, cfg.max_streams = "cpu", False, 1
            checks.append(Check(
                "warn",
                "macOS không có MPS khả dụng: chạy CPU, chậm. "
                "Đo tốc độ bằng: tqd-voicestudio doctor --bench",
            ))
    elif f.cuda_available and (f.vram_total_gb or 0) >= 6:
        vram = f.vram_total_gb
        cfg.device, cfg.fp16 = "cuda", True
        cfg.max_streams = 4 if vram >= 10 else 2
        checks.append(Check("ok", f"GPU {f.gpu_name} {vram:.0f} GB"))
    elif f.cuda_available and (f.vram_total_gb or 0) >= 4:
        cfg.device, cfg.fp16, cfg.max_streams = "cuda", True, 1
        checks.append(Check("warn", "VRAM thấp, chỉ chạy 1 luồng"))
    elif f.cuda_available:
        cfg.device, cfg.fp16, cfg.max_streams = "cpu", False, 1
        checks.append(Check("warn", "VRAM dưới 4 GB, chuyển sang CPU"))
    elif f.nvidia_smi and f.torch_cuda is None:
        cfg.device, cfg.fp16, cfg.max_streams = "cpu", False, 1
        checks.append(Check(
            "error",
            f"Máy có GPU NVIDIA (driver {f.driver_version}) nhưng PyTorch là bản CPU",
            f"uv tool install --reinstall --python 3.12 --torch-backend=auto {_PKG_SPEC}",
        ))
    elif f.nvidia_smi:
        cfg.device, cfg.fp16, cfg.max_streams = "cpu", False, 1
        checks.append(Check(
            "error",
            f"PyTorch CUDA {f.torch_cuda} không chạy được với driver {f.driver_version}",
            "Cập nhật driver NVIDIA mới nhất, hoặc cài lại với --torch-backend=auto",
        ))
    else:
        cfg.device, cfg.fp16, cfg.max_streams = "cpu", False, 1
        checks.append(Check(
            "warn",
            "Không có GPU NVIDIA: chạy CPU, chậm. Đo tốc độ bằng: tqd-voicestudio doctor --bench",
        ))
    if f.disk_free_gb < 3:
        checks.append(Check("error", f"Ổ đĩa còn {f.disk_free_gb:.1f} GB, cần ít nhất 3 GB"))
    if f.ram_total_gb < 8:
        checks.append(Check("warn", f"RAM {f.ram_total_gb:.0f} GB, khuyến nghị ≥ 8 GB"))
    if f.ffmpeg is None:
        fix = {
            "Windows": "winget install --id Gyan.FFmpeg -e",
            "Linux": "sudo apt install ffmpeg",
            "Darwin": "brew install ffmpeg",
        }.get(f.os, "Cài ffmpeg và thêm vào PATH")
        checks.append(Check("warn", "Thiếu ffmpeg: chỉ xuất được wav", fix))
    if f.port_state == "other":
        checks.append(Check(
            "warn", f"Cổng {f.port} đang bị chương trình khác dùng",
            f"Sửa port trong {paths.config_path()}",
        ))
    if not f.model_present:
        checks.append(Check("warn", "Chưa có model", "tqd-voicestudio install"))
    return cfg, checks


_LABELS = {"ok": "[OK]", "warn": "[CẢNH BÁO]", "error": "[LỖI]"}


def analyze_hardware(f: Facts, rec: Config, checks: list[Check]) -> SetupProfile:
    """Classify machine hardware and return a tailored setup workflow."""
    forced = os.environ.get("VIZIPVOICE_DEVICE", "").strip().lower()
    ffmpeg_fix = next((c.fix for c in checks if "ffmpeg" in c.message.lower() and c.fix), "")
    install_auto = f'uv tool install --python 3.12 --torch-backend=auto "{_PKG_SPEC}"'
    install_cpu = f'uv tool install --python 3.12 --torch-backend=cpu "{_PKG_SPEC}"'

    def _with_ffmpeg(steps: list[str]) -> list[str]:
        if ffmpeg_fix:
            return [f"Cài ffmpeg để xuất MP3/Opus/FLAC hoặc trích xuất video: {ffmpeg_fix}", *steps]
        return steps

    if f.os != "Darwin" and f.nvidia_smi and not f.cuda_available and forced not in {"cpu", "mps"}:
        reinstall_cmd = f'uv tool install --reinstall --python 3.12 --torch-backend=auto "{_PKG_SPEC}"'
        reason = (
            "PyTorch hiện tại là bản CPU trong khi máy có GPU NVIDIA."
            if f.torch_cuda is None
            else f"PyTorch CUDA {f.torch_cuda} không tương thích với driver {f.driver_version}."
        )
        return SetupProfile(
            tier="cuda-mismatch",
            label="GPU NVIDIA nhưng PyTorch/Driver chưa khớp",
            summary=f"{reason} Cần khắc phục trước khi tải model.",
            install_package_cmd=reinstall_cmd,
            install_models_cmd="tqd-voicestudio install",
            recommended_steps=_with_ffmpeg([
                f"Cập nhật driver NVIDIA (nếu lỗi tương thích) hoặc cài lại gói CUDA: {reinstall_cmd}",
                "Chạy lại `tqd-voicestudio doctor` để xác nhận hết [LỖI] và nhận `device = \"cuda\"`.",
                "Tải model & kiểm tra 1 câu: `tqd-voicestudio install`.",
                "Đo hiệu năng thực tế: `tqd-voicestudio doctor --bench`.",
            ]),
            asr_recommended=True,
            remote_recommended=False,
            expected_speed="Cần sửa driver/PyTorch CUDA trước để đạt ~1.5–3.5x thời gian thực",
            notes=[
                "Không nên chạy `install` khi CUDA chưa khớp vì sẽ cấu hình nhầm sang CPU.",
                "Nếu cố tình bỏ qua GPU để chạy CPU tạm thời, đặt `VIZIPVOICE_DEVICE=cpu`.",
            ],
        )

    if f.disk_free_gb < 3 or (f.ram_total_gb < 8 and rec.device == "cpu"):
        reasons = []
        if f.disk_free_gb < 3:
            reasons.append(f"ổ đĩa chỉ còn {f.disk_free_gb:.1f} GB (< 3 GB)")
        if f.ram_total_gb < 8 and rec.device == "cpu":
            reasons.append(f"RAM {f.ram_total_gb:.0f} GB (< 8 GB khi chạy CPU)")
        return SetupProfile(
            tier="remote-client",
            label="Máy cấu hình thấp — khuyến nghị chạy Client từ xa",
            summary=f"Chưa đủ tài nguyên cài model cục bộ ({', '.join(reasons)}); nên nối MCP tới máy chủ GPU.",
            install_package_cmd="",
            install_models_cmd="",
            recommended_steps=[
                "Không tải model cục bộ trên máy này để tránh thiếu ổ đĩa hoặc tràn RAM.",
                "Kết nối trực tiếp MCP client (Claude Code / Cursor) tới server GPU qua Tailscale HTTPS `/mcp` (xem `docs/REMOTE.md`).",
                "Nếu chỉ dùng client stdio như Claude Desktop: cài gói mỏng `tqd-voicestudio` và trỏ `VIZIPVOICE_API_URL` + `VIZIPVOICE_API_KEY` sang máy GPU.",
                "Muốn cài cục bộ: giải phóng tối thiểu >= 3 GB ổ trống (khuyến nghị 8 GB) và đảm bảo >= 8 GB RAM.",
            ],
            asr_recommended=False,
            remote_recommended=True,
            expected_speed="Không khuyến nghị chạy cục bộ; dùng server GPU từ xa (~1.5–3.5x)",
            notes=[
                "Đường kết nối khuyến nghị qua Tailscale Serve (`https://<may>.<tailnet>.ts.net/mcp`) không cần tải PyTorch/model trên máy client.",
            ],
        )

    if rec.device == "cuda":
        vram = f.vram_total_gb or 0.0
        if vram >= 10:
            return SetupProfile(
                tier="cuda-high",
                label="GPU NVIDIA mạnh (VRAM >= 10 GB)",
                summary=f"Phần cứng tối ưu ({f.gpu_name or 'CUDA'} {vram:.0f} GB VRAM): bật đầy đủ tính năng v1.0.",
                install_package_cmd=install_auto,
                install_models_cmd="tqd-voicestudio install",
                recommended_steps=_with_ffmpeg([
                    f"Cài gói với CUDA PyTorch: `{install_auto}`",
                    "Kiểm tra môi trường: `tqd-voicestudio doctor`",
                    "Tải model + PhoWhisper ASR + chạy thử: `tqd-voicestudio install` (thêm `--voices vivos --yes` nếu muốn 22 giọng VIVOS)",
                    "Đo tốc độ và cấu hình MCP cho agent: `tqd-voicestudio doctor --bench` và `tqd-voicestudio mcp-config`",
                ]),
                asr_recommended=True,
                remote_recommended=False,
                expected_speed="~2.5–3.5x thời gian thực",
                notes=[
                    "Đủ tài nguyên bật đầy đủ PhoWhisper ASR QC (`quality_check`), `expressive_takes=2..3`, Auto-Miner, gói `--voices vivos`.",
                    f"Khuyến nghị `max_streams = {rec.max_streams}` (fp16=true), phù hợp làm máy chủ Tailscale phục vụ nhiều agent.",
                ],
            )
        if vram >= 6:
            return SetupProfile(
                tier="cuda-mid",
                label="GPU NVIDIA tầm trung (VRAM 6–9 GB)",
                summary=f"Đạt mức khuyến nghị tiêu chuẩn ({f.gpu_name or 'CUDA'} {vram:.0f} GB VRAM) cho chạy cục bộ hằng ngày.",
                install_package_cmd=install_auto,
                install_models_cmd="tqd-voicestudio install",
                recommended_steps=_with_ffmpeg([
                    f"Cài gói với CUDA PyTorch: `{install_auto}`",
                    "Kiểm tra môi trường: `tqd-voicestudio doctor`",
                    "Tải model + PhoWhisper ASR: `tqd-voicestudio install` (hoặc `--no-asr` nếu ổ đĩa còn hạn chế)",
                    "Kiểm tra tốc độ thực tế: `tqd-voicestudio doctor --bench`",
                ]),
                asr_recommended=True,
                remote_recommended=False,
                expected_speed="~1.5–2.5x thời gian thực",
                notes=[
                    f"Giữ `max_streams = {rec.max_streams}` (fp16=true) để tránh tranh chấp VRAM.",
                    "Bật `quality_check` chọn lọc (khi clone giọng hoặc câu quan trọng); giới hạn `expressive_takes <= 2`.",
                ],
            )
        return SetupProfile(
            tier="cuda-low",
            label="GPU NVIDIA VRAM thấp (4–5 GB)",
            summary=f"Chạy được ViZipVoice trên GPU ({f.gpu_name or 'CUDA'} {vram:.0f} GB) nhưng cần tiết kiệm VRAM.",
            install_package_cmd=install_auto,
            install_models_cmd="tqd-voicestudio install --no-asr",
            recommended_steps=_with_ffmpeg([
                f"Cài gói với CUDA PyTorch: `{install_auto}`",
                "Kiểm tra môi trường: `tqd-voicestudio doctor`",
                "Tải model bỏ qua PhoWhisper ASR để tránh tràn VRAM: `tqd-voicestudio install --no-asr`",
                "Chạy thử & đo tốc độ: `tqd-voicestudio doctor --bench`",
            ]),
            asr_recommended=False,
            remote_recommended=False,
            expected_speed="~1.0–1.5x thời gian thực",
            notes=[
                "Giữ `max_streams = 1` (fp16=true) và `expressive_takes = 1`; bỏ PhoWhisper ASR hoặc chỉ nhập transcript thủ công khi clone.",
                "Văn bản dài > 200 từ nên gửi qua job nền (`--job` / `create_job`). Nếu gặp lỗi CUDA OOM, đặt `device = \"cpu\"` trong `config.toml`.",
            ],
        )

    if rec.device == "mps":
        want_asr = f.ram_total_gb >= 16
        models_cmd = "tqd-voicestudio install" if want_asr else "tqd-voicestudio install --no-asr"
        return SetupProfile(
            tier="apple-mps",
            label="Apple Silicon (MPS thử nghiệm)",
            summary=f"Mac Apple Silicon ({f.ram_total_gb:.0f} GB unified RAM): dùng Metal MPS (fp16=false, 1 luồng).",
            install_package_cmd=install_auto,
            install_models_cmd=models_cmd,
            recommended_steps=_with_ffmpeg([
                f"Cài gói qua uv: `{install_auto}`",
                "Kiểm tra môi trường: `tqd-voicestudio doctor`",
                f"Tải model theo mức RAM hợp nhất ({f.ram_total_gb:.0f} GB): `{models_cmd}`",
                "Đo tốc độ thực tế để so sánh MPS vs CPU: `tqd-voicestudio doctor --bench`",
            ]),
            asr_recommended=want_asr,
            remote_recommended=False,
            expected_speed="~0.7–1.5x thời gian thực (tùy chip M1–M4)",
            notes=[
                "MPS là tính năng thử nghiệm (`fp16 = false`, `PYTORCH_ENABLE_MPS_FALLBACK=1`). Nếu gặp lỗi hoặc chậm hơn CPU, sửa `device = \"cpu\"` trong `config.toml`.",
                "Nên bật ASR (`PhoWhisper-small`) từ 16 GB RAM trở lên; máy 8 GB nên dùng `--no-asr`.",
            ],
        )

    return SetupProfile(
        tier="cpu-only",
        label="Chỉ chạy CPU (không có GPU phù hợp)",
        summary=f"Chạy ở chế độ CPU ({f.cpu_cores or '?'} luồng CPU, {f.ram_total_gb:.0f} GB RAM): ưu tiên gói nhẹ.",
        install_package_cmd=install_cpu,
        install_models_cmd="tqd-voicestudio install --no-asr",
        recommended_steps=_with_ffmpeg([
            f"Cài bản PyTorch CPU (tránh tải ~2 GB thư viện GPU thừa): `{install_cpu}`",
            "Kiểm tra cấu hình: `tqd-voicestudio doctor`",
            "Tải model tối giản (bỏ ASR ~926 MB): `tqd-voicestudio install --no-asr`",
            "Đo tốc độ nền: `tqd-voicestudio doctor --bench`",
        ]),
        asr_recommended=False,
        remote_recommended=True,
        expected_speed="~0.15–0.4x thời gian thực (tùy số nhân CPU)",
        notes=[
            "Dùng `--torch-backend=cpu` và `--no-asr` để tiết kiệm ~3 GB ổ đĩa và RAM.",
            "Cân nhắc giảm `num_step = 12` trong `config.toml` để tăng tốc ~25%; bài > 100 từ luôn dùng `--job` / `create_job`.",
            "Nếu sản xuất nội dung dài thường xuyên, khuyến nghị chạy server trên máy GPU và kết nối qua Tailscale (`docs/REMOTE.md`).",
        ],
    )


def print_report(
    f: Facts,
    checks: list[Check],
    cfg: Config,
    file=None,
    profile: SetupProfile | None = None,
) -> None:
    out = file or sys.stdout
    prof = profile or analyze_hardware(f, cfg, checks)
    print("== Máy ==", file=out)
    for key, value in asdict(f).items():
        print(f"  {key}: {value}", file=out)
    print("== Kiểm tra ==", file=out)
    for c in checks:
        print(f"{_LABELS[c.level]} {c.message}", file=out)
        if c.fix:
            print(f"  → {c.fix}", file=out)
    print("== Cấu hình đề xuất ==", file=out)
    print(f"  device: {cfg.device}", file=out)
    print(f"  fp16: {cfg.fp16}", file=out)
    print(f"  max_streams: {cfg.max_streams}", file=out)
    print("== Phân tích phần cứng & Quy trình setup phù hợp ==", file=out)
    print(f"  tier: {prof.tier} ({prof.label})", file=out)
    print(f"  summary: {prof.summary}", file=out)
    print(f"  expected_speed: {prof.expected_speed}", file=out)
    if prof.install_package_cmd:
        print(f"  install_package_cmd: {prof.install_package_cmd}", file=out)
    if prof.install_models_cmd:
        print(f"  install_models_cmd: {prof.install_models_cmd}", file=out)
    for idx, step in enumerate(prof.recommended_steps, 1):
        print(f"  {idx}. {step}", file=out)
    for note in prof.notes:
        print(f"  * {note}", file=out)


def bench(cfg: Config) -> str:
    import httpx

    base = daemon.ensure_server(cfg)
    t0 = time.perf_counter()
    resp = httpx.post(
        f"{base}/v1/audio/speech",
        headers=daemon.auth_headers(cfg),
        json={"input": BENCH_TEXT, "voice": cfg.default_voice,
              "response_format": "wav", "sample_rate": 24000},
        timeout=None,
    )
    elapsed = time.perf_counter() - t0
    if resp.status_code != 200:
        raise RuntimeError(f"bench failed: HTTP {resp.status_code} {resp.text[:200]}")
    import io

    import soundfile as sf

    info = sf.info(io.BytesIO(resp.content))
    audio_s = info.frames / info.samplerate
    return (f"Thời gian: {elapsed:.2f} s | Âm thanh: {audio_s:.2f} s | "
            f"Tốc độ: {audio_s / elapsed:.2f} lần thời gian thực")


def run(args, cfg: Config) -> int:
    facts = collect(cfg)
    rec, checks = recommend(facts, cfg)
    profile = analyze_hardware(facts, rec, checks)
    if args.json:
        print(json.dumps(
            {
                "facts": asdict(facts),
                "checks": [asdict(c) for c in checks],
                "recommended": asdict(rec),
                "profile": asdict(profile),
            },
            ensure_ascii=False, indent=2,
        ))
    else:
        print_report(facts, checks, rec, profile=profile)
    if args.bench:
        print(bench(cfg))
    return 1 if any(c.level == "error" for c in checks) else 0
