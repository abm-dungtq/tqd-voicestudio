# Hướng dẫn Agent: Yêu cầu phần cứng, Phân tích máy & Quy trình Setup (`v1.0.0`)

Tài liệu này giúp **agent** (Claude Code, Cursor, Antigravity, Codex…) khảo sát phần cứng máy đích trước khi cài đặt, chọn đúng nhánh setup nhẹ và ổn định nhất cho **TQD-VoiceStudio v1.0.0**, đồng thời tránh các lỗi tốn thời gian (tải nhầm PyTorch CUDA trên máy không GPU, tràn VRAM/ổ đĩa, lỗi UTF-8 trên Windows).

> Tham khảo thêm: [README](../README.md) · [CLI & API](TQD_VOICESTUDIO.md) · [Kết nối MCP từ xa qua Tailscale](REMOTE.md) · [Đạo diễn giọng & Clone](AGENT_VOICE_GUIDE.md)

---

## 1. Yêu cầu phần cứng (dựa trên dung lượng & hiệu năng thực đo)

### Chi tiết dung lượng ổ đĩa thực tế

| Thành phần | Dung lượng ước tính | Ghi chú |
|---|---|---|
| Python 3.12 + PyTorch + thư viện (`[import]`) | ~3.5–4.5 GB (CUDA) · ~1.2–1.5 GB (CPU/macOS) | Dùng `--torch-backend=cpu` khi không có GPU NVIDIA để tiết kiệm ~2–3 GB |
| Model `contextboxai/ViZipvoice` (`checkpoint-1860000.pt` + 30 giọng mẫu) | ~245 MB | Bắt buộc khi chạy server cục bộ |
| Vocoder `charactr/vocos-mel-24khz` | ~52 MB | Tự tải lần đầu vào `cache/hf` |
| ASR `vinai/PhoWhisper-small` (tùy chọn) | ~926 MB | Dùng cho `quality_check`, tự nhận dạng khi clone và Auto-Miner; bỏ qua bằng `--no-asr` |
| Gói 22 giọng VIVOS (`--voices vivos`, tùy chọn) | ~12 MB | 17 VIVOS (CC BY-NC-SA 4.0) + 5 DNU-ViSpeech (CC BY-NC 4.0) |
| **Tổng ổ trống cần thiết** | **Tối thiểu 3 GB** (CPU + `--no-asr`) · **Khuyến nghị 8–10 GB** | Chừa thêm dung lượng cho `outputs/`, `jobs/`, `history/`, `voices/` |

### Bảng phân tầng cấu hình phần cứng (6 mức vận hành)

| Tier (`doctor --json`) | Phần cứng (GPU / VRAM / RAM / CPU / OS) | Cấu hình `config.toml` đề xuất | Cài ASR (`PhoWhisper`)? | Tính năng v1.0 khuyên dùng | Tốc độ dự kiến |
|---|---|---|---|---|---|
| `cuda-high` | NVIDIA VRAM **≥ 10 GB** (VD: RTX 3060 12 GB, RTX 3080/4070+); RAM ≥ 16 GB; ổ trống ≥ 10 GB (Windows/Linux) | `device = "cuda"`, `fp16 = true`, `max_streams = 4`, `num_step = 16` | **Có** (mặc định) | Đầy đủ: `quality_check`, `expressive_takes = 2..3`, Auto-Miner, `--voices vivos`, làm máy chủ Tailscale cho nhiều agent | **~2.5–3.5x** thời gian thực *(thực đo RTX 3060 12 GB: bài 2.830 từ → 564,7 s audio trong 200 s kể cả cold start)* |
| `cuda-mid` | NVIDIA VRAM **6–9 GB** (VD: RTX 3060 6 GB, 4060 8 GB); RAM ≥ 16 GB; ổ trống ≥ 8 GB (Windows/Linux) | `device = "cuda"`, `fp16 = true`, `max_streams = 2`, `num_step = 16` | **Có** (bật chọn lọc) | Đọc cảm xúc đa sắc thái, Job nền, Auto-Miner; bật `quality_check` khi clone/câu quan trọng; giữ `expressive_takes <= 2` | **~1.5–2.5x** thời gian thực |
| `cuda-low` | NVIDIA VRAM **4–5 GB**; RAM ≥ 8 GB; ổ trống ≥ 6 GB (Windows/Linux) | `device = "cuda"`, `fp16 = true`, `max_streams = 1`, `num_step = 16` | **Không** (`--no-asr`) | Đọc theo thẻ/preset, giữ `expressive_takes = 1`, nhập transcript thủ công khi clone; bài > 200 từ dùng `--job`; nếu OOM chuyển `device = "cpu"` | **~1.0–1.5x** thời gian thực |
| `apple-mps` | Mac Apple Silicon (M1/M2/M3/M4), RAM hợp nhất **8–16+ GB**; ổ trống ≥ 6 GB (macOS `arm64`) | `device = "mps"` (thử nghiệm), `fp16 = false`, `max_streams = 1` | **Có nếu RAM ≥ 16 GB**; RAM 8 GB dùng `--no-asr` | Chạy cục bộ câu ngắn/trung bình; bắt buộc `tqd-voicestudio doctor --bench` kiểm chứng — nếu MPS lỗi/chậm thì đặt `device = "cpu"` | **~0.7–1.5x** thời gian thực (tùy chip M1–M4) |
| `cpu-only` | Không GPU NVIDIA / Mac Intel; CPU ≥ 4–8 luồng; RAM **≥ 8 GB**; ổ trống ≥ 4 GB | `device = "cpu"`, `fp16 = false`, `max_streams = 1`, cân nhắc `num_step = 12` | **Không** (`--no-asr`) | Cài PyTorch bản CPU (`--torch-backend=cpu`); bài > 100 từ luôn dùng `--job`; ưu tiên nối máy GPU qua Tailscale nếu dùng thường xuyên | **~0.15–0.4x** thời gian thực |
| `remote-client` | Máy yếu: ổ trống **< 3 GB** hoặc (không GPU & RAM **< 8 GB**); mọi OS | Không chạy server cục bộ | **Không** | Nối thẳng MCP client (Claude Code / Cursor) tới server GPU qua Tailscale HTTPS `/mcp` ([REMOTE.md](REMOTE.md)) | Phụ thuộc máy chủ GPU (~1.5–3.5x) |

> **Lưu ý mạng & công cụ nền:** Cần `uv`, kết nối mạng lần đầu tải package/model, và `ffmpeg` để xuất `mp3`/`opus`/`flac` hoặc tách audio từ video `.mp4`/`.mkv`/`.webm` trong Auto-Miner (thiếu `ffmpeg` vẫn đọc và xuất `wav`/`pcm` bình thường).

---

## 2. Phân tích phần cứng trước khi cài (Pre-flight cho Agent)

Agent **nên chạy lệnh khảo sát 1 bước dưới đây TRƯỚC khi gọi `uv tool install`** để biết chính xác OS, CPU, RAM, ổ trống và GPU/driver — tránh tải nhầm ~2–3 GB PyTorch CUDA trên máy không có GPU NVIDIA hoặc cài cục bộ trên máy thiếu ổ đĩa.

### Lệnh khảo sát nhanh 1 bước

**Windows (PowerShell):**

```powershell
[pscustomobject]@{
  OS = [System.Environment]::OSVersion.VersionString
  Arch = $env:PROCESSOR_ARCHITECTURE
  CPUs = [Environment]::ProcessorCount
  RAM_GB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
  FreeDisk_GB = [math]::Round((Get-PSDrive ($PWD.Drive.Name)).Free / 1GB, 1)
  UV = [bool](Get-Command uv -ErrorAction SilentlyContinue)
  FFmpeg = [bool](Get-Command ffmpeg -ErrorAction SilentlyContinue)
  Tailscale = [bool](Get-Command tailscale -ErrorAction SilentlyContinue)
}; if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader } else { "NO_NVIDIA_SMI" }
```

**Linux / macOS (bash):**

```bash
uname -srm; nproc 2>/dev/null || sysctl -n hw.ncpu
df -h "$HOME" | tail -n 1
command -v uv ffmpeg tailscale || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "NO_NVIDIA_SMI"
```

### Cây quyết định ánh xạ sang `profile.tier`

| Kết quả khảo sát trước cài | `profile.tier` | Quyết định cài đặt |
|---|---|---|
| Có server GPU từ xa sẵn URL + API key, hoặc `FreeDisk_GB < 3`, hoặc (`NO_NVIDIA_SMI` trên x86/Windows/Linux & `RAM_GB < 8`) | `remote-client` | **Không cài model cục bộ.** Nối MCP HTTP `/mcp` ([REMOTE.md](REMOTE.md)) hoặc cài gói mỏng làm cầu nối stdio. |
| `OS != macOS` và có `nvidia-smi` (VRAM ≥ 6 GB) | `cuda-high` (≥10 GB) / `cuda-mid` (6–9 GB) | Cài `--torch-backend=auto`, chạy `tqd-voicestudio install` đầy đủ (kèm PhoWhisper ASR). |
| `OS != macOS` và có `nvidia-smi` nhưng VRAM 4–5 GB | `cuda-low` | Cài `--torch-backend=auto`, chạy `tqd-voicestudio install --no-asr`. |
| `OS != macOS` và có `nvidia-smi`, nhưng sau cài `doctor --json` báo `cuda_available: false` | `cuda-mismatch` | **Dừng trước `install`**, sửa theo `checks[i].fix` (cập nhật driver NVIDIA hoặc `uv tool install --reinstall --python 3.12 --torch-backend=auto ...`), rồi chạy lại `doctor`. |
| `macOS` chip `arm64` (Apple Silicon) | `apple-mps` | Cài `--torch-backend=auto`; RAM ≥ 16 GB chạy `install`, RAM 8 GB chạy `install --no-asr`; xong chạy `doctor --bench`. |
| Không có GPU NVIDIA (hoặc VRAM < 4 GB / Mac Intel) và đủ RAM ≥ 8 GB, ổ trống ≥ 3 GB | `cpu-only` | Cài `--torch-backend=cpu` (tiết kiệm ~2 GB), chạy `tqd-voicestudio install --no-asr`. |

Sau khi đã cài gói `tqd-voicestudio`, lệnh **`tqd-voicestudio doctor --json`** tự động chạy phân tích phần cứng và trả về sẵn object `profile` gồm: `tier`, `label`, `summary`, `install_package_cmd`, `install_models_cmd`, `recommended_steps`, `asr_recommended`, `remote_recommended`, `expected_speed`, `notes`.

---

## 3. Quy trình Agent Setup hiệu quả nhất (5 bước chuẩn hóa)

### Bước 1 — Pre-flight phần cứng & chọn nhánh
- Chạy lệnh khảo sát mục 2.
- Nếu đi hướng **Remote MCP Client** (`remote-client`): chỉ cần xin người dùng `<BASE>` (`https://<may>.<tailnet>.ts.net`) và `<KEY>`, kiểm tra `curl <BASE>/health`, rồi cấu hình MCP theo [REMOTE.md](REMOTE.md) và **dừng tại đây** (không tải Python/PyTorch/model).
- Nếu cài cục bộ: chọn nhánh `--torch-backend=auto` (NVIDIA / Apple Silicon) hoặc `--torch-backend=cpu` (CPU-only).

### Bước 2 — Cài điều kiện tiên quyết & gói `tqd-voicestudio` (`v1.0.0`)
1. Cài `uv` nếu thiếu:
   - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Linux/macOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Cài `ffmpeg` nếu thiếu (khuyến nghị trước khi dùng mp3/Auto-Miner):
   - Windows: `winget install --id Gyan.FFmpeg -e`
   - Linux (Debian/Ubuntu): `sudo apt install -y ffmpeg`
   - macOS: `brew install ffmpeg`
3. Cài CLI & server từ tag `v1.0.0` (chọn **1 trong 2** lệnh theo Bước 1):
   ```bash
   # Có GPU NVIDIA hoặc Mac Apple Silicon:
   uv tool install --python 3.12 --torch-backend=auto "tqd-voicestudio[import] @ git+https://github.com/abm-dungtq/tqd-voicestudio@v1.0.0"

   # Không có GPU NVIDIA (CPU-only):
   uv tool install --python 3.12 --torch-backend=cpu "tqd-voicestudio[import] @ git+https://github.com/abm-dungtq/tqd-voicestudio@v1.0.0"
   ```

### Bước 3 — Phân tích phần cứng với `doctor --json`
Chạy (trên Windows luôn bật `PYTHONUTF8=1`):

```powershell
$env:PYTHONUTF8 = "1"
tqd-voicestudio doctor --json
```

Agent kiểm tra 3 trường trong JSON trả về:
1. `checks`: nếu có phần tử `level == "error"` (ví dụ `cuda-mismatch` hoặc thiếu ổ đĩa `< 3 GB`), **dừng ngay**, thực thi lệnh trong `fix` và chạy lại `doctor --json` tới khi hết `error`.
2. `recommended`: xác nhận `device`, `fp16`, `max_streams` khớp với máy.
3. `profile`: đọc `profile.tier`, `profile.install_models_cmd`, `profile.recommended_steps` để quyết định dùng `install` đầy đủ hay `install --no-asr`.

### Bước 4 — Tải model, khởi động & kiểm chuẩn tốc độ (`--bench`)
Thực thi đúng lệnh theo `profile.install_models_cmd`:

```bash
# Tier cuda-high / cuda-mid / apple-mps (>= 16 GB RAM):
tqd-voicestudio install --yes

# Tier cuda-low / cpu-only / apple-mps (8 GB RAM):
tqd-voicestudio install --no-asr --yes

# Tùy chọn thêm gói 22 giọng VIVOS (CC BY-NC-SA 4.0, phi thương mại; cần sự đồng ý giấy phép):
tqd-voicestudio install --voices vivos --yes
```

Sau khi `install` xong, xác minh 2 điểm:
- `tqd-voicestudio doctor --bench` (đo tốc độ sinh 1 câu thực tế; trên Apple Silicon giúp biết nên giữ `mps` hay chuyển `cpu`).
- Nếu chạy chế độ server nền, kiểm tra `curl http://127.0.0.1:8765/health` trả `{"status": "ok", ...}`.

### Bước 5 — Nối MCP cho Agent & Smoke test biểu cảm v1.0
In và gắn cấu hình MCP phù hợp client:

```bash
tqd-voicestudio mcp-config --client claude-code     # hoặc cursor / claude-desktop
```

Chạy smoke test 1 câu có thẻ cảm xúc + `[pause:N]` + `--preset story`:

```bash
tqd-voicestudio say "[trầm] Đêm xuống rất nhanh trên bến sông cũ. [pause:0.8] [nhấn] Và chính khoảnh khắc ấy là điểm mấu chốt." --preset story -o smoke-v1.wav
```

Nếu tạo ra file `smoke-v1.wav` phát được bình thường và `doctor --bench` không báo lỗi, hệ thống đã sẵn sàng để agent vận hành quy trình AI Director trong [AGENT_VOICE_GUIDE.md](AGENT_VOICE_GUIDE.md).

---

## 4. Quy tắc tối ưu & Anti-patterns cho Agent

| Nên làm (Best Practices) | Tránh làm (Anti-patterns) |
|---|---|
| Dùng `synthesize_speech` cho câu ngắn/vài câu; dùng `create_job` + `job_status` cho bài dài (`> 100–300` từ, hoặc trên CPU/VRAM thấp). | Nhồi cả bài viết 1.000+ từ vào `synthesize_speech` (dễ timeout hoặc vượt giới hạn audio inline 8 MB qua HTTP MCP). |
| Luôn đặt `PYTHONUTF8=1` trước các lệnh CLI/Python trên Windows. | Chạy CLI trên Windows console `cp1252` mặc định khiến tiếng Việt có dấu gây `UnicodeEncodeError`. |
| Chạy pre-flight trước, dùng `--torch-backend=cpu` cho máy không có NVIDIA GPU. | Chạy `--torch-backend=auto` mù quáng hoặc tải PyTorch CUDA trên VPS/máy chỉ có CPU làm tốn ~2–3 GB dung lượng vô ích. |
| Tôn trọng giới hạn tài nguyên theo tier: chỉ bật `quality_check=true` và `expressive_takes=2..3` mặc định trên `cuda-high`/`cuda-mid`. | Bật `quality_check=true` + `expressive_takes=4` đồng loạt trên `cuda-low` (4 GB VRAM) hoặc `cpu-only` gây chậm gấp 4–8 lần hoặc OOM. |
| Hỏi và xác nhận chủ giọng đồng ý rõ ràng trước khi truyền `--consent` / `consent=true`. | Tự ý gắn `consent=true` khi chưa được người dùng xác nhận. |
| Tách riêng `TQD_VOICESTUDIO_HOME` và `port` nếu chạy song song bản dev với bản production. | Để hai tiến trình server khác nhau trỏ vào cùng `TQD_VOICESTUDIO_HOME` (xung đột SQLite `studio.db` và `server.pid`) hoặc đụng cổng đang chạy production. |

---

## 5. Bảng khắc phục sự cố cài đặt nhanh

| Triệu chứng | Nguyên nhân phổ biến | Cách xử lý nhanh |
|---|---|---|
| `doctor` báo `GPU NVIDIA ... nhưng PyTorch là bản CPU` (`cuda-mismatch`) | Đã cài nhầm wheel CPU hoặc driver chưa hỗ trợ CUDA 12.x | Cập nhật driver NVIDIA, rồi chạy `uv tool install --reinstall --python 3.12 --torch-backend=auto "tqd-voicestudio[import] @ git+https://github.com/abm-dungtq/tqd-voicestudio@v1.0.0"`. |
| Thiếu `ffmpeg` (chỉ xuất được `wav`, Auto-Miner không đọc `.mp4`) | Chưa cài hoặc chưa vào `PATH` | Cài bằng `winget install --id Gyan.FFmpeg -e` (Win), `sudo apt install ffmpeg` (Linux), `brew install ffmpeg` (macOS) rồi mở shell mới. |
| `UnicodeEncodeError: 'charmap' codec` trên Windows | Terminal dùng encoding `cp1252` | Đặt `$env:PYTHONUTF8 = "1"` trước khi gọi CLI / Python. |
| macOS Apple Silicon báo lỗi kernel hoặc chậm với `mps` | Metal MPS fallback chưa ổn định cho tác vụ cụ thể | Mở `~/.tqd-voicestudio/config.toml`, đổi `device = "cpu"` rồi `tqd-voicestudio stop`. |
| `Cổng 8765 đang bị chương trình khác dùng` | Có dịch vụ khác chiếm cổng `8765` | Đổi `port = 8766` (hoặc cổng trống khác) trong `~/.tqd-voicestudio/config.toml`. |
| Lỗi symlink / timeout khi tải từ Hugging Face trên Windows | Windows không bật Developer Mode hoặc mạng tải song song lỗi | Không cần quyền symlink (code đã dùng copy + `max_workers=1`); thử đặt `HF_HOME` vào ổ còn nhiều dung lượng và chạy lại `tqd-voicestudio install`. |
| Lần gọi MCP/CLI đầu tiên mất 30–120 giây rồi mới phản hồi | Server đang nạp `checkpoint-1860000.pt`, vocoder và warm-up GPU | Bình thường ở cold start; kiểm tra `GET /health` tới khi `"status": "ok"` thay vì gửi lại request liên tiếp. |
