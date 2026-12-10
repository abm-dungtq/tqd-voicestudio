# Hướng dẫn agent: sử dụng và clone giọng

## Bắt đầu

Đọc [README](../README.md) để cài đặt, chọn thiết bị và chạy thử; xem [hướng dẫn setup & phân tích phần cứng cho agent](AGENT_SETUP.md) để khảo sát máy và chọn quy trình cài tối ưu, [hướng dẫn CLI và API](TQD_VOICESTUDIO.md) để biết tham số hiện hành, [kết nối MCP](REMOTE.md) nếu agent chạy ở máy khác. `GET /health` và `GET /v1/voices` cho biết server đang dùng có hoạt động và đã nạp giọng nào; không suy diễn từ các tệp trên đĩa hay từ một server khác. Dùng `tqd-voicestudio doctor` (hoặc `--json`) khi cần kiểm tra môi trường.

Các tệp giọng và model là dữ liệu ngoài Git. Không đưa bản ghi, transcript riêng tư, API key hay thông tin cá nhân vào commit; không tải dữ liệu giọng lên dịch vụ hoặc đặt quyền công khai nếu chưa được người dùng cho phép. Trước khi clone, xác nhận người có giọng đã đồng ý và mục đích sử dụng phù hợp giấy phép; không mạo danh. `--consent` hoặc `consent=true` là xác nhận thực tế, không tự đánh dấu khi chưa có cơ sở.

## Tạo giọng

Đây là **zero-shot voice cloning**, không phải train hay fine-tune: model dùng đoạn tham chiếu và lời của chính đoạn đó khi tổng hợp. Giữ nguyên bản ghi gốc và xuất các đoạn thử ra thư mục riêng.

1. Kiểm tra thời lượng, kênh và tần số mẫu bằng `ffprobe`; nghe bản ghi nếu có thể. Chọn 2–3 đoạn ứng viên dài khoảng 3–10 giây: một người nói, rõ tiếng, ít nhạc và nhiễu, không vỡ tiếng, có ranh giới câu tự nhiên và có ngữ điệu phù hợp mục đích. Không mặc định đoạn được máy chọn là tốt nhất.
2. Dùng `ffmpeg` xuất từng đoạn WAV mono riêng, ghi lại thời điểm bắt đầu và kết thúc. Transcript phải khớp chính xác từng đoạn, gồm các từ ở đầu và cuối; ưu tiên đối chiếu bằng nghe hoặc nhờ người nói. ASR là bản nháp, không coi là đã xác minh nếu chưa đối chiếu. Nếu không có transcript đáng tin, nói rõ giới hạn khi báo kết quả.
3. Kiểm tra tên giọng bằng `tqd-voicestudio voices --json` và kiểm tra cả dữ liệu giọng trên đĩa của **đúng server**. Tên chưa có trong danh sách vẫn có thể có tệp từ một server khác hoặc chưa được nạp. Dùng tên ứng viên mới, không `--force`; bảo toàn các bản cũ.
4. Đăng ký bằng `tqd-voicestudio clone NAME AUDIO --text 'lời đúng của AUDIO' --consent`. Thay các đối số bằng tên, đường dẫn và transcript thật; bỏ `--text` chỉ khi chấp nhận server dùng transcript thư viện hoặc ASR theo logic hiện hành. API `POST /v1/voices` và MCP `create_voice` cũng yêu cầu xác nhận đồng ý; chi tiết tại [hướng dẫn API](TQD_VOICESTUDIO.md) và [MCP](REMOTE.md).
5. Kiểm tra phản hồi, nguồn transcript và thời lượng; đối chiếu WAV và TXT đã lưu, sau đó xác nhận giọng được server thực sự sử dụng liệt kê. Giọng tạo ở server này không nhất thiết tự xuất hiện trong bộ nhớ của server khác.

Khi bắt buộc thay giọng đã có: sao lưu đầy đủ WAV, TXT và metadata trước, xác nhận tên đích và chỉ dùng `--force` khi người dùng đã yêu cầu thay thế. Phiên bản server khác nhau có thể xử lý transcript cũ khác nhau: kiểm tra [`enroll_voice`](../vizipvoice_openai_server.py) của **server đang chạy**, truyền transcript mới đã đối chiếu và xác minh kết quả; không giả định một bản sửa trong Git đã được triển khai. Không gửi lại giọng cũ vào tên hiện có chỉ để nạp lại bộ nhớ: thao tác đăng ký có thể ghi đè tệp.

## Đánh giá và chọn ứng viên

- So sánh đúng giọng gốc/phiên bản cũ với từng ứng viên; dùng cùng văn bản, model, tốc độ và các thiết lập xử lý. Kiểm tra đúng ID giọng, tắt cache nếu cần đo lần sinh mới. Chọn nhiều câu: câu dài, câu hỏi, số và hội thoại; cung cấp file từng bản và file nghe liên tiếp có thứ tự rõ ràng.
- Bật `quality_check` trong API speech nếu ASR đã sẵn sàng; ghi `X-QC-Max-CER` và `X-QC-Retries` khi có. CER là ước lượng lỗi ký tự theo ASR, không phải bằng chứng đọc đúng tuyệt đối; header vắng không chứng minh đã kiểm tra. Nghe hoặc nhờ người dùng nghe để phát hiện nuốt chữ, phát âm và ngữ điệu.
- Nếu cần so sánh người nói bằng WavLM, xem [`scripts/eval/eval_tts.py`](../scripts/eval/eval_tts.py): script hiện đo độ giống với **prompt**, không mặc định đo với đoạn giữ riêng. Với phép thử giọng, giữ một đoạn tham chiếu độc lập, không trùng clip tạo giọng; báo cách đo, điều kiện thu và sai lệch có thể xảy ra. Điểm embedding không phải xác suất nhận dạng hay bằng chứng giọng giống gần như tuyệt đối.
- Đo thời lượng và khoảng lặng để hỗ trợ nghe nhịp, nhưng không suy ra tự nhiên hoặc giống người chỉ từ cao độ, khoảng lặng hay một câu. So sánh thêm tốc độ 1,0 và 1,1 nếu phù hợp; ghi rõ mọi bước rút ngắn lặng hoặc xử lý hậu kỳ. `trim_silence` không bảo đảm sửa mọi khoảng ngắt và không tự áp dụng cho lần sinh sau.
- Chọn theo nghe và nhu cầu người dùng, có ghi lý do, sai số và các giới hạn. Nếu không thể nghe, không khẳng định chất lượng âm thanh; đưa tệp để người dùng đánh giá. Chỉ thay giọng chính sau khi có quyết định phù hợp; không xóa ứng viên hoặc bản sao lưu của người dùng ngoài phạm vi được cho phép.

---

## AI Director (v1.0 Expressive Storytelling)

### 1. Tổng quan AI Director (v1.0)

Từ phiên bản **v1.0**, agent có thể đóng vai **đạo diễn giọng đọc (AI Voice Director)** cho các kịch bản kể chuyện, sách nói, YouTube, podcast hoặc tin tức:

1. Khảo sát giọng và kho sắc thái sẵn có qua MCP `list_voices` (hoặc `GET /v1/voices`, CLI `tqd-voicestudio voices --json`), kiểm tra trường `emotions` của từng giọng.
2. Chọn **Preset thể loại (`preset`)** phù hợp ngữ cảnh và biên tập kịch bản bằng hệ thẻ cảm xúc & ngắt nghỉ thống nhất.
3. Thử nghiệm nhanh câu/đoạn ngắn bằng `synthesize_speech` (`preset`, `emotion`, `intensity`, `seed`, `expressive_takes`).
4. Tổng hợp bài dài bằng `create_job` + `job_status`, sau đó rà từng đoạn `segments` và gọi `rerender_job_segment` (hoặc `POST /v1/jobs/{id}/segments/{idx}/rerender`) để đọc lại riêng đoạn chưa đạt mà không phải chạy lại toàn bài.

**Nguyên tắc bảo toàn thanh điệu**: Toàn bộ bộ xử lý sắc thái trong `vizipvoice_addons/prosody.py` giữ cố định `pitch_steps = 0.0` (tuyệt đối không pitch-shift lên clip tham chiếu hay âm thanh đầu ra), nhờ đó bảo toàn 6 thanh điệu tiếng Việt và bản sắc giọng gốc.

### 2. 5 Preset Thể loại (`preset`)

Tham số `preset` nhận một trong 5 giá trị: `story` (mặc định), `youtube`, `podcast`, `news`, `manual`.

| `preset` | Ngữ cảnh sử dụng | `auto_detect` | `speed_scale` | `pause_scale` | `intensity_mult` | Sắc thái tự động (`auto_emotions`) |
|---|---|---|---|---|---|---|
| `story` | Kể chuyện, tiểu thuyết, sách nói | Bật | `0.99` | `1.10` | `1.00` | `hoi`, `nhan`, `tram`, `nhe` |
| `youtube` | YouTube, kiến thức, review (câu mở đầu ≤ 22 từ tự nhận hook `nhanh`) | Bật | `1.03` | `0.88` | `1.05` | `hoi`, `nhan`, `nhanh`, `tram` |
| `podcast` | Podcast, tâm sự, trò chuyện | Bật | `0.96` | `1.15` | `0.95` | `hoi`, `tram`, `nhe`, `nhan` |
| `news` | Tin tức, giải thích, bản tin nhanh | Bật | `1.04` | `0.82` | `0.85` | `hoi`, `nhan`, `nhanh` |
| `manual` | Thủ công — tắt tự đoán, chỉ áp dụng thẻ/tham số agent gắn | Tắt | `1.00` | `1.00` | `1.00` | *(không tự đoán)* |

### 3. 6 Sắc thái cốt lõi (`emotion`) & Bảng Alias

Các sắc thái được nội suy tuyến tính từ `ke` theo cường độ hiệu dụng `min(1.0, intensity * preset.intensity_mult)` (mặc định `intensity = 0.7`, biên `0.0..1.0`). Bảng dưới là thông số mục tiêu ở mức `intensity = 1.0` trong `prosody.py`:

| `emotion` | Vai trò & ngữ cảnh | Nhịp (`speed_mult`) | Âm lượng (`gain_db`) | Nghỉ trước / sau (`ms`) | EQ nhẹ (không pitch-shift) | Alias hỗ trợ (tiếng Việt & tiếng Anh) |
|---|---|---|---|---|---|---|
| `ke` | Kể chuyện tự nhiên (mặc định) | `1.00` | `0.00` | `0 / 200` | Phẳng | `kể`, `ke_chuyen`, `kể_chuyện`, `story`, `neutral`, `default`, `mac_dinh`, `binh_thuong` |
| `tram` | Trầm lắng, chiêm nghiệm, tâm sự | `0.89` | `-0.60` | `240 / 460` | Ấm `+2.5 dB`, presence `-1.0 dB`, cắt nhẹ dải cao `1.5 dB` | `trầm`, `ấm`, `ấm_áp`, `trầm_lắng`, `chiêm_nghiệm`, `tâm_sự`, `calm`, `warm`, `deep`, `contemplative` |
| `nhan` | Nhấn mạnh luận điểm, câu chốt, cao trào | `0.91` | `+2.10` | `300 / 420` | Ấm `+0.5 dB`, sáng rõ presence `+2.8 dB` | `nhấn`, `nhấn_mạnh`, `cao_trào`, `kết_luận`, `chốt`, `emphasis`, `dramatic`, `climax` |
| `hoi` | Câu hỏi tu từ, gợi mở | `0.96` | `+0.40` | `160 / 520` | Presence `+1.2 dB` | `hỏi`, `nghi_vấn`, `tu_tu`, `câu_hỏi_tu_từ`, `question`, `rhetorical` *(lưu ý: `"từ từ"` được loại trừ có chủ đích khỏi bảng gấp ASCII)* |
| `nhanh` | Hook mở đầu, liệt kê hào hứng, sôi nổi | `1.30` | `+1.15` | `0 / 115` | Ấm `-0.5 dB`, presence `+1.5 dB` | `nhanh`, `hào_hứng`, `sôi_nổi`, `tin_tức`, `hook`, `fast`, `brisk`, `excited`, `energetic` |
| `nhe` | Dịu dàng, nhẹ hơi, thì thầm, buồn | `0.78` | `-3.50` | `220 / 480` | Ấm `+1.5 dB`, presence `-2.0 dB`, cắt dải cao `3.5 dB` | `nhẹ`, `nhẹ_nhàng`, `thì_thầm`, `thủ_thỉ`, `buồn`, `dịu`, `soft`, `sad`, `whisper`, `gentle` |

### 4. Cú pháp Thẻ thống nhất & Ngắt nghỉ

1. **Thẻ ngắn tiếng Việt** (dễ viết, giữ trạng thái cho tới khi đổi thẻ khác hoặc đóng bằng `[/emo]`):
   - `[trầm]`, `[nhấn]`, `[hỏi]`, `[nhanh]`, `[nhẹ]`, `[kể]` (và các alias như `[ấm]`, `[cao trào]`, `[thì thầm]`, `[buồn]`, `[hào hứng]`, `[sôi nổi]`).
2. **Thẻ chuẩn có cường độ (`0.0..1.0`, mặc định `0.7`) & đóng vùng**:
   - `[emo:tram]`, `[emo:nhan:0.85]`, có thể lồng nhau và kết thúc bằng `[/emo]` để quay về sắc thái trước đó.
3. **Thẻ ngắt nghỉ (được bảo vệ khỏi `trim_silence` qua `pause_ranges`)**:
   - **Chuẩn chính (giây)**: `[pause:N]` với `0 < N <= 10.0` (hỗ trợ dấu `.` hoặc `,` và hậu tố `s`/`giây`, ví dụ `[pause:1.5]`; ngoài khoảng `(0, 10]` sẽ báo lỗi `400`).
   - **Tương thích ngược (ms)**: `[ngắt=N]`, `[ngat=N]`, `[pause=N]` (được giới hạn trong `80..10000` ms; nếu viết `[ngắt]` không có số sẽ mặc định `380` ms).
4. **Kịch bản nhiều vai & chuyển giọng**:
   - Định dạng `Tên vai: [trầm] lời thoại` (kèm `cast` trong request) hoặc thẻ nội tuyến `[voice=Tên]` / `[giọng=Tên]`.
   - Khi chuyển sang vai/giọng khác, stack sắc thái được reset sạch; trong cùng một vai ở job dài, sắc thái đang mở (chưa gặp `[/emo]`) được truyền tiếp qua ranh giới đoạn văn và các chunk dài.

### 5. Tinh chỉnh nâng cao (`seed`, `expressive_takes`, `quality_check`)

- `seed` (`int >= 0`, mặc định server `666`): cố định ngẫu nhiên để tái lập hoặc thử các biến thể khác nhau của cùng một câu (nhớ đặt `cache=false` khi thử nhiều `seed` trên REST API).
- `expressive_takes` (`1..4`, mặc định `1`): sinh `N` phương án và xếp hạng lại bằng điểm prosody âm học (`compute_prosody_score`) kết hợp kiểm tra CER PhoWhisper nếu bật `quality_check=true`.

### 6. Emotion Bank & Auto-Miner (CLI & REST API)

Nếu giọng có sẵn các clip cảm xúc riêng (`<voice>__<emo>.wav` + `.txt`), engine tự ưu tiên dùng prompt sắc thái tương ứng và tự làm mới fingerprint cache. Kiểm tra `emotions` qua `list_voices` hoặc `GET /v1/voices` trước khi đạo diễn.

- **CLI (`tqd-voicestudio`)**:
  - `tqd-voicestudio say "Xin chào" --preset youtube --emotion nhan --intensity 0.85 -o out.wav`
  - `tqd-voicestudio voice emotions list <voice> [--json]`
  - `tqd-voicestudio voice emotions add <voice> --emotion tram --file clip.wav [--transcript "lời thoại"]`
  - `tqd-voicestudio voice emotions mine <voice> --file source.mp4 --top 3 [--save]`
  - `tqd-voicestudio voice emotions rm <voice> --emotion tram`
- **REST API**:
  - `GET /v1/voices/{name}/emotions`
  - `POST /v1/voices/{name}/emotions` (multipart gồm `emotion`, file trường `audio`, tùy chọn `transcript`; hoặc JSON gồm `emotion`, `candidate_id`/`source_path`, `transcript`)
  - `DELETE /v1/voices/{name}/emotions/{emo}`
  - `POST /v1/voices/{name}/emotions/mine?top=3` (multipart file trường `audio`)

### 7. Quy trình Đạo diễn Long-Form (MCP + Jobs + Retake)

1. **Khảo sát giọng**: gọi `list_voices` để lấy `name` và `emotions`.
2. **Thử giọng ngắn**: gọi `synthesize_speech(text="[nhanh] ... [/emo] [trầm] ...", voice_id=..., preset="youtube", intensity=0.8)` để kiểm tra nhịp và màu giọng.
3. **Chạy job dài**: gọi `create_job(text=kịch_bản, voice_id=..., preset="story", emotion="ke", intensity=0.75, normalize=True)`.
4. **Theo dõi & rà soát đoạn**: gọi `job_status(job_id=...)`; khi `status == "done"`, kiểm tra mảng `segments` (`idx`, `emotion`, `speed`, `seed`, `start_s`, `end_s`, `text`).
5. **Đọc lại đoạn chưa đạt (Retake)**: gọi `rerender_job_segment(job_id=..., segment_index=2, emotion="nhan", intensity=0.85, speed=0.95, seed=777)` (yêu cầu endpoint retake `/v1/jobs/{id}/segments/{idx}/rerender` trên server); audio tổng và phụ đề `.srt`/`.vtt` sẽ được ghép lại tự động.

**Ví dụ kịch bản gắn thẻ**:

- *Kể chuyện / Sách nói (`preset="story"`)*:
  `[trầm] Đêm xuống rất nhanh trên bến sông cũ. [pause:1.2] [hỏi] Có bao giờ bạn tự hỏi điều gì còn ở lại sau những chuyến đi dài? [/emo] [nhấn] Chính khoảnh khắc im lặng ấy mới là câu trả lời. [/emo]`
- *YouTube (`preset="youtube"`)*:
  `[nhanh] Ba lỗi khiến giọng đọc AI nghe bị đều và thiếu cảm xúc là gì? [/emo] [pause:0.8] [ke] Hãy cùng nghe thử sự khác biệt ngay sau đây. [nhấn] Điểm mấu chốt nằm ở nhịp ngắt và độ nhấn từng mệnh đề.`
- *Podcast nhiều vai (`preset="podcast"`, kèm `cast`)*:
  `MC: [nhanh] Chào mừng bạn quay lại với số podcast tối nay! [pause:0.6]`
  `Khach: [tram] Cảm ơn bạn, hôm nay mình muốn kể một câu chuyện rất thật.`
