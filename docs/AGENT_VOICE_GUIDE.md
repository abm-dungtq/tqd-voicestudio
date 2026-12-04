# Hướng dẫn agent: sử dụng và clone giọng

## Bắt đầu

Đọc [README](../README.md) để cài đặt, chọn thiết bị và chạy thử; xem [hướng dẫn CLI và API](TQD_VOICESTUDIO.md) để biết tham số hiện hành, [kết nối MCP](REMOTE.md) nếu agent chạy ở máy khác. `GET /health` và `GET /v1/voices` cho biết server đang dùng có hoạt động và đã nạp giọng nào; không suy diễn từ các tệp trên đĩa hay từ một server khác. Dùng `tqd-voicestudio doctor` khi cần kiểm tra môi trường.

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
