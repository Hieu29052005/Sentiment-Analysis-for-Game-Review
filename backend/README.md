# Demo phân tích cảm xúc review game

Chạy các lệnh sau từ thư mục chứa `roberta_run/` và `Sentiment-Analysis-for-Game-Review/`, với môi trường Python 3.12 đã kích hoạt.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r Sentiment-Analysis-for-Game-Review/backend/requirements.txt
python -m uvicorn backend.app:app --app-dir Sentiment-Analysis-for-Game-Review --host 127.0.0.1 --port 8000
```

Backend nạp `model.safetensors`, `config.json`, `tokenizer.json` và `tokenizer_config.json` từ `roberta_run/` khi khởi động. Đặt biến môi trường `ROBERTA_MODEL_DIR` nếu checkpoint nằm ở thư mục khác.

LSTM dùng `lstm_run/model.pt`, `tokenizer.pkl` và `config.json`. XGBoost dùng `xgboost/xgboost_model.json`, `config.json` và [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m). Dùng `HF_TOKEN` chỉ đọc có quyền với EmbeddingGemma hoặc trỏ `EMBEDDINGGEMMA_DIR` đến bản đã tải hợp lệ. Trên Railway, lưu token dưới dạng biến service đã seal.

## Thử trên giao diện web

Trang dùng bố cục, bảng màu và ảnh nền từ [thiết kế Google Stitch](https://stitch.google.com/projects/5832213008054664698). Các nút và trạng thái dự đoán được nối với backend trong `web/review.js`.

Mở [giao diện local](http://127.0.0.1:8000/) khi Uvicorn đã sẵn sàng. Bấm **Dùng ví dụ**, rồi bấm **Phân tích** để gửi review đến `POST /predict` trên cùng địa chỉ.

Để thử review quá dài, chạy `('game ' * 300).Trim() | Set-Clipboard` trong PowerShell, dán nội dung vào ô review và bấm **Phân tích**. Giao diện báo số token thực tế và giữ nguyên nội dung trong ô nhập.

## Hợp đồng cho UI

Gửi `POST /predict` với JSON có trường `text` chứa review tiếng Anh. Trường `model` nhận `roberta`, `lstm` hoặc `xgboost`, mặc định là `roberta`. HTTP 200 trả về `model`, `label` và `scores` cho ba nhãn `mixed`, `negative` và `positive`.

Toàn bộ phần thân JSON của `POST /predict` được giới hạn ở 16 KiB (16.384 byte), bao gồm cả tên trường và ký tự phân cách. Khi vượt mức này, API trả HTTP 413 với `detail.code` là `request_too_large` và `detail.max_bytes` là `16384` trước khi phân tích JSON và đếm token.

RoBERTa và XGBoost giới hạn 256 token theo tokenizer tương ứng. LSTM giới hạn 200 từ, tách theo khoảng trắng. Review quá dài trả HTTP 422 với mã `review_too_long`, độ dài đo được và giới hạn trong `detail.tokens` và `detail.max_tokens`.

Trang web có thể mở trong lúc các mô hình đang nạp ở nền. API trả HTTP 503 với mã `model_loading` nếu mô hình đang nạp hoặc `model_unavailable` nếu mô hình thiếu cấu hình hay nạp thất bại.

Mỗi tiến trình xử lý tối đa 2 dự đoán cùng lúc và cho phép 16 yêu cầu chờ. Khi hàng đợi đầy, API trả HTTP 429 với mã `queue_full` và `Retry-After`. Giao diện giữ review và tự thử lại trong tối đa 3 phút nếu mô hình đang nạp, máy chủ bận hoặc kết nối tạm thời bị gián đoạn. Lỗi dữ liệu và `model_unavailable` được hiển thị ngay.

## Kiểm tra qua HTTP

Trong cửa sổ PowerShell 7 khác, chạy hai request sau khi server đã sẵn sàng.

```powershell
$endpoint = 'http://127.0.0.1:8000/predict'
$review = @{ text = 'I loved the gameplay and would recommend this game.' } | ConvertTo-Json
Invoke-RestMethod -Uri $endpoint -Method Post -ContentType 'application/json' -Body $review

$longReview = @{ text = ('game ' * 300).Trim() } | ConvertTo-Json
$response = Invoke-WebRequest -Uri $endpoint -Method Post -ContentType 'application/json' -Body $longReview -SkipHttpErrorCheck
$response.StatusCode
$response.Content
```

Request đầu trả HTTP 200 và ba điểm. Request thứ hai trả HTTP 422 với `detail.code` là `review_too_long`, số token thực tế trong `detail.tokens` và giới hạn trong `detail.max_tokens`.
