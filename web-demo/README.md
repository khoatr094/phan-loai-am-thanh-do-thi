---
title: Phân loại âm thanh đô thị
emoji: 🎧
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
---

Ứng dụng Gradio dùng đúng giao diện bản bàn giao và ba mô hình CNN4, ResCNN, BEATs V11 epoch 12. Có tải tệp, ghi âm, trộn hai/ba nguồn, chọn mô hình, xuất CSV và cảnh báo OOD. Máy chủ tự suy luận bằng CPU, không phụ thuộc máy cá nhân.

Chạy Docker từ thư mục này:

```sh
docker build -t urban-sound-demo .
docker run --rm -p 7860:7860 urban-sound-demo
```

Mở http://localhost:7860 để thử. `models/` trong gói đầy đủ chứa đủ trọng số; ứng dụng kiểm tra SHA-256 trước khi khởi động. Không dùng checkpoint khác để thay thế.

Triển khai Hugging Face: chạy `python tools/deploy_hf.py` và đăng nhập bằng lời nhắc ẩn. Script tạo Docker Space, tải mã nguồn và đúng năm tệp mô hình, rồi chờ trạng thái RUNNING. Mặc định Space private; thêm `--public` nếu cần chia sẻ demo công khai. Tài khoản cần có quyền tạo Space chạy Docker; dịch vụ có thể yêu cầu gói trả phí. Không nhập token vào chat.

Triển khai Render: đẩy mã trong thư mục này vào repo riêng, dùng Blueprint `render.yaml`. Vì Git không chứa các checkpoint lớn, cần tải `TRONG_SO_WEB.zip` lên nơi lưu trữ HTTPS rồi đặt đường dẫn tải trực tiếp ở `MODEL_BUNDLE_URL`. URL phải trả ZIP, không phải trang xem file. Máy chủ xác minh năm tệp bằng SHA-256. Nếu build từ gói đầy đủ có sẵn `models/`, không cần biến này. Blueprint khai báo `2c-4g` (4 GB RAM), có tính phí; kiểm tra gói và giá trong tài khoản trước khi tạo dịch vụ. [Cấu hình máy chủ Render](https://render.com/docs/compute-plans).

`PORT` mặc định 7860. Có thể đặt cả `DEMO_USERNAME` và `DEMO_PASSWORD` để giới hạn người xem. Không đưa mật khẩu/token vào mã nguồn.

Lịch sử chỉ thuộc phiên trình duyệt hiện tại; làm mới trang sẽ mất lịch sử. CSV và nghe lại vẫn dùng được trong phiên. Bộ demo chỉ chạy một tác vụ suy luận tại một thời điểm; người dùng khác cần chờ. Micro cần HTTPS trên web và quyền của trình duyệt. Tệp tải lên tối đa 32 MB; thời lượng tối đa 15 phút theo ứng dụng cũ. CPU có thể chậm với tệp dài và chế độ real time.

Thư mục tạm và kết quả không phải bộ lưu trữ lâu dài. Không tải dữ liệu nhạy cảm lên demo công khai. Bản gốc và trọng số trong workspace không bị sửa.

Kiểm thử cục bộ và trạng thái triển khai nằm ở `../../deliverables/WEB_DEMO_DOC_LAP/`.
