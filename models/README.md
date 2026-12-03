# Trọng số ngoài Git

Tải gói `TRONG_SO_UNG_DUNG.zip` từ bộ bàn giao hoặc phần dữ liệu ứng dụng Kaggle,
rồi chạy ở thư mục có `app.py`:

```bash
python tools/prepare_models.py --zip /duong/dan/TRONG_SO_UNG_DUNG.zip
python tools/check_package.py --with-models
```

Script chỉ lấy đúng năm tệp trong `configs/model_manifest.json` và kiểm tra kích thước,
SHA-256 trước khi đưa vào `models/`. Trọng số BEATs phải là checkpoint epoch 12 đã chốt;
không thay bằng trọng số tiền huấn luyện gốc. Nếu tải từ Kaggle, giải nén gói nguồn ứng dụng
để tìm `TRONG_SO_UNG_DUNG.zip` hoặc thư mục `models/` tương ứng.
Không commit trọng số, dữ liệu âm thanh hoặc lịch sử người dùng vào repo.
