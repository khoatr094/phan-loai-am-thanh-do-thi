# Phân loại âm thanh đô thị bằng học sâu

Ứng dụng Gradio nhận diện một đến ba nhãn trong bảy lớp âm thanh bằng CNN4, ResCNN
và BEATs.

Các lớp: còi xe, trẻ em vui chơi, chó sủa, tiếng súng, búa khoan, còi hú, nhạc đường phố.
Ứng dụng hỗ trợ tải tệp, thu âm, trộn tối đa ba tệp, nghe lại, lưu lịch sử SQLite
và xuất kết quả. BEATs có bộ cảnh báo âm ngoài bảy lớp riêng.

![Ảnh demo](docs/assets/demo.png)

## Cài đặt và chạy

Môi trường bản bàn giao: Python 3.13, PyTorch 2.7.1, Gradio 5.50.0.
`requirements.txt` giữ các phiên bản đã ghi nhận trong môi trường đó;
chưa xác nhận cài mới trên mọi hệ điều hành hoặc mọi biến thể CUDA.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\prepare_models.py --zip C:\duong_dan\TRONG_SO_UNG_DUNG.zip
.venv\Scripts\python.exe tools\check_package.py --with-models
.venv\Scripts\python.exe app.py --no-browser
```

Linux/macOS, dùng `.venv/bin/python` thay cho `.venv\Scripts\python.exe`.
Mở địa chỉ localhost được in ra, mặc định cổng 7870. Có thể chỉ định cổng:
`python app.py --port 7871 --no-browser` hoặc mở `CHAY_UNG_DUNG.bat` sau khi cài đặt trên Windows.
Ứng dụng giữ cấu hình bind `0.0.0.0` của bản bàn giao; khi chỉ chạy trên máy cá nhân
có thể đổi `server_name` trong `app.py` thành `127.0.0.1`.

**Cần cài trọng số trước khi phân loại.** Tải gói trọng số riêng hoặc tài nguyên ứng dụng
ở [Kaggle](https://www.kaggle.com/datasets/f8kinwd/ma-nguon-ung-dung).
Script `prepare_models.py` kiểm tra đúng năm tệp theo SHA-256; không tải tự động.
Nếu đã có thư mục `models/`, đặt nó cạnh `app.py` rồi chạy bước kiểm tra.

## Cách dùng

Chọn mô hình, tải tệp hoặc thu âm rồi chạy phân loại. Giữ chế độ **Tự động** để
mô hình tự chọn số nhãn k. Các chế độ biết trước số lớp chỉ phục vụ đối chiếu thủ công,
không dùng tạo bảng kết quả chính. Không suy ra nhãn từ tên tệp hoặc số tệp đã trộn.

Đầu vào tối đa 900 giây, chuyển mono 16 kHz và xử lý theo cửa sổ 4 giây; thiếu thì đệm 0.
Ứng dụng tạo `cache/` và `outputs/ood_app/` khi chạy. Hai thư mục này không đưa lên Git.

## Kết quả báo cáo

BEATs đạt **87,96% đúng toàn bộ tập nhãn** và **97,12% Micro-F1** trên 5.931 mẫu thuộc lớp.
ResCNN đúng số nhãn cao nhất: **93,95%**. OOD BEATs: 158/160 mẫu phát hiện,
4/5.931 mẫu thuộc lớp bị cảnh báo nhầm.
Test đã được tham khảo trong phát triển, chưa phải holdout mù mới; OOD chưa đánh giá
âm lạ chồng âm mục tiêu. Xem [phương pháp, kết quả và giới hạn](docs/PHUONG_PHAP_VA_KET_QUA.md).

## Dữ liệu và notebook

[Nguồn dữ liệu, số lượng và notebook Kaggle](docs/DU_LIEU_VA_NOTEBOOK.md).
Bốn notebook chính nằm trong [notebooks/](notebooks/README.md), đã xóa output.
Không có dữ liệu âm thanh hoặc trọng số trong gói repo.

## Cấu trúc

```text
app.py                   # Khởi động Gradio
src/                     # Giao diện, xử lý âm, suy luận, SQLite
configs/                 # Cấu hình, danh sách tài nguyên, manifest trọng số
models/README.md         # Cách đặt trọng số ngoài Git
notebooks/               # BEATs, CNN4, ResCNN và đánh giá chung
training/common/         # Mã pipeline CNN và chấm điểm dễ đọc
training/data/           # Mã tái tạo âm đôi/ba và giải thích recipe
tools/                   # Kiểm tra gói và cài trọng số từ ZIP
docs/                    # Dữ liệu, phương pháp, kết quả và hình minh họa
```

Kiểm tra mã nguồn không cần trọng số: `python tools/check_package.py`.
Tệp nguồn bên thứ ba và giấy phép xem [NOTICE.md](NOTICE.md).
