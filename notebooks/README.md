# Notebook của cấu hình báo cáo

1. `01_beats_v11.ipynb`: tinh chỉnh tiếp checkpoint V9 để nhận 1–3 nhãn; cần bộ dữ liệu V11 chứa mã runtime, WAV và baseline V9.
2. `02_cnn4.ipynb`: học CNN4 từ đầu, đầu lớp và đầu đếm nhãn.
3. `03_rescnn.ipynb`: học ResCNN từ đầu theo cùng nguồn và quy tắc trộn.
4. `04_danh_gia_chung.ipynb`: chấm và so sánh dự đoán đã xuất; không huấn luyện lại.

Chạy ba notebook huấn luyện trong các phiên Kaggle GPU riêng. Thêm các Kaggle Input
theo hướng dẫn ngay trong notebook; xem liên kết ở `docs/DU_LIEU_VA_NOTEBOOK.md`.
Notebook đánh giá cần output của hai CNN và gói kết quả BEATs, bao gồm đáp án chấm riêng.
Ba bộ dữ liệu đầu vào không tự thay thế cho gói đáp án/kết quả của bước chấm.

Đây là các tệp notebook nguồn, đã xóa output và số lần chạy; không phải bản Save Version
có minh chứng kết quả. Notebook có mã Python nhúng để chạy độc lập trên Kaggle.
`training/common/` giữ bản mã dễ đọc của pipeline CNN và chấm điểm. Mã CNN trong
notebook là snapshot nhúng; sửa tệp trong `training/common/` không tự sửa snapshot.
