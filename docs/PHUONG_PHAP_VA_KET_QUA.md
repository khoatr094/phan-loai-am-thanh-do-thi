# Phương pháp và kết quả chính

CNN4/ResCNN học từ đầu trên phổ log-Mel 64 dải, có đầu lớp và đầu đếm riêng.
Mô hình tự dự đoán k rồi chọn top-k; không được cấp số nhãn thật.
BEATs dùng 128 dải Mel, 12 khối mã hóa, attention pooling 768 chiều;
chọn một trong 63 tập nhãn để suy ra số nhãn. Trình tự khởi tạo là tiền huấn luyện
→ checkpoint đã học âm đơn/đôi → tinh chỉnh cho 1–3 nhãn.
Bộ cảnh báo OOD học riêng trên đặc trưng BEATs, không phải lớp thứ tám.

| Mô hình | Đúng tập nhãn | Đúng số nhãn | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| CNN4 | 77,32% | 93,88% | 91,95% | 91,89% |
| ResCNN | 75,70% | 93,95% | 91,17% | 91,10% |
| BEATs | 87,96% | 90,12% | 97,12% | 97,12% |

Đánh giá phân loại trên 5.931 mẫu thuộc lớp. Micro/Macro-F1 của BEATs khác nhau
trước làm tròn: 97,12038% và 97,11864%. OOD: phát hiện 158/160 mẫu Test,
cảnh báo nhầm 4/5.931 mẫu thuộc lớp. CNN4/ResCNN không đạt tiêu chí bộ dò trên Val
nên không công bố kết quả OOD Test cho hai bộ dò đó.

Test lịch sử đã được xem trong phát triển; chưa phải tập giữ kín mới. Dữ liệu trộn
có tái sử dụng nguồn, một cách chia tập và một seed. OOD chỉ đánh giá âm lạ xuất hiện riêng,
cùng 20 loại giữa phát triển và Test; chưa xác nhận âm lạ chồng âm mục tiêu.
BEATs chọn epoch 12 tại giới hạn 12; early stopping chưa kích hoạt.
Kết quả so sánh các cấu hình hoàn chỉnh, không tách riêng đóng góp của từng thành phần.

## Biểu đồ gốc

![CNN4](assets/cnn4_learning_curves.png)
![ResCNN](assets/rescnn_learning_curves.png)
![BEATs](assets/beats_learning_curves.png)

Ảnh giữ nguyên từ đầu ra chạy mô hình. CNN4/ResCNN có loss và Exact trên Val;
ảnh BEATs chỉ có BCE Train/Val, không có đường accuracy.
