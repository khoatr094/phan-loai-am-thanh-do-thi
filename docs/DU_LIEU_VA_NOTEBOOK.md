# Dữ liệu và notebook

| Tài nguyên | Liên kết |
| --- | --- |
| V11: âm đơn, đôi, ba và runtime | [Kaggle dataset](https://www.kaggle.com/datasets/f8kinwd/beats-v11-v9-mo-rong-du-lieu) |
| Test chung | [Kaggle dataset](https://www.kaggle.com/datasets/f8kinwd/test-chung-input-usc) |
| OOD Train/Val | [Kaggle dataset](https://www.kaggle.com/datasets/f8kinwd/ood-train-val-640) |
| BEATs | [Kaggle notebook](https://www.kaggle.com/code/f8kinwd/beats-v11) |
| CNN4 | [Kaggle notebook](https://www.kaggle.com/code/boyluong/cnn4-a-nh-n) |
| ResCNN | [Kaggle notebook](https://www.kaggle.com/code/boyluong/rescnn-a-nh-n) |
| Tổng hợp đánh giá | [Kaggle notebook](https://www.kaggle.com/code/f8kinwd/t-ng-h-p-nh-gi) |
| Mã nguồn và tài nguyên ứng dụng | [Kaggle dataset](https://www.kaggle.com/datasets/f8kinwd/ma-nguon-ung-dung) |

Các liên kết do nhóm cung cấp; chưa gắn ID Saved Version cố định trong gói này.
Khi tái lập, dùng phiên bản notebook và dữ liệu khớp với các checkpoint trong manifest.

UrbanSound8K (Salamon và cộng sự): nhóm chọn bảy lớp, giữ `salience = 1` theo metadata
tác giả — âm mục tiêu nổi bật. ESC-50 (Piczak): 20 loại ngoài bảy lớp mục tiêu.

| Thành phần | Train | Val | Test |
| --- | ---: | ---: | ---: |
| Âm đơn | 2.596 | 388 | 331 |
| Âm đôi | 10.500 | 2.100 | 2.100 |
| Âm ba | 17.500 | 3.500 | 3.500 |
| Tổng thuộc lớp | 30.596 | 5.988 | 5.931 |
| OOD | 480 | 160 | 160 |

Chia nguồn trước khi trộn: Train fold 2–9, Val fold 1, Test fold 10; đối chiếu fsID và hash.
Mỗi đoạn một kênh, 16 kHz, 4 giây; thiếu thì đệm 0, không lặp ABAB.
Âm đôi cân RMS hoạt động, dịch vị trí theo bước 20 ms và có chồng lấn.
Âm ba: 50% âm đơn đã chuẩn hóa + 50% cụm đôi đã chuẩn hóa; không chia đều ba nguồn.
Mẫu trộn tái sử dụng nguồn, không tương đương các bản ghi độc lập mới.
Chính sách trộn khi chuẩn bị dữ liệu có recipe/offset; bộ trộn tương tác trong ứng dụng
nhận tệp người dùng và tỷ lệ, không thay thế pipeline tạo tập dữ liệu.

Test chung gồm 6.091 WAV: 5.931 thuộc lớp và 160 OOD. Chỉ waveform được đưa vào mô hình;
đáp án chấm và số nhãn thật không phải đầu vào. Dữ liệu âm thanh không nằm trong repo này.
