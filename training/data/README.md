# Tái tạo âm trộn theo công thức đã báo cáo

`mix_audio.py` được giữ nguyên từ `CODE_TRON_AM.py` trong gói minh chứng luận văn.
Đầu vào là NumPy array mono 16 kHz, đủ cửa sổ 64.000 mẫu (4 giây).

- `mix_pair(a, b, recipe)`: tái tạo âm đôi bằng vị trí, độ dài và gain đã lưu;
  gain bao gồm hệ số giảm đỉnh chung. Đây không phải bộ sinh recipe mới.
- `active_rms(x)`: RMS trên khung hoạt động, mỗi khung 320 mẫu (20 ms).
- `normalize(x)`: đưa RMS hoạt động về 0,1; tín hiệu im lặng bị từ chối.
- `mix_triple(single, pair)`: phối 50/50 giữa âm đơn và cả cụm âm đôi đã cân RMS,
  sau đó giảm chung nếu đỉnh vượt −1 dBFS. Không phải ba nguồn chia đều một phần ba.

Nhãn mẫu trộn là hợp các lớp thành phần. Nguồn phải được chia Train/Val/Test
trước khi tạo hỗn hợp. Chọn ba lớp khác nhau cho mẫu ba và không lấy nguồn chéo tập.
Tệp nguồn và recipe cần tải từ gói dữ liệu đã dẫn trong tài liệu dữ liệu.
Hàm tái tạo yêu cầu recipe hợp lệ: offset, độ dài và cửa sổ phải khớp; không phải API
để nhận trực tiếp các tệp tùy ý của người dùng.
