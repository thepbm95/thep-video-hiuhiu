# Kho icon

Hai icon tự vẽ bằng mã, cùng giấy phép với mã nguồn của gói. Mở kho này trước khi định vẽ icon mới: có cái hợp ý cảnh thì dùng lại.

Mỗi video càng ít icon càng tốt. Chỉ thêm khi đúng chỗ đó thật sự vui; bỏ đi mà cảnh không kém vui thì bỏ. Phần mềm của gói chưa tự đặt các icon này, bạn gọi bằng đoạn mã dưới.

| Tên (dùng trong lệnh) | Hình | Hợp cảnh |
|---|---|---|
| `cuoi-nac-ne` | Mặt cười híp mắt, há miệng, hai giọt nước mắt văng ra | Câu đùa, câu chơi chữ, vừa bật mí xong |
| `them-an` | Mặt cười híp mắt, má hồng, nước miếng chảy dài | Hỏi ai mê món này, món vừa ra còn nóng, câu rủ đi ăn |

## Dùng

Cần Python có `numpy`, `opencv-python` (hoặc bản `headless`) và `Pillow`. Chạy từ thư mục gốc của gói:

```python
import sys
sys.path.insert(0, "assets/icon")
from dat import dat

khung = dat(khung, "them-an", t, cx, cy, cao=230)
```

`khung` là ảnh RGB `uint8` dạng (cao, rộng, 3); `t` là số giây từ lúc icon bật ra; `cx`, `cy` là tâm icon; `cao` là chiều cao tính bằng điểm ảnh. Nên đặt cao 175 đến 260 px trên khung 1080 x 1920, trong vùng x 60 đến 960, y 200 đến 1440, không che món, không che chữ.

## Thêm icon mới

1. PNG 600 x 600, nền trong suốt, nét nâu đậm, viền kem kiểu nhãn dán. Tự vẽ bằng mã (chép `icon_them.py` ra sửa), không lấy ảnh trên mạng.
2. Đặt tên không dấu theo ý nghĩa (ví dụ `nong-hoi.png`). `dat()` tự cho nảy; cần chuyển động riêng thì thêm nhánh trong `dat.py`.
3. Thêm một dòng vào bảng trên.
