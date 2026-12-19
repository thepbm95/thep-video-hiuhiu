# Mô hình tách nền BiRefNet General Lite (kiểu chữ 4 và 5)

Ghi đúng những gì kiểm được; chỗ nào chưa rõ thì ghi "CHƯA RÕ".

## Tóm tắt

- Mã (rembg, onnxruntime): giấy phép MIT.
- Trọng số BiRefNet General Lite (tệp ONNX): **dùng được có điều kiện** (mục 4). Mã và trọng số BiRefNet đều MIT, tác giả README cho dùng thương mại; rủi ro còn: dữ liệu huấn luyện có phần phi thương mại (DIS5K…), và rembg nói trọng số mang giấy phép riêng.
- Câu báo cho người dùng: máy chủ đã trả qua `GET /api/session` ở trường `seg_notice` (kèm `seg_enabled`), và kiểu dữ liệu đã có ở web. **Màn Cài đặt CHƯA hiện câu này ở bản này**: phải kiểm màn Cài đặt hiển thị câu trước khi cho bật `VIAN_SEG_ENABLED`. Câu:
  "Tách nền dùng BiRefNet (MIT, tác giả cho dùng thương mại); dữ liệu huấn luyện có phần phi thương mại — người dùng tự cân nhắc.".
- Studio **không gói kèm** trọng số. Extra `seg` **tắt mặc định** (`VIAN_SEG_ENABLED=false`). Chỉ khi bật và có extra, lần dựng đầu tiên cần tách nền mới tải tệp (khoảng 224 MB) về `data/models/rembg`.

## Nguồn

| Thứ | Nguồn |
|---|---|
| Mô hình gốc | BiRefNet, Zheng Peng và cộng sự, "Bilateral Reference for High-Resolution Dichotomous Image Segmentation" (CAAI AIR 2024). https://github.com/ZhengPeng7/BiRefNet , https://huggingface.co/ZhengPeng7/BiRefNet |
| Tệp ONNX dùng | `BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx`, do rembg đóng ONNX và đặt ở https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx (rembg gọi tên `birefnet-general-lite`) |
| Thư viện tách | rembg 2.0.93 (https://github.com/danielgatis/rembg), onnxruntime 1.31.1 (bản CPU) |
| Ghi công | Xem `NOTICE` ở gốc repo (BiRefNet, rembg; studio không kèm trọng số) |

## Giấy phép, theo từng tầng

1. **Mã rembg**: MIT, bản quyền Daniel Gatis (README rembg).
2. **Mã BiRefNet**: MIT (trang kho và thẻ mô hình Hugging Face).
3. **Trọng số**: README BiRefNet nói được dùng thương mại "nếu tuân theo MIT", nhưng cũng nói các tập dữ liệu huấn luyện (DIS5K, COD10K, CAMO, DUTS, HRSOD, UHRSD, P3M, AIM-500, AM-2k, Human-2k, Distinctions-646, HIM2K...) "có phần phi thương mại / chỉ nghiên cứu" và dữ liệu không nằm trong bản phát hành; ý kiến rằng điều khoản dữ liệu không lan sang người dùng trọng số là đánh giá của tác giả, không phải tư vấn pháp lý. README rembg: "trọng số có giấy phép riêng, độc lập với MIT của rembg; kiểm nguồn trước khi dùng thương mại", và không ghi giấy phép riêng cho `birefnet-general-lite`.
4. Kết luận: **dùng được có điều kiện.** Mã và trọng số BiRefNet đều MIT; tác giả README nói dùng thương mại được.
   - Điều kiện: giữ thông báo MIT và `NOTICE` ở gốc repo; ghi nguồn model; không phân phối lại dữ liệu huấn luyện.
   - Rủi ro còn: dữ liệu huấn luyện có phần phi thương mại (DIS5K…). Lập luận rằng điều khoản dữ liệu không lan sang trọng số là của tác giả, không phải tư vấn pháp lý.
   - Giữ nguyên: tải `.onnx` từ mirror rembg (nguồn tác giả không có `.onnx`) với SHA-256 ghim; `VIAN_SEG_ENABLED` mặc định `false`; chỉ bật khi người dùng đã xem bản dựng thử. Studio để người dùng tự cân nhắc (câu báo ở trên), không bật sẵn.

## Tệp đã tải ở máy này

- Tên tệp: `birefnet-general-lite.onnx` (rembg đặt tên theo phiên làm việc), 224.005.088 byte.
- SHA-256: `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333`
- MD5: `4fab47adc4ff364be1713e97b7e66334` (khớp giá trị rembg ghim trong mã nguồn của nó).
- Bản này là bản đã được tải bằng rembg 2.0.93 ở thư mục dựng thử; lần tải tới cần cho cùng SHA-256 (rembg tự kiểm MD5).

## Cách dùng trong studio

- Bật: đặt `VIAN_SEG_ENABLED=true` trong `.env` và cài extra: `uv sync --inexact --extra ml --extra seg` (không `uv sync` trần).
- Không bật hoặc không có extra: kiểu 4 và 5 không được chọn (mã `seg_disabled`, `seg_extra_missing`), clip được dựng như trước, không nhập rembg, không tải gì.
- Chỗ lưu: tệp mô hình ở `data/models/rembg`, mask đã tách ở `data/cache/seg` (khoá theo cảnh, thời điểm của nguồn, kích thước và phiên bản mô hình).
- Thời gian máy ghi vào `data/cache/seg/timing.json`; ước tính quá 60 giây máy cho mỗi giây video thì không chọn (mã `seg_too_slow`).

## Phương án thay (nếu cần giấy phép rõ ràng)

Chưa tìm được mô hình tách nền nào đã kiểm được giấy phép trọng số rõ ràng cho thương mại và chất lượng đủ dùng cho nhiều loại vật. Ứng viên để cân nhắc, **chưa kiểm và chưa thử**:

- Các mô hình khác rembg liệt kê (`u2net`, `isnet-general-use`, `silueta`...): rembg ghi mỗi trọng số có giấy phép riêng; **chưa mở từng nguồn để kiểm** nên không khẳng định giấy phép nào. Chất lượng mép chưa so với BiRefNet.
- `isnet-general-use` và `bria-rmbg` KHÔNG được dùng trong studio (isnet-general-use: giấy phép trọng số không nêu, dữ liệu huấn luyện chưa xác nhận).
- RMBG-2.0 (BRIA, `bria-rmbg`): trọng số CHỈ phi thương mại (README BiRefNet và rembg đều nói vậy): không dùng.
- Mô hình tự huấn luyện trên dữ liệu có giấy phép rõ: ngoài phạm vi lane này.


## Yêu cầu máy và RAM

- **Cần khoảng 8 GB RAM trống** khi một lần dựng tách nền (kiểu 4 và 5). Mô hình chạy ở **tiến trình phụ** (`rendering/seg_worker.py`, khởi bằng `segmentation.isolated_alphas`): nạp model, tách cả lô khung của một lần cần (một khung dừng, hoặc các khung chính của một cửa sổ chữ), ghi mặt nạ vào bộ nhớ đệm đĩa (khoá giữ nguyên) rồi thoát. RAM đỉnh của tiến trình phụ ~6,0 GB; xong thì trả lại hệ thống (studio chính vẫn nhỏ). Mặc định onnxruntime/rembg đỉnh 11,8 GB.
- Phiên onnxruntime: `enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, tối ưu đồ thị BASIC (`seg_worker.SESSION_OPTIONS`); mặt nạ giống hệt mặc định (lệch tối đa 1/255 trên 4 khung thử). Cỡ vào cố định 1024x1024 (ONNX không có trục động), số luồng không đổi RAM.
- Nếu RAM trống **dưới ngưỡng** `VIAN_SEG_MIN_AVAILABLE_GB` (mặc định 7; 0 = tắt kiểm) thì kiểu 4 và 5 không được chọn (mã `seg_low_memory`, đi qua `seg_feasible`/`unavailable` cùng chỗ với `seg_disabled`, `seg_extra_missing`).
- Một lô chạy quá `VIAN_SEG_WORKER_TIMEOUT_S` (mặc định 600 giây) bị dừng; tiến trình phụ chết hay thiếu mặt nạ cũng vậy: cảnh báo `seg_failed` (mã `seg_worker_timeout` / `seg_worker_died` / `seg_worker_incomplete`), clip dựng như trước, lần dựng không sập.
- Số đo (máy 16 luồng, tiến trình phụ thật, cùng model, 1 khung khởi động + 8 khung): RAM đỉnh tiến trình phụ 5,96 GB (BASIC) / 5,3 GB (DISABLE_ALL); giây mỗi khung 8,1 s (BASIC, máy rảnh trước khi chạy). Mặc định cũ đo lúc máy rảnh: 6,8 s/khung, RAM 11,8 GB (đo tiến trình riêng). Tắt arena chưa thấy chậm rõ nhưng số giây ở các lần sau bị nhiễu do máy bận (xem K3-SO-MAT-NA.md). Mục tiêu <= 4 GB KHÔNG đạt: đỉnh ~6 GB là tensor trung gian 1024x1024 của BiRefNet.
- Đã kiểm với rembg THẬT (2.0.93, onnxruntime 1.31.1, bản khoá trong uv.lock): tiến trình phụ thật, RAM đỉnh **6,07 GB**, **6,3 đến 6,6 giây mỗi khung** (CPU rảnh 5 đến 7 % trước khi đo; lệch +1,8 % RAM so với lớp thay rembg lúc đo trước, 5,96 GB). `SessionOptions` áp thật: arena tắt, mem-pattern tắt, ORT_ENABLE_BASIC (test tích hợp `test_the_real_child_applies_the_low_memory_options_when_rembg_builds_the_session`, đánh dấu `slow`, bỏ qua khi thiếu extra seg hoặc `VIAN_TEST_REMBG_HOME`). DISABLE_ALL khi máy rảnh: 5,4 GB nhưng chậm hơn 12 đến 15 % (7,4 và 8,1 giây so với 6,6 và 7,0 giây của BASIC), vượt ngưỡng 10 % nên giữ BASIC.
- Tệp mô hình: tiến trình phụ gọi lookup của rembg (`REMBG_HOME`) rồi **kiểm SHA-256 ghim** (`segmentation.MODEL_SHA256`, trùng mục "Tệp đã tải ở máy này") TRƯỚC khi nạp trọng số; sai SHA thì thoát mã 5 và lần dựng báo `seg_failed: seg_model_sha256`. rembg 2.0.93 dùng `REMBG_HOME` (biến cũ `U2NET_HOME`, nếu có trên máy, sẽ đè lên và đổi cách xếp thư mục).

- **Thư mục mô hình do studio đặt, không dựa biến máy:** `VIAN_SEG_MODEL_DIR` (`Settings.seg_model_dir`; mặc định `data/models/rembg`) là MỘT chỗ duy nhất; `segmentation.worker_env` đưa nó cho tiến trình phụ làm `REMBG_HOME` và bỏ `U2NET_HOME` khỏi môi trường của tiến trình phụ. Tệp mô hình nằm ở `<thư mục>/models/birefnet-general-lite/birefnet-general-lite.onnx`. Biến `REMBG_HOME`, `U2NET_HOME` của máy không lấn được.
- **Lần tải đầu (đã chạy thật):** thư mục trống, `VIAN_SEG_MODEL_DIR` trỏ vào nó; tiến trình phụ để rembg (pooch) tải từ release chính thức của rembg: https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx (rembg kiểm md5 4fab47ad…, rồi studio kiểm SHA-256 ghim). Kết quả: đúng MỘT tệp `models/birefnet-general-lite/birefnet-general-lite.onnx`, 224.005.088 byte, SHA-256 khớp ghim; không có model khác, `~/.u2net` và `~/.rembg` không đổi. Mất mạng (proxy từ chối kết nối): tiến trình phụ chết, `seg_failed: seg_worker_died`, không để lại tệp .onnx, lần dựng không sập. Test: `tests/integration/rendering/test_seg_download.py` (mất mạng chạy luôn; tải thật cần `VIAN_TEST_ALLOW_DOWNLOAD=1`).
