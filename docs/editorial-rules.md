# Quy tắc biên tập mặc định (Editorial Rules)

Các giới hạn này **nằm trong mã studio**, nên được tự động kiểm tra trước khi dựng video.
Bảng số liệu máy đọc được nằm ở `docs/editorial-rules.json`; bài test `tests/unit/tools/test_luat_nha.py` đảm bảo tệp JSON luôn khớp với hằng số trong mã.

## Giới hạn hiệu ứng & nhịp dựng (máy tự giữ)

| Quy tắc | Giá trị | Nơi trong mã |
|---|---|---|
| Cảnh rung (shake): tối đa mỗi video | 2 | `planning/effects.py` `MAX_SHAKES` |
| Đen trắng nở màu: tối đa mỗi video | 1 | `planning/effects.py` `MAX_BW_REVEALS` |
| Thẻ ảnh nghiêng (polaroid): tối đa mỗi video | 1 | `planning/effects.py` `MAX_POLAROIDS` |
| Đứng hình rồi đẩy vào (freeze_push): tối đa mỗi video | 1 | `planning/effects.py` `MAX_FREEZE_PUSHES` |
| Đổi tốc độ (speed_ramp): tối đa mỗi video | 1 | `planning/effects.py` `MAX_SPEED_RAMPS` |
| Chiếu đi chiếu lại (boomerang): tối đa mỗi video | 1 | `planning/effects.py` `MAX_BOOMERANGS` |
| Màn trập (shutter): tối đa mỗi video | 1 | `planning/effects.py` `MAX_SHUTTERS` |
| Chữ gạch nhấn (marker): tối đa mỗi video, cái sau thành chữ sáng | 2 | `planning/effects.py` `MAX_MARKERS` |
| Thẻ kính (glass_tag): tối đa số cảnh mỗi video | 2 | `planning/effects.py` `MAX_GLASS_TAGS` |
| Hơi nóng (steam): tối đa số cảnh mỗi video | 2 | `planning/effects.py` `MAX_STEAMS` |
| Sticker: tối đa mỗi video | 2 | `planning/effects.py` `MAX_STICKERS` |
| Hai sticker bắt đầu cách nhau ít nhất (ms) | 8000 | `planning/effects.py` `STICKER_GAP_MS` |
| Hai hiệu ứng lớn bắt đầu cách nhau ít nhất (ms) | 5000 | `planning/effects.py` `BIG_EFFECT_GAP_MS` |
| Chuyển cảnh mạnh: tối đa mỗi video (còn lại là chuyển cảnh nhẹ) | 2 | `planning/effects.py` `MAX_STRONG_TRANSITIONS` |
| Các chuyển cảnh nhẹ (không tính vào mức tối đa) | cut, match_cut, dissolve, fade_black, blur | `planning/effects.py` `SOFT_TRANSITIONS` |
| Chữ trên hình: thời gian đọc mỗi từ (ms) | 300 | `planning/effects.py` `READ_MS_PER_WORD` |
| Chữ trên hình: thời gian đọc tối thiểu (ms) | 1000 | `planning/effects.py` `READ_MIN_MS` |
| Câu mở đầu (hook): tối đa số từ | 14 | `planning/schemas.py` `MAX_HOOK_WORDS` |
| Lời đọc: thời gian cho mỗi từ (ms) | 250 | `planning/schemas.py` `VOICEOVER_MS_PER_WORD` |
| Cỡ chữ nhỏ nhất trên video (px) | 48 | `rendering/subtitles.py` `MIN_READABLE_SIZE` |
| Kiểm kỹ thuật: video ngắn nhất (ms) | 13500 | `config.py` `Settings.qc_min_duration_ms` |
| Kiểm kỹ thuật: video dài nhất (ms) | 61500 | `config.py` `Settings.qc_max_duration_ms` |
| Kiểm kỹ thuật: khung đen kéo dài quá mức này là lỗi (ms) | 30 | `config.py` `Settings.qc_black_min_ms` |

## Quy tắc xác thực tên sản phẩm / danh mục

- Tên sản phẩm chỉ hiện trên video khi **chính chữ/lời của clip** chứng minh (chữ in trên hình, lời nói) và khớp danh mục đã duyệt, hoặc khi người dùng đã **xác nhận** cho cảnh đó.
- Mục chưa xác nhận thì **không tự động gắn tên**.
- Khi người dùng bấm "Báo sai" cho một cảnh, nhãn bị báo sai không còn được coi là bằng chứng cho cảnh đó (trừ khi xác nhận lại sau đó). Cảnh bị báo "cắt ghép sai" bị hạ thứ hạng khi tìm cảnh.
- Kiểm chứng trong mã: `planning/prompts.py` và `planning/claims.py`.

## Chính sách âm thanh

- Nếu muốn xuất video **không có nhạc nền** để tự thêm nhạc xu hướng khi đăng lên TikTok/Reels/Shorts, đặt `VIAN_RENDER_SOURCE_AUDIO=mute` và `VIAN_RENDER_ALLOW_SILENT=true` trong `.env` (xem `docs/operations.md`).
- Sticker mặc định chỉ có hình, không phát âm thanh.
