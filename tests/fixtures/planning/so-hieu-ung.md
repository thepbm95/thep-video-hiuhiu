# Sổ hiệu ứng — AI Video Studio

Ngày 2026-12-19. Mục 1 = đã xem demo và duyệt. Mục 2 = duyệt theo hướng dẫn AI trong studio, chưa xem từng cái.
CÁCH DÙNG SỔ: chọn hiệu ứng theo câu chuyện từng cảnh; đọc cột "Nên dùng khi / Tránh khi / Tối đa" trước khi đặt. Không phải có là dùng.
Quy ước: Mã là đúng chuỗi trong code. "prompt" = hướng dẫn cho AI trong `planning\prompts.py`. "Thiếu ở nguồn" = không có trong code hay tài liệu đã đọc.

## 1. Đã đã duyệt (19/12)

HOÀ TAN DÀI ~1 s — Nên: 2 cảnh liền mạch cùng món/không gian, cùng tông màu hoặc bố cục (múc → chia đĩa); chuyển thời gian (nấu xong → bày lên bàn); đoạn chậm, ấm (canh bốc hơi, mâm cơm gia đình), nhạc calm/warm; mở hoặc kết video. Tránh: tông lệch (lửa cam → đĩa trắng: cắt thẳng); cảnh hành động mạnh (tung chảo); trong đoạn nhịp nhanh; khi chữ quan trọng đang hiện (chồng thành bóng ma); khi lời nói gốc đang nói dở (lời gắn đúng cảnh); cảnh < 2 s; tối đa 2–3 lần/video. Bản 0.3 s bị chê là đột ngột; bản ~1 s đã duyệt.

NHỊP NHANH 0.2 s + 1 cảnh chậm 0.5x + tối dần — Nên: móc 2–3 giây đầu; quy trình nhiều bước có ≥ 8 cảnh KHÁC nhau của cùng món; nhạc vui/nhanh (bright, warm); dồn nhịp trước cảnh khoe món đẹp nhất (cảnh chậm = rót, múc, bốc hơi, tung). Tránh: ít cảnh hoặc cảnh gần trùng; video kể chuyện chậm hoặc có lời thoại (lời bị cắt vụn); nhạc calm; khi cần đọc chữ; tối đa 1 lần/video. Demo: demo-output\tham-khao-2026-12-19\B-nhip-nhanh.mp4 (đã duyệt). Studio chưa có dò phách; demo tự dò bằng ffmpeg+numpy .


18 HIỆU ỨNG ĐỢT 4 (7 CGI: whip, zoom_through, flash_hit, spin, cube_flip, light_leak, lens_warp; 11 ffmpeg: speed_ramp, finish grade, warm_bloom, rack_focus, glass_tag, boomerang, shutter, letterbox, checklist, split_curtain, steam) — đã xem dot4 + so v2, DUYỆT giữ nguyên (kể cả letterbox 44%, split_curtain 400 ms), TRỪ steam bị bỏ (xem dưới). Finish grade (lớp màu hoàn thiện): đang BẬT (`.env` VIAN_RENDER_FINISH_GRADE=true), giữ bật (chỉ thấy rực ở demo B-fin, các clip khác đẹp); "Màu rực" (vivid) giữ nguyên.
ĐÃ BỎ: hơi nóng/khói (steam, mở nắp bốc hơi) và khói 3D Three.js — "nhìn kiểu gì cũng giả". Không đề xuất, không dùng.

## 2. Đang chạy trong studio

### 2.0 Trần cứng trong code

| Giới hạn | Giá trị | Nguồn |
|---|---|---|
| Chuyển cảnh mạnh (mọi kiểu trừ cut, match_cut, dissolve, fade_black, blur) | 2 mỗi video | planning/effects.py MAX_STRONG_TRANSITIONS |
| Hiệu ứng lớn: shake, freeze_push, speed_ramp, boomerang, shutter, bw_reveal, polaroid | Hai hiệu ứng lớn cách nhau ≥ 5 s; từng loại tối đa 1 (shake 2) | effects.py BIG_EFFECT_GAP_MS, MAX_* |
| Sticker | 2 mỗi video, cách nhau ≥ 8 s | effects.py MAX_STICKERS, STICKER_GAP_MS |
| Nhãn kính (glass_tag) | 2 mỗi video | effects.py MAX_GLASS_TAGS |
| Hơi nóng (steam) | ĐÃ BỎ (trước: 2 mỗi video) | effects.py MAX_STEAMS |
| Chữ marker (khối màu quét) | 2 mỗi video | effects.py MAX_MARKERS |
| Chuyển động tối thiểu cho cảnh | 0,8 s | effects.py MIN_MOTION_MS |
| Kiểu chữ "tốn" khi video có chữ của người dùng | 2 kiểu | rendering/look_motion.py USER_EXPENSIVE_LOOKS |

Ghi chú: "Tối đa/video = Không có trần riêng" nghĩa là code không đặt số riêng; chỉ kiểu video (planning/formats.py) cho phép hay không.

### 2.1 Chuyển cảnh (planning/formats.py Transition; rendering/filtergraph.py, cgi_transitions.py)

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| cut | Cắt thẳng | Nối hai cảnh không chuyển tiếp | Mặc định cho đa số mối nối (prompt: đa số là cut) | Khi cần chuyển mềm ở chỗ không đổi cảnh/địa điểm/bước | Không giới hạn (chuyển mềm) | planning/formats.py; rendering/filtergraph.py |
| match_cut | Cắt nối nhịp | Cắt thẳng khớp hình giữa hai cảnh | Hai cảnh có hình hoặc động tác khớp nhau | Thiếu ở nguồn | Không giới hạn (chuyển mềm) | planning/formats.py; rendering/filtergraph.py |
| dissolve | Mờ chồng | Cảnh sau hiện dần, chồng lên cảnh trước (xfade fade) | Theo mục 1 (hoà tan dài ~1 s, đã duyệt). Hoà tan được vẽ dài ~1 s (config render_long_dissolve_ms); các chuyển xfade khác giữ render_dissolve_ms | Cảnh nhịp nhanh; tông lệch nhau (cắt thẳng) | Không giới hạn (chuyển mềm) | rendering/filtergraph.py (XFADE_TRANSITIONS) |
| fade_black | Tối dần rồi sáng | Tối về đen rồi sáng lại sang cảnh sau | Chuyển thời gian hoặc kết đoạn | Cảnh đang nhịp nhanh | Không giới hạn (chuyển mềm) | rendering/filtergraph.py |
| slide | Trượt ngang | Cảnh sau trượt vào từ phải (slideleft) | Nhanh, vui, dồn dập (prompt) | Cảnh êm, chậm (prompt chọn chuyển mờ) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| zoom | Phóng chuyển cảnh | Phóng vào (zoomin) rồi đổi sang cảnh sau | Đổi quy mô, tiến gần món | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| slide_right | Trượt sang phải | Cảnh sau trượt sang phải (slideright) | Nhanh, vui, dồn dập (prompt) | Cảnh êm, chậm | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| slide_up | Trượt lên trên | Cảnh sau trượt lên (slideup) | Nhanh, vui, dồn dập (prompt) | Cảnh êm, chậm | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| slide_down | Trượt xuống dưới | Cảnh sau trượt xuống (slidedown) | Nhanh, vui, dồn dập (prompt) | Cảnh êm, chậm | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| wipe_left | Quét sang trái | Quét hình sang trái (wipeleft) | Nhanh, dồn dập (prompt: quét) | Cảnh êm, chậm | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| wipe_right | Quét sang phải | Quét hình sang phải (wiperight) | Nhanh, dồn dập (prompt: quét) | Cảnh êm, chậm | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| circle_open | Mở vòng tròn | Vòng tròn mở từ giữa sang cảnh sau (circleopen) | Khoe món hoàn chỉnh; êm (prompt) | Cảnh cần đọc chữ ở giữa khung | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| circle_close | Khép vòng tròn | Khép vòng tròn vào giữa (circleclose) | Kết một đoạn | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| fade_white | Loé trắng chuyển | Loé trắng rồi hiện cảnh mới (fadewhite) | Êm, gợi thèm (prompt) | Cảnh đã sáng gắt | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| blur | Nhoè rồi rõ | Nhoè ngang sang cảnh mới (hblur) | Êm, chậm (prompt) | Thiếu ở nguồn | Không giới hạn (chuyển mềm) | rendering/filtergraph.py |
| radial | Quét xoay tròn | Quét xoay như kim đồng hồ (radial) | Nhanh, dồn dập (prompt) | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| pixelize | Vỡ hạt chuyển | Vỡ ô vuông rồi rõ lại (pixelize) | Nhanh, dồn dập (prompt) | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/filtergraph.py |
| whip | Vụt ngang nhoè | Hình nhoè quất ngang sang cảnh sau (CGI) | Đổi bước dứt khoát (prompt) | Cảnh tĩnh (prompt) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| zoom_through | Phóng xuyên cảnh | Phóng xuyên vào cảnh sau (CGI) | Tiến gần món, đổi quy mô (prompt) | Cảnh rung (prompt) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| flash_hit | Loé sáng ấm | Loé sáng ấm tại điểm cắt (CGI) | Khoảnh khắc bùng nổ (prompt) | Cảnh quá sáng (prompt) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| spin | Xoay tròn cảnh | Xoay tròn sang cảnh sau (CGI) | Chuyển bước đầy năng lượng (prompt) | Cảnh cần ngắm món (prompt) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| cube_flip | Lật khối | Lật khối 3D giữa hai cảnh (CGI) | Đối chiếu hai bước; chuyển phân đoạn (prompt) | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| light_leak | Vệt nắng quét | Vệt sáng ấm phủ khung rồi chuyển cảnh (CGI) | Cần mềm mại (prompt) | Cảnh sáng gắt (prompt) | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| lens_warp | Phồng rồi bung | Phồng rồi bung sang cảnh sau (CGI) | Chuyển phân đoạn (prompt) | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |
| split_curtain | Tách rèm đôi | Hai nửa cảnh tách ra như rèm (CGI) | Chuyển phân đoạn (prompt) | Thiếu ở nguồn | 2 chuyển mạnh chung (MAX_STRONG_TRANSITIONS) | rendering/cgi_transitions.py |

### 2.2 Chuyển động máy (Motion)

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| none | Không chuyển động | Máy đứng yên | Cảnh cần giữ nguyên hình | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| zoom_in | Phóng chậm | Phóng 100 → phần trăm trong code suốt cảnh; có focus thì hướng về focus | Khoe món hoàn chỉnh (prompt: zoom_in hoặc spotlight) | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| zoom_out | Lùi chậm | Lùi chậm từ phóng về 100 % suốt cảnh | Cảnh cần mở rộng dần | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| push_in | Đẩy vào | Đẩy nhanh vào giữa hoặc focus trong 0,6 s đầu rồi giữ | Dẫn mắt vào món bằng focus (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| spotlight | Soi chi tiết | Làm tối viền, giữ sáng vùng tròn tại focus | Khoe một chi tiết; cần focus (prompt) | Cảnh không có điểm nhấn rõ | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| pan_left | Lia trái | Lia chậm sang trái suốt cảnh | Cảnh rộng: không gian quán, bàn tiệc dài (prompt) | Cảnh hẹp, một món | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| pan_right | Lia phải | Lia chậm sang phải suốt cảnh | Cảnh rộng: không gian quán, bàn tiệc dài (prompt) | Cảnh hẹp, một món | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| pan_up | Lia lên | Lia chậm lên trên suốt cảnh | Cảnh rộng theo chiều dọc | Cảnh hẹp | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| pan_down | Lia xuống | Lia chậm xuống dưới suốt cảnh | Cảnh rộng theo chiều dọc | Cảnh hẹp | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| swing | Nghiêng nhẹ | Nghiêng qua lại ±4 độ, một nhịp chậm | Món đẹp và chậm (prompt) | Cảnh nhanh, nhịp dồn | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| shake | Rung | Rung mạnh 0,7 s đầu rồi đứng yên | Cú chạm mạnh, lúc đổ vào chảo nóng, chữ nhấn hook (prompt) | Cảnh chậm, êm (prompt) | 2 (MAX_SHAKES); thuộc hiệu ứng lớn | planning/effects.py; rendering/filtergraph.py |
| freeze_push | Đứng hình rồi phóng | Đứng khung cuối cảnh rồi đẩy vào 130 %, tối đa 1,4 s | Món hoàn chỉnh, cảnh dài từ 1,2 s (prompt) | Cảnh ngắn hơn 1,2 s (prompt) | 1 (MAX_FREEZE_PUSHES); hiệu ứng lớn | planning/effects.py; rendering/filtergraph.py |
| speed_ramp | Tua nhanh rồi hãm chậm | Tua 2x rồi chậm 0,5x ở phần đỉnh động tác | Nhấn thao tác chính (prompt) | Cảnh ngắn (prompt) | 1 (MAX_SPEED_RAMPS); hiệu ứng lớn | planning/effects.py; rendering/filtergraph.py |
| boomerang | Lặp xuôi ngược | Đoạn ngắn chạy xuôi, ngược, xuôi | Động tác vui, rõ (prompt) | Bước nấu cần trình tự (prompt) | 1 (MAX_BOOMERANGS); hiệu ứng lớn | planning/effects.py; rendering/filtergraph.py |
| rack_focus | Mờ sang nét | Mờ lúc đầu rồi nét dần vào món (chuỗi gblur) | Dẫn mắt; êm (prompt) | Cảnh thiếu điểm nhấn rõ (prompt) | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| letterbox | Mở rèm điện ảnh | Hai dải đen mở ra ở đầu clip | Mở đầu trang trọng; clip mở đầu (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py; rendering/filtergraph.py |
| shutter | Chớp màn trập | Chớp như máy ảnh rồi đứng hình ở đầu clip | Chốt cảnh món hoàn chỉnh (prompt) | Clip quá ngắn (code: sàn 1,2 s) | 1 (MAX_SHUTTERS); hiệu ứng lớn | planning/effects.py; rendering/filtergraph.py |

### 2.3 Màu (Look)

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| none | Không đổi màu | Giữ màu gốc | Mặc định | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| warm | Màu ấm | Màu ấm, đậm đà hơn một chút (prompt) | Êm, chậm, gợi thèm (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/prompts.py (LOOK_TEXT) |
| vivid | Màu rực | Màu rực, tương phản hơn (prompt) | Nhanh, vui | Thiếu ở nguồn | Không có trần riêng trong code | planning/prompts.py (LOOK_TEXT) |
| bw_reveal | Đen trắng rồi nở màu | Bắt đầu đen trắng, nở màu trong 1,4 s | Khoe món hoàn chỉnh (prompt) | Cảnh cần màu ngay từ đầu | 1 (MAX_BW_REVEALS); hiệu ứng lớn | planning/effects.py |
| fade_in_color | Màu đậm dần | Màu nhạt rồi đậm dần suốt cảnh | Êm, chậm (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/prompts.py (LOOK_TEXT) |
| warm_bloom | Toả sáng ấm | Vùng sáng quanh món toả ấm | Cảnh món hoàn chỉnh (prompt) | Cảnh nhiều vùng trắng (prompt) | Không có trần riêng trong code | planning/prompts.py (LOOK_TEXT) |

### 2.4 Chữ động (TextAnimation)

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| none | Hiện ngay | Chữ hiện luôn, không hiệu ứng | Chữ phụ, ít nhấn | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| pop | Bật lên | Chữ bật lên nhanh | Mở đầu, chữ thường | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| fade | Hiện dần | Chữ hiện dần từ mờ | Chữ phụ, êm | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| typewriter | Gõ chữ | Chữ hiện từng chữ như gõ máy | Câu ngắn, kể chuyện | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| highlight | Tô nổi | Nổi bật một cụm từ | Một cụm từ cần nhấn | Chữ dài | Không có trần riêng trong code | planning/effects.py |
| wave | Nổi sóng | Chữ gợn sóng | Chữ phụ, êm | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| bounce | Rơi nảy | Chữ rơi xuống rồi nảy | Câu chốt mạnh (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| slide_in | Trượt vào | Chữ trượt vào khung | Câu chốt mạnh (prompt) | Thiếu ở nguồn | Không có trần riêng trong code | planning/effects.py |
| shake_text | Rung chữ | Chữ rung | Câu chốt mạnh (prompt; code: câu nhấn) | Câu dài | Không có trần riêng trong code | planning/effects.py |
| color_shift | Đổi màu | Chữ đổi màu | Một dòng ngắn (code: để Claude chọn) | Câu dài | Không có trần riêng trong code | planning/effects.py |
| karaoke | Sáng từng từ | Từng từ sáng lên lần lượt | Danh sách, các bước, đếm số (prompt) | Câu dài | Không có trần riêng trong code | planning/effects.py |
| slam | Chữ dập | Chữ dập mạnh xuống khung | Hook và câu ngắn (prompt) | Câu dài | Không có trần riêng trong code | planning/effects.py |
| marker | Khối màu quét | Khối màu quét qua cụm từ | Cụm từ cần nhấn (code: ghi chú) | Chữ không có cụm từ (code) | 2 (MAX_MARKERS); cái sau thành tô nổi | planning/effects.py |
| punch | Mở đầu phóng mạnh | Chữ hook phóng to rồi thu về trong 0,6 s | Chỉ hook_primary ở 0 ms, hook khoảng 4 từ (prompt) | Mọi chữ khác (prompt) | 1 (chữ hook đầu tiên, code _punch_hook_index) | planning/effects.py |

### 2.5 Kiểu chữ (LookId 1–31; rendering/text_looks.py, text_looks_more.py)

Cột "Tối đa/video" dòng "Theo chung" nghĩa: tối đa 2 kiểu "tốn" trong video có chữ của người dùng (rendering/look_motion.py). Các mã 5, 8, 13, 14, 17, 19, 21, 24, 26 không nằm trong danh sách AI được chọn (planning/formats.py AI_EXCLUDED_LOOK_IDS); người dùng chọn tay.

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| 1 | Viền dày | Chữ có viền dày màu nâu đậm (chú thích code) | Chữ chính trên nền sáng hoặc tối | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 2 | Từ khoá đổi màu nhấn | Một từ khoá lấy màu nhấn của bảng màu | Có một từ khoá cần nhấn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 3 | Nhãn viên thuốc (pill) | Chữ nằm trong nhãn bo tròn | Tên món, nhãn ngắn | Câu dài | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 4 | Chữ chuyển màu (gradient) | Chữ có dải màu chuyển dần | Chữ chính ngắn | Nền có nhiều màu | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 6 | Chữ nổi 3D | Chữ có khối nổi 3D | Chữ chính ngắn | Câu dài | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 7 | Nhãn dán (sticker) | Chữ dán như nhãn dán | Nhãn ngắn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 15 | Giấy xé (torn paper) | Chữ trên mảnh giấy xé | Nhãn, ghi chú | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 22 | Dấu đỏ (red stamp) | Chữ như dấu đỏ đóng | Chốt cảnh, nhấn kết luận | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 5, 19, 21, 24 | Phát sáng, chữ rỗng, neon, retro | Kiểu có sẵn trong code (glow, chữ rỗng, biển neon, lớp retro) | AI không tự chọn; người dùng chọn tay (formats.py AI_EXCLUDED_LOOK_IDS) | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks.py / text_looks_more.py |
| 8, 25 | Chữ viết tay (25 tự viết) | Chữ viết tay bằng font Playwrite VN; 25 tự viết | Lời chú thích, ghi tay; AI không tự chọn 8 | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 9, 10, 27 | Từng từ / từng chữ / lật từ | Chữ đi từng mảnh: từng từ (9), từng chữ (10), lật từ (27) | Từ khoá cần nhấn | Câu dài | Theo chung (xem ghi chú) | rendering/text_looks_more.py; look_motion.py |
| 11 | Quét và gạch chân | Chữ quét hiện rồi gạch chân | Một cụm từ cần nhấn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 13, 14 | Dấu mộc; bảng phấn | Dấu mộc (13); chữ trên bảng phấn (14) | AI không tự chọn (formats.py) | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 16b, 16c | Thẻ viền vàng; huy hiệu tròn | Nhãn có viền vàng (16b); huy hiệu tròn (16c) | Tên món, nhãn ngắn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 17 | Bong bóng thoại | Chữ trong bong bóng thoại, không có tên hay ảnh người | Chỉ cho clip bình luận (formats.py AI_EXCLUDED_LOOK_IDS: AI không chọn) | Clip không phải bình luận | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 20 | Lá vàng (gold foil) | Chữ kiểu lá vàng | Chữ chính, món đẹp | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 23 | Phiếu gọi món | Phiếu in đúng dòng chữ của overlay, không bịa món | Ghi chú món đã xác minh | Chữ không phải tên món | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 28 | Trượt tách đôi | Chữ trượt tách hai nửa | Chữ chuyển đoạn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 29 | Đàn hồi (elastic) | Chữ nảy đàn hồi | Chữ ngắn, nhấn | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 30 | Đếm số (count up) | Số đếm lên, cần một số ở đầu chữ | Có số ở đầu câu, ví dụ "3 món phải thử" (chú thích code) | Không có số: không vẽ (code) | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 31 | Quét sáng (light sweep) | Dải sáng quét qua chữ | Chữ chính, khoe món | Thiếu ở nguồn | Theo chung (xem ghi chú) | rendering/text_looks_more.py |
| 12, 18, 26 | Chưa vẽ | Mã được nhận nhưng chưa có hình (code: sẽ làm sau) | Không dùng | Không dùng | — | rendering/text_looks.py (docstring) |

### 2.6 Bố cục (Layout)

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| single | Một ô | Một cảnh đầy khung (mặc định) | Mặc định | — | Không giới hạn | planning/effects.py |
| split2 | Hai ô | Hai ô trên/dưới; 1 cảnh phụ; có label | Hai bước đối nhau trong một nhịp | Cảnh cần đọc to | Theo kiểu video (formats.py) | planning/effects.py; prompts.py (LAYOUT_TEXT) |
| split3 | Ba ô dọc | Ba ô dọc; 2 cảnh phụ; có label | Danh sách hoặc ba bước | Cảnh cần đọc to | Theo kiểu video (formats.py) | planning/effects.py |
| grid4 | Lưới bốn ô | Lưới 2×2; 3 cảnh phụ; không label | Danh sách, các bước, đếm số (prompt) | Có chữ hook hoặc cta (prompt) | Theo kiểu video (formats.py) | planning/effects.py |
| side2 | Hai ô ngang | Hai ô trái/phải; 1 cảnh phụ; không label | So sánh trước/sau, sống/chín (prompt) | Có chữ hook hoặc cta (prompt) | Theo kiểu video (formats.py) | planning/prompts.py |
| pip | Hình trong hình | Cảnh chính đầy khung, 1 cảnh phụ nhỏ ở góc; không label | Khoe chi tiết khi hành động chính vẫn chạy (prompt) | Có chữ hook hoặc cta (prompt) | Theo kiểu video (formats.py) | planning/prompts.py |
| polaroid | Thẻ ảnh nghiêng | Cảnh chính làm nền mờ; 2–3 cảnh phụ thành thẻ nghiêng | Gom 2–3 món hoặc khoảnh khắc đã xong, gần cuối video (prompt) | Có chữ hook hoặc cta (prompt) | 1 (MAX_POLAROIDS); hiệu ứng lớn | planning/effects.py |

### 2.7 Sticker (emoji nhỏ; rendering/sticker.py, rendering/stickers/*.png)

Hình emoji là PNG Apache-2.0 (ghi trong rendering/stickers/README.md và LICENSE-APACHE-2.0.txt). Sticker chờ số của clip (commit 8581bc4).

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| none | Không có | Không hiện hình | Mặc định | — | Không giới hạn | planning/effects.py |
| yum | Thèm ăn | Hình emoji nhỏ bật lên ở góc rồi biến mất | Cảnh món đáng nhớ (prompt) | Cảnh không có món | 2 (MAX_STICKERS), cách nhau ≥ 8 s (STICKER_GAP_MS) | rendering/sticker.py; rendering/stickers/yum.png |
| drool | Chảy nước miếng | Như trên, hình nước miếng | Cảnh món đáng nhớ (prompt) | Cảnh không có món | 2; cách ≥ 8 s | rendering/stickers/drool.png |
| fire | Nóng hổi | Như trên, hình lửa | Cảnh món vừa ra lò, lửa | Cảnh không có lửa | 2; cách ≥ 8 s | rendering/stickers/fire.png |
| heart | Tim | Như trên, hình trái tim | Cảnh món đáng nhớ (prompt) | Thiếu ở nguồn | 2; cách ≥ 8 s | rendering/stickers/heart.png |
| sparkle | Lấp lánh | Như trên, hình lấp lánh | Cảnh món đáng nhớ (prompt) | Thiếu ở nguồn | 2; cách ≥ 8 s | rendering/stickers/sparkle.png |
| wow | Ngạc nhiên | Như trên, hình bất ngờ | Khoảnh khắc bất ngờ | Thiếu ở nguồn | 2; cách ≥ 8 s | rendering/stickers/wow.png |
| ok | Chuẩn | Như trên, hình OK | Món đạt chuẩn | Thiếu ở nguồn | 2; cách ≥ 8 s | rendering/stickers/ok.png |
| star_eyes | Mê tít | Như trên, hình mắt sao | Cảnh món đẹp | Thiếu ở nguồn | 2; cách ≥ 8 s | rendering/stickers/star_eyes.png |

### 2.8 Hiệu ứng khác của clip

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| glass_tag | Nhãn tên món trên kính mờ | Nhãn tên món trên nền kính mờ | Giới thiệu món đã xác minh (prompt) | Món chưa xác minh (prompt) | 2 (MAX_GLASS_TAGS); clip đủ dài (overlays.py) | planning/effects.py; rendering/overlays.py |
| steam | Hơi nóng bốc | **ĐÃ BỎ — trông giả, không dùng.** (code vẽ còn để test cũ không vỡ; đề xuất tắt và bỏ khi dựng) | — | Mọi cảnh | 0 | planning/effects.py; planning/steam_lid.py |
| numeral | Số lớn | Số lớn trên clip (chỉ top3) | Kiểu top3 (formats.py numerals) | Kiểu khác top3 (formats.py) | Theo kiểu top3 | planning/formats.py; planning/effects.py |

### 2.9 Chuyển cảnh 3D (Three.js; rendering/threejs/graph.py)

Không nằm trong danh sách Transition; gắn qua transition_3d và chỉ chạy khi bật cờ render_threejs (ghi trong comment filtergraph.py). Đã duyệt bộ này , nhưng chưa gắn vào studio.

| Mã | Tên (nhãn studio) | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |
|---|---|---|---|---|---|---|
| shatter | Vỡ kính (3D) | Mảnh kính vỡ rồi tan đi, chuyển sang cảnh sau (Three.js) | Chuyển mạnh, nhịp nhanh | Cảnh cần đọc chữ lúc chuyển | Theo kiểu video; sau cờ render_threejs | rendering/threejs/graph.py |
| curl | Lật trang (3D) | Trang cuộn lật sang cảnh sau (Three.js) | Đổi đoạn, kể chuyện | Nhịp nhanh | Theo kiểu video; sau cờ render_threejs | rendering/threejs/graph.py |
| particles | Tan thành hạt (3D) | Cảnh tan thành hạt rồi hiện lại (Three.js) | Chuyển thời gian, đổi không gian | Cảnh cần đọc chữ | Theo kiểu video; sau cờ render_threejs | rendering/threejs/graph.py |
| ink-bleed | Mực loang (3D) | Mực loang sang cảnh sau (Three.js) | Êm, nghệ thuật | Nhịp nhanh | Theo kiểu video; sau cờ render_threejs | rendering/threejs/graph.py |
| swirl | Xoáy (3D) | Cảnh xoáy sang cảnh sau (Three.js) | Chuyển bước đầy năng lượng | Thiếu ở nguồn; ghi chú đã bỏ "xoáy khi trộn" : chưa rõ là cùng mã | Theo kiểu video; sau cờ render_threejs | rendering/threejs/graph.py |

## 5. Cách dùng khi viết kịch bản

- Chọn hiệu ứng theo câu chuyện từng cảnh (câu chuyện → cảnh cần → đối chiếu CÓ/THIẾU → hiệu ứng → chữ).
- Không có chữ hay hiệu ứng cố định; AI đọc dự án rồi viết theo từng cảnh.
- Mối nối mặc định là cắt thẳng (cut); chuyển cảnh mạnh tối đa 2 mỗi video.
- Lời nói gốc của clip chỉ đi với đúng cảnh của nó.

## 6. Chỗ chưa rõ

- Thời lượng hoà tan: config render_dissolve_ms = 300 ms.
- Tên tiếng Việt cho kiểu chữ 1–7, 15, 22 và các kiểu khác: code chỉ có chú thích tiếng Anh.
- Hàm vẽ màu (warm, vivid, fade_in_color, warm_bloom): chưa tìm được đúng file.
