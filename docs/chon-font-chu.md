# Chọn font và định dạng chữ cho video dọc

Tài liệu này hướng dẫn chọn font và định dạng chữ trên video dọc 1080×1920. Phần "Font có trong gói" chỉ liệt kê font thật sự nằm trong code của gói này. Ví dụ ngành trong tài liệu là **giả định**, chỉ để minh hoạ.

## 1. Quy tắc giấy phép

Chỉ dùng font thuộc một trong các loại sau:

- **SIL Open Font License 1.1 (OFL):** dùng, nhúng vào video, đóng gói, phân phối lại, kể cả thương mại. **Không bán riêng font** như một sản phẩm; font đã sửa không được dùng "tên dành riêng" của bản gốc. Giữ file `OFL-<họ>.txt` cạnh font.
- **Apache-2.0:** dùng thương mại được; giữ file giấy phép và ghi nguồn. (Trong gói, giấy phép này áp cho bộ hình emoji của sticker, không phải font.)
- **Font có giấy phép ghi rõ cho phép dùng thương mại.**

Không dùng: font độc quyền hoặc thương mại không có giấy phép dùng trong video; font tải từ nguồn không rõ giấy phép; font không ghi giấy phép.

Cách kiểm giấy phép một font mới (làm trước khi đưa vào gói):

1. Mở bảng `name` của tệp font: mã 0 (bản quyền), 13 (mô tả giấy phép), 14 (địa chỉ giấy phép).
2. Đối chiếu với trang nguồn (ví dụ trang của họ font trên Google Fonts: giấy phép nằm trong metadata của họ font). Ghi nguồn và giấy phép vào bảng, kèm ngày kiểm.
3. Lưu `OFL-<họ>.txt` cạnh tệp font.

## 2. Font có trong gói

Mọi tệp nằm ở `apps/api/src/vian_studio/rendering/fonts/` (mã đọc qua `font_packs.py`). Đã đọc bảng `name` của cả 18 tệp ngày 19/12/2026: cả 18 ghi "SIL Open Font License, Version 1.1". Mỗi họ có một `OFL-<họ>.txt` cạnh tệp.

| Họ font | Tệp | Bản quyền và nguồn (ghi trong tệp font) | Giấy phép |
|---|---|---|---|
| Baloo 2 | `Baloo2[wght].ttf` | Copyright 2019 The Baloo 2 Project Authors, github.com/EkType/Baloo2 | OFL 1.1 |
| Barlow Condensed | `BarlowCondensed-Bold.ttf` | Copyright 2017 The Barlow Project Authors, github.com/jpt/barlow | OFL 1.1 |
| Be Vietnam Pro | `BeVietnamPro-Bold.ttf`, `-SemiBold.ttf`, `-Light.ttf` | Copyright 2021 The Be Vietnam Pro Project Authors, github.com/bettergui/BeVietnamPro | OFL 1.1 |
| Bricolage Grotesque | `BricolageGrotesque[opsz,wdth,wght].ttf` | Copyright 2022 The Bricolage Grotesque Project Authors, github.com/ateliertriay/bricolage | OFL 1.1 |
| Chonburi | `Chonburi-Regular.ttf` | Copyright 2015, Cadson Demak | OFL 1.1 |
| Fraunces | `Fraunces[SOFT,WONK,opsz,wght].ttf` | Copyright 2020 The Fraunces Project Authors, github.com/undercasetype/Fraunces | OFL 1.1 |
| Inter | `Inter[opsz,wght].ttf` | Copyright 2016 The Inter Project Authors, github.com/rsms/inter | OFL 1.1 |
| Lora | `Lora[wght].ttf` | Copyright 2011 The Lora Project Authors, github.com/cyrealtype/Lora-Cyrillic | OFL 1.1 |
| Newsreader | `Newsreader[opsz,wght].ttf` | Copyright 2020 The Newsreader Project Authors, github.com/productiontype/Newsreader | OFL 1.1 |
| Nunito | `Nunito[wght].ttf` | Copyright 2014 The Nunito Project Authors, github.com/googlefonts/nunito | OFL 1.1 |
| Paytone One | `PaytoneOne-Regular.ttf` | Copyright 2011 The Paytone Project Authors, github.com/googlefonts/paytoneFont | OFL 1.1 |
| Phudu | `Phudu[wght].ttf` | Copyright 2022 The Phudu Project Authors, github.com/duongtrtype/DTPhudu | OFL 1.1 |
| Playfair Display | `PlayfairDisplay[wght].ttf` | Copyright 2017 The Playfair Display Project Authors, github.com/clauseggers/Playfair-Display | OFL 1.1 |
| Playwrite VN | `PlaywriteVN[wght].ttf` | Copyright 2023 The Playwrite Project Authors, github.com/TypeTogether/Playwrite | OFL 1.1 |
| Plus Jakarta Sans | `PlusJakartaSans[wght].ttf` | Copyright 2020 The Plus Jakarta Sans Project Authors, github.com/tokotype/PlusJakartaSans | OFL 1.1 |
| Sigmar One | `SigmarOne-Regular.ttf` | Copyright 2011 The Sigmar One Project Authors (nhóm Sans Oxygen) | OFL 1.1 |

Lưu ý khi dùng: font biến thiên (variable) phải chọn độ đậm theo **tên trục** (`weight`, `optical_size`, `width`...), không theo vị trí; code từ chối trục không có hoặc giá trị ngoài khoảng (`load_face`). Sticker emoji: bộ hình Noto Emoji, Apache-2.0 (không phải font).

## 3. Đủ dấu tiếng Việt: cách kiểm

Chuỗi thử bắt buộc (đủ `ă â đ ê ô ơ ư`, năm dấu thanh trên nhiều nguyên âm, và chồng dấu):

```
Ă Â Đ Ê Ô Ơ Ư ă â đ ê ô ơ ư
à á ả ã ạ   è é ẻ ẽ ẹ   ì í ỉ ĩ ị   ò ó ỏ õ ọ   ù ú ủ ũ ụ   ỳ ý ỷ ỹ ỵ
Ở Ẫ Ự Ể Ồ Ặ Ữ   ẩ ễ ộ ừ ữ ỡ ặ
```

Hai bước, đều phải qua:

1. **Kiểm bảng ký tự (máy):** mọi chữ cái tiếng Việt có dấu (hoa và thường, 134 ký tự dựng sẵn) phải có trong bảng `cmap` của font. Ví dụ với thư viện fontTools: `TTFont(path).getBestCmap()` rồi xem ký tự nào thiếu.
2. **Kiểm bằng mắt:** vẽ chuỗi thử bằng đúng bộ vẽ chữ của studio ở **48 px và 72 px**, mở ảnh, xem dấu không dính nhau, không bị cắt ở mép trên, chồng dấu ("Ở Ẫ Ự") còn đọc được. Chừa lề trên khung chữ đủ rộng và giãn dòng đủ để dấu không bị cắt.

Kết quả đã làm cho 18 tệp trong gói:

| Phép kiểm | Kết quả |
|---|---|
| Bảng ký tự: 134 chữ cái có dấu (hoa + thường) | **ĐẠT** cả 18 tệp (thiếu 0 ký tự), kiểm 19/12/2026 |
| Mắt, tờ mẫu 72 px, chuỗi thử ở trên (đã mở ảnh) | **ĐẠT** cả 18 tệp: dấu thấy đủ, không cắt, không dính |
| Mắt, 48 px trên khung video thật | **CHƯA KIỂM** |

Chú ý khi nhìn tờ mẫu:

- **Playwrite VN:** nét mảnh (độ đậm tối đa 400), chữ hoa rất cao và dấu cao; code đặt giãn dòng riêng cho bộ này (1,5 thay vì 1,12).
- **Phudu** và **Sigmar One:** chữ thường được vẽ dạng chữ hoa; viết câu dài dễ nặng mắt, hợp chữ ngắn.
- **Be Vietnam Pro Light** và các nét mảnh: dễ chìm trên nền động (xem mục 6).

## 4. Kiểu chữ ↔ tâm trạng

Bộ chữ gồm hai font: tiêu đề và phụ (tối đa hai font mỗi video). Bảng này là **gợi ý thẩm mỹ**, người duyệt quyết cuối cùng.

| Bộ (mã) | Tâm trạng | Font tiêu đề | Font phụ | Ví dụ ngành (giả định) |
|---|---|---|---|---|
| Bộ mặc định | Ấm, tròn, thân thiện, đọc nhanh | Baloo 2 ExtraBold 800 | Be Vietnam Pro SemiBold (thêm Bold) | Quán ăn, cà phê, cửa hàng đời thường |
| p1 | Ấm và sang | Playfair Display 700 | Be Vietnam Pro Light | Tiệm bánh cao cấp, quán trà (giả định) |
| p2 | Hiện đại, tối giản | Bricolage Grotesque (opsz 96, 800) | Plus Jakarta Sans 600 | Cửa hàng thiết kế, đồ gia dụng (giả định) |
| p3 | Trẻ, vui | Paytone One | Nunito 800 | Đồ ăn vặt, quà tặng, "top 3" (giả định) |
| p4 | Viết tay, thủ công | Playwrite VN 400 | Lora 600 | Tiệm bánh thủ công, quà handmade (giả định) |
| p5 | Truyền thống, hoài niệm | Fraunces (opsz 96, 800) | Lora 600 | Món truyền thống, cửa hàng lâu năm (giả định) |
| p6 | Đường phố, nhịp mạnh | Phudu 800 | Barlow Condensed Bold | Quầy đồ ăn đường phố, hậu trường bếp (giả định) |
| p7 | Bistro | Chonburi | Inter 600 | Quán kiểu bistro (giả định) |
| p8 | Cổ điển, retro | Sigmar One | Nunito 800 | Quán phong cách retro (giả định) |
| p9 | Thanh lịch, tối giản | Newsreader (500, opsz 36) | Inter 500 | Cửa hàng tối giản, cà phê specialty (giả định) |

Gợi ý chọn:

- Ấm, gần gũi, đọc nhanh: bộ mặc định.
- Sang, chậm, nhiều khoảng thở: p1, p5, p9 (nét thanh, cần bóng và cỡ lớn để không chìm).
- Nhanh, vui, danh sách: p3, p6 (nét dày, đọc trong nửa giây).
- Thủ công, kể chuyện: p4 (chỉ dòng ngắn, không viền cứng).
- Không trộn quá hai tâm trạng trong một video.

Kiểu chữ (hiệu ứng vẽ chữ) cũng có tâm trạng riêng. Trong code của gói có 32 kiểu (mã 1–31, kèm 16b, 16c). Chọn theo bảng; kiểu **AI không tự chọn** (5, 8, 13, 14, 17, 19, 21, 24, 26) người dùng vẫn chọn tay được.

| Kiểu | Dùng khi | Tránh khi |
|---|---|---|
| 1 Viền chữ dày | Chữ chính trên nền sáng hoặc tối | Thiếu ở nguồn |
| 2 Tô màu từ khoá | Có một từ khoá cần nhấn | Thiếu ở nguồn |
| 3 Thẻ bo tròn mềm | Tên, nhãn ngắn | Câu dài |
| 4 Chữ chuyển màu | Chữ chính ngắn | Nền nhiều màu |
| 6 Chữ nổi khối | Chữ chính ngắn | Câu dài |
| 7 Nhãn dán chữ | Nhãn ngắn | Thiếu ở nguồn |
| 15 Chữ giấy xé | Nhãn, ghi chú | Thiếu ở nguồn |
| 22 Con dấu đỏ | Chốt cảnh, nhấn kết luận | Thiếu ở nguồn |
| 20 Chữ ánh kim vàng, 31 Ánh sáng lướt | Chữ chính, khoe đối tượng đẹp | Thiếu ở nguồn |
| 23 Kiểu hoá đơn | Ghi chú đã xác minh; in đúng chữ của overlay, không bịa | Chữ không phải tên sản phẩm |
| 30 Số đếm tăng | Có số ở đầu câu | Không có số: không vẽ |
| 9, 10, 27 (từng từ, từng chữ, lật chữ) | Từ khoá cần nhấn | Câu dài |

Trần: kiểu chữ "tốn" (11, 14, 20, 23, 25, 31) mặc định tối đa **1** mỗi video (`render_expensive_looks`); người dùng tự đặt chữ có thể lên 2 (`USER_EXPENSIVE_LOOKS`). Kiểu thứ hai trở đi vẽ bằng hiệu ứng hiện dần đơn giản.

Kiểu mới thêm sau: **kiểu chữ mới khi có**; kịch bản và tài liệu này không dựa vào chúng.

## 5. Cỡ chữ tối thiểu trên khung 1080×1920

Số trong code (`rendering/subtitles.py`), đơn vị px trên khung chuẩn 1080×1920:

| Vai trò | Cỡ mặc định | Sàn co nhỏ | Số dòng tối đa |
|---|---|---|---|
| Hook (`hook_primary`) | 72 | 52 | 4 |
| Chữ thân (`body`) | 56 | 44 | 3 |
| Lời kêu gọi (`cta`) | 60 | 46 | 3 |
| Nhãn trong ô chia (`panel_label`) | 48 | 36 | 1 |

- **`MIN_READABLE_SIZE` = 48:** chữ thân và lời kêu gọi không bị co dưới 48 px chừng nào thêm một dòng còn giải quyết được. Luật biên tập ghi **48 px là cỡ nhỏ nhất trên video**. Chữ người dùng tự dời hoặc phóng nhỏ không bao giờ nhỏ hơn 48 px (hook: 52 px).
- Sàn trong bảng (44, 46, 36) thấp hơn 48: đó là mức tối đa code cho co khi dòng quá dài. Khi viết, nhắm **≥ 48 px** cho mọi chữ cần đọc; chữ ngắn lại thì không co.
- **Vùng an toàn** (tránh giao diện TikTok): chừa trái 60, phải 120, trên 200, dưới 480 px, tức chữ nằm trong x 60–960, y 200–1440. Chữ của một kiểu chữ rộng tối đa 900 px (`MAX_W`). Vị trí mặc định: hook ở trên (y 300), chữ thân ở dưới (đáy khối ở y 1340), chữ "giữa" ở y 960.
- Đề xuất từ vòng thử chữ (chưa là luật trong code): hook 84–110 px, tiêu đề 68–88 px, phụ đề 48–56 px; mỗi màn hình 1–2 dòng, 5–7 từ, hiện 1,5–2,5 s. Nên chữ không thấp hơn 48 px.
- Mép phải: code chừa 120 px. Giao diện nền tảng che thực tế bao nhiêu: Thiếu ở nguồn.

## 6. Viền, bóng, nền cho chữ trên nền động

Video có nền thay đổi liên tục (sáng, tối, nhiều chi tiết), nên chữ phải tự đứng được:

- **Màu viền và bóng mặc định là nâu đậm `#3A2420`,** không phải đen tuyền (ấm hơn, ít "cứng").
- Viền dày vừa (code thường dùng nét 5–8 px ở chữ tiêu đề lớn) cộng bóng mềm (ví dụ lệch xuống 8 px, nhoè 10 px, độ đặc 0,5). Tránh viền đen mảnh 1–2 px quanh chữ trắng: kiểu cũ, dễ nhoè.
- **Chữ mảnh** (nét Light, Playwrite VN) dễ chìm: dùng bóng mềm rộng, không dùng viền cứng làm bết nét nối; tăng cỡ.
- **Chữ từng từ** vẽ bằng hộp đen 40 % đệm 18 px quanh khối chữ (`BOX_PADDING`).
- Màu chữ: trắng hoặc kem (`#FFF6E2` là màu kem trong code) thay trắng tinh khi nền ấm; một từ khoá lấy màu nhấn.
- Không phát sáng (glow) sáng trên nền sáng; hạn chế kiểu chữ cầu kỳ khi nền nhiều chi tiết.

Cách kiểm: lấy **khung sáng nhất và khung tối nhất** của cảnh, đặt chữ lên cả hai, xem có đọc được trong nửa giây không. Ngưỡng độ tương phản bằng số: **Thiếu ở nguồn** (code của gói không đo).

## 7. Giới hạn số font mỗi video

- **Tối đa hai font** mỗi video: một cho tiêu đề (hook), một cho dòng phụ. Mỗi bộ trong `font_packs.py` là đúng một cặp. Ba font trở lên làm loạn mắt khi phải đọc nhanh.
- Video dưới 12 s: một họ font, hai độ đậm (đề xuất).
- Giữ một bộ chính cho phần lớn video; đổi bộ khi đổi hẳn chuyên mục, không đổi ngẫu nhiên (đề xuất).
- Mỗi lớp chữ tối đa hai hiệu ứng chuyển động (đề xuất); kiểu chữ "tốn" theo mục 4.

## 8. Quy trình chọn font cho một dự án

1. Đọc dự án: ngành, giọng thương hiệu, kiểu video thường làm (do người dùng xác nhận).
2. Chọn tâm trạng (mục 4), chọn **một bộ**.
3. Kiểm giấy phép (mục 1) và đủ dấu (mục 3) nếu có font mới.
4. Thử chữ thật của dự án (không dùng chữ mẫu) trên khung sáng nhất và tối nhất (mục 6).
5. Người duyệt xem mẫu rồi mới chốt. Font hoặc kiểu chữ mới: dựng mẫu cho người duyệt xem trước khi gắn vào studio.

## 9. Danh sách kiểm

- [ ] Font thuộc OFL, Apache-2.0 hoặc giấy phép ghi rõ cho dùng thương mại; có file giấy phép và ghi nguồn.
- [ ] Bảng `cmap` đủ 134 chữ cái tiếng Việt có dấu; đã vẽ chuỗi thử (có "Ở Ẫ Ự") và mở ảnh xem.
- [ ] Đã xem ở 48 px (và 72 px) trên khung video thật, không dấu bị cắt hoặc dính.
- [ ] Cỡ chữ ≥ 48 px (hook ≥ 52 px); nằm trong vùng an toàn x 60–960, y 200–1440.
- [ ] Chữ đọc được trên khung sáng nhất và tối nhất; có viền nâu đậm hoặc bóng mềm.
- [ ] Tối đa hai font mỗi video; tối đa một kiểu chữ "tốn".
- [ ] Kiểu chữ chọn đã có trong studio (không dùng kiểu chưa có).
- [ ] Mỗi dòng đứng ≥ max(1,0 s; 0,3 s × số từ).
