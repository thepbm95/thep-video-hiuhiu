# Cách làm một video món ăn dọc, từ đầu tới cuối

Tài liệu này dành cho người có clip món ăn tự quay và muốn làm video dọc 9:16 (TikTok, Reels, Shorts). Đọc riêng được. Khi cần đi sâu, xem thêm:

- [Cách xây dựng kịch bản](cach-xay-dung-kich-ban.md)
- [Hiệu ứng theo góc kể](hieu-ung-theo-goc-ke.md)
- [Hướng dẫn quay](huong-dan-quay.md)
- [Hoạt hình 2D và nhân vật](hoat-hinh-2d-nhan-vat.md)
- [Sổ hiệu ứng có sẵn trong phần mềm](so-hieu-ung.md)

Vài từ dùng trong tài liệu:

| Từ | Nghĩa |
|---|---|
| Clip | Một tệp video quay thô |
| Storyboard (bảng hình) | Trang ghép khung hình thật, đặt sẵn chữ và ghi hiệu ứng, để xem trước khi dựng |
| Dựng | Cắt ghép, thêm chữ, hiệu ứng rồi xuất ra tệp video |
| Máy trôi | Khung hình xê dịch dần do tay cầm máy |
| Tách nền | Cắt riêng món hoặc người ra khỏi phông phía sau |
| HDR, SDR | HDR là chế độ màu dải rộng của điện thoại đời mới; SDR là màu thường |

## 1. Mười bước

### Bước 1. Đưa clip vào
- Chép tệp gốc (gửi dạng tệp, không gửi qua tin nhắn vì bị giảm nét).
- Không sửa, không xoá tệp gốc. Làm việc trên bản sao.
- Kiểm ngay định dạng từng clip: cỡ hình, số khung mỗi giây, HDR hay SDR. Công cụ `ffprobe` xem được các thông số này.

### Bước 2. Lập danh mục
Mỗi clip một dòng trong bảng tính: tên tệp, món gì, dài bao lâu, đoạn nào đẹp (giây nào đến giây nào), máy yên hay rung, chỗ trống để đặt chữ, đĩa có trọn trong khung không, có tay người hay vật che không, có chữ in sẵn không.
- Chỉ ghi tên món khi chắc. Món giấu nhân hoặc đậy nắp thì hỏi người nấu.
- Mở khung hình để xem, đừng đoán theo tên tệp.
- Thêm clip mới thì xem nó nối được với clip cũ nào (cùng món ở khâu khác, cùng góc máy, cùng hướng chuyển động) và ghi cả hai chiều.

### Bước 3. Tìm chuyện
- Trả lời ngắn trước: món này ăn thế nào, điều gì đặc biệt, điều gì không được nói.
- Đi được hai chiều: có ý thì tìm cảnh; có cảnh hay thì từ cảnh đó nghĩ ra chuyện.
- Móc (vài giây đầu) phải gợi tò mò, có món chính trong khung và có chữ ngay từ khung đầu tiên.

### Bước 4. Viết lời
- Lời cả video đọc liền được như một người đang kể: câu sau đáp hoặc nối câu trước.
- Mỗi câu tối đa 2 dòng, khoảng 8 từ. Thời gian mỗi dòng chữ đứng: ít nhất 1 giây và ít nhất 0,3 giây mỗi từ.
- Thiếu thông tin thì bỏ, không bịa.
- Chi tiết cách nghĩ: [cach-xay-dung-kich-ban.md](cach-xay-dung-kich-ban.md).

### Bước 5. Làm storyboard
Mỗi cảnh 2 đến 3 khung thật, chữ ghép đúng chỗ, đúng cỡ, đúng lúc; ghi tên hiệu ứng và giây nguồn. Kịch bản chữ suông rất khó duyệt, vì người duyệt không hình dung được chữ đè lên đâu.

Trước khi làm storyboard, đo sẵn: chỗ trống trong khung, độ máy trôi đúng đoạn sẽ dùng, hiệu ứng nào cảnh đó làm được.

### Bước 6. Duyệt
Chủ quán (hoặc người chịu trách nhiệm nội dung) duyệt kịch bản và hiệu ứng trên storyboard. Chưa duyệt thì chưa dựng cả video.

### Bước 7. Chọn hiệu ứng
- Chọn theo khoảnh khắc thật của cảnh, không theo "cho vui". Bảng tra: [hieu-ung-theo-goc-ke.md](hieu-ung-theo-goc-ke.md).
- Một cảnh phối 2 đến 4 hiệu ứng khi bố trí hợp cảnh, tính cả hiệu ứng chữ và chuyển cảnh; một đã đủ ý thì dừng ở một. Mỗi lúc chỉ một thứ chuyển động mạnh.
- Cảnh có động tác rõ (thả, rót, gắp) thì nên có điểm nhấn. Cũng phải có cảnh nghỉ: tối đa khoảng 80% số cảnh có hiệu ứng mạnh.
- Hiệu ứng phải đủ to và đủ lâu để khách nhận ra.

### Bước 8. Dựng
- Thử riêng các chỗ nhấn bằng đoạn ngắn khoảng 3 giây, rồi mới dựng cả video một lần.
- Hiệu ứng không chạy được với cảnh (không đủ chỗ, máy rung) thì sửa đầu vào: đổi đoạn, dời chữ, bớt từ. Đừng lặng lẽ đổi sang kiểu khác mà người duyệt chưa biết.
- Đọc hết cảnh báo sau khi dựng. Chữ có thể bị bỏ dù lúc thử báo đủ.
- Clip HDR phải đổi sang SDR một lần ngay ở đầu vào, nếu không hình bị loang hoặc bệt màu.
- Video xuất không nhạc thì thêm nhạc xu hướng khi đăng. Không thêm tiếng hiệu ứng.

### Bước 9. Kiểm ở cỡ thật
- Mở khung ở 100% (1080 x 1920) tại mỗi chỗ nhấn, tên món, màn kết. Ảnh thu nhỏ không cho thấy loang màu, chữ nhỏ, mép răng cưa.
- Đặt khung gốc cạnh khung đã dựng để so màu.
- Xem chạy ở tốc độ thật. Xem khung rời không biết nhịp nhanh hay chậm.
- Thu khung còn rộng 360 điểm ảnh, chữ vẫn phải đọc được.
- Vùng an toàn cho chữ: chừa trên 200, dưới 480, trái 60, phải 120 điểm ảnh.
- Ghi từng mục: ĐẠT, KHÔNG ĐẠT hoặc CHƯA KIỂM. Chưa mở ảnh thì không ghi ĐẠT.

### Bước 10. Cất bài học
- Ghi mỗi góp ý của người duyệt ngay khi nhận, trước khi sửa. Ghi rõ áp cho mọi video hay chỉ video này.
- Luật đo được thì thêm vào phép kiểm. Chuyện thẩm mỹ thì giữ cặp ảnh được và không được.
- Cất kịch bản, sơ đồ dựng (clip nào, giây nào, hiệu ứng nào) của video đã duyệt. Xoá bản thử thừa.

## 2. Cách quay nào thì làm thế nào

| Clip quay kiểu | Dùng được | Tránh | Chữa thế nào |
|---|---|---|---|
| Điện thoại cầm tay, rung | Cảnh ngắn, hất chảo, không khí bếp | Kính lúp, khoanh vẽ, mờ viền cố định, nối khớp hình | Khoá khung theo một vật phẳng trong cảnh (mép đĩa, mặt bàn) rồi phóng nhẹ; hoặc chọn đoạn yên nhất. Chữ để đứng yên trên màn hình |
| Máy đặt trên chân | Gần như mọi hiệu ứng | Để cảnh tĩnh quá lâu | Đẩy vào rất nhẹ cho có hơi thở |
| Máy có chống rung, lia chậm | Không gian, bàn dài, chữ bám mặt bàn | Hiệu ứng cần máy yên | Chữ dính cảnh thì bám đúng mặt chữ nằm trên đó, mặt có vân. Đo lại độ lệch, không tin số khớp của máy |
| Lia nhanh | Chuyển cảnh quất ngang, cảnh vài trăm mili giây | Đặt chữ; phép đo trôi tự động có thể báo 0 dù máy đang lia rất nhanh | Cắt ngắn, chỉ lấy đầu hoặc cuối cú lia; kiểm bằng mắt từng khung |
| Quay cận | Khoe chất món: kính lúp, dải sáng, phóng chậm | Chữ đè lên món vì hết chỗ trống | Đặt chữ trước hoặc sau cảnh cận; quay 4K để còn phóng |
| Quay từ trên xuống | Đĩa tròn: nối khớp hình, đĩa bật ra, chữ nằm trên bàn, tường nhiều món | Hiệu ứng cần thấy chiều cao món | Chừa mặt bàn trống quanh đĩa khi quay |
| Toàn cảnh quán | Mở đầu không gian, chỉ đường, kết mời ghé | Dùng làm móc khi chưa thấy món | Lia chậm; ghép ngay sau cảnh món |
| Có tay người | Nét cọ theo tay, mở nắp, gắp, rắc: rất sống | Đĩa thành phẩm còn tay đang đặt; tay chen vào đúng chỗ chữ | Cắt từ lúc tay đã rút; dời chữ; khi tách nền phải soát tay, đũa |
| Clip quá ngắn | Một điểm nhấn ngắn | Kéo quá chậm | Chạy chậm vừa phải (clip 30 khung cần nội suy, tức máy tự sinh khung ở giữa); món đứng yên có thể chạy xuôi rồi ngược; giữ khung cuối và tiến nhẹ |
| HDR | Mọi cảnh, sau khi đổi sang SDR | Dựng thẳng tệp HDR; cắt ảnh so màu từ tệp chưa đổi | Đổi màu một lần ở đầu vào (ffmpeg: `zscale` rồi `tonemap=hable`), giữ hình ở `yuv420p` suốt chuỗi lớp chữ |
| SDR | Mọi cảnh | Phủ màu rực lên cả video | Chỉnh từng cảnh |
| 60 khung mỗi giây | Chậm còn một nửa vẫn mượt | Chậm hơn nữa | Đổi thời gian trực tiếp, không cần nội suy |
| 30 khung mỗi giây | Tốc độ thật | Chậm nhiều bằng cách lặp khung (bị giật) | Muốn chậm: thu về 1080 rồi nội suy theo chuyển động; xem lại mép món có bị nhoè đôi không |
| Quay ngang | Cảnh có món ở giữa | Toàn cảnh cần hai bên | Cắt 9:16 quanh món chỉ còn khoảng một phần ba bề ngang: nguồn 1080p sẽ mềm, nên quay 4K hoặc quay dọc |
| Ánh sáng xấu, ám vàng hoặc tím | Vẫn dùng nếu nét | Cảnh quá tối, cháy sáng | Cân màu sao cho đĩa trắng ra trắng, món giữ màu thật; đo vùng đĩa trước và sau |
| Bếp bừa | Cảnh đang nấu, tiếng thật | Khung có giấy ghi, bút, đồ lặt vặt, mặt người ngoài ý muốn | Phóng cắt bỏ mép thừa; làm mờ viền quanh món; chọn đoạn sạch; lần sau dọn mặt bàn |

Người lộ mặt trong clip chỉ dùng khi họ đã đồng ý.

## 3. Danh sách kiểm trước khi đăng

- [ ] Chữ có ngay khung đầu tiên, món chính có trong móc.
- [ ] Lời đọc liền một mạch.
- [ ] Mỗi dòng chữ đứng đủ lâu, đủ dấu, không đè món, trong vùng an toàn.
- [ ] Không có chữ trắng trơn đứng yên (nhìn nhạt); chữ trắng cần có chuyển động.
- [ ] Tên món đúng như thực đơn.
- [ ] Đã mở khung cỡ thật và đã xem chạy tốc độ thật.
- [ ] Không bịa số liệu, lời khen, chuyện quán.

## 4. Bài học đã trả giá

**Nền giật vì kéo chậm clip ngắn.** Clip ngắn mà kéo cho đủ giờ thì mỗi hình đứng 4 đến 5 khung, nhìn khựng.
- Chọn đoạn đủ dài ở tốc độ gốc trước, rồi mới vẽ đồ hoạ lên. Thiếu thì đổi đoạn hoặc rút bài, đừng giữ hình.
- Kiểm: tua từng khung ở đoạn nền; mỗi hình nguồn đứng tối đa 2 khung và đều nhau. Video 60 khung mỗi giây cần nguồn còn ít nhất 30 hình mỗi giây sau khi đổi tốc độ.
- Hình đầu đứng 3 đến 4 khung thường do điểm bắt đầu rơi giữa hai hình: chỉnh giây bắt đầu đúng mốc hình.

**Chữ viền dày thì các từ dính nhau.** Khoảng cách từ mặc định không đủ. Đo khe từ viền tới viền, để từ khoảng 0,27 cỡ chữ trở lên; thiếu chỗ thì giảm cỡ chữ. Phóng to soát cả dấu tiếng Việt, kẻo dấu dính nét chữ bên cạnh.

**Vật treo thả nhanh rồi đứng cứng trông giả.** Thẻ, bảng, rèm thả chậm, đung đưa rồi tắt dần ít nhất 1 giây, mỗi vật lệch nhịp một chút.

**Khung thử đẹp mà video vẫn lỗi.** Tay, muôi, đồ lạ lọt vào đúng những khung không được chụp thử. Xem dải khung cả đoạn, có khung đầu, khung cuối, chỗ chuyển và từng khung của giây cuối. Sửa sau khi đã soát thì soát lại đúng tệp sẽ giao.

**Đừng ghi đè tệp đang được xem.** Xuất ra tệp tạm, giải mã hết một lượt (`ffmpeg -v error -xerror -i tam.mp4 -f null -` không in lỗi), rồi mới đổi sang một tên mới. Lệnh bị ngắt giữa chừng có thể để lại mp4 hỏng hoặc tệp cũ: kiểm bằng `ffprobe` và xem giờ tệp.

**Nguyên liệu của hiệu ứng để cạnh mã.** Ảnh cắt, mặt nạ, file tham số mà đặt trong thư mục thử thì dọn một lần là hiệu ứng hỏng. Trước khi dọn, dựng lại từ thư mục mã và so với bản đã duyệt.
