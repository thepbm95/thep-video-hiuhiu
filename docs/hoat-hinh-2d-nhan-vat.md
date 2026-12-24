# Hoạt hình 2D: nhân vật và cảnh

Dành cho người làm phim hoạt hình ngắn quanh chuyện ăn uống, vẽ bằng mã (canvas), có ghép cảnh quay thật. Đây là bài học rút ra khi làm thật, không phải khuôn để chép. Phần mềm của gói **chưa có** công cụ vẽ này.

## 1. Thứ tự làm

1. Kịch bản. Thêm cột "ai chạm vào gì": mỗi việc xảy ra trên hình do tay ai làm, bắt đầu và xong ở giây nào.
2. Mẫu nhân vật. Vẽ trước 1 dáng đứng và 1 dáng khó nhất của mỗi người, người duyệt ưng rồi mới vẽ cả bộ.
3. Vẽ bộ bàn tay (mu tay úp, tay cầm máy, tay cầm đũa, hai tay nắm, tay vòng vai) trước khi vẽ dáng.
4. Bảng hình: mỗi cảnh một phiếu cảnh (mục 3).
5. Dựng thử 3 giây có cử động của 2 cảnh khó nhất. Đạt rồi mới dựng cả phim: điểm bảng hình không đoán được điểm cử động.
6. Bản nháp, rồi bản chính. Xong bước nào gửi duyệt bước đó.

Làm trọn một phim tới khi đạt rồi mới mở phim khác, để một lỗi không phải sửa ở nhiều nơi.

## 2. Nhân vật

### Hỏi trước khi vẽ một dáng
1. Người này đang làm gì, vì sao, trong lòng thấy gì? Chép hẳn câu kịch bản vào đề.
2. Cái gì phải thấy đầu tiên? Chỗ đó để nền trống, màu tương phản.
3. Trọng tâm dồn vào chân nào, người nghiêng về đâu?
4. Nét ngộ, đáng yêu nằm ở đâu? Một chi tiết là đủ. Cuống hay buồn vẫn phải thấy thương.
5. Vật cầm trên tay chạm vào ngón nào?

### Hình ra "hộp", "phồng" và cách gỡ
| Nhìn thấy | Gỡ |
|---|---|
| Thân như cái hộp | Thân là một đường cong liền: cổ, vai xuôi, ngực, eo, hông, gấu áo võng |
| Đầu vai có viền tròn như dán | Tay liền vai, dùng chung dải màu với thân, chỉ giữ một nét nách ngắn |
| Tay như ống cao su | Thon dần, cổ tay nhỏ hơn bắp chừng một phần tư |
| Khuỷu thành cục | Đổi góc: mở khuỷu trên 60 đến 75 độ, dời bàn tay; đừng vá nét |
| Tay như que | Luôn gập 15 đến 30 độ |
| Đứng như tượng | Dồn trọng tâm một chân, hai tay khác nhau, đầu nghiêng nhẹ |
| Cầm đồ như dán | Ít nhất ngón cái đè lên mặt trước của vật |

Sửa hộp quá tay thì sang phồng. Phép thử: phủ đen cả hình, vẫn phải nhận ra dáng người và việc đang làm.

### Bàn tay: chỗ hỏng nhiều nhất
Kiểu hình tròn mềm mà vẽ đủ năm ngón, đủ đốt thì ngón như xúc xích hay chân gà. Mắt chỉ cần đọc ra tay đang làm gì.
- Chọn mặt tay trước: đặt bàn, áp ngực, ôm người thì thấy mu tay; chìa ra xin, vẫy thì thấy lòng tay.
- Phần khuất sau vật thì đừng vẽ; chỉ ló bốn đầu ngón ngắn, liền nhau.
- Ngón cái chỉ giữ khi giúp đọc ra việc (kẹp, bấm, cầm đũa).
- Nắm tay nhau: hai cẳng tay buông thành chữ V; một mu tay phẳng ở trước, tay kia chỉ ló bốn đầu ngón từ dưới; không đan mười ngón.
- Cảnh cận thì vẽ riêng bàn tay cho cỡ đó, đừng phóng to tay của dáng toàn thân.
- Tờ mẫu gửi duyệt phải có một hàng tay phóng to đúng cỡ cảnh cận.

### Dáng chạy
1. Thân và đầu xoay 3/4 theo hướng chạy, thân lao về trước khoảng 28 đến 38 độ, đầu nghiêng ít hơn. Không quay nghiêng hẳn, kẻo mất mắt và má.
2. Gối chỉ gập về trước. Chân đẩy ở sau trọng tâm, gối chùng.
3. Tay chân ngược bên. Tay bám vật thì tính khớp ngược từ điểm chạm, giữ đúng chiều dài tay.
4. Thứ tự vẽ: chân xa, tay xa, chân gần, tay đang bám vật, thân, tay gần, thứ bay, đầu.
5. Mỗi người một kiểu chạy, không chép dáng của nhau.

### Trẻ, già, mập
- Trẻ nhỏ: đầu to hơn tỉ lệ người lớn, chân là một đường liền, tay ngắn.
- Người già: vai xuôi, lưng hơi cong, vẫn có eo và khuỷu.
- Người mập: tròn ở bụng, tay chân vẫn vừa người.
- Không để hai người trùng dáng, tóc, màu áo.

### Kỹ thuật
- Mỗi nhóm nhân vật một tệp, một hàm thuần theo giây `(ctx, { ai, dang, x, y, s, lat, t })`, trả về vị trí hai bàn tay để ghép vật. Vật ghép lấy theo giá trị trả về, không ghi số cứng.
- Vẽ bằng bảng khớp nên một mẫu ra được mọi dáng.
- Sửa xong so từng điểm ảnh với bản trước: chỉ dáng được giao mới được khác.
- Không vẽ đồ ăn. Bát, khay, nồi vẽ trống, món thật ghép lên sau.

## 3. Cảnh

Mỗi cảnh một góc máy, một thời điểm, nên không chữa lỗi bằng con số cố định. Trả lời phiếu cảnh trước khi vẽ:

| Hỏi | Cách nghĩ |
|---|---|
| Chỗ nào giữ trống? | Mắt, miệng người đang diễn, tay đang làm, phần ngon của món, chữ quan trọng. Bong bóng và hiệu ứng chỉ nằm ở phần còn lại |
| Lúc này ai đang ở trạng thái nào? | Trạng thái cảnh sau bằng cảnh trước cộng việc vừa xảy ra: tay cầm gì, trên bàn còn mấy bát, ai đã đi |
| Vật nào to bao nhiêu? | Chọn một vật làm thước (cái đầu, cái bát), định tỷ lệ trước khi vẽ; vật gần máy to hơn |
| Ở đâu, mấy giờ, sáng kiểu gì? | Không ghi đổi thì giữ như cảnh trước; clip thật chọn theo cả giờ và độ sáng trong truyện |
| Vật chạm vào đâu? | Món nằm trên đĩa, trên đũa hoặc trong tay ai đó |

Thứ tự nghĩ: nội dung, dựng cảnh, động tác, cái gì tác động lên cái gì, tỷ lệ, chỗ giữ trống; rồi mới vẽ người, đồ, sau cùng là bong bóng, chữ, hiệu ứng.

Thêm:
- Mỗi phim vẽ bối cảnh riêng, đúng nơi và đúng dịp trong truyện. Dùng lại được nhân vật, hàm vẽ cơ bản, kiểu chữ, bong bóng.
- Cảnh ở quán thì logo quán treo một chỗ cố định, chữ và đầu người không che ở cảnh toàn.
- Đồ ăn cắt từ hình thật, không vẽ lại, không tô đè để xoá món.
- Lật hình người thì chữ vẽ sau.

## 4. Lời và nhịp
- Che hết khung trước, đọc một bong bóng, đoán người nghe. Đoán sai thì đổi chữ.
- Trẻ con trong phim không nói móc, không trách người lớn.
- Yếu tố thời sự (lễ, năm mới) phải là lý do làm chuyện xảy ra, không phải lời bình bên ngoài.
- Cho nhân vật quãng im, lấy đà, phản ứng rồi mới tới câu sau. Phim dài tối đa khoảng 2 phút, không bắt buộc kéo đủ.
- Phim hoạt hình xuất 30 khung mỗi giây là đủ mượt.

## 5. Chuyển từ hoạt hình sang cảnh thật
Cách đã làm: tay vẽ nhấc vung vẽ, nét cọ bung ra thành tay thật, vung thật; khép lại quanh miệng nồi để về hoạt hình.

## 6. Chia việc

| Việc | Ai làm |
|---|---|
| Mẫu nhân vật, bàn tay, dáng phải đổi tư thế, bố cục và màu | Người (hoặc trợ lý AI) vẽ đẹp nhất bạn có |
| Viết bộ cử động, dựng cảnh, ghép lớp, sửa góc tay và đường áo | Thợ dựng |
| Đổi chữ, màu, số trong khối có sẵn; dựng loạt; làm tờ khung | Việc lặp, giao cấp đơn giản |

- Viết hợp đồng chung trước (mỗi cảnh một tệp, hàm thuần theo giây, ai ghi tệp nào) thì nhiều người dựng song song được.
- Mỗi người một thư mục tạm, mỗi tệp mã chỉ một người sửa.
- Đề giao phải có câu kịch bản của từng dáng, kẻo người chấm chê đúng chỗ truyện cố ý.
- Chỉ lỗi cho rõ: khớp nào, dời hướng nào, bao nhiêu. "Cho mềm hơn" thì không ai biết sửa.

## 7. Tiêu chí duyệt

**Máy đo** (ngưỡng đặt cho video 60 khung mỗi giây; xuất 30 khung thì đổi số tương ứng):
- Số khung bằng số giây nhân số khung mỗi giây đã chọn; không có hai khung liền giống hệt nhau (đứng yên nhân vật vẫn thở).
- Thân đi không quá 45 px mỗi khung; vận tốc giữa hai khung liền đổi không quá 9 px, trừ lúc chạm đất, giật mình.
- Chân đang đứng lệch không quá 1 px.
- Nhân vật chiếm 2 đến 8% khung hình; cách mép lớp vẽ từ 4 px trừ khi cố ý khuất.
- Vẽ hai lần cùng một khung cho ảnh giống từng điểm.

**Mắt nhìn** (ảnh cỡ thật):
- Che chữ, nhìn 1 giây đoán đúng cảm xúc và hành động.
- Động tác lớn có lấy đà 4 đến 8 khung, quá đà rồi về trong 8 đến 16 khung; phụ kiện đi trễ hơn thân 2 đến 6 khung.
- Có bóng ở chỗ chân chạm, sáng cùng hướng với cảnh; không viền trắng như dán.
- Ghép với món thật thì món vẫn là vai chính.
- Khớp gập đúng chiều; cắt từng chỗ tay chạm, phóng to, hỏi "nhìn một giây có ghê không", "ngón này của ai".

**Lỗi cử động hay gặp:**
| Lỗi | Đích |
|---|---|
| Vật tự bay | Vật di chuyển phải có tay chạm ít nhất 6 khung, trước và sau |
| Nhân vật lại gần máy mà vẫn bé | Cỡ theo khoảng cách |
| Đám đông đổi hình giữa cảnh | Nền chỉ đổi ở chỗ cắt cảnh |
| Người bỗng xuất hiện | Ai có trong cảnh thì có từ khung đầu, trừ khi truyện cần vào sau |
| Đồ ăn biến mất | Thấy vào miệng 6 đến 8 khung rồi mới phồng má |
| Chữ kêu mà mặt chưa đổi | Mặt đổi trước hoặc cùng khung với chữ |
| Phóng to đột ngột che mặt | Đổi cỡ từ 8 khung trở lên, soi từng khung |
