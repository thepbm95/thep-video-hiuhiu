# Hiệu ứng theo góc kể

Tra theo điều bạn muốn kể, rồi xem điều kiện của từng hiệu ứng. Đây là gợi ý chỗ hợp, không phải khuôn: món nào cũng dùng được, miễn cảnh đủ điều kiện.

**Quan trọng:** các hiệu ứng trong tài liệu này đã được dựng thử bằng script riêng và duyệt bằng video mẫu, nhưng **chưa gắn vào phần mềm của gói**. Muốn dùng phải tự dựng theo thông số (ví dụ bằng Python với OpenCV và ffmpeg). Hiệu ứng có sẵn trong phần mềm xem ở [so-hieu-ung.md](so-hieu-ung.md). Thông số tính trên khung 1080 x 1920, 30 khung mỗi giây; "px" là điểm ảnh. Riêng các mục 10 đến 12 được dựng mẫu ở 60 khung mỗi giây.

## 0. Bảng tra

| Muốn kể | Hiệu ứng |
|---|---|
| Mở đầu, giữ người xem | Tường ảnh chọn món, tường ảnh đĩa bật ra, ô ảnh bay quanh chữ, chữ tách đôi, mở khung theo nhịp, chữ tung nảy, chữ nhún |
| Gợi tò mò rồi bật mí | Chữ đảo vần, xé giấy, chữ tung nảy bật theo nắp |
| So xưa nay, trước sau | Cảnh cũ bừng màu, chữ viết tay, so màu trước và sau, khớp hình, flashback |
| Soi bên trong, khoe chi tiết | Kính lúp, chữ bay kèm mũi tên, mờ viền, dải sáng, khoanh tay và mũi tên, nét toả |
| Nhiều món | Tường ảnh (ba kiểu), ô ảnh bay, chữ tách đôi, món bật ra trước |
| Quá trình | Mốc công đoạn, khớp hình, flashback, chữ nhấn từ, máy trượt |
| Giới thiệu một món, một người | Tiêu đề hai tầng, cắt viền giấy, chữ nằm trên bàn, máy trượt |
| Mời khách, kết | Tường ảnh thu nhỏ, chữ nhún, bút sáp sau chữ, icon |
| Chuyển cảnh | Khớp hình, xé giấy, cọ sơn quét, mặt kính trượt, món bật ra trước, vật che, dải đèn dầu, mở vung loé sáng |
| Chữ làm từ chất liệu (mở đầu, tên món, câu kể) | Mục 10: bảng phấn, rèm vải, thẻ gỗ, biển khắc, lá vàng, tem giấy, giấy ghi chú, bảng số lật và các kiểu khác |
| Minh hoạ độ chín, lỗi nấu, đố và chốt | Mục 11 |
| Phối nhiều hiệu ứng thành một ý | Mục 12 |

## 1. Mở đầu và nhiều món

### Tường ảnh chọn món
- **Dùng khi:** mở đầu, từ nhiều món dồn vào một món rồi kể chuyện món đó.
- **Tránh khi:** món được chọn không phải món của video; không đủ 9 món khác nhau có cảnh sạch.
- **Clip cần:** 12 ô món khác nhau, đĩa trọn, mỗi đoạn sạch từ 1,4 giây (chạy chậm được); món chọn yên ít nhất 3 giây, đẹp cả khung dọc lẫn khung cắt 3:4.
- **Cách dựng:** tường ô 360 x 480, khe 22, bo góc 24, nghiêng 6 độ, cột bên trôi xuống, cột giữa trôi lên 40 px mỗi giây, nền nâu tối. Câu hỏi có ngay khung đầu. Viền vàng dừng ở hai món (mỗi món 0,3 giây) rồi tới món chọn (0,5 giây); ô khác tối còn 35%. Ô chọn phóng đầy khung trong 1 giây, tường xoay về thẳng. Tên món hiện khi đã đầy khung. Tối đa 1 lần mỗi video.
- Viền vàng nhảy qua nhiều ô; mỗi video một đường nhảy và ô dừng khác nhau.
- **Lỗi đã gặp:** ô chạy chậm và nguồn gần tĩnh thì tường trông đứng; đoạn cuối clip lòi ngón tay, phải cắt bớt; tên món đè vành đĩa.

### Tường ảnh, đĩa món bật ra
- **Dùng khi:** muốn món mở đầu nổi mạnh hơn kiểu trên; đĩa tròn nhìn từ trên.
- **Tránh khi:** đĩa bị cắt mép hoặc bị che; máy lia nhanh; video đã dùng kiểu trên.
- **Clip cần:** đĩa trọn vành, không tay, không chữ che, máy gần yên.
- **Cách dựng:** đĩa tách nền bay ra giữa trong 0,95 giây (vượt đà không quá 4%), rộng khoảng 87% khung, đứng 1,5 giây trước tường tối và nhoè, có bóng đổ, rồi hoà 10 khung vào cảnh thật.
- **Lỗi đã gặp:** vành đĩa phải chấm tay cho từng đĩa; lúc hoà, đĩa lệch quá 12 px là thấy nhảy.

### Tường ảnh thu nhỏ (kết)
- **Dùng khi:** kể xong món thì lùi ra cho thấy quán có nhiều món, kèm lời mời.
- **Tránh khi:** đang giữa chuyện một món; không đủ 9 món có cảnh sạch; cảnh dưới 4 giây.
- **Cách dựng:** món đang đầy khung thu nhỏ trong 0,95 giây về đúng ô của nó, giữ tường khoảng 3 giây, chữ mời hiện khi tường đã lộ, vùng sau chữ tối nâu. Cân màu từng ô để đĩa và bàn cùng tông.
- **Lỗi đã gặp:** vài ô lộ đồ bếp; gạch chân đè dấu nặng của chữ phía trên, nên bỏ.

### Ô ảnh bay quanh chữ
- **Dùng khi:** mở đầu bằng câu hỏi ngắn, quán nhiều món.
- **Tránh khi:** câu quá hai dòng; không đủ 8 món; đã dùng tường ảnh trong cùng video.
- **Clip cần:** ô nào cũng đĩa trọn, nhìn ra món khi cắt 3:4; cảnh cuối đầy khung, yên.
- **Cách dựng:** câu hỏi lớn ở giữa, 9 ô bo góc bay từ sâu ra (xa thì nhỏ, tối, mềm), khoảng 2,5 giây; lao xuyên khe giữa hai dòng chữ vào một món trong 0,8 giây; đứng ít nhất 1,4 giây. Chữ phải đọc được ngay khung đầu.
- **Lỗi đã gặp:** chữ nhún vào từ rỗng làm khung đầu chỉ có một, hai chữ cái, phải cắt bỏ 0,4 giây đầu; ô chạy rất chậm trông giật.

### Chữ tách đôi
- **Dùng khi:** nêu chủ đề 2 đến 3 từ rồi vào món chính; điểm ba món rồi chọn món giữa.
- **Tránh khi:** câu dài; không có ba món đĩa trọn.
- **Cách dựng:** chữ lớn đứng 1,3 giây, vạch sáng quét ngang giữa dòng 0,2 giây, hai nửa dạt lên xuống 0,85 giây, khe mở ra dải ba món đứng 1,3 giây, ô giữa nở đầy khung trong 0,75 giây.
- **Lỗi đã gặp:** ô hẹp cắt mất vành đĩa; nguồn 720p trong một ô mềm hơn các ô khác.

### Mở khung theo nhịp
- **Dùng khi:** cảnh có lửa, hất chảo, đủ ba nhịp đều; mở đầu.
- **Tránh khi:** cảnh tĩnh, máy lia, không đủ ba nhịp, tường phía sau bẩn.
- **Cách dựng:** khung bo góc trên nền nâu đen, rộng 65%, 78%, 90% rồi 100% bề ngang; mỗi nấc mở khớp một cú hất, lệch không quá 2 khung; bung 0,2 đến 0,3 giây, nảy 2 đến 3%; đầy màn giữ ít nhất 1,2 giây. Chữ tan hết trước nấc cuối. Video bên trong không co giãn, chỉ mặt nạ rộng ra.
- **Lỗi đã gặp:** cho món lòi ra ngoài khung bằng tách nền tự động thì mép lỗ chỗ; phóng to cho khuất tường bẩn thì mất mép chảo, nên đổi clip.

### Chữ tung nảy theo chảo
- **Dùng khi:** có động tác hất chảo, mở nắp, múc lên rõ.
- **Tránh khi:** cảnh không có động tác; chữ lệch động tác quá 2 khung; đang có hiệu ứng mạnh khác.
- **Cách dựng:** chữ nhỏ nằm trong chảo, bay lên khi chảo nhấc (0,4 giây, chậm dần), vượt chỗ đậu khoảng 70 px, rơi quá khoảng 60 px, nảy lên khoảng 30 px, nhún nhẹ khoảng 8 px rồi đứng ít nhất 1,5 giây; bẹt và giãn nhẹ lúc chạm.
- **Lỗi đã gặp:** chữ đứng trên chảo quá ngắn thì không ai thấy nó xuất phát từ chảo.

### Chữ nhún (font Shantell Sans)
- **Dùng khi:** lời mời, câu kể vui, tên món cơm nhà, 2 đến 5 từ.
- **Tránh khi:** giá, địa chỉ, giờ mở cửa; câu dài; chuyện trang trọng.
- **Cách dựng:** font chữ viết tay tròn Shantell Sans (giấy phép OFL, gói chưa kèm, tự tải). Mỗi chữ cái nhún 0,68 giây, cách nhau 0,04 giây, đi từ nét mảnh tới đậm (Weight 760), rồi đứng yên để đọc; dòng kem và dòng vàng mật, viền nâu, gạch chân vẽ tay. Tối đa 2 lần.
- **Lỗi đã gặp:** lúc bật, chữ vươn quá mép an toàn phía trên; gạch chân chạm bát.

## 2. Gợi tò mò, bật mí

### Chữ đảo vần
- **Dùng khi:** đổi vần hai từ ra nghĩa mới.
- **Tránh khi:** đảo ra không có nghĩa; đang có thứ khác chuyển động; video liền trước vừa chơi chữ.
- **Cách dựng:** hai vần nhảy vòng qua nhau (một trên, một dưới) trong 0,56 giây, chớp vàng nhỏ, thu vào câu; icon cười (nếu có) bật **sau** khi câu đã đủ chữ. Tối đa 1 lần, khoảng 2 đến 4 video mới dùng lại.

Ngoài ra: nắp nồi bật mở thì cho chữ tung theo nắp (xem chữ tung nảy); vết xé giấy mở ra đáp án như mở quà.

## 3. Xưa và nay, trước và sau

### Cảnh cũ bừng màu
- **Dùng khi:** chuyện xưa và nay, nhớ cơm nhà. Lời về ngày xưa phải có thật.
- **Tránh khi:** video không có đoạn kể chuyện.
- **Clip cần:** 1 đến 2 cảnh nấu rồi một cảnh món đứng yên ít nhất 3 giây, cùng món.
- **Cách dựng:** đoạn đầu nâu ấm giữ khoảng một phần ba màu gốc, chạy 10 khung mỗi giây, có hạt phim, mép nhoè, tối góc; tới cảnh món, màu thật lan tròn từ giữa món ra trong 0,9 giây rồi chạy 30 khung; đứng màu thật ít nhất 1,2 giây. Tối đa 1 lần.
- **Lỗi đã gặp:** đoạn cũ làm món tối đục; chữ đè lên món khi đặt giữa khung; tay người chiếm hết chỗ chữ nên phải đổi clip.

### Chữ viết tay lộ dần
- **Dùng khi:** lời tâm tình, tên món cơm nhà, cảnh êm, lời chúc dịp lễ.
- **Tránh khi:** cảnh nhanh, nền rối, giá, địa chỉ.
- **Cách dựng:** chữ hiện dần theo nét như đang viết. Tối đa 2 lần.

### So màu trước và sau (màu sạch)
- **Dùng khi:** clip ám vàng hoặc tím, đĩa trắng không ra trắng. Chỉnh màu này cũng dùng cho cả cảnh mà không cần so.
- **Tránh khi:** cảnh đang cần màu ấm hoặc cũ; món bị đổi màu sau khi chỉnh.
- **Cách dựng:** cân màu theo vùng đĩa, chỉnh khay và nền nhẹ hơn, món giữ màu thật. Muốn so: vạch quét khoảng 1 giây, chậm lại qua đĩa, trái ghi "Trước", phải ghi "Sau"; không làm xấu bản gốc đi cho khác biệt.
- **Lỗi đã gặp:** nhãn bị vạch cắt ngang; khay nâu ngả xám tím sau chỉnh.

### Flashback xoay nhoè
- **Dùng khi:** một món đổi trạng thái rõ (trơn, phủ, chan).
- **Tránh khi:** hai trạng thái khác ít; đĩa lệch chỗ; có tay, vợt che.
- **Cách dựng:** cả khung xoay nhoè như một khối trong 0,53 giây, món không méo, hình sạch giữa hai cú từ 1,2 giây. Tối đa 2 cú, một cụm.

(Nối khớp hình ở mục 7.)

## 4. Soi bên trong, khoe chi tiết

### Kính lúp
- **Dùng khi:** chất món nhìn thấy được: sốt sánh, thớ thịt, hạt cơm, mặt cắt.
- **Tránh khi:** chi tiết vốn mờ; máy lia nhanh; nhãn nói điều hình không có.
- **Clip cần:** nguồn 4K, đĩa đứng yên 4 đến 5 giây, hai chỗ ngon cách nhau.
- **Cách dựng:** đường kính khoảng 53% bề ngang (35% bị coi là nhỏ), viền vàng mảnh, bóng mềm, phóng đều khoảng 1,6 lần và lấy thẳng từ nguồn lớn; nở 0,25 giây, dừng mỗi chỗ khoảng 1,2 giây, trượt 0,7 giây theo đường cong; nhãn ngắn cạnh vành. Kính bám theo vật nếu máy trôi.
- **Lỗi đã gặp:** phóng quá độ nét nguồn thì mềm; nền còn người và giấy tờ kéo mắt khỏi kính, nên chọn cảnh sạch.

### Chữ bay ra kèm mũi tên
- **Dùng khi:** kể trong món có gì, đi cùng kính lúp trên mặt cắt.
- **Tránh khi:** không nhìn thấy mặt cắt; danh sách quá ba thứ.
- **Cách dựng:** lần lượt ba chữ lớn bay cong ra ba phía, xoay, nảy, đứng yên; mũi tên vẽ tay nét dày khoảng 18 px từ kính ra chữ; cả ba cùng đứng đủ đọc rồi thu vào kính.
- **Lỗi đã gặp:** mũi tên nét mảnh không thấy; ngón tay cầm đĩa ở mép, phải phóng cắt bỏ.

### Mờ viền
- **Dùng khi:** dồn mắt vào một món khi quanh nó có nhiều đồ.
- **Tránh khi:** hai món cùng quan trọng; vành đĩa ra ngoài khung; nền vốn đã mờ.
- **Cách dựng:** vùng elip giữ nét ôm trọn món, ngoài đó kéo nhoè theo tia (mức 0,07) cộng nhoè mềm (7,5), tối mép khoảng 10%; vào trong 0,9 giây rồi giữ. Máy trôi thì elip phải bám theo đĩa. Nhoè quanh phải thấy rõ ngay. Tối đa 2 lần.
- **Lỗi đã gặp:** nhoè quá nhẹ không ai nhận ra; elip cố định trên clip máy xích thì món bị mờ.

### Dải sáng
- **Dùng khi:** khoe đúng một chi tiết.
- **Tránh khi:** đoạn dưới 4 giây, máy lắc, cảnh vốn tối.
- **Cách dựng:** cả khung tối còn khoảng 19% độ sáng, chừa dải sáng khoảng 420 px mép mềm 120 px; khép 0,9 giây kèm phóng nhẹ 1,12, giữ 1,8 giây, mở 0,8 giây. Tối đa 1 lần.
- **Lỗi đã gặp:** làm nhanh và tối nhẹ thì khách không thấy có hiệu ứng.

### Khoanh tay và mũi tên
- **Dùng khi:** chỉ một chi tiết, món tách khỏi nền rõ, máy gần yên.
- **Tránh khi:** máy lia, tay che món, nhiều món cùng khung.
- **Cách dựng:** nét vẽ tay ôm viền món, mũi tên chỉ chi tiết. Tối đa 1 lần.

### Nét toả theo tay
- **Dùng khi:** đặt miếng xuống đĩa, chạm đũa, rắc hành; chỉ cách ăn (chấm vào đâu).
- **Tránh khi:** tay ra khỏi khung, động tác liên tục, cảnh buồn chậm.
- **Cách dựng:** nét cọ vàng thuôn (đuôi 4 px, đầu 32 px) bám đường đũa; đúng khung chạm thì 7 tia kem dày 12 đến 16 px bắn ra (0,23 giây) rồi tan (0,3 giây). Tối đa 2 lần.
- **Lỗi đã gặp:** nét và tia mảnh quá gần như không thấy trên đĩa sáng; phải che đũa và tay để nét không đè lên.

## 5. Quá trình chế biến

### Mốc công đoạn
- **Dùng khi:** 3 đến 4 công đoạn của một món, mỗi đoạn dùng được từ 2,1 giây, máy yên.
- **Tránh khi:** thiếu cảnh công đoạn; muốn ghi giờ, số phút mà không có số thật.
- **Cách dựng:** mỗi cảnh một chữ mốc to (khoảng 128 px, vàng cam viền nâu), đổi đúng điểm cắt: chữ cũ trượt ra, chữ mới trượt vào; giữa hai cảnh máy "vuốt" khoảng 0,47 giây (trượt, xoay 4 độ, nhoè). Tên món chỉ hiện ở cảnh cuối.
- **Lỗi đã gặp:** nhiều chữ phụ làm rối; màu cam của gia vị bị gắt sau đổi HDR, phải dịu lại.

### Chữ nhấn từ
- **Dùng khi:** đọc theo nhịp thao tác, cụm 2 đến 4 từ, từ khoá to.
- **Tránh khi:** câu dài; không có chỗ trống phía trên. Mỗi cụm đứng ít nhất 1,3 giây, tối đa ba cụm.

### Máy trượt, chữ dính cảnh
- **Dùng khi:** đi từ toàn cảnh vào chi tiết mà không cắt.
- **Tránh khi:** nguồn mềm nét; không có mặt phẳng cho chữ.
- **Clip cần:** 4K, máy gần yên, mặt phẳng sạch.
- **Cách dựng:** tên món nằm cạnh món, bám mặt bàn từ khung đầu; khung nhìn tiến và trượt vào món trong khoảng 1,35 giây (phóng 1,06 lên 1,55), chữ trôi theo cảnh rồi tan; chữ thứ hai viết ra ở chỗ mới. Đứng trước ít nhất 1 giây, sau 1,3 giây. Tối đa 1 lần.
- **Lỗi đã gặp:** clip cầm tay phải khoá khung trước; vật bị cắt ở mép vẫn ổn khi máy đang tiến vào món.

## 6. Giới thiệu một món, một người

### Chữ nằm trên mặt bàn
- **Dùng khi:** giới thiệu món nhẹ nhàng, cảnh nhìn từ trên, bàn trống.
- **Tránh khi:** mặt bàn trơn không vân, máy lia nhanh, chỗ trống hẹp.
- **Cách dựng:** tên món nghiêng theo phối cảnh mặt bàn, có bóng; hiện từng dòng, đứng khoảng 2 giây, nhấc lên và tan trong 0,9 giây. Tối đa 1 lần.
- **Lỗi đã gặp:** chữ rung do cách bám sai dù số khớp của máy rất đẹp. Bám cả mảng vân gỗ quanh chữ thì hết; đạt khi chữ lệch so với bàn thật dưới 1 px ở phần lớn khung.

**Chữ, nhãn dính theo cảnh:** bám đúng mặt chữ nằm trên; chọn vùng lớn, có vân, có trong khung suốt lúc chữ hiện; bỏ tay, đũa, hơi nóng, bóng loá ra khỏi vùng bám; không đạt thì đổi cảnh hoặc để chữ đứng yên.

### Tiêu đề hai tầng kèm ảnh món
- **Dùng khi:** giới thiệu món lần đầu, có tên đủ và ảnh món tách sạch.
- **Tránh khi:** tên món chưa chắc; khung đã đầy.
- **Cách dựng:** tên món to hai tầng, ảnh món tròn bên cạnh. Tối đa 1 lần.

### Cắt viền giấy
- **Dùng khi:** giới thiệu người nấu hoặc món đinh.
- **Tránh khi:** tách nền không sạch cả đồ đựng; chủ thể bị khung cắt.
- **Cách dựng:** dừng hình, tách chủ thể, viền giấy xé dày mỏng không đều 15 đến 34 px có bóng, rung nhẹ; chủ thể phóng 1,00 lên 1,04, nền phủ nâu; nhãn là vệt sơn cọ màu kem mép gai, quét 0,33 giây; đứng ít nhất 1,5 giây rồi chạy tiếp. Tối đa 1 lần.
- **Lỗi đã gặp:** công cụ tách nền thủng ở lòng nồi, phải vẽ thêm đường bao bằng tay; viền trơn trông giả.

## 7. Chuyển cảnh

Mặc định vẫn là cắt thẳng. Chuyển cảnh mạnh tối đa 2 lần mỗi video.

### Nối khớp hình
- **Dùng khi:** đang nấu rồi lên mâm, trước và sau; hai cảnh có vật cùng dáng, cùng chỗ, cùng cỡ, cùng động tác (nhấc vung nồi sang nhấc nắp niêu, muôi rưới sang thìa rưới, chảo tròn sang đĩa tròn).
- **Tránh khi:** tâm hai vật lệch quá 20 px sau khi chỉnh; phải phóng quá 1,6 lần; khác món.
- **Cách dựng:** dịch và phóng cho hai vật trùng nhau, cắt thẳng, không hoà; chỉnh hai bên cùng tông. Kiểm bằng cách chồng hai khung mờ 50%. Tối đa 2 lần.

### Xé giấy
- **Dùng khi:** sang món khác, sang ý khác; từ bếp ra đĩa đẹp.
- **Tránh khi:** đường rách chẻ đôi món; cảnh dưới 1,5 giây; đoạn êm.
- **Cách dựng:** cả cú 0,9 giây: vết rách chạy dọc 0,3 giây, hai mảnh kéo ra, mảnh nhỏ ra trong khoảng 0,56 giây; đường rách lệch một bên; mép lởm chởm màu kem, có xơ và bóng. Tối đa 1 lần.
- **Lỗi đã gặp:** mảnh nhỏ đi quá nhanh; đường rách cắt giữa miếng ngon.

### Cọ sơn quét
- **Dùng khi:** từ bếp ra thành phẩm; đoạn vui, thủ công.
- **Tránh khi:** hai cảnh cùng màu; máy lia; cảnh dưới 1,4 giây.
- **Cách dựng:** 4 nhát cọ khô quét trái phải xen kẽ từ trên xuống, nghiêng 7 đến 12 độ, nét mảnh mép khô, viền vàng mật mỏng 2 đến 10 px, cả cú 1,4 giây. Mỗi cú đổi bộ nhát cho khỏi lặp. Tối đa 2 lần.
- **Lỗi đã gặp:** bản vệt sơn dày trông như mành tre và xấu; viền đè lên cảnh mới để vệt mờ ngang món.

### Mặt kính trượt
- **Dùng khi:** từ bếp ra bàn, từ toàn sang cận, đoạn sang và êm.
- **Tránh khi:** cảnh dưới 2,2 giây, đoạn dồn nhịp, hai cảnh lệch tông mạnh.
- **Cách dựng:** tấm kính rộng khoảng 22% khung đi ngang, sau kính là cảnh mới; trong kính phóng ngang 1,11, lệch 30 px, hai mép có vệt sáng; mỗi lượt khoảng 1,7 giây (1,1 giây bị coi là nhanh). Tối đa 2 lần.

### Món bật ra trước
- **Dùng khi:** sang món mới có đĩa trọn, tách sạch.
- **Tránh khi:** đĩa bị cắt, tách lem viền, hai cảnh cùng món cùng góc.
- **Cách dựng:** món của cảnh sau tách nền, bay đè lên cảnh trước rồi khớp đúng chỗ khi đổi cảnh. Tối đa 2 lần.

### Vật che
- **Dùng khi:** đi vào quán, qua các phòng.
- **Tránh khi:** không có vật thật che kín khung.
- **Cách dựng:** cột hoặc tấm gỗ trong clip lướt qua che kín, cảnh mới lộ sau nó. Phải quay chủ đích; clip quay ngẫu nhiên hầu như không dùng được.

## 8. Mời khách, kết

### Bút sáp sau chữ
- **Dùng khi:** câu ngắn cần nhấn, lời kể gần gũi.
- **Tránh khi:** câu quá hai dòng; nền rối làm vệt chìm.
- **Cách dựng:** chữ hiện 0,3 giây, vệt sáp quét sau chữ từng dòng 0,47 giây. Vàng mật với chữ nâu là mặc định; chỗ đặt chữ sáng màu thì cam đất với chữ kem viền nâu. Tối đa 2 lần.
- **Lỗi đã gặp:** chữ nâu chìm trên inox trước khi vệt tới, cần quầng kem quanh chữ.

### Icon
Càng ít càng tốt, chỉ khi đúng chỗ đó thật sự vui. Bỏ icon đi mà cảnh không kém vui thì bỏ. Gói có hai icon tự vẽ ở [assets/icon](../assets/icon/README.md).

Tường ảnh thu nhỏ (mục 1) và chữ nhún cũng hợp cảnh kết.

## 9. Ghép hiệu ứng

- Một cảnh được phối **2 đến 4 hiệu ứng** khi bố trí hợp cảnh, tính cả hiệu ứng chữ và chuyển cảnh vào cảnh đó. Đó là trần, không phải mục tiêu; một hiệu ứng đã đủ ý thì dừng ở một.
- **Mỗi lúc chỉ một thứ chuyển động mạnh.** Một hiệu ứng chính kéo mắt, cái phụ đỡ; hoặc cái sau bắt đầu khi cái trước đã dừng.
- Ghép khi cả hai cùng phục vụ một ý. Cảnh ghép từ hai hiệu ứng trở lên thì viết được một câu vì sao.
- Hiệu ứng nào cũng phải đủ điều kiện cảnh riêng của nó.

| Cặp | Ý | Trạng thái |
|---|---|---|
| Tường ảnh chọn món + đĩa bật ra | Từ nhiều món dồn vào một | Đã có mẫu |
| Kính lúp + chữ bay kèm mũi tên | Trong món có gì | Đã có mẫu |
| Chữ đảo vần + icon cười | Bật mí rồi cười | Đã có mẫu |
| Mờ viền + cắt viền giấy | Nền lùi, món thành nhân vật | Chưa dựng thử |
| Khớp hình + chữ nhấn từ | Hình đổi, chữ đổi cùng nhịp | Chưa dựng thử |
| Cảnh cũ bừng màu + chữ viết tay | Lời nhớ lại rồi bừng màu | Chưa dựng thử |

Cặp chưa dựng thử thì làm mẫu cho người duyệt xem trước.

## 10. Chữ và đồ hoạ làm từ chất liệu

Gu chung: chất liệu gần với bếp và quán (gỗ, phấn, giấy, men gốm, cọ, đèn vàng), đặt ở khoảng trống, món là vai chính, mỗi kiểu một động tác rõ. Nhìn là gọi được tên chất liệu. Số giây dưới đây là của video mẫu, khung 1080 x 1920.

Ba quy tắc chung:
- Vật đang viết hoặc vẽ (phấn, bút, cọ) cùng màu với nét nó để lại; đổi màu thì đổi vật lúc đã nhấc lên.
- Vật treo (thẻ, bảng, rèm) thả chậm, đung đưa rồi tắt dần ít nhất 1 giây, mỗi vật lệch nhịp một chút.
- Hạt, vụn do đồ hoạ sinh ra nhỏ như rắc gia vị và rơi vào chảo hoặc món.

### Bảng phấn
- **Dùng khi:** mở đầu bằng một câu hỏi rồi đáp; món ở nửa dưới, nửa trên trống, máy gần yên.
- **Tránh khi:** câu quá hai dòng; bảng che món.
- **Cách dựng:** bảng đen khung gỗ treo dây thả xuống; phấn trắng viết từng nét câu hỏi, nhấc lên, đổi phấn vàng viết câu đáp và gạch chân. Chữ hiện theo nét, không hiện cả cụm. Mẫu dài 5,35 giây.

### Rèm vải khép
- **Dùng khi:** mở đầu bằng câu hai vế đối nhau; bếp đang nấu; phía trên món trống một dải ngang.
- **Tránh khi:** câu không chia được hai vế; vế dài phải thu nhỏ chữ; đồ ăn hất chạm rèm.
- **Cách dựng:** sào tre hạ xuống, hai cánh rèm mang hai vế trượt vào và khép ở giây 1,26; đung đưa khoảng 4 độ, tắt dần trong khoảng 1,25 giây; chữ đứng thêm khoảng 1,7 giây. Mẫu dài 4,2 giây.

### Thẻ treo thả từng từ
- **Dùng khi:** câu bốn từ, bếp đang nấu, phía trên món đủ hai hàng thẻ.
- **Tránh khi:** câu dài; thả nhanh; thẻ hiện mờ dần (trông như bóng ma) hoặc xuống rồi đứng im ngay.
- **Cách dựng:** bốn thẻ thả ở giây 0,19 / 0,63 / 1,06 / 1,50; mỗi thẻ rơi 0,80 giây từ nằm ngang xuống đứng, đung đưa 13, 7, 3,5, 2 độ, tắt trong khoảng 1,3 giây, lắc ngang gần 3 độ; đủ chữ đứng 1,42 giây. Mẫu dài 5 giây.

### Biển gỗ khắc chữ
- **Dùng khi:** câu mời hai dòng ngắn; chảo hoặc nồi mở miệng nằm ngay dưới biển.
- **Tránh khi:** dăm gỗ to, bụi gỗ; hạt che chữ hoặc rơi ra ngoài chảo.
- **Cách dựng:** đục khắc chữ chìm theo từng nét; hết dòng 1, đục nhấc lên lướt đường cong xuống dòng 2 trong 0,40 giây (nhanh nhất 40 px mỗi khung); hạt gỗ 3 đến 7 px (26 đến 39 hạt cùng rơi) rơi xuống chảo rồi tan; chữ đứng 1,32 giây. Mẫu dài 6,87 giây.

### Chữ dát lá vàng
- **Dùng khi:** mở đầu bằng cụm ngắn ấm, trang trọng; phía trên là nền trơn, tối.
- **Tránh khi:** nền sáng hoặc rối; muôi, món nhấc lên chạm chữ; câu dài.
- **Cách dựng:** chữ đỏ son hai dòng; lá vàng phủ dần từ trái sang phải, hết dòng trên tới dòng dưới (tới khoảng giây 2); chổi lông quét (giây 1,8 đến 2,6), lá thừa bay đi, lộ mép đỏ và vài vẩy vàng; chữ đứng 1,75 giây. Mẫu dài 4,37 giây.

### Thẻ gỗ trượt ngang
- **Dùng khi:** tên món, nhãn ngắn; món lớn, phía trên còn chỗ.
- **Tránh khi:** câu dài; thẻ sát món (khe từ 40 px ở mọi khung, kể cả lúc đang trượt).
- **Cách dựng:** thẻ khắc tên, buộc dây đay, trượt từ trái vào trong 0,48 giây có nhoè chuyển động, dừng êm; đuôi dây đung đưa trễ rồi yên. Mẫu dài 2,8 giây.

### Tem giấy đóng triện
- **Dùng khi:** giới thiệu tên món; món ở nửa dưới, phía trên là tường trống.
- **Tránh khi:** tem chạm đồ vật bên cạnh; triện hạ, nhấc nhanh.
- **Cách dựng:** tem giấy kraft răng cưa mang tên hai dòng dán xuống, yên từ giây 0,78; triện gỗ vào từ góc trên phải ở giây 1,7, ấn, nhấc từ giây 2,6, để lại dấu son không chữ; đứng 1,3 giây. Triện không che tên món ở khung nào. Mẫu dài 4,6 giây.

### Tên món viết tay, vệt sốt gạch chân
- **Dùng khi:** tên món một dòng; món đã bày đĩa; phía trên là nền trơn, tối hoặc xám.
- **Tránh khi:** nền sáng làm chữ chìm; tên dài quá một dòng; tay lọt khung; hiện chữ bằng vệt quét thay cho nét viết.
- **Cách dựng:** chữ kem viền nâu viết theo nét từ giây 0,2 đến 2,8, chữ trước dấu sau; viết xong mới quệt vệt sốt cam (giây 3,0 đến 3,9). Mẫu dài 5,2 giây.

### Vệt cọ màu nước phía sau từ khoá
- **Dùng khi:** câu ngắn có một cụm cần nhấn.
- **Tránh khi:** vệt chạm món hoặc vành đĩa; vệt trùng màu nền; quét cả câu.
- **Cách dựng:** hai dòng chữ rõ từ đầu; vệt cọ quét trái sang phải sau cụm từ khoá trong 0,45 đến 0,5 giây, mép loang nhẹ rồi đứng yên; chữ không đổi chỗ, không đổi màu. Mẫu dài 3,2 giây.

### Câu kể đổi màu theo giọng đọc
- **Dùng khi:** có giọng đọc và có mốc từng từ; câu 6 đến 9 từ, hai dòng.
- **Tránh khi:** không có giọng đọc; câu quá hai dòng.
- **Cách dựng:** chữ kem dày viền nâu có sẵn từ đầu; từng từ ngấm sang đỏ từ chân lên, từ đang đọc nhấc 4,5 px; cả câu đỏ đứng 1,4 giây. Khe giữa hai từ tính từ viền tới viền từ 0,27 cỡ chữ (mẫu: 23 px ở cỡ 85); thiếu chỗ thì giảm cỡ chữ. Mốc giờ phải lấy theo giọng thật, không dùng lại nhịp của mẫu.

### Giấy ghi chú có mũi tên
- **Dùng khi:** khoe một thứ nhìn thấy rõ trong món (hạt, rau, sốt) bằng câu ngắn.
- **Tránh khi:** mũi tên chỉ nhầm nguyên liệu; giấy chạm đĩa; nói điều hình không có.
- **Cách dựng:** mẩu giấy ô ly xé mép, chữ mực tím, bay vào từ trên, nằm yên ở giây 0,95; mũi tên vẽ từ giây 1,6 đến 2,7, đầu mũi tên bám đúng vật khi máy xê dịch; đứng 1,3 giây. Mẫu dài 4,03 giây.

### Bảng số lật
- **Dùng khi:** mâm có vài thứ đếm được; cạnh mâm có mặt bàn trống; máy gần yên.
- **Tránh khi:** số không khớp số thứ thấy trong hình; số không có nguồn (giá, số liệu); nhãn dài (ô nhỏ, tên có dấu chồng thường không vừa).
- **Cách dựng:** bảng sắt tráng men bám mặt bàn; bốn nấc bắt đầu ở giây 0,95 / 1,95 / 2,95 / 3,95, mỗi nấc lật và khựng trong 0,65 giây, tên lật ra cùng số; đủ bốn đứng 1,4 giây. Chữ thường trên bảng cao từ 46 px. Mẫu dài 6 giây.

### Dải đèn dầu quét qua (chuyển cảnh)
- **Dùng khi:** sang món hoặc ý mới, giọng êm; hai cảnh cùng góc nhìn, món cùng cỡ.
- **Tránh khi:** dải thẳng, hẹp như đèn pin; quét nhanh; cảnh trước chưa kịp thấy.
- **Cách dựng:** dải sáng ấm cong, rộng hẹp không đều, mép tan mềm, đi qua khung trong khoảng 1,28 giây, vào ra êm; chỗ đổi cảnh nằm trong vùng sáng. Mẫu dài 2,8 giây.

### Món xong, bát nhỏ chiếu lúc nấu
- **Dùng khi:** khoe món xong và nhắc nó được nấu ra sao; hai clip phải cùng một món.
- **Tránh khi:** màn chính là lúc nấu (đảo vai); bát bay khi chữ chưa tan; bát mờ dần thay vì thu nhỏ.
- **Cách dựng:** đĩa món xong đầy khung; góc trên có bát gốm chiếu cảnh đang nấu, cạnh là một câu viết tay; chữ tan hết rồi bát bay cong về đĩa, thu nhỏ khoảng 0,35 giây rồi mất; món đứng lại 0,6 giây. Mẫu dài 4,1 giây.

### Mâm bốn món (kết)
- **Dùng khi:** tóm lại bốn món vừa kể và mời khách.
- **Tránh khi:** đĩa bị cắt vành; đĩa đè nhau; câu mời chưa đủ lâu để đọc.
- **Cách dựng:** mâm gỗ tròn nhìn thẳng từ trên; bốn đĩa đặt lần lượt cách nhau khoảng 0,4 giây, đĩa đặc, có bóng; biển gỗ nhỏ ghi tên quán và câu mời, đứng khoảng 1,75 giây sau khi đủ chữ. Món là ảnh tĩnh lấy từ clip. Mẫu dài 5,1 giây.

## 11. Minh hoạ và điểm nhấn theo khoảnh khắc

Đồ hoạ minh hoạ phải chuyển động liền mạch (thanh chạy, vật lăn, vật trượt), không phải các ô đứng yên đổi chỗ khoanh. Cùng một ý thì mỗi món đổi hình, chất liệu và nhịp theo món đó.

### Thang độ chín
- **Dùng khi:** món đổi màu thấy rõ khi nấu.
- **Tránh khi:** phải đảo thứ tự clip; ghi nhiệt độ, thời gian; dùng lại hình 3D của món khác.
- **Cách dựng:** vệt cọ cong; vật 3D hình chính món đó lăn dọc vệt, đổi màu qua ba nấc chín, mỗi nấc một câu; cuối cùng nhảy vào chỗ món thật, có mũi tên và câu kết. Mẫu dài 6 giây.

### Chữ theo nhịp tay
- **Dùng khi:** xào, rang, trộn, chiên có cú hất, cú xóc hoặc nhát dao thấy rõ.
- **Tránh khi:** không có đỉnh nhịp; chữ nằm trên món quá 0,6 giây.
- **Cách dựng:** chữ bật đúng đỉnh cú hất (lệch tối đa 1 khung), bay theo đà, rơi nảy, đậu ở mép sau chảo; cụm cuối đọc trọn từ 1 giây. Món trộn thì chữ nảy thấp; món chiên thì chữ nhỏ, rung nhẹ. Mẫu dài 5,3 giây.

### Đôi đũa làm hai thanh so
- **Dùng khi:** so hai thứ một cách vui; cạnh nồi đang nấu có hơi thật; phía trên món còn chỗ.
- **Tránh khi:** trông như bảng phần mềm; phải vẽ khói.
- **Cách dựng:** đũa sẫm và đũa sáng là hai thanh so có nhãn; đũa trên lùi lấy đà rồi vọt dài theo tiêu đề, đũa dưới thụt lại kèm mũi tên; cuối bài hiện tên món. Mẫu dài 6 giây.

### Hậu quả bằng màu
- **Dùng khi:** nói tới lỗi nấu, lời dạng "nếu"; 4 đến 7 giây.
- **Tránh khi:** mất màu cả khung; gợi là món thật của quán bị hỏng.
- **Cách dựng:** chỉ món đổi màu rồi màu thật tràn lại. Quá lửa phải ra đúng quá lửa (sẫm, cháy cạnh, héo), không xám hay ngả nâu phim cũ, kẻo người xem tưởng là cảnh hồi tưởng.

### Gạch loại trừ rồi lật
- **Dùng khi:** chốt một đáp án trong ba món hoặc ba nguyên liệu.
- **Tránh khi:** không đủ ba thứ có cảnh rõ; món bị gạch trông mất ngon; mặt bàn có chữ in sẵn.
- **Cách dựng:** hai thẻ bị nét cọ gạch, thẻ thứ ba bung ra; giữ đúng thứ tự thời gian của clip gốc; chữ cách mép trên từ 100 px, mỗi chữ đọc từ 0,9 giây. Tối đa 1 lần. Mẫu dài 6,8 giây.

### Báo nguy lúc cao trào
- **Dùng khi:** có lửa bùng thật, một đỉnh rõ.
- **Tránh khi:** không có lửa thật; phải vẽ khói.
- **Cách dựng:** đúng đỉnh lửa: viền ấm (khoảng 12 đến 15% mép trên), rung, lệch màu một nhịp, chữ bật. Tối đa 1 lần. Mẫu dài 4,5 giây.

### Mở vung loé sáng
- **Dùng khi:** clip nhấc nắp liền một mạch, có hơi thật, món trong nồi thấy rõ.
- **Tránh khi:** phải vẽ khói; không thấy khoảnh khắc nhấc nắp; nguyên liệu nêu trong chữ không nhìn ra.
- **Cách dựng:** đúng khung nhấc nắp: loé sáng ấm, hơi thật, món lộ ra, hiện tên món; quanh lúc mở chạy chậm nếu nguồn đủ khung. Tối đa 1 lần. Mẫu dài 5 giây.

### Nhãn luật vui
- **Dùng khi:** video có người, giọng đùa.
- **Tránh khi:** nền nhiều chữ in, logo; giấy đè mặt, tay.
- **Cách dựng:** mẩu giấy dán băng keo, chấm mực, kèm câu "luật" vui; hai tờ rách khác nhau. Tối đa 1 lần. Mẫu dài 5,5 giây.

## 12. Kiểu phối: nhiều hiệu ứng thành một ý

Mỗi kiểu dưới đây đã dựng mẫu. Cảnh không đủ điều kiện thì đừng ép. "Máy gần yên từ N giây" nghĩa là đoạn nguồn dùng được phải dài chừng đó.

| Kiểu | Gồm | Dùng khi | Cảnh cần có | Chỗ dễ hỏng |
|---|---|---|---|---|
| Lia mâm, gạch, đóng mộc | Lia qua ba đĩa, gạch hai món, đóng mộc món chọn | Chọn một trong ba món | Ba đĩa cùng mặt bàn, cùng ánh sáng, chéo từ trên, phía trên trống | Đĩa cắt sát mép; mộc đè chữ |
| Lửa nung chữ | Chữ theo nhịp, chữ đỏ như than rồi nguội | Lửa bùng khi áp chảo, rang | Lửa thật, mảng tường sạch phía trên, không có mặt người | Chữ mờ lúc lửa bùng |
| Câu luật vui, món bật ra | Nhãn giấy, món bật ra, nét toả | Câu đùa trước khi đặt món | Cùng một chỗ đủ ba đoạn: bàn trống, đĩa trọn, tay đặt đĩa; đĩa khác màu nền | Đĩa tách nền đứng lâu, nhỏ hơn đĩa thật |
| Món này nhớ món kia | Kiểu chữ riêng, lao xuyên chuyển cảnh, tiêu đề hai tầng | Nối món chính sang món ăn kèm | Cảnh 1 máy yên, góc trên phải trống, từ 3,2 giây; cảnh 2 cận, từ 2 giây | Tay người sau chữ; đoạn kết đứng yên |
| Trời lạnh, mở kính ra nồi nóng | Kính mờ, mặt kính trượt | Mở bài ngày lạnh, mưa | Nồi sôi thật ở 2/3 dưới, máy gần yên, từ 3,4 giây | Đồ bếp phụ làm rối nền chữ |
| Đi chợ cùng phiếu | Phiếu tích, dải sáng, kiểu chữ phiếu | Giới thiệu mâm, gọi món | Nhìn từ trên, ba món tách nhau, phía trên còn khoảng 400 px, máy gần yên | Phiếu không thu lại ở cuối |
| Thực đơn sống dậy | Thẻ thực đơn, đĩa bật ra, khoanh tay | Giới thiệu món | Một clip có đoạn bàn trống và đoạn đĩa trọn đứng yên | Đĩa bay phẳng như cắt dán |
| Chữ nhường chỗ cho món | Chữ sau vật, chuyển nét, dải sáng | Khoe món đinh | Đĩa tròn trọn phần trên, máy gần yên từ 2,7 giây, phía trên đĩa là nền tĩnh | Đĩa che quá sâu chân chữ |
| Đố vui nguyên liệu | Lùi chậm, khoanh đáp án | Mở đầu bằng câu đố | Nguồn 4K, có miếng màu nổi, cận thì khó đoán | Phóng quá lớn thì mềm |
| Mở cửa đón lễ | Chữ tách đôi, vảy vàng thưa | Dịp lễ, Tết | Mâm đủ món rõ từ 4 giây, món ở 2/3 dưới | Cửa vẽ phẳng, vảy mờ |
| Món hiện từ nét mực | Mực loang, mờ viền, nét cọ vàng | Món đãi khách, trang trọng | Đĩa trọn, máy gần yên từ 6 giây, phía trên thoáng | Khăn, khay, đũa còn sau chữ |
| Món áp chảo, lửa to | Rung, loé sáng, chữ | Cao trào áp chảo | Cảnh lửa bùng và cảnh cận đĩa của cùng món nhìn từ trên | Lọ, tay đi sau chữ |
| Cuốn sổ nhà | Lật trang, ảnh màu cũ, chữ tay | Kể xưa và nay | Đĩa trọn đứng yên từ 4 giây; hai trang cùng một món | Khung ảnh mất đột ngột |
| Dọn món ra bàn | Chữ trên mặt bàn, chữ tung nảy, rung | Giới thiệu tên món | Bàn trống rồi tay đặt đĩa vào 2/3 dưới, không đi qua vùng chữ, đứng yên từ 2 giây | Thẻ số bàn, vết nước; đoạn tĩnh cuối dài |
| Canh trong lòng chữ | Video trong chữ, đổi tốc, dải sáng | Canh, món nóng | Tô nhìn từ trên, gần yên từ 5 giây, không tay | Tâm phóng rơi vào khe giữa hai dòng |
| Một miếng, thêm miếng nữa | Xuôi ngược, chữ nhún theo tay, giật nhẹ | Vui, gợi thèm | Cú gắp rõ, bát đứng từ 0,8 giây | Miếng nhoè, sát mép |
| Cả tuần đổi món | Lật lịch, cắt viền giấy, giật nhẹ | Cảnh kết và mời | Mỗi món một đoạn yên từ 1,6 giây; mâm cuối từ 1,2 giây | Nhãn thứ phải theo lịch món thật, không có thì đổi nhãn |
| Lưới bốn ô chọn món | Bốn ô, ba ô ngả xám, ô chọn phóng đầy | Phân vân chọn món | Bốn món, đĩa trọn; món chọn sạch từ 3,5 giây | Ô lộ tay, giấy |
| Đang nấu, hé món xong | Ô nhỏ, vòng tròn mở, chữ tay | Hé thành phẩm giữa lúc nấu | Cảnh bếp liền từ 4 giây, góc trên thoáng; đĩa cùng món từ 1,5 giây | Chữ sát mép; ô nhỏ nên vào trong ít nhất 8% bề ngang |
| Món chấm | Đổi tốc, nét toả, vòng tròn nở | Miếng ăn chạm bát chấm | Cận, thấy miếng đi vào bát; cảnh sau cùng món, từ 3,5 giây | Nhìn từ trên thì không thấy miếng chìm |
| Miếng này để phần em | Dải sáng, chữ sáng từng từ, mờ viền | Tình cảm, mời ăn | Cú gắp liền từ 3 giây, nền tối, chừa 1/4 trên | Miếng nhoè; ngón tay gần chữ |
| Máy chọn mâm | Ba dải ngang quay, quất, chữ tung nảy | Trưa nay ăn gì | Ba món nhìn từ trên, trọn vành, mỗi cảnh từ 1 giây | Ba dải lệch độ sáng; chữ chạm vành |
| Rủ ăn trưa | Bong bóng thoại, ô nhỏ, đẩy vào | Rủ nhau ăn | Món đang gắp rồi tay rút, đứng yên từ 2,2 giây, chừa 1/3 trên | Tay, đũa sau tên món |
| Mở vung, ký ức bừng màu | Mở vung loé sáng, cảnh cũ bừng màu | Nhớ cơm nhà | Nhấc hoặc đậy vung nhìn chéo từ trên, liền mạch; tay rời hẳn miệng | Vệt sáng giả; đoạn cuối tĩnh lâu |
| Lố lửa một nhịp, kéo lại vừa tới | Thang độ lửa, hậu quả bằng màu | Kể độ lửa món rang, áp chảo | Một đĩa gần trọn, gần yên, trống phía trên và phía dưới | Clip tĩnh ngắn; ghim trôi ra mép |
| Kính soi thấy lớp trong tô | Kính lúp, tô cắt lớp nguyên liệu | Kể trong tô có gì | Tô đã bày, gần yên từ 1 giây; có clip từng nguyên liệu | Tô đứng im như ảnh |
| Giấy rách, lộ món chọn | Xé giấy, gạch loại trừ | Bỏ hai món, chọn một | Đĩa đầy, sáng, trống phía trên; không tay che | Lâu chưa thấy món; vết xé quá thẳng |
| Cọ quét màu thật lên | Cọ sơn, cảnh cũ bừng màu, chữ tay | Từ màu cũ sang màu thật lúc đang đảo | Món nhiều màu, 1/3 trên tối đơn, dài từ 5,8 giây | Lửa liếm vào chữ |
| Chữ uốn quanh vành tô | Chữ cong, đẩy nhẹ, toả ấm | Múc canh, giới thiệu tên | Tô trọn vành trên, muôi động rồi rút hẳn, trên vành còn từ 200 px | Viền chữ dày như nhãn dán |
| Hai món nói chuyện | Chia đôi, bong bóng thoại, nhún theo tay | Hai món trong một mâm | Mỗi món một cảnh cận từ 1,3 giây, góc trên phải trống | Một nửa đứng im; chữ nhỏ |
| Hai món đi cặp | Hai nửa đĩa trượt khớp, chữ | Món mặn đi với món rau | Hai đĩa trọn, độ dẹt lệch dưới 15%, mỗi đĩa liền từ 5 giây; có cảnh bàn trống làm nền | Nhảy hình lúc đổi chữ; chữ sát mép |

**Rút ra khi nghĩ kiểu phối mới:**
- Kiểu đạt có **một** ý nhìn là hiểu, gắn vào một việc có thật trong cảnh (đĩa chạm khay thì chữ nảy, canh dâng thì chữ đầy).
- Hay bị trừ điểm: chữ nhỏ, chữ đè món, bàn ghế giấy vẽ phẳng, đĩa tách nền nằm im như dán, hai bước trông giống nhau, tay hoặc lọ nằm sau chữ, chữ và hình lệch nhịp.
- Bàn vẽ bị chê giả thì đổi sang cảnh quay thật; không có cảnh thì ghi thiếu, đừng ghép.
