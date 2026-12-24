# thep-video-hiuhiu — AI Video Studio cục bộ (Windows & macOS)

Công cụ dựng video ngắn dọc **9:16** (TikTok, Reels, Shorts) chạy hoàn toàn trên máy tính của bạn: tự động phân tích kho clip nguồn, dùng AI viết kịch bản bám sát cảnh quay thật và danh mục sản phẩm đã xác minh, dựng video bằng FFmpeg với bộ hiệu ứng/chữ/chuyển cảnh có sẵn (kèm tuỳ chọn 3D Three.js), và cho phép người dùng xem trước — góp ý — duyệt trước khi xuất bản.

Phù hợp cho hai nhóm người dùng:
- **Thương mại điện tử / Chủ shop / Content team**: cài bằng một lệnh, thao tác trên giao diện web trực quan, kiểm soát tên sản phẩm để AI không bịa thông tin.
- **Người làm công nghệ / Dev**: cấu trúc rõ ràng (FastAPI + SQLite + Next.js + FFmpeg), hỗ trợ tắt/mở từng bộ ML, chọn nguồn AI CLI (`claude`, `codex`, `agy`), tuỳ biến quy tắc biên tập và cấu hình qua `.env`.

> **Không có clip và không có dữ liệu thương hiệu nào đóng sẵn trong gói.** Bạn nhập danh mục sản phẩm/dịch vụ và kho clip của chính mình sau khi cài.

---

## 1. Cài đặt một lệnh

### Windows (10 / 11, PowerShell)

Mở PowerShell tại thư mục dự án:

```powershell
# Xem trước các bước sẽ làm (không cài, không ghi gì)
powershell -ExecutionPolicy Bypass -File scripts\cai-dat.ps1 -ThuKho

# Cài đặt đầy đủ (có gói ML phân tích giọng nói, chữ trên hình, tìm cảnh bằng ngữ nghĩa)
powershell -ExecutionPolicy Bypass -File scripts\cai-dat.ps1
```

### macOS (Apple Silicon & Intel, Terminal)

Mở Terminal tại thư mục dự án:

```bash
# Xem trước các bước sẽ làm (không cài, không ghi gì)
bash scripts/cai-dat.sh --thu-kho

# Cài đặt đầy đủ
bash scripts/cai-dat.sh
```

### Script cài đặt làm gì?
Script sẽ kiểm tra và **hỏi trước rồi mới cài** các công cụ cần thiết (qua `winget` trên Windows hoặc `Homebrew` trên macOS): **Python 3.12**, **uv**, **Node.js LTS (>= 20)**, **pnpm**, **FFmpeg / ffprobe**. Sau đó tự động:
1. Cài thư viện Python (`uv sync --inexact --extra ml`; gói ML gồm PyTorch, faster-whisper, EasyOCR, OpenCLIP nặng vài GB).
2. Cài và build giao diện web (`pnpm --dir apps/web install --frozen-lockfile` + `build`).
3. Tạo tệp `.env` từ `.env.example` (giữ nguyên nếu đã có) và khởi tạo cơ sở dữ liệu SQLite tại `data/` (`alembic upgrade head`).
4. Tạo hồ sơ dự án sạch và hỏi đường dẫn thư mục clip nguồn có sẵn (tùy chọn) để nhập + phân tích vào kho — **chỉ đọc**, không sửa hay xoá tệp gốc.

### Các tuỳ chọn hữu ích khi cài

| Mục đích | Windows (`cai-dat.ps1`) | macOS (`cai-dat.sh`) |
|---|---|---|
| Chạy thử, không thay đổi máy | `-ThuKho` | `--thu-kho` |
| Tự động đồng ý cài công cụ thiếu | `-DongY` | `--dong-y` |
| Cài nhẹ, bỏ gói ML (không tải vài GB) | `-KhongML` | `--khong-ml` |
| Truyền sẵn thư mục clip để nối kho | `-KhoClip "<thư mục>"` | `--kho-clip "<thư mục>"` |
| Bỏ qua bước hỏi thư mục clip | `-BoQuaKhoClip` | `--bo-qua-kho-clip` |
| Chỉ dùng công cụ đã có sẵn | `-BoQuaCaiPhanMem` | `--bo-qua-cai-phan-mem` |

> **Lưu ý phần cứng cho ML**: Trên Windows có GPU NVIDIA (CUDA), bộ phân tích tự tận dụng GPU (`auto`). Trên máy không có GPU rời hoặc macOS, quá trình phân tích chạy trên CPU (ổn định nhưng chậm hơn với kho clip lớn). Nếu máy cấu hình thấp, cài với `-KhongML` / `--khong-ml` và đặt các `*_PROVIDER=none` trong `.env`.

---

## 2. Khởi động, khởi động lại và dừng studio

**Windows:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\chay.ps1               # Chạy và mở trình duyệt
powershell -ExecutionPolicy Bypass -File scripts\chay.ps1 -KhoiDongLai  # Khởi động lại
powershell -ExecutionPolicy Bypass -File scripts\chay.ps1 -Dung         # Dừng studio
```

**macOS:**
```bash
bash scripts/chay.sh                   # Chạy và mở trình duyệt
bash scripts/chay.sh --khoi-dong-lai   # Khởi động lại
bash scripts/chay.sh --dung            # Dừng studio
```

Trình duyệt sẽ mở `http://127.0.0.1:8000`. Nhập tên hiển thị để bắt đầu phiên làm việc (không dùng mã PIN; ứng dụng chỉ nhận kết nối từ chính máy tính đang chạy).

---

## 3. Kết nối AI viết kịch bản (dùng gói đăng ký, không API key)

Studio được thiết kế để dùng **gói đăng ký AI sẵn có trên máy của bạn**, không yêu cầu nhập API key trả phí theo token. Chọn nhà cung cấp trong `.env` qua biến `VIAN_AI_PROVIDER`:

1. **Claude Code CLI** (`VIAN_AI_PROVIDER=claude`, mặc định):
   - Cài Claude Code CLI, chạy `claude` rồi gõ `/login` để đăng nhập bằng gói đăng ký (Pro/Max).
   - Studio gọi `claude -p` ở chế độ an toàn và chủ động lọc bỏ biến `ANTHROPIC_*` để tránh phát sinh cước API.
2. **Codex CLI** (`VIAN_AI_PROVIDER=codex`):
   - Cài Codex CLI hoặc extension ChatGPT VS Code và đăng nhập tài khoản ChatGPT trên máy.
3. **Antigravity CLI** (`VIAN_AI_PROVIDER=agy`):
   - Cài `agy` và đăng nhập tài khoản Google của bạn trên máy.

---

## 4. Thiết lập dự án lần đầu (5 phút)

1. **Tuỳ chỉnh mô tả thương hiệu**: Mở `.env`, cập nhật `VIAN_BRAND_BRIEF` (và `VIAN_TIKTOK_CHANNEL_URL` nếu muốn quét kênh) cho đúng ngành hàng của bạn.
2. **Nhập danh mục sản phẩm đã xác minh**:
   - Xem tệp mẫu trung tính trong `samples/catalog-tmdt-mau.json`, chỉnh theo sản phẩm/dịch vụ của bạn rồi tải lên tại **Cài đặt > Danh mục sản phẩm** (hoặc chạy CLI `uv run python -m vian_studio.brand.import_menu --file samples/catalog-tmdt-mau.json --reviewer "<tên bạn>"`).
3. **Thông tin thẻ kết thúc (End Card)**: Xem mẫu `samples/brand-profile-mau.json` hoặc vào **Cài đặt > Thông tin thương hiệu** để nhập tên thương hiệu, địa chỉ/kênh bán, hotline hoặc lời mời (tùy chọn).
4. **Thêm kho clip**: Tải clip trực tiếp tại trang **Kho clip** hoặc nối thư mục clip bằng `scripts\noi-kho-clip.ps1` / `scripts/noi-kho-clip.sh`.
5. **Tạo video**: Nhập ý tưởng hoặc chọn kiểu video → xem bảng phân cảnh → biên tập & góp ý → dựng video → duyệt và tải MP4.

### Chính sách âm thanh (khuyên dùng cho kênh bán hàng)
Để tránh vấn đề bản quyền nhạc khi đăng trên TikTok/Reels/Shorts, bạn có thể xuất video **không nhạc** rồi chọn nhạc xu hướng trực tiếp trong app lúc đăng bằng cách đặt trong `.env`:
```ini
VIAN_RENDER_SOURCE_AUDIO=mute
VIAN_RENDER_ALLOW_SILENT=true
```

### Cập nhật từ bản cũ (bản cắt ghép, tháng 12/2026)
Bản này giúp AI và máy chọn điểm cắt hợp hơn. AI xem dải 4 khung của mỗi cảnh và đoạn "đang có động tác". Máy không kết thúc cảnh giữa động tác, dời cảnh ra khỏi đoạn tối ở đầu và cuối file, và không để chuyển cảnh âm thầm biến thành cắt thẳng. Các tính năng này bật sẵn.
Nếu bạn đã cài bản cũ: tắt studio, cập nhật thư viện, giao diện và cơ sở dữ liệu (có `alembic upgrade head` tới `0011`):
- Windows: `powershell -ExecutionPolicy Bypass -File scripts\build.ps1`
- macOS: `bash scripts/cai-dat.sh --bo-qua-cai-phan-mem --bo-qua-kho-clip`

Rồi đo lại kho clip cũ theo đúng thứ tự:
```bash
uv run python -m vian_studio.intelligence.rescan_library --only edge-dark
uv run python -m vian_studio.intelligence.rescan_library --only cut-profile
```
Clip nhập mới được đo tự động.

### Cập nhật nhỏ: hoà tan dài, bỏ hiệu ứng hơi nóng/khói
Chuyển cảnh hoà tan (dissolve) giờ dài ~1 s (chồng tối đa 1/3 clip ngắn hơn trong hai clip; clip quá ngắn dùng chồng thường), AI chỉ đặt khi hai cảnh cùng tông. Hiệu ứng hơi nóng/khói (2D và 3D) đã bỏ: không còn đề xuất; bản nháp cũ còn hiệu ứng này vẫn dựng được, chỉ bỏ hiệu ứng và ghi cảnh báo. **Không cần migration**: tắt studio, cập nhật mã, mở lại.

Thêm tài liệu và công cụ phụ (không nằm trong quy trình dựng): `docs/so-hieu-ung.md` (sổ hiệu ứng: nên dùng khi nào, tránh khi nào, trần mỗi video), `tools/hieu-ung-thu/` (script thử hiệu ứng, thử nghiệm, chưa vào studio) và `tools/catalog/` (lập catalog kho clip ra Excel).

### Cập nhật lớn: kiểu chữ mới, hồ sơ dự án, bộ lập hiệu ứng, tách nền tuỳ chọn
Không có migration mới (schema vẫn dừng ở 0011): tắt studio, cập nhật mã, mở lại.

- 13 kiểu chữ mới (tiêu đề trộn font, chồng chữ, chữ cung, bay vào mờ nét, tiêu đề chuyển màu có tia sáng, chữ rải rác, hình trong đám mây...), tự đặt chỗ theo vùng trống của khung hình, nền mờ dưới chữ khi cảnh sáng; kiểu 4 và 5 (chữ dán từ khung đứng hình, chữ nằm sau vật) cần tách nền.
- Tách nền (BiRefNet General Lite qua rembg) **tắt mặc định** (`VIAN_SEG_ENABLED=false`) và không kèm trọng số: bật bằng `uv sync --inexact --extra ml --extra seg` rồi `VIAN_SEG_ENABLED=true`; xem `docs/models-birefnet.md` (giấy phép, RAM cần ~8 GB trống) và `NOTICE`.
- Ngành của dự án (`VIAN_INDUSTRY`): `.env.example` của gói này đặt `general` (lời lẽ cho mọi sản phẩm hay thương hiệu); `food` là lời lẽ quán ăn.
- Hồ sơ dự án `du-an.json` (mẫu: `du-an.mau.json`; hỏi đáp: `uv run python -m vian_studio.project_setup`; màn Cài đặt và `GET/PUT /api/project`): ngành, kênh, màu thương hiệu, ngưỡng, kiến thức dự án; không ghi khoá hay mật khẩu vào đó. Danh sách từ dò vật theo từng dự án.
- Bộ lập hiệu ứng theo cảnh (bảng khả thi, kiểm chữ, cổng kiến thức dự án; tắt khi chưa có sổ hiệu ứng), chuyển cảnh `zoom` / `zoom_strong`, chữ bóng ma xếp lớp (`stack_ghost`), kiểu thẻ menu (hình dừng ở một mục); mẫu Flow hơi nóng đã bỏ hẳn.
- Font Dancing Script (OFL) kèm trong gói, xem `docs/fonts-dancingscript.md`; hai tài liệu mới: `docs/cach-xay-dung-kich-ban.md` (cách xây dựng kịch bản) và `docs/chon-font-chu.md` (chọn font chữ).

---

## Tài liệu làm video

- [Cách làm một video từ đầu tới cuối](docs/cach-lam-video.md), kèm bảng xử lý theo cách quay.
- [Hiệu ứng theo góc kể](docs/hieu-ung-theo-goc-ke.md): dùng khi nào, tránh khi nào, thông số dựng; chữ làm từ chất liệu, minh hoạ và các kiểu phối.
- [Hoạt hình 2D và nhân vật](docs/hoat-hinh-2d-nhan-vat.md): vẽ nhân vật, dựng cảnh, chia việc và tiêu chí duyệt.
- [Hướng dẫn quay bằng điện thoại](docs/huong-dan-quay.md).
- [Cách xây dựng kịch bản](docs/cach-xay-dung-kich-ban.md).
- [Kho icon](assets/icon/README.md).

Các hiệu ứng mới mô tả trong những tài liệu này **chưa gắn vào phần mềm** của gói; muốn dùng phải tự dựng theo hướng dẫn.

---

## 5. Cấu trúc thư mục

| Thư mục / Tệp | Vai trò |
|---|---|
| `apps/api/` | Backend FastAPI, SQLAlchemy 2.0, Alembic migrations, worker, pipeline AI & FFmpeg |
| `apps/web/` | Giao diện web Next.js (xuất tĩnh tại `apps/web/out`) |
| `assets/icon/` | Icon tự vẽ và mã đặt icon lên khung hình |
| `assets/fonts/` | Bộ 18 font tiếng Việt (SIL OFL 1.1) + cấu hình `font-packs.json` |
| `samples/` | Mẫu JSON danh mục sản phẩm & hồ sơ thương hiệu trung tính để chạy thử |
| `scripts/` | Script cài đặt/chạy/nối kho/sao lưu cho Windows (`.ps1`) và macOS (`.sh`), bộ quét riêng tư |
| `docs/` | Tài liệu vận hành (`operations.md`), chuyển giao (`handoff.md`), quy tắc biên tập (`editorial-rules.md`), sổ hiệu ứng (`so-hieu-ung.md`) |
| `tools/threejs/` | Bộ dựng hiệu ứng 3D không đầu (tùy chọn qua `VIAN_RENDER_THREEJS=true`) |
| `tools/hieu-ung-thu/` | Script thử hiệu ứng mới (thử nghiệm, chưa vào studio); xem README trong thư mục |
| `tools/catalog/` | Công cụ lập catalog kho clip (thông số, khung, lời nói, tiếng nền) ra Excel; xem README trong thư mục |
| `tests/` | Bộ kiểm thử tự động (`pytest`, `vitest`) |

---

## 6. An toàn, riêng tư và giấy phép

- **Chỉ chạy cục bộ (`127.0.0.1`)**: Ứng dụng từ chối khởi động nếu cấu hình nghe trên địa chỉ mạng ngoài. **Không** đặt reverse proxy hay tunnel trước ứng dụng vì ứng dụng không dùng mật khẩu đăng nhập.
- **Quét riêng tư**: Chạy `python3 scripts/quet-rieng-tu.py` (macOS) hoặc `python -I scripts\quet-rieng-tu.py` (Windows) để kiểm tra không lọt email, đường dẫn máy, khóa API hay số điện thoại cá nhân.
- **Giấy phép**:
  - Mã nguồn studio: **MIT License** (`LICENSE`, Copyright © 2026 thepbm95).
  - Bộ font tiếng Việt (`assets/fonts/`, `apps/api/src/vian_studio/rendering/fonts/`, `apps/web/src/app/fonts/`): **SIL Open Font License 1.1**.
  - Bộ sticker emoji (`apps/api/src/vian_studio/rendering/stickers/`): **Apache License 2.0** (Noto Emoji).

---

## English Summary

**thep-video-hiuhiu** is a local-first **9:16 short-form AI Video Studio** (FastAPI + SQLite + Next.js + FFmpeg) for Windows and macOS. It analyzes your local clip library (PySceneDetect, faster-whisper, EasyOCR, OpenCLIP), plans grounded storyboards/timelines via your subscription-based AI CLI (`claude`, `codex`, or `agy` — no API key required), renders vertical videos with FFmpeg (plus optional Three.js 3D effects), and provides a human review & feedback loop.

- **One-command setup**:
  - Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File scripts\cai-dat.ps1`
  - macOS (Terminal): `bash scripts/cai-dat.sh`
- **Start / Stop**:
  - Windows: `powershell -ExecutionPolicy Bypass -File scripts\chay.ps1` (`-Dung` to stop)
  - macOS: `bash scripts/chay.sh` (`--dung` to stop)
- **No brand data included**: Start with `samples/catalog-tmdt-mau.json` and `samples/brand-profile-mau.json` or upload your own catalog in **Settings**.
- **License**: MIT (`LICENSE`), Copyright (c) 2026 thepbm95.
