"""The one owner-facing message for "there is no approved menu yet" (all paths use it)."""

MENU_MISSING_MESSAGE = (
    "Chưa có thực đơn đã duyệt (hoặc danh mục sản phẩm) nên hệ thống không kiểm tra được tên mục. "
    "Hãy nhập tệp danh mục đã duyệt (lệnh này nhập và duyệt luôn): "
    'uv run python -m vian_studio.brand.import_menu --file "<đường dẫn>/catalog.json" '
    '--reviewer "<tên người duyệt>"; hoặc gửi tệp đó bằng POST /api/brand/menu. '
    "Sau đó thử lại."
)
