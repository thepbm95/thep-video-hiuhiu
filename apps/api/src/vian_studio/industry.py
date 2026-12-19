"""Industry profile: one code base for the restaurant pack ("food") and the general pack.

`VIAN_INDUSTRY` (settings.industry) is `food` by default and then nothing changes: every text the
studio builds is the one it always was, byte for byte. With `general` the nouns of the food trade
in the texts sent to the AI become those of any product or brand ("món" -> "sản phẩm", "thực đơn"
-> "danh mục", "nhà hàng" -> "thương hiệu", "đặt bàn" -> a general invitation).

How the general wording is made:
- the video formats carry their own general name, description and beat formula (`GENERAL_FORMATS`);
- the rules and effect lines are rewritten sentence by sentence (`GENERAL_REWRITES`, written by
  hand, longest first) and applied to the finished prompt, never inside a fenced data block: text
  of the user, the menu or the scenes is data and is passed on untouched;
- a test lists the words of the food trade and fails when one is left in a general prompt, so a
  new sentence added to a prompt without a rewrite is caught.

This module imports nothing of the studio at load time (config imports it).
"""

import re
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

Industry = Literal["food", "general"]
INDUSTRIES: tuple[str, ...] = get_args(Industry)
DEFAULT_INDUSTRY: Industry = "food"
GENERAL_VERSION_SUFFIX = "+general"

# The brand brief (settings.brand_brief) of a general install that did not set its own.
GENERAL_BRAND_BRIEF = (
    "Nội dung chân thực, gần gũi với khách hàng, bám sát cảnh quay thực tế và danh mục "
    "sản phẩm đã duyệt; không bán hàng trực tiếp quá đà, không chạy trend phản cảm; "
    "giọng thân thiện, không quảng cáo quá mức."
)

# Stickers that only suit the food trade (planning/effects.py swaps them for a neutral one in a
# general plan). These are sticker NAMES of the studio's own set, not words drawn on a video.
FOOD_ONLY_STICKERS: tuple[str, ...] = ("yum", "drool")
NEUTRAL_STICKER = "sparkle"

# What people read for the boxes the detector finds (intelligence/regions.py): the food labels
# name vessels and dishes, the general pack says "vật chính" (the main object) for all of them.
GENERAL_REGION_LABEL = "vật chính"
# The words of a detector list that name a person or a part of one: they are stored apart from the
# objects, never counted as the main box and never an object text must stay off.
PEOPLE_REGION_KEYS = frozenset(
    {"face", "person", "hand", "human hand", "head", "human head", "fingers", "wrist"}
)
# Thiếu ở nguồn: default min_score for general detector terms until measured on real product clips.
GENERAL_DEFAULT_MIN_SCORE = 0.25


@dataclass(frozen=True)
class RegionKeyProfile:
    served_labels: tuple[str, ...]
    cooking_labels: tuple[str, ...]
    avoid_labels: tuple[str, ...]
    dish_labels: tuple[str, ...]
    round_keys: tuple[str, ...]
    lid_labels: tuple[str, ...]
    label_min_scores: dict[str, float]


REGION_PROFILES: dict[Industry, RegionKeyProfile] = {
    "food": RegionKeyProfile(
        served_labels=("bowl", "plate"),
        cooking_labels=("wok", "pot"),
        avoid_labels=("bowl", "pot", "plate"),
        dish_labels=("bowl", "plate", "pot", "wok"),
        round_keys=("pot", "wok", "bowl", "plate"),
        lid_labels=("pot", "wok"),
        label_min_scores={"pot": 0.30, "bowl": 0.35, "plate": 0.35},
    ),
    # general has no fixed table: its words come from the project (intelligence/detector_terms.py)
}
# The vessels and dishes of the restaurant pack, derived from the table above (nothing reads it in
# src today; kept for callers that ask "is this key a food box?").
FOOD_REGION_KEYS = frozenset(REGION_PROFILES["food"].round_keys)


@dataclass(frozen=True)
class FormatTexts:
    name: str
    description: str
    beat_text: str


GENERAL_FORMATS: dict[str, FormatTexts] = {
    "story": FormatTexts(
        name="Kể chuyện sản phẩm",
        description=(
            "Kể chuyện một sản phẩm từ lúc chuẩn bị tới lúc hoàn thiện và được trải nghiệm."
        ),
        beat_text=(
            "Trụ cột A — Sản phẩm nổi bật. Beat theo thứ tự: hook (0–2 giây: hình mạnh nhất + "
            "hook ngắn) → preparation (2–6 giây: chuẩn bị, thao tác, hoàn thiện) và/hoặc food "
            "(6–20 giây: 3–6 cảnh sản phẩm và chi tiết nổi bật, nhịp tăng dần) → experience "
            "(20–28 giây: không gian, khách hàng, chi tiết dịch vụ gắn với bản sắc thương hiệu) "
            "→ interaction (28–32 giây: câu kết hoặc câu hỏi tạo bình luận)."
        ),
    ),
    "top3": FormatTexts(
        name="Top 3 nổi bật",
        description="Giới thiệu 3 mục khác nhau, mỗi mục một đoạn có tên gọi rõ ràng.",
        beat_text=(
            "Kiểu Top 3 nổi bật. Beat theo thứ tự: hook (0–2 giây: hứa hẹn 3 mục) → item ×3 "
            "(đúng 3 beat item, mỗi beat là MỘT mục khác nhau, mỗi beat ít nhất 1 cảnh; tên gọi "
            "chỉ khi có claim dish_name trích scene_text của một cảnh trong beat đó) → cta hoặc "
            "interaction (câu hỏi kiểu “bạn chọn mục nào?”)."
        ),
    ),
    "slow_closeup": FormatTexts(
        name="Cận cảnh chậm",
        description="Cận cảnh chậm từng chi tiết nổi bật, ít chữ.",
        beat_text=(
            "Kiểu Cận cảnh chậm. Beat: hook (một hình cận đẹp nhất) → detail (3–6 cảnh cận: "
            "đường nét, chất liệu, chi tiết bề mặt, thao tác) → resolution (toàn cảnh sản phẩm). "
            "Ít chữ: tối đa 2 chữ body. Chỉ kể bằng hình, không dựa vào âm thanh."
        ),
    ),
    "kitchen": FormatTexts(
        name="Hậu trường sản xuất",
        description="Hậu trường thực hiện: các bước chuẩn bị và hoàn thiện, kiểu “bạn có biết”.",
        beat_text=(
            "Kiểu Hậu trường sản xuất. Beat: hook (câu “Bạn có biết…?” gắn với cảnh thực hiện) → "
            "process (3–5 cảnh các bước thực hiện, đúng thứ tự trong clip) → food (sản phẩm hoàn "
            "thiện) → interaction hoặc cta (câu hỏi). Chữ kiểu “bạn có biết”, chỉ nói điều nhìn "
            "thấy trong cảnh."
        ),
    ),
    "guest_pov": FormatTexts(
        name="Góc nhìn khách hàng",
        description="Đi theo góc nhìn của khách hàng: tiếp cận, khám phá, sử dụng và cảm nhận.",
        beat_text=(
            "Kiểu Góc nhìn khách hàng. Beat: arrival (tiếp cận không gian, cửa, lối vào) → table "
            "(khu vực trải nghiệm, trưng bày) → food (sản phẩm thực tế, mở hộp/sử dụng) → "
            "reaction và/hoặc interaction (khách trải nghiệm — chỉ cảnh có thật). Không bịa lời "
            "hay cảm nhận của khách; không dùng dấu ngoặc kép trích lời."
        ),
    ),
    "space": FormatTexts(
        name="Không gian & Thương hiệu",
        description="Không gian, bầu không khí và câu chuyện bản sắc thương hiệu.",
        beat_text=(
            "Trụ cột B — Câu chuyện thương hiệu. Beat theo thứ tự: cultural_hook (0–3 giây: một "
            "quan sát văn hóa hoặc cảm xúc) → preparation (3–10 giây: chuẩn bị/sắp đặt) và/hoặc "
            "table (10–24 giây: sản phẩm, không gian, chi tiết thao tác) → resolution (24–32 "
            "giây: kết nối về giá trị và bản sắc thương hiệu)."
        ),
    ),
    "fast_montage": FormatTexts(
        name="Nhanh dồn dập",
        description="Nhiều cảnh cắt nhanh liên tục, video ngắn 15–20 giây.",
        beat_text=(
            "Kiểu Nhanh dồn dập. Beat: hook (1 cảnh mạnh) → food (ít nhất 6 cảnh ngắn, mỗi cảnh "
            "0,4–1 giây, nhịp đều) → cta hoặc interaction. Tổng 15–20 giây."
        ),
    ),
}

# (food wording, general wording), written by hand. Applied longest first, outside data blocks.
# The last four are short noun phrases that read the same anywhere; everything else is a sentence.
GENERAL_REWRITES: tuple[tuple[str, str], ...] = (
    (
        (
            "Không bịa tên món, giá, giải thưởng, địa chỉ, ưu đãi hay phản hồi của khách. Chỉ "
            "gọi tên món khi chữ hoặc lời trong clip (scene_text) cho thấy tên đó; nếu không "
            'chắc, dùng mô tả chung như "món kho", "mâm cơm" hoặc đặt human_review=true.'
        ),
        (
            "Không bịa tên sản phẩm, giá, giải thưởng, địa chỉ, ưu đãi hay phản hồi của khách "
            "hàng. Chỉ gọi tên sản phẩm khi chữ hoặc lời trong clip (scene_text) cho thấy tên "
            'đó; nếu không chắc, dùng mô tả chung như "sản phẩm" hoặc đặt '
            "human_review=true."
        ),
    ),
    (
        "CTA ưu tiên câu hỏi tạo bình luận, không ép đặt bàn.",
        "CTA ưu tiên câu hỏi tạo bình luận, không ép khách ghé xem hay liên hệ.",
    ),
    (
        (
            "món khác nhau, mỗi món có claim dish_name trích scene_text của một cảnh trong beat "
            "item của món đó."
        ),
        (
            "sản phẩm khác nhau, mỗi sản phẩm có claim dish_name trích scene_text của một cảnh "
            "trong beat item của sản phẩm đó."
        ),
    ),
    (
        (
            "món khác nhau, mỗi món có tên trong một beat item: KHÔNG được bỏ tên món, và claim "
            "có human_review=true không được tính. Với tên món bị từ chối: giữ đủ "
        ),
        (
            "sản phẩm khác nhau, mỗi sản phẩm có tên trong một beat item: KHÔNG được bỏ tên sản "
            "phẩm, và claim có human_review=true không được tính. Với tên sản phẩm bị từ chối: "
            "giữ đủ "
        ),
    ),
    (
        "món khác nhau, đổi tên món sang một tên có trong verified_dishes",
        "sản phẩm khác nhau, đổi tên sản phẩm sang một tên có trong verified_dishes",
    ),
    (
        "KHÔNG nghe tiếng nấu, tiếng sôi, tiếng xào, tiếng nói hay nhạc trong clip.",
        "KHÔNG nghe tiếng thao tác, tiếng máy, tiếng nói hay nhạc trong clip.",
    ),
    (
        "(ví dụ “tiếng sôi”, “nghe tiếng…”)",
        "(ví dụ “tiếng máy chạy”, “nghe tiếng…”)",
    ),
    (
        "dùng khi tiến gần món hoặc đổi quy mô",
        "dùng khi tiến gần sản phẩm hoặc đổi quy mô",
    ),
    (
        "không dùng cảnh cần ngắm món",
        "không dùng cảnh cần ngắm kỹ sản phẩm",
    ),
    (
        "hợp tên món, câu chốt",
        "hợp tên sản phẩm, câu chốt",
    ),
    (
        (
            "yum, drool, fire, heart, sparkle, wow, ok, star_eyes; tối đa 2 lần mỗi video, "
            "cách nhau ít nhất 8 giây, đặt ở cảnh món đáng nhớ"
        ),
        (
            "fire, heart, sparkle, wow, ok, star_eyes; tối đa 2 lần mỗi video, cách nhau ít "
            "nhất 8 giây, đặt ở cảnh sản phẩm đáng nhớ"
        ),
    ),
    (
        (
            "glass_tag (nhãn tên món trên kính mờ; dùng khi giới thiệu món; không dùng nếu món "
            "chưa xác minh)"
        ),
        (
            "glass_tag (nhãn tên sản phẩm trên kính mờ; dùng khi giới thiệu sản phẩm; không dùng "
            "nếu tên chưa xác minh)"
        ),
    ),
    (
        "cho cú chạm mạnh hoặc lúc đổ vào chảo nóng)",
        "cho cú chạm mạnh hoặc khoảnh khắc bất ngờ)",
    ),
    (
        "cho cảnh món hoàn chỉnh dài từ 1,2 giây",
        "cho cảnh sản phẩm hoàn chỉnh dài từ 1,2 giây",
    ),
    (
        "không dùng bước nấu cần trình tự",
        "không dùng bước thao tác cần trình tự",
    ),
    (
        "hình mờ rồi nét dần vào món;",
        "hình mờ rồi nét dần vào vật chính;",
    ),
    (
        "warm_bloom (vùng sáng quanh món toả ấm; dùng cho cảnh món hoàn chỉnh;",
        "warm_bloom (vùng sáng quanh vật chính toả ấm; dùng cho cảnh sản phẩm hoàn chỉnh;",
    ),
    (
        "Êm, chậm, gợi thèm:",
        "Êm, chậm, gợi mong muốn:",
    ),
    (
        "push_in hướng vào món bằng focus; shutter; glass_tag;",
        "push_in hướng vào vật chính bằng focus; shutter; glass_tag;",
    ),
    (
        "(trước/sau, sống/chín)",
        "(trước/sau, cũ/mới)",
    ),
    (
        "polaroid gom 2–3 món hoặc khoảnh khắc",
        "polaroid gom 2–3 sản phẩm hoặc khoảnh khắc",
    ),
    (
        "ưu tiên cận món và khoảnh khắc đẹp nhất; warm hoặc vivid chỉ cho cận cảnh món,",
        (
            "ưu tiên cận vật chính và khoảnh khắc đẹp nhất; warm hoặc vivid chỉ cho cận cảnh "
            "sản phẩm,"
        ),
    ),
    (
        "chỉ đặt khi món rõ ràng lệch khỏi giữa khung",
        "chỉ đặt khi vật chính rõ ràng lệch khỏi giữa khung",
    ),
    (
        "(món chính và món kèm, các bước)",
        "(sản phẩm và phụ kiện, các bước)",
    ),
    (
        (
            "Khi hình chuyển sang món kèm, đồ chấm hoặc nguyên liệu mới (miến, rau, mắm, nước "
            "chấm...) thì đặt chữ ngắn cho nó (body hoặc label). Tên có trong menu chỉ được "
            "viết khi"
        ),
        (
            "Khi hình chuyển sang phụ kiện hoặc chi tiết mới của sản phẩm thì đặt chữ ngắn cho "
            "nó (body hoặc label). Tên có trong menu chỉ được viết khi"
        ),
    ),
    (
        (
            "nếu không thì dùng từ chung KHÔNG chứa tên món (“đồ ăn kèm”, “bát chấm”, “rau "
            "sống”), và giữ đủ claim cho mọi tên món khác vẫn còn trong chữ."
        ),
        (
            "nếu không thì dùng từ chung KHÔNG chứa tên sản phẩm (“phụ kiện”), và giữ đủ claim "
            "cho mọi tên sản phẩm khác vẫn còn trong chữ."
        ),
    ),
    (
        "hệ thống tự điền: không viết tên quán, địa chỉ, hotline",
        "hệ thống tự điền: không viết tên thương hiệu, địa chỉ, hotline",
    ),
    (
        "do chủ nhà hàng cung cấp cho đợt clip này (ví dụ món mới đang giới thiệu)",
        "do chủ thương hiệu cung cấp cho đợt clip này (ví dụ sản phẩm mới đang giới thiệu)",
    ),
    (
        "wrong_dish = sai món,",
        "wrong_dish = sai tên sản phẩm,",
    ),
    (
        "scenes kèm món sai và món đúng nếu có",
        "scenes kèm tên sai và tên đúng nếu có",
    ),
    (
        "đòi có chữ khi đổi sang món kèm thì mọi lần đổi",
        "đòi có chữ khi đổi sang phụ kiện đi kèm thì mọi lần đổi",
    ),
    (
        "gọi chung (“bát chấm”, “rau thơm”)",
        "gọi chung (“phụ kiện đi kèm”, “chi tiết nhỏ”)",
    ),
    (
        (
            "các tên món đã kiểm tra cho cảnh đó (chữ, lời nói hoặc chủ quán đã xác nhận). Chỉ "
            "viết tên món (claim"
        ),
        (
            "các tên sản phẩm đã kiểm tra cho cảnh đó (chữ, lời nói hoặc chủ thương hiệu đã xác "
            "nhận). Chỉ viết tên sản phẩm (claim"
        ),
    ),
    (
        "“không phải món X” nghĩa là cảnh KHÔNG có món X",
        "“không phải sản phẩm X” nghĩa là cảnh KHÔNG có sản phẩm X",
    ),
    (
        "“là món Y” chỉ giúp chọn cảnh",
        "“là sản phẩm Y” chỉ giúp chọn cảnh",
    ),
    (
        "Không bịa tên món: chỉ gọi tên món nằm trong",
        "Không bịa tên sản phẩm: chỉ gọi tên sản phẩm nằm trong",
    ),
    (
        'chưa xác minh thì gọi chung ("món kho", "bát chấm")',
        'chưa xác minh thì gọi chung ("sản phẩm", "phụ kiện")',
    ),
    (
        "(tên món đã xác minh khớp thực đơn nếu cảnh bắt buộc đúng món đó,",
        "(tên sản phẩm đã xác minh khớp danh mục nếu cảnh bắt buộc đúng sản phẩm đó,",
    ),
    (
        "(đúng: “chảo chả tôm cốm”, “gắp chả tôm”, “đĩa miến”, “đĩa rau thơm”, “khách ăn”)",
        (
            "(đúng: “hộp sản phẩm trên bàn”, “tay mở nắp hộp”, “bàn tay cầm sản phẩm”, “cận cảnh "
            "chi tiết”, “khách thử”)"
        ),
    ),
    (
        "Món chủ gõ trong user_idea nhưng KHÔNG có trong danh sách món đã xác minh:",
        "Sản phẩm chủ gõ trong user_idea nhưng KHÔNG có trong danh sách sản phẩm đã xác minh:",
    ),
    (
        (
            "thực đơn và brand_brief; không bịa tên món. Góp ý nhắc món chưa có trong thực đơn "
            "đã xác minh thì xử lý như món chủ gõ:"
        ),
        (
            "danh mục và brand_brief; không bịa tên sản phẩm. Góp ý nhắc sản phẩm chưa có trong "
            "danh mục đã xác minh thì xử lý như sản phẩm chủ gõ:"
        ),
    ),
    (
        "“múc canh”, “mâm cơm gia đình”",
        "“mở hộp sản phẩm”, “bàn tay cầm sản phẩm”",
    ),
    (
        "(đảo chảo, lửa bùng, mở vung, bưng món) theo `tags`, `fire`;",
        "(mở hộp, xoay sản phẩm, đưa sản phẩm ra) theo `tags`, `fire`;",
    ),
    (
        "lệch tông (lửa, đĩa) thì cut",
        "lệch tông (ánh sáng, vật chính) thì cut",
    ),
    (
        "zoom (êm cùng món, tiến gần)/zoom_strong (lộ món chính, nhịp gấp)",
        "zoom (êm cùng vật chính, tiến gần)/zoom_strong (lộ vật chính, nhịp gấp)",
    ),
    (
        "zoom (nhẹ: êm giữa hai cảnh cùng món hoặc tiến lại gần)",
        "zoom (nhẹ: êm giữa hai cảnh cùng vật chính hoặc tiến lại gần)",
    ),
    (
        "zoom_strong (mạnh: lộ món chính hoặc nhịp gấp)",
        "zoom_strong (mạnh: lộ vật chính hoặc nhịp gấp)",
    ),
    (
        (
            "- Hiệu ứng 3D (Three.js) và cảnh tạo mới (Flow) chỉ đặt vào suggestions[] riêng để "
            "chủ duyệt; trong lý do không ghi số lượt hay chi phí (giao diện tự hiện câu chi phí). "
        ),
        (
            "- Hiệu ứng 3D (Three.js) chỉ đặt vào suggestions[] riêng để chủ duyệt; trong lý do "
            "không ghi chi phí. "
        ),
    ),
    (
        (
            "Nếu đề xuất 3D hoặc cảnh Flow, chỉ ghi vào suggestions[] tách riêng; trong lý do "
            "không ghi số lượt hay chi phí (giao diện tự hiện câu chi phí). Không coi là cảnh hay "
            "hiệu ứng đã chốt."
        ),
        (
            "Nếu đề xuất hiệu ứng 3D, chỉ ghi vào suggestions[] tách riêng; trong lý do không "
            "ghi chi phí. Không coi là hiệu ứng đã chốt."
        ),
    ),
    (
        "suggestions[] (3D/Flow) chưa được chủ duyệt",
        "suggestions[] (3D) chưa được chủ duyệt",
    ),
    (
        "Tên món",
        "Tên sản phẩm",
    ),
    (
        "Vòng xoay món",
        "Vòng xoay sản phẩm",
    ),
    (
        "Hơi nóng bốc lên",
        "Hơi nước bốc lên",
    ),
    (
        "Tia lửa theo nhịp đảo",
        "Tia sáng theo nhịp chuyển động",
    ),
    (
        "tên món",
        "tên sản phẩm",
    ),
    (
        "món hoàn chỉnh",
        "sản phẩm hoàn chỉnh",
    ),
    (
        "thực đơn",
        "danh mục",
    ),
    (
        "nhà hàng",
        "thương hiệu",
    ),
)
_REWRITES_LONGEST_FIRST = tuple(sorted(GENERAL_REWRITES, key=lambda pair: -len(pair[0])))

_FENCE = re.compile(r"<<<DATA name=(?P<name>[a-z_]+)>>>\n.*?\n<<<END DATA (?P=name)>>>", re.S)


def current_industry() -> Industry:
    """The industry in force (settings.industry); anything else counts as the default."""
    from vian_studio.config import get_settings

    value = getattr(get_settings(), "industry", DEFAULT_INDUSTRY)
    return "general" if value == "general" else DEFAULT_INDUSTRY


def _resolve(industry: str | None) -> Industry:
    return (
        current_industry() if industry is None else ("general" if industry == "general" else "food")
    )


def rewrite_text(text: str, industry: str | None = None) -> str:
    """`text` in the wording of the industry: unchanged for food."""
    if _resolve(industry) != "general":
        return text
    for food, general in _REWRITES_LONGEST_FIRST:
        text = text.replace(food, general)
    return text


def adapt_prompt(prompt: str, industry: str | None = None) -> str:
    """A finished prompt in the wording of the industry. Fenced data blocks are passed on as they
    are: the words in them are the user's, the menu's or the scenes', never the code's."""
    if _resolve(industry) != "general":
        return prompt
    pieces: list[str] = []
    last = 0
    for match in _FENCE.finditer(prompt):
        pieces.append(rewrite_text(prompt[last : match.start()], "general"))
        pieces.append(match.group(0))
        last = match.end()
    pieces.append(rewrite_text(prompt[last:], "general"))
    return "".join(pieces)


def versioned(prompt_version: str, industry: str | None = None) -> str:
    """The prompt version stored with a run: food keeps its version, general adds a suffix."""
    return prompt_version + (GENERAL_VERSION_SUFFIX if _resolve(industry) == "general" else "")


def localize_format(fmt: Any, industry: str | None = None) -> Any:
    """`fmt` (a planning.formats.VideoFormat) with the name, description and beat formula of the
    industry. Food: `fmt` itself."""
    if _resolve(industry) != "general":
        return fmt
    texts = GENERAL_FORMATS.get(fmt.key)
    if texts is None:
        return fmt
    return replace(fmt, name=texts.name, description=texts.description, beat_text=texts.beat_text)


def flow_allowed(industry: str | None = None) -> bool:
    """May the studio suggest making a missing shot with Google Flow? Food: yes. General: no
    (its Flow templates are cooking shots; a general set comes later)."""
    return _resolve(industry) != "general"


def food_stickers_allowed(industry: str | None = None) -> bool:
    """May a plan keep the stickers of the food trade (yum, drool)? Food: yes. General: no, the
    plan swaps them for `NEUTRAL_STICKER` and says so."""
    return _resolve(industry) != "general"


def round_keys_for(industry: str | None = None, terms: Any = None) -> tuple[str, ...]:
    """Round-shaped object keys for text look 7 (m7), per industry."""
    if _resolve(industry) != "general":
        return REGION_PROFILES["food"].round_keys
    if not terms:
        return ()
    return tuple(
        item["term"] if isinstance(item, dict) else item.term
        for item in terms
        if (item.get("role") if isinstance(item, dict) else item.role) == "round"
    )


def region_label(key: str, food_label: str, industry: str | None = None) -> str:
    """The Vietnamese name of a detected box: main/round objects are "vật chính" in the
    general pack; people keep theirs."""
    if _resolve(industry) == "general" and key not in PEOPLE_REGION_KEYS:
        return GENERAL_REGION_LABEL
    return food_label
