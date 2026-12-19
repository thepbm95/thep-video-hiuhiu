"""The catalog of video formats ("kiểu video"): the one place their rules live (phần 2 §A).

A `VideoFormat` says which pillar(s) it serves, its beat grammar (`steps`, matched in order:
`Step(roles, min, max)` consumes `min`..`max` consecutive beats whose role is one of `roles`),
how many clips some roles need (`role_clips`), the shot length and duration ranges, the
transitions it may use, where body text goes, and its extra guards (distinct dishes for top3,
little text for slow_closeup, no quoted guest words for guest_pov).

`story` and `space` are the two formulas the planner always had (`schemas.FORMULAS`). They are
`legacy`: their beats are still checked by the pillar formula and their shot range stays a
guideline, so every stored timeline without a format keeps validating. A missing or unknown
format is read as the legacy format of the timeline's pillar (`resolve_format`, `format_of`).

Each format also declares the effects it may use (`text_animations`, `motions`, `layouts`,
`max_panel_clips`) and whether a timeline that leaves `end_card` null gets one
(`end_card_default`).

No format may depend on sound: the server keeps or mutes source audio as configured
(VIAN_RENDER_SOURCE_AUDIO, default "keep").
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from vian_studio.industry import localize_format

# Stored timelines and the hand editor also accept these. Keep the planner's
# per-format text_animations (and therefore its prompt) unchanged.
MANUAL_ANIMATIONS = frozenset({"stack_ghost"})

FormatKey = Literal[
    "story", "top3", "slow_closeup", "kitchen", "guest_pov", "space", "fast_montage"
]
Transition = Literal[
    "cut",
    "match_cut",
    "dissolve",
    "fade_black",
    "slide",
    "zoom",
    "zoom_strong",
    "slide_right",
    "slide_up",
    "slide_down",
    "wipe_left",
    "wipe_right",
    "circle_open",
    "circle_close",
    "fade_white",
    "blur",
    "radial",
    "pixelize",
    "whip",
    "zoom_through",
    "flash_hit",
    "spin",
    "cube_flip",
    "light_leak",
    "lens_warp",
    "split_curtain",
]
TextPosition = Literal["top", "middle", "bottom"]

# Shared overlay-geometry vocabulary (phase B, task X1). The renderer (T11) gives each id its
# drawing; the schema only fixes which ids exist. The LLM is never asked for any of them.
# Text looks: the designs the owner approved, 1-31 without 16, plus the labels 16b and 16c.
# (12, 18 and 26 are accepted now; their renderers come later.)
LookId = Literal[
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15",
    "16b", "16c", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28",
    "29", "30", "31",
    "m1", "m2", "m6", "m7", "m8", "m9", "m12",
]  # fmt: skip
# The four accent colours of the editor's palette (warm brown, earth brown, earth orange, beige).
AccentId = Literal["vi_an_brown", "earth_brown", "earth_orange", "beige"]
# Font packs: the house font and the nine packs P1-P9.
FontPackId = Literal["vi_an", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"]
# The effects of a clip that may be moved (VideoClip.placements).
EffectSlot = Literal["sticker", "glass_tag", "steam", "numeral"]
LOOK_IDS: tuple[str, ...] = get_args(LookId)
# T11-polish (Neon's K3 grading): the looks the AI may choose for a video's visual plan. The owner
# still picks any of the 32 by hand in the editor. Left out: 5 glow (old, small), 8 handwriting (25
# does it better), 13 stamp (a near twin of 7, which stays), 14 chalkboard (everyday), 17 comment
# bubble (only for comment clips), 19 hollow letters, 21 neon (pink clashes with the food), 24 retro
# (busy marks), 26 shuffle (techy). The four chu-moi looks (m1 mixed fonts, m2 word stack, m7 arc,
# m9 fly-in) and the three of B1b (m6 gradient title with glints, m8 scattered words, m12 picture
# in a cloud) need a scene check first (`rendering/chu_moi_place`), so the AI does not see them
# until the planner (B5) offers them under that check.
AI_EXCLUDED_LOOK_IDS: frozenset[str] = frozenset(
    {"5", "8", "13", "14", "17", "19", "21", "24", "26", "m1", "m2", "m6", "m7", "m8", "m9", "m12"}
)
AI_LOOK_IDS: tuple[str, ...] = tuple(i for i in LOOK_IDS if i not in AI_EXCLUDED_LOOK_IDS)
ACCENT_IDS: tuple[str, ...] = get_args(AccentId)
FONT_PACK_IDS: tuple[str, ...] = get_args(FontPackId)
EFFECT_SLOTS: tuple[str, ...] = get_args(EffectSlot)

FORMAT_KEYS: tuple[str, ...] = get_args(FormatKey)
LEGACY_FORMAT_BY_PILLAR: dict[str, str] = {"food_craving": "story", "brand_story": "space"}
# Where an overlay style sits when neither the overlay nor its format says otherwise.
DEFAULT_TEXT_POSITION: dict[str, str] = {"hook_primary": "top", "body": "bottom", "cta": "bottom"}


@dataclass(frozen=True)
class Step:
    """`min`..`max` consecutive beats whose role is one of `roles`."""

    roles: tuple[str, ...]
    min: int = 1
    max: int = 1


@dataclass(frozen=True)
class VideoFormat:
    key: str
    name: str  # what staff read (web labels.ts carries the same names)
    description: str  # one sentence, shown on the web card and to Claude
    pillars: tuple[str, ...]  # the first one is the pillar of an explicitly chosen format
    beat_text: str  # the beat formula told to Claude (Vietnamese)
    shot_ms: tuple[int, int]
    duration_ms: tuple[int, int]  # target_duration_ms range
    transitions: frozenset[str]
    steps: tuple[Step, ...] = ()  # empty for legacy formats (checked by schemas.FORMULAS)
    role_clips: tuple[tuple[str, int, int], ...] = ()  # (role, min clips, max clips)
    text_position: str | None = None  # where body overlays go; None = style default
    min_scenes: int = 0  # eligible scenes needed (on top of planning_min_scenes_per_concept)
    min_dishes: int = 0  # distinct menu dishes the clip text must name
    max_body_overlays: int | None = None
    no_quotes: bool = False  # overlays may not quote anyone (no invented guest words)
    legacy: bool = False
    # Effects (planning/effects.py) besides the defaults "none"/"single", which every format allows.
    text_animations: frozenset[str] = frozenset()
    motions: frozenset[str] = frozenset()
    looks: frozenset[str] = frozenset()
    layouts: frozenset[str] = frozenset()
    max_panel_clips: int = 0  # clips with a multi-panel layout (not single) in one video
    end_card_default: bool = False  # `end_card` when the timeline leaves it null
    numerals: bool = False  # code-only "Số lớn" numerals (top3 only; effects.apply_numerals)
    stickers: bool = False  # emoji stickers may stay (effects._sticker_rules removes them else)
    # Hot vapour over a dish may stay (effects._steam_rules removes it else). No format sets it: the
    # steam was dropped (it always looked fake); the drawing code stays, unused.
    steam: bool = False
    glass_tags: bool = False  # a glass tag with a verified dish name may stay (effects)
    checklist: bool = False  # code-only dish checklist (effects.apply_checklist)

    @property
    def allowed_animations(self) -> frozenset[str]:
        """What the AI may choose (its prompt, schema and repair messages)."""
        return self.text_animations | {"none"}

    @property
    def editor_animations(self) -> frozenset[str]:
        """What a person may choose (editor, API) and what a stored timeline may hold."""
        return self.allowed_animations | MANUAL_ANIMATIONS

    @property
    def allowed_motions(self) -> frozenset[str]:
        return self.motions | {"none"}

    @property
    def allowed_looks(self) -> frozenset[str]:
        return self.looks | {"none"}

    @property
    def allowed_layouts(self) -> frozenset[str]:
        return self.layouts | {"single"}

    @property
    def roles(self) -> frozenset[str]:
        return frozenset(role for step in self.steps for role in step.roles)


_ALL_CUTS = frozenset({"cut", "match_cut"})

# The catalogue is the food (restaurant) wording. Read it through `format_for` / `all_formats` for
# the
# words of the industry in force; the dict itself is never copied or iterated outside this module.
FORMATS: dict[str, VideoFormat] = {
    fmt.key: fmt
    for fmt in (
        VideoFormat(
            key="story",
            glass_tags=True,  # glass tag with a verified dish name (effects._glass_tag_rules)
            stickers=True,  # emoji stickers may stay (effects._sticker_rules)
            name="Kể chuyện sản phẩm",
            description="Kể chuyện một sản phẩm từ lúc chuẩn bị tới lúc hoàn thiện và được trải nghiệm.",
            pillars=("food_craving",),
            beat_text=(
                "Trụ cột A — Sản phẩm nổi bật. Beat theo thứ tự: hook (0–2 giây: hình mạnh nhất + "
                "hook ngắn) → preparation (2–6 giây: chuẩn bị, thao tác, hoàn thiện) "
                "và/hoặc food (6–20 giây: 3–6 cảnh sản phẩm và chi tiết nổi bật, nhịp tăng dần) → experience "
                "(20–28 giây: không gian, khách hàng, chi tiết dịch vụ gắn với bản sắc thương hiệu) "
                "→ interaction (28–32 giây: câu kết hoặc câu hỏi tạo bình luận)."
            ),
            shot_ms=(600, 2_500),
            duration_ms=(15_000, 60_000),
            transitions=_ALL_CUTS
            | {
                "dissolve",
                "slide",
                "slide_right",
                "wipe_left",
                "circle_open",
                "fade_white",
                "whip",
                "light_leak",
                "cube_flip",
                "lens_warp",
                "split_curtain",
            },
            legacy=True,
            text_animations=frozenset(
                {
                    "pop",
                    "fade",
                    "highlight",
                    "wave",
                    "color_shift",
                    "bounce",
                    "slide_in",
                    "karaoke",
                    "slam",
                    "marker",
                    "punch",
                }
            ),
            motions=frozenset(
                {
                    "zoom_in",
                    "zoom_out",
                    "pan_left",
                    "pan_right",
                    "swing",
                    "freeze_push",
                    "speed_ramp",
                    "rack_focus",
                    "letterbox",
                    "shutter",
                }
            ),
            looks=frozenset({"warm", "vivid", "bw_reveal", "warm_bloom"}),
            layouts=frozenset({"split2", "side2", "pip", "polaroid"}),
            max_panel_clips=2,
            end_card_default=True,
        ),
        VideoFormat(
            key="top3",
            checklist=True,  # dish checklist (effects.apply_checklist)
            glass_tags=True,  # glass tag with a verified dish name (effects._glass_tag_rules)
            stickers=True,  # emoji stickers may stay (effects._sticker_rules)
            name="Top 3 nổi bật",
            description="Giới thiệu 3 mục khác nhau, mỗi mục một đoạn có tên gọi rõ ràng.",
            pillars=("food_craving",),
            beat_text=(
                "Kiểu Top 3 nổi bật. Beat theo thứ tự: hook (0–2 giây: hứa hẹn 3 mục) → item ×3 "
                "(đúng 3 beat item, mỗi beat là MỘT mục khác nhau, mỗi beat ít nhất 1 cảnh; tên "
                "gọi chỉ khi có claim dish_name trích scene_text của một cảnh trong beat đó) → "
                "cta hoặc interaction (câu hỏi kiểu “bạn chọn mục nào?”)."
            ),
            shot_ms=(800, 2_500),
            duration_ms=(15_000, 35_000),
            transitions=_ALL_CUTS
            | {
                "slide",
                "zoom",
                "zoom_strong",
                "slide_right",
                "slide_up",
                "wipe_left",
                "wipe_right",
                "radial",
                "pixelize",
                "whip",
                "flash_hit",
                "spin",
                "zoom_through",
            },
            steps=(Step(("hook",)), Step(("item",), 3, 3), Step(("cta", "interaction"))),
            text_position="top",
            min_scenes=6,
            min_dishes=3,
            text_animations=frozenset(
                {
                    "pop",
                    "highlight",
                    "bounce",
                    "shake_text",
                    "slide_in",
                    "karaoke",
                    "slam",
                    "marker",
                    "punch",
                }
            ),
            motions=frozenset(
                {"zoom_in", "zoom_out", "shake", "freeze_push", "speed_ramp", "shutter"}
            ),
            looks=frozenset({"warm", "vivid", "bw_reveal", "warm_bloom"}),
            layouts=frozenset({"split3", "grid4", "polaroid"}),
            max_panel_clips=1,
            end_card_default=True,
            numerals=True,
        ),
        VideoFormat(
            key="slow_closeup",
            glass_tags=True,  # glass tag with a verified dish name (effects._glass_tag_rules)
            name="Cận cảnh chậm",
            description="Cận cảnh chậm từng chi tiết nổi bật, ít chữ.",
            pillars=("food_craving",),
            beat_text=(
                "Kiểu Cận cảnh chậm. Beat: hook (một hình cận đẹp nhất) → detail (3–6 cảnh cận: "
                "đường nét, chất liệu, chi tiết bề mặt, thao tác) → resolution (toàn cảnh sản "
                "phẩm). Ít chữ: tối đa 2 chữ body. Chỉ kể bằng hình, không dựa vào âm thanh."
            ),
            shot_ms=(1_500, 4_000),
            duration_ms=(15_000, 35_000),
            transitions=frozenset(
                {
                    "cut",
                    "dissolve",
                    "fade_black",
                    "fade_white",
                    "blur",
                    "circle_open",
                    "light_leak",
                    "lens_warp",
                }
            ),
            steps=(Step(("hook",)), Step(("detail",), 1, 6), Step(("resolution",))),
            role_clips=(("detail", 3, 6),),
            text_position="bottom",
            min_scenes=5,
            max_body_overlays=2,
            text_animations=frozenset({"fade", "wave", "color_shift"}),
            motions=frozenset(
                {"zoom_in", "spotlight", "pan_up", "pan_down", "swing", "rack_focus", "letterbox"}
            ),
            looks=frozenset({"warm", "vivid", "fade_in_color", "warm_bloom"}),
            end_card_default=True,
        ),
        VideoFormat(
            key="kitchen",
            glass_tags=True,  # glass tag with a verified dish name (effects._glass_tag_rules)
            stickers=True,  # emoji stickers may stay (effects._sticker_rules)
            name="Hậu trường sản xuất",
            description="Hậu trường thực hiện: các bước chuẩn bị và hoàn thiện, kiểu “bạn có biết”.",
            pillars=("food_craving", "brand_story"),
            beat_text=(
                "Kiểu Hậu trường sản xuất. Beat: hook (câu “Bạn có biết…?” gắn với cảnh thực hiện) → "
                "process (3–5 cảnh các bước thực hiện, đúng thứ tự trong clip) → food (sản phẩm "
                "hoàn thiện) → interaction hoặc cta (câu hỏi). Chữ kiểu “bạn có biết”, chỉ nói "
                "điều nhìn thấy trong cảnh."
            ),
            shot_ms=(800, 2_500),
            duration_ms=(15_000, 35_000),
            transitions=_ALL_CUTS
            | {
                "slide",
                "slide_right",
                "slide_up",
                "slide_down",
                "wipe_left",
                "wipe_right",
                "radial",
                "whip",
                "flash_hit",
                "zoom_through",
            },
            steps=(
                Step(("hook",)),
                Step(("process",), 1, 5),
                Step(("food",), 1, 2),
                Step(("interaction", "cta")),
            ),
            role_clips=(("process", 3, 5), ("food", 1, 4)),
            text_position="top",
            min_scenes=6,
            text_animations=frozenset(
                {
                    "typewriter",
                    "highlight",
                    "bounce",
                    "shake_text",
                    "slide_in",
                    "karaoke",
                    "slam",
                    "marker",
                    "punch",
                }
            ),
            motions=frozenset({"push_in", "shake", "freeze_push", "speed_ramp", "boomerang"}),
            looks=frozenset({"warm", "vivid", "bw_reveal", "warm_bloom"}),
            layouts=frozenset({"side2", "pip"}),
            max_panel_clips=1,
            end_card_default=True,
        ),
        VideoFormat(
            key="guest_pov",
            checklist=True,  # dish checklist (effects.apply_checklist)
            glass_tags=True,  # glass tag with a verified dish name (effects._glass_tag_rules)
            stickers=True,  # emoji stickers may stay (effects._sticker_rules)
            name="Góc nhìn khách hàng",
            description="Đi theo góc nhìn của khách hàng: tiếp cận, khám phá, sử dụng và cảm nhận.",
            pillars=("food_craving", "brand_story"),
            beat_text=(
                "Kiểu Góc nhìn khách hàng. Beat: arrival (tiếp cận không gian, cửa, lối vào) → "
                "table (khu vực trải nghiệm, trưng bày) → food (sản phẩm thực tế, mở hộp/sử dụng) "
                "→ reaction và/hoặc interaction (khách trải nghiệm — chỉ cảnh có thật). Không bịa "
                "lời hay cảm nhận của khách; không dùng dấu ngoặc kép trích lời."
            ),
            shot_ms=(1_000, 3_000),
            duration_ms=(15_000, 35_000),
            transitions=_ALL_CUTS
            | {
                "dissolve",
                "slide",
                "fade_white",
                "blur",
                "circle_open",
                "whip",
                "zoom_through",
                "light_leak",
                "split_curtain",
            },
            steps=(
                Step(("arrival",), 1, 2),
                Step(("table",), 1, 2),
                Step(("food",), 1, 3),
                Step(("reaction", "interaction", "cta"), 1, 2),
            ),
            text_position="bottom",
            min_scenes=5,
            no_quotes=True,
            text_animations=frozenset({"fade", "wave", "color_shift", "slide_in", "punch"}),
            motions=frozenset(
                {"zoom_in", "zoom_out", "pan_left", "pan_right", "boomerang", "rack_focus"}
            ),
            looks=frozenset({"warm", "vivid", "fade_in_color", "warm_bloom"}),
            layouts=frozenset({"pip"}),
            max_panel_clips=1,
            end_card_default=True,
        ),
        VideoFormat(
            key="space",
            name="Không gian & Thương hiệu",
            description="Không gian, bầu không khí và câu chuyện bản sắc thương hiệu.",
            pillars=("brand_story",),
            beat_text=(
                "Trụ cột B — Câu chuyện thương hiệu. Beat theo thứ tự: cultural_hook (0–3 giây: một "
                "quan sát văn hóa hoặc cảm xúc) → preparation (3–10 giây: chuẩn bị/sắp đặt) "
                "và/hoặc table (10–24 giây: sản phẩm, không gian, chi tiết thao tác) → "
                "resolution (24–32 giây: kết nối về giá trị và bản sắc thương hiệu)."
            ),
            shot_ms=(600, 2_500),
            duration_ms=(15_000, 60_000),
            transitions=_ALL_CUTS
            | {
                "dissolve",
                "fade_black",
                "fade_white",
                "blur",
                "circle_open",
                "circle_close",
                "light_leak",
                "cube_flip",
                "lens_warp",
                "split_curtain",
            },
            legacy=True,
            text_animations=frozenset({"fade", "wave", "color_shift", "punch"}),
            motions=frozenset(
                {
                    "zoom_out",
                    "pan_left",
                    "pan_right",
                    "pan_up",
                    "pan_down",
                    "swing",
                    "rack_focus",
                    "letterbox",
                }
            ),
            looks=frozenset({"warm", "vivid", "fade_in_color", "warm_bloom"}),
            layouts=frozenset({"polaroid"}),
            max_panel_clips=1,
            end_card_default=True,
        ),
        VideoFormat(
            key="fast_montage",
            checklist=True,  # dish checklist (effects.apply_checklist)
            stickers=True,  # emoji stickers may stay (effects._sticker_rules)
            name="Nhanh dồn dập",
            description="Nhiều cảnh cắt nhanh liên tục, video ngắn 15–20 giây.",
            pillars=("food_craving",),
            beat_text=(
                "Kiểu Nhanh dồn dập. Beat: hook (1 cảnh mạnh) → food (ít nhất 6 cảnh ngắn, mỗi "
                "cảnh 0,4–1 giây, nhịp đều) → cta hoặc interaction. Tổng 15–20 giây."
            ),
            shot_ms=(400, 1_000),
            duration_ms=(15_000, 20_000),
            transitions=_ALL_CUTS
            | {
                "zoom",
                "zoom_strong",
                "slide_right",
                "slide_up",
                "slide_down",
                "wipe_left",
                "wipe_right",
                "radial",
                "pixelize",
                "whip",
                "flash_hit",
                "spin",
                "zoom_through",
            },
            steps=(Step(("hook",)), Step(("food",), 1, 12), Step(("cta", "interaction"))),
            role_clips=(("food", 6, 40),),
            text_position="middle",
            min_scenes=16,
            text_animations=frozenset({"pop", "bounce", "shake_text", "slide_in", "slam", "punch"}),
            # no shutter: its 1.2 s floor is above every 0.4-1 s shot, it would always be dropped
            motions=frozenset({"push_in", "shake", "speed_ramp", "boomerang"}),
            looks=frozenset({"warm", "vivid", "bw_reveal", "warm_bloom"}),
            layouts=frozenset({"grid4"}),
            max_panel_clips=1,
        ),
    )
}


# Preference order inside a pillar: ties in "Để AI chọn" go to the earlier one, so a library
# with no history plans exactly what it planned before formats existed (story / space).
PILLAR_FORMATS: dict[str, tuple[str, ...]] = {
    "food_craving": ("story", "top3", "slow_closeup", "kitchen", "guest_pov", "fast_montage"),
    "brand_story": ("space", "kitchen", "guest_pov"),
}


def format_for(key: object, industry: str | None = None) -> VideoFormat | None:
    """The format `key` with the name, description and beat formula of `industry` (default: the
    one in force, vian_studio/industry.py); None for an unknown key. Food: the catalogue object."""
    found = FORMATS.get(key) if isinstance(key, str) else None
    return None if found is None else localize_format(found, industry)


def all_formats(industry: str | None = None) -> dict[str, VideoFormat]:
    """Every format by key, in the words of `industry` (a new dict each call)."""
    return {key: localize_format(fmt, industry) for key, fmt in FORMATS.items()}


def get_format(key: object) -> VideoFormat | None:
    return format_for(key)


def resolve_format(key: object, pillar: str | None) -> VideoFormat | None:
    """The format `key`, else the legacy format of `pillar` (old drafts), else None."""
    found = get_format(key)
    if found is not None:
        return found
    legacy = LEGACY_FORMAT_BY_PILLAR.get(pillar or "")
    return format_for(legacy) if legacy else None


def format_of(stored: Mapping[str, Any] | None, pillar: object) -> str | None:
    """Format key of a stored timeline report or concept payload (legacy mapping included)."""
    fmt = resolve_format((stored or {}).get("format"), pillar if isinstance(pillar, str) else None)
    return fmt.key if fmt is not None else None


def match_steps(roles: Sequence[str], steps: Sequence[Step]) -> bool:
    """Whether the beat roles follow `steps` exactly (all beats consumed, all steps satisfied)."""
    memo: dict[tuple[int, int], bool] = {}

    def go(i: int, s: int) -> bool:
        key = (i, s)
        if key in memo:
            return memo[key]
        if s == len(steps):
            result = i == len(roles)
        else:
            step = steps[s]
            result = step.min == 0 and go(i, s + 1)
            taken = 0
            while (
                not result
                and i + taken < len(roles)
                and taken < step.max
                and roles[i + taken] in step.roles
            ):
                taken += 1
                result = taken >= step.min and go(i + taken, s + 1)
        memo[key] = result
        return result

    return go(0, 0)


def sequence_text(fmt: VideoFormat) -> str:
    """The step grammar for error messages, e.g. `hook -> item x3-3 -> cta|interaction`."""
    parts: list[str] = []
    for step in fmt.steps:
        roles = "|".join(step.roles)
        if (step.min, step.max) == (1, 1):
            parts.append(roles)
        elif (step.min, step.max) == (0, 1):
            parts.append(f"{roles}?")
        else:
            parts.append(f"{roles} x{step.min}-{step.max}")
    return " -> ".join(parts)


def rank_candidates(
    pillar: str, history: Sequence[str], feasible: Collection[str], *, limit: int = 3
) -> list[str]:
    """Formats to offer for "Để AI chọn": the pillar's feasible formats, the one unused for
    longest first (never used = oldest; ties by the pillar's preference order), without the
    latest format unless it is the only one possible. `history` is newest first."""
    preference = [key for key in PILLAR_FORMATS.get(pillar, ()) if key in feasible]

    def age(key: str) -> int:
        return history.index(key) if key in history else len(history)

    ranked = sorted(preference, key=lambda key: (-age(key), preference.index(key)))
    if history:
        ranked = [key for key in ranked if key != history[0]] or ranked
    return ranked[:limit]


def effective_position(style: str, position: str | None, fmt: VideoFormat | None) -> str:
    """Where an overlay is drawn: its own position, else the format's body position, else the
    style default."""
    if position:
        return position
    if style == "body" and fmt is not None and fmt.text_position:
        return fmt.text_position
    return DEFAULT_TEXT_POSITION.get(style, "bottom")
