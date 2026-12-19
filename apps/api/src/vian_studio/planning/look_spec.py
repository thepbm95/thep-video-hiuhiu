"""The table of what each effect look takes as parameters (B5, decision 82, 86).

One row per look: which parameters the AI fills (the name the renderer lane really reads, which
field of `SceneEffect` carries it, how long it may be), whether it is a standout look, whether it
is safe
before the project knowledge is approved, whether it needs the optional extra `seg`, and which looks
may not stand next to it. There is NO sample text and NO kind of scene here: the AI writes the words
from what the scene shows, the code only holds them to these limits.

Two sources, one shape:
- `default_registry()`: the Python table below, with the parameter names of the renderer lanes
  (B1 m1/m2/m7/m9, B1b m6/m8/m12, B2 `clip.video_in_text`, B3 `SegLook`);
- `load_registry(path)`: the machine-readable handbook `hieu_ung.json` of lane B8d (a list of looks,
  each with `id`, `tham_so[{ten, kieu, gioi_han}]`, `tran_moi_video`, `cap_cam[]`, `muc_dich`,
  optional `ban_rut_gon`), laid over the defaults: what the file says wins, a look it does not
  know is added with only the parameters it names. A broken file raises `LookSpecError` (never
  half-read). The file is written by people: a free-form `kieu` ("str | null", "phrases
  (comma-separated str)") or `ten` is mapped back to a kind / a name of the table and
  `LookRegistry.warnings` says so; a `kieu` that cannot be mapped does not stop the load, it makes
  the look NOT ready (`WHY_KIEU`), so nothing unchecked reaches the prompt. Whether a look is
  offered at all is decided by `effect_ready` (live, rules, scene).

The look ids: `m1 m2 m6 m7 m8 m9 m12` (text looks, `TextOverlay.look`), `video_in_text` (style 3,
`VideoClip.video_in_text`), `sticker` and `behind` (styles 4 and 5, `VideoClip.seg_look.kind`).
Styles 10, 11 and 13 are not built yet: they have no row until their lanes are merged.
"""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

ParamField = Literal["text", "sub", "words", "image_ref"]
ParamKind = Literal["text", "phrases", "ref"]
Target = Literal["overlay", "video_in_text", "seg_look"]

M1, M2, M6, M7, M8, M9, M12 = "m1", "m2", "m6", "m7", "m8", "m9", "m12"

# What a scene must have been measured for before a look may stand on it (the key of
# `effect_ready.scene_measures`): m8 keeps its words off the people of EVERY keyframe of the scene,
# which is known only after the `people_track` backfill (lane B1b, `regions["people_track"]`).
NEED_PEOPLE_TRACK = "people_track"

# Why a look is not ready (`LookSpec.not_ready`); `effect_ready` adds not live, no rules, not
# listed.
WHY_NO_RENDERER = "no_renderer"  # no renderer is registered for it (styles 10, 11, 13 today)
WHY_HANDBOOK = "handbook_not_ready"  # the handbook row does not say `san_sang: true`
WHY_KIEU = "kieu_unverified"  # a `kieu` of the handbook that could not be mapped to a kind
VIDEO_IN_TEXT, STICKER, BEHIND = "video_in_text", "sticker", "behind"

# the demo number of each look (the user's "kieu N"), for the handbook and the adjacency table
STYLE_NO: dict[str, int] = {
    M1: 1, M2: 2, VIDEO_IN_TEXT: 3, STICKER: 4, BEHIND: 5, M6: 6, M7: 7, M8: 8, M9: 9, M12: 12,
}  # fmt: skip
LOOK_BY_STYLE_NO = {number: look for look, number in STYLE_NO.items()}


class LookSpecError(ValueError):
    """The handbook file is not a usable table of looks."""


@dataclass(frozen=True)
class ParamSpec:
    """One parameter of a look. `name` is what the renderer reads, `field` which field of the
    AI's `SceneEffect` carries it. Limits that are None are not checked."""

    name: str
    field: ParamField
    kind: ParamKind = "text"
    required: bool = True
    max_chars: int | None = None
    max_words: int | None = None
    min_letters: int | None = None  # letters only (spaces and marks not counted): the arc of m7
    max_letters: int | None = None
    min_items: int | None = None  # phrases: how many
    max_items: int | None = None
    item_max_chars: int | None = None
    item_max_words: int | None = None
    max_total_chars: int | None = None  # all phrases joined with ", "
    names_allowed: bool = True  # may it name a dish or product (it then needs scene evidence)


@dataclass(frozen=True)
class LookSpec:
    look_id: str
    style_no: int
    target: Target
    params: tuple[ParamSpec, ...]
    prominent: bool = False  # a standout look (design): capped per video by its length
    safe_without_knowledge: bool = False  # may be chosen before the project knowledge is approved
    needs_seg: bool = False  # needs VIAN_SEG_ENABLED and the extra `seg`
    needs_action_fact: bool = False  # the AI must tie it to an action the scene facts list
    max_per_video: int | None = None  # None: the thresholds decide
    # the widest the drawn text may be, as a share of the frame (a measure of the renderer; it is
    # told to the planner, the renderer's own check refuses what is wider)
    max_width_share: float | None = None
    # May the planner be offered this look and may the review accept it? True only when a renderer
    # is registered for it (`REGISTERED_LOOKS`) AND the handbook row says `san_sang: true` (a row
    # that does not say is not ready). A look the handbook lists with no renderer (styles 10, 11,
    # 13 not built yet) is never ready, even if the handbook says so: both conditions are needed
    # (decision 136). Without a handbook the code's own table is all ready.
    ready: bool = True
    not_ready: tuple[str, ...] = ()  # why it is not ready (the WHY_* codes); () when it is
    # What the SCENE must have been measured for (NEED_*): a look is offered for, and accepted on,
    # only a scene that has all of them. An unmeasured scene is "not feasible", never "unknown".
    scene_needs: frozenset[str] = frozenset()
    forbidden_next: frozenset[str] = frozenset()  # looks that may not stand in the next scene
    name: str = (
        ""  # the handbook's `ten` without the "Kiểu N — " lead: the prompt names the look by it
    )
    rule_line: str = (
        ""  # use / avoid rules of the effect book, one line (`effect_ready.compose_rule`)
    )
    purpose: str = ""  # one clause: what the look does (a way of working, no industry words)
    short: str = ""  # the line the prompt carries (handbook "ban_rut_gon"); purpose if empty

    def param_for(self, field_name: str) -> ParamSpec | None:
        return next((p for p in self.params if p.field == field_name), None)

    @property
    def needs_scene_ref_image(self) -> bool:
        return any(p.field == "image_ref" and p.required for p in self.params)


def _text(name: str = "text", **limits: Any) -> ParamSpec:
    return ParamSpec(name=name, field="text", **limits)


# What the renderer lanes enforce (their constants), so the AI's text is refused here before the
# renderer would refuse it: B1 `SCENE_CONDITIONS` (words, letters), B1b `M8_*`, B2 `video_in_text`
# (1-10 characters), B3 `SegLook` (24 / 24) and `behind_max_word_chars` (14, sub 18).
_DEFAULT_ROWS: tuple[LookSpec, ...] = (
    LookSpec(
        M1,
        1,
        "overlay",
        (_text(max_words=6, max_chars=30),),
        safe_without_knowledge=True,
        purpose="một tiêu đề trộn hai font, từ khoá ở font thứ hai",
    ),
    LookSpec(
        M2,
        2,
        "overlay",
        (_text(max_words=5, max_chars=26),),
        safe_without_knowledge=True,
        purpose="xếp từng từ một dòng, dòng cuối có nét gạch tay",
    ),
    LookSpec(
        VIDEO_IN_TEXT,
        3,
        "video_in_text",
        (_text("video_in_text", min_letters=1, max_chars=10, max_words=2),),
        prominent=True,
        safe_without_knowledge=True,
        max_per_video=1,
        max_width_share=0.86,
        purpose="một đến hai từ ngắn mà hình cảnh chạy bên trong nét chữ rồi mở ra toàn khung",
    ),
    LookSpec(
        STICKER,
        4,
        "seg_look",
        (
            _text("seg_look.text", max_chars=24, max_words=4),
            ParamSpec("seg_look.sub", "sub", required=False, max_chars=24, max_words=4),
        ),
        prominent=True,
        needs_seg=True,
        purpose="dừng hình, vật chính thành nhãn dán giấy kèm một nhãn ngắn",
    ),
    LookSpec(
        BEHIND,
        5,
        "seg_look",
        (
            _text("seg_look.text", max_chars=14, max_words=2),
            ParamSpec("seg_look.sub", "sub", required=False, max_chars=18, max_words=3),
        ),
        prominent=True,
        needs_seg=True,
        purpose="chữ lớn nằm sau vật chính, vật đi qua che một phần",
    ),
    LookSpec(
        M6,
        6,
        "overlay",
        (_text(max_words=5, max_chars=24),),
        prominent=True,
        purpose="tiêu đề chuyển màu có tia lấp lánh, các từ cuối thành dòng viết tay",
    ),
    LookSpec(
        M7,
        7,
        "overlay",
        (_text(max_words=4, max_chars=19, min_letters=8, max_letters=16),),
        purpose="chữ uốn theo vòng cung ôm một vật tròn",
    ),
    LookSpec(
        M8,
        8,
        "overlay",
        (
            ParamSpec(
                "text",
                "words",
                kind="phrases",
                min_items=2,
                max_items=8,
                item_max_chars=14,
                item_max_words=3,
                max_total_chars=120,
                names_allowed=False,
            ),
        ),
        needs_action_fact=True,
        scene_needs=frozenset({NEED_PEOPLE_TRACK}),
        purpose="các cụm chữ ngắn lần lượt bay quanh vật chính rồi tan",
    ),
    LookSpec(
        M9,
        9,
        "overlay",
        (_text(max_words=3, max_chars=18),),
        safe_without_knowledge=True,
        purpose="các từ bay vào nhoè theo hướng chuyển động rồi dừng rõ",
    ),
    LookSpec(
        M12,
        12,
        "overlay",
        (
            _text(max_words=20, max_chars=120),
            ParamSpec("inset", "image_ref", kind="ref"),
        ),
        prominent=True,
        purpose="đám mây ý nghĩ chứa một ảnh khác đã xác minh, ba chấm dẫn từ vật chính",
    ),
)

# Looks that may not stand in two scenes in a row (design, the design notes (b)), by demo number;
# the pairs of styles that are not built yet (10, 11, 13) are kept so a later row joins them.
_FORBIDDEN_STYLE_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 13), (5, 10), (13, 10), (4, 12), (3, 4), (6, 8), (6, 1), (8, 9), (7, 10),
)  # fmt: skip


def _forbidden_by_id(extra: Mapping[str, Iterable[str]] | None = None) -> dict[str, frozenset[str]]:
    table: dict[str, set[str]] = {}
    for a_no, b_no in _FORBIDDEN_STYLE_PAIRS:
        a, b = LOOK_BY_STYLE_NO.get(a_no, f"k{a_no}"), LOOK_BY_STYLE_NO.get(b_no, f"k{b_no}")
        table.setdefault(a, set()).add(b)
        table.setdefault(b, set()).add(a)
    for look, others in (extra or {}).items():
        for other in others:
            table.setdefault(look, set()).add(other)
            table.setdefault(other, set()).add(look)
    return {look: frozenset(others) for look, others in table.items()}


@dataclass(frozen=True)
class LookRegistry:
    specs: Mapping[str, LookSpec]
    source: str = "default"  # "default" or the path of the handbook file
    # Overlays the handbook lists that are NOT a choice of a scene (smoke, 3D logo): at most one
    # per video, never a `look_id` of `scene_effects` (the review does not know them).
    overlays: Mapping[str, int] = field(default_factory=dict)
    # What the loader mapped or could not map (codes `kieu_mapped:...`, `kieu_unmapped:...`,
    # `ten_mapped:...`), for the log: a free-form handbook never goes in silently.
    warnings: tuple[str, ...] = ()
    # The ids the handbook lists (empty for the default table): a registered look the handbook
    # does not list is not ready once a handbook is in use (`effect_ready.apply_readiness`).
    listed: frozenset[str] = frozenset()

    def get(self, look_id: str) -> LookSpec | None:
        return self.specs.get(look_id)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self.specs)

    def forbidden_pair(self, first: str, second: str) -> bool:
        one, two = self.specs.get(first), self.specs.get(second)
        return bool(
            (one is not None and second in one.forbidden_next)
            or (two is not None and first in two.forbidden_next)
        )

    def safe_ids(self) -> tuple[str, ...]:
        return tuple(i for i, s in self.specs.items() if s.safe_without_knowledge and s.ready)


# The looks a renderer is registered for on this branch: the rows above. A look of a lane that is
# not merged yet is added here (as a row) when it is, and not before.
REGISTERED_LOOKS: frozenset[str] = frozenset(row.look_id for row in _DEFAULT_ROWS)


def default_registry() -> LookRegistry:
    forbidden = _forbidden_by_id()
    return LookRegistry(
        {
            row.look_id: replace(row, forbidden_next=forbidden.get(row.look_id, frozenset()))
            for row in _DEFAULT_ROWS
        }
    )


# ------------------------------------------------------------------------------ the handbook file

_NUM = r"(\d+)"
_RE_TOTAL = re.compile(
    r"(?:tổng|total)\s*(?:tối đa\s*)?" + _NUM + r"\s*(?:ký tự|ky tu|chars?)", re.IGNORECASE
)
_RE_CHARS = re.compile(_NUM + r"\s*(?:ký tự|ky tu|chars?|characters?)", re.IGNORECASE)
_RE_WORDS = re.compile(_NUM + r"\s*(?:từ|tu|words?)\b", re.IGNORECASE)
_RE_ITEMS = re.compile(_NUM + r"\s*(?:-|–|đến|to)\s*" + _NUM + r"\s*(?:cụm|cum|phrases?|items?)")
_LIMIT_KEYS = {
    "max_chars": "max_chars", "toi_da_ky_tu": "max_chars", "do_dai_toi_da": "max_chars",
    "max_words": "max_words", "toi_da_tu": "max_words", "so_tu_toi_da": "max_words",
    "min_letters": "min_letters", "toi_thieu_chu_cai": "min_letters",
    "max_letters": "max_letters", "toi_da_chu_cai": "max_letters",
    "min_items": "min_items", "toi_thieu_cum": "min_items",
    "max_items": "max_items", "toi_da_cum": "max_items",
    "item_max_chars": "item_max_chars", "moi_cum_toi_da_ky_tu": "item_max_chars",
    "item_max_words": "item_max_words", "moi_cum_toi_da_tu": "item_max_words",
    "max_total_chars": "max_total_chars", "tong_toi_da_ky_tu": "max_total_chars",
}  # fmt: skip
# the limit of a PHRASES parameter that a handbook states for "the text" is meant per phrase
_PER_PHRASE = {"max_chars": "item_max_chars", "max_words": "item_max_words"}
_TEXT_ONLY = ("min_letters", "max_letters", "max_chars", "max_words")
_PHRASES_ONLY = ("min_items", "max_items", "item_max_chars", "item_max_words", "max_total_chars")
# `kieu` of a handbook parameter -> (the field of SceneEffect that carries it, its kind)
_KINDS: dict[str, tuple[ParamField, ParamKind]] = {
    **dict.fromkeys(("text", "chuoi", "string", "str", "van_ban"), ("text", "text")),
    "sub": ("sub", "text"),
    **dict.fromkeys(
        ("words", "phrases", "cum", "cac_cum", "danh_sach", "list"), ("words", "phrases")
    ),
    **dict.fromkeys(("image_ref", "ref", "anh", "image", "tham_chieu_anh"), ("image_ref", "ref")),
}  # fmt: skip
# ids of the handbook that are not a look of a scene: smoke and the 3D logo (one per video)
OVERLAY_ALIASES: dict[str, str] = {
    "khoi": "khoi", "khoi_loop": "khoi", "smoke": "khoi", "steam": "khoi",
    "logo_3d": "logo_3d", "logo3d": "logo_3d", "logo": "logo_3d",
}  # fmt: skip


def _limit_name(key: object) -> str:
    name = _LIMIT_KEYS.get(str(key))
    if name is None:
        raise LookSpecError(f"unknown limit {key!r} in gioi_han")
    return name


def parse_limits(raw: Any, kind: ParamKind = "text") -> dict[str, int]:
    """The limits a handbook parameter states (`gioi_han`), by the names of `ParamSpec`: a dict, a
    number (characters) or a sentence such as "tối đa 24 ký tự, 4 từ" or "2-8 cụm". For a
    PHRASES parameter a limit of characters or words is per phrase (`item_max_*`), the total is
    stated as "tổng 120 ký tự" or `max_total_chars`; a limit that does not belong to the kind
    is refused."""
    if raw is None:
        return {}
    if isinstance(raw, bool):
        raise LookSpecError(f"gioi_han {raw!r} is not a limit")
    found: dict[str, int] = {}
    if isinstance(raw, int):
        found["max_chars"] = raw
    elif isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise LookSpecError(f"limit {key!r} must be a whole number, got {value!r}")
            found[_limit_name(key)] = value
    elif isinstance(raw, str):
        if m := _RE_TOTAL.search(raw):
            found["max_total_chars"] = int(m.group(1))
            raw = raw.replace(m.group(0), " ")
        if m := _RE_ITEMS.search(raw):
            found["min_items"], found["max_items"] = int(m.group(1)), int(m.group(2))
        if m := _RE_CHARS.search(raw):
            found["max_chars"] = int(m.group(1))
        if m := _RE_WORDS.search(raw):
            found["max_words"] = int(m.group(1))
    else:
        raise LookSpecError(f"gioi_han {raw!r} is not a limit")
    if kind == "phrases":
        found = {_PER_PHRASE.get(k, k): v for k, v in found.items()}
        wrong = [k for k in found if k in ("min_letters", "max_letters")]
    elif kind == "text":
        wrong = [k for k in found if k in _PHRASES_ONLY]
    else:
        wrong = list(found)
    if wrong:
        raise LookSpecError(f"limit {wrong[0]!r} does not apply to a parameter of kind {kind!r}")
    return found


def _look_of_number(number: int) -> str | None:
    """The id of demo style `number` (1-13): a built look, or `k<n>` for one not built yet."""
    if not 1 <= number <= 13:
        return None
    return LOOK_BY_STYLE_NO.get(number, f"k{number}")


def normalize_look_id(raw: Any) -> str | None:
    """`m8`, `8`, 8, `kieu-8` or `video_in_text` as a look id; None when it is none of them."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return _look_of_number(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip().lower().replace(" ", "_")
    if text in STYLE_NO:
        return text
    digits = re.fullmatch(r"(?:kieu[-_]?|k|m)?(\d{1,2})", text)
    if digits:
        return _look_of_number(int(digits.group(1)))
    text = text.replace("-", "_")
    return text if re.fullmatch(r"[a-z][a-z0-9_]{0,30}", text) else None


_GENERIC_TEXT = frozenset(("text", "chuoi", "string", "str", "van_ban"))
_NULLISH = frozenset(("null", "none", "nullable", "optional"))
_SPLIT_KIEU = re.compile(r"[|/,;]|\bor\b|\bhoặc\b")
_PAREN = re.compile(r"\([^)]*\)")
_NAME_HEAD = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def _short(value: object, limit: int = 60) -> str:
    return " ".join(str(value).split())[:limit]


def read_kieu(raw: str) -> tuple[tuple[ParamField, ParamKind] | None, bool, bool]:
    """What a handbook `kieu` means: (the field and kind it maps to or None when it cannot be
    mapped, may the value be null, was it exactly a name of the table). The handbook is written by
    people, so `str | null` (an optional text) and `phrases (comma-separated str)` (a list of
    phrases) are read; anything that says more than a kind and "null" is NOT mapped (None): its
    words are never trusted or carried on."""
    text = raw.strip().lower()
    exact = _KINDS.get(text)
    if exact is not None:
        return exact, False, True
    tokens = [t.strip() for t in _SPLIT_KIEU.split(_PAREN.sub(" ", text)) if t.strip()]
    optional = any(t in _NULLISH for t in tokens)
    kinds = {_KINDS[t] for t in tokens if t in _KINDS}
    others = [t for t in tokens if t not in _KINDS and t not in _NULLISH]
    if len(kinds) == 1 and not others:
        return kinds.pop(), optional, False
    return None, optional, False


def _merge_param(
    look_id: str, params: list[ParamSpec], entry: Mapping[str, Any], warnings: list[str]
) -> bool:
    """Lay one `tham_so` over `params` (in place): the parameter of that name, or the one that
    carries the same field, or a new one. A free-form `ten` or `kieu` is mapped back to the
    table and a warning says so; a `kieu` that cannot be mapped leaves the parameter as the table
    has it and returns True (the look is then not ready: its handbook row was not verified)."""
    raw_name = entry.get("ten")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise LookSpecError(f"a tham_so of {look_id!r} needs a ten, got {entry!r}")
    head = _NAME_HEAD.match(raw_name.strip())
    if head is None:
        raise LookSpecError(f"a tham_so of {look_id!r} needs a ten, got {raw_name!r}")
    name = head.group(0)
    if name != raw_name.strip():
        warnings.append(f"ten_mapped:{look_id}:{name}: {_short(raw_name)!r} -> {name}")
    where = f"tham_so {name!r} of {look_id!r}"
    kieu = entry.get("kieu")
    if kieu is not None and not isinstance(kieu, str):
        raise LookSpecError(f"kieu of {where} must be a word, got {kieu!r}")
    wanted: tuple[ParamField, ParamKind] | None = None
    optional = unverified = False
    if kieu is not None:
        wanted, optional, exact = read_kieu(kieu)
        if wanted is None:
            unverified = True
            warnings.append(f"kieu_unmapped:{look_id}:{name}: {_short(kieu)!r}")
        elif not exact:
            suffix = "+optional" if optional else ""
            warnings.append(
                f"kieu_mapped:{look_id}:{name}: {_short(kieu)!r} -> {wanted[0]}/{wanted[1]}{suffix}"
            )
    slot = next((i for i, p in enumerate(params) if p.name == name), None)
    by_name = slot is not None
    if wanted is None and slot is None and kieu is None:
        wanted = _KINDS.get(name.strip().lower())  # a parameter named "words", "sub", "image_ref"
    if slot is None and wanted is not None:
        slot = next((i for i, p in enumerate(params) if p.field == wanted[0]), None)
    if slot is None:
        field_name, kind = wanted or ("sub" if name.endswith("sub") else "text", "text")
        params.append(ParamSpec(name=name, field=field_name, kind=kind))
        slot = len(params) - 1
    base = params[slot]
    if wanted is not None:
        # a plain "text" kind of a parameter found BY NAME may be any text field (sub included)
        same_text = by_name and wanted == ("text", "text") and base.kind == "text"
        if wanted != (base.field, base.kind) and not same_text:
            raise LookSpecError(
                f"kieu of {where} ({wanted[0]}/{wanted[1]}) differs from the look's parameter "
                f"{base.name!r} ({base.field}/{base.kind}); changing it is not supported"
            )
    limits = parse_limits(entry.get("gioi_han"), base.kind)
    raw_limit = entry.get("gioi_han")
    if isinstance(raw_limit, str) and raw_limit.strip() and not limits:
        raise LookSpecError(f"gioi_han of {where} states no limit I can read: {raw_limit!r}")
    if optional:
        limits["required"] = False
    params[slot] = replace(base, **limits)  # type: ignore[arg-type]
    return unverified


def _list_of(value: Any, what: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise LookSpecError(f"{what} must be a list, got {value!r}")
    return value


_NAME_LEAD = re.compile(r"^\s*(?:kiểu|kieu)\s*\d+\s*[—–:-]\s*", re.IGNORECASE)
NAME_MAX = 40


def _look_name(raw: Any) -> str:
    """The name of a look as the prompt says it: the handbook's `ten`, one line, without the
    "Kiểu N — " lead (the id is said next to it), at most `NAME_MAX` characters."""
    if not isinstance(raw, str):
        return ""
    text = " ".join(_NAME_LEAD.sub("", raw).split())
    return text if len(text) <= NAME_MAX else text[: NAME_MAX - 1].rstrip() + "…"


def _merge_row(
    base: LookSpec | None, look_id: str, entry: Mapping[str, Any], warnings: list[str] | None = None
) -> LookSpec:
    params = list(base.params) if base else []
    notes: list[str] = warnings if warnings is not None else []
    said = entry.get("san_sang")
    if said is not None and not isinstance(said, bool):
        raise LookSpecError(f"san_sang of {look_id!r} must be true or false, got {said!r}")
    # the conditions of the row: a registered renderer, AND the handbook row saying `san_sang: true`
    # (a row that says nothing is NOT ready, the safe default, decision 9b), AND every kieu of
    # it readable. A look the handbook does not list is not judged here and keeps the row of the
    # code's own table (`effect_ready.apply_readiness` judges it once a handbook is in use)
    why: list[str] = []
    if look_id not in REGISTERED_LOOKS:
        why.append(WHY_NO_RENDERER)
    if said is not True:
        why.append(WHY_HANDBOOK)
    for item in _list_of(entry.get("tham_so"), f"tham_so of {look_id!r}"):
        if not isinstance(item, Mapping):
            raise LookSpecError(f"tham_so of {look_id!r} must hold objects, got {item!r}")
        if _merge_param(look_id, params, item, notes) and WHY_KIEU not in why:
            why.append(WHY_KIEU)  # a kieu nobody could read: the row is not verified
    changes: dict[str, Any] = {
        "params": tuple(params),
        "ready": not why,
        "not_ready": tuple(why),
    }
    cap = entry.get("tran_moi_video")
    if cap is not None:
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise LookSpecError(f"tran_moi_video of {look_id!r} must be a whole number")
        changes["max_per_video"] = cap
    width = entry.get("be_rong_toi_da")
    if width is not None:
        if isinstance(width, bool) or not isinstance(width, int | float) or not 0 < width <= 1:
            raise LookSpecError(f"be_rong_toi_da of {look_id!r} must be a share of the frame")
        changes["max_width_share"] = float(width)
    name = _look_name(entry.get("ten"))
    if name:
        changes["name"] = name
    for key, attr in (("muc_dich", "purpose"), ("ban_rut_gon", "short")):
        value = entry.get(key)
        if value is not None and not isinstance(value, str):
            raise LookSpecError(f"{key} of {look_id!r} must be text, got {value!r}")
        if isinstance(value, str) and value.strip():
            changes[attr] = " ".join(value.split())
    if base is None:
        return LookSpec(
            look_id=look_id, style_no=STYLE_NO.get(look_id, 0), target="overlay", **changes
        )
    return replace(base, **changes)


def _load(data: Any, source: str) -> LookRegistry:
    if isinstance(data, dict):
        data = data.get("hieu_ung", data.get("kieu"))
    if not isinstance(data, list):
        raise LookSpecError("the handbook must be a list of looks (or {'hieu_ung': [...]})")
    specs = dict(default_registry().specs)
    overlays: dict[str, int] = {}
    extra_pairs: dict[str, list[str]] = {}
    warnings: list[str] = []
    listed: set[str] = set()
    for entry in data:
        if not isinstance(entry, Mapping):
            raise LookSpecError(f"a look of the handbook must be an object, got {entry!r}")
        look_id = normalize_look_id(entry.get("id"))
        if look_id is None:
            raise LookSpecError(f"a look of the handbook has no usable id: {entry.get('id')!r}")
        if look_id in OVERLAY_ALIASES:  # smoke, 3D logo: not a look of a scene, one per video
            overlays[OVERLAY_ALIASES[look_id]] = 1
            continue
        specs[look_id] = _merge_row(specs.get(look_id), look_id, entry, warnings)
        listed.add(look_id)
        pairs: list[str] = []
        for raw in _list_of(entry.get("cap_cam"), f"cap_cam of {look_id!r}"):
            other = normalize_look_id(raw)
            if other is None:
                raise LookSpecError(f"cap_cam of {look_id!r} has no usable id: {raw!r}")
            pairs.append(other)
        if pairs:
            extra_pairs[look_id] = pairs
    forbidden = _forbidden_by_id(extra_pairs)
    return LookRegistry(
        {
            look_id: replace(spec, forbidden_next=forbidden.get(look_id, spec.forbidden_next))
            for look_id, spec in specs.items()
        },
        source=source,
        overlays=overlays,
        warnings=tuple(warnings),
        listed=frozenset(listed),
    )


def load_registry(path: Path) -> LookRegistry:
    """The default table with the handbook file `path` laid over it. Raises `LookSpecError` (and
    only it) for a file that cannot be read or does not say what it should."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LookSpecError(f"cannot read the handbook {path}: {error}") from error
    except ValueError as error:
        raise LookSpecError(f"the handbook {path} is not JSON: {error}") from error
    try:
        return _load(data, str(path))
    except LookSpecError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise LookSpecError(f"the handbook {path} cannot be read: {error!r}") from error


def registry_for(path: Path | None) -> LookRegistry:
    """The registry of an install: the handbook file if one is set and exists, else the default."""
    if path is not None and Path(path).is_file():
        return load_registry(Path(path))
    return default_registry()


__all__ = [
    "BEHIND",
    "NEED_PEOPLE_TRACK",
    "REGISTERED_LOOKS",
    "WHY_HANDBOOK",
    "WHY_KIEU",
    "WHY_NO_RENDERER",
    "LOOK_BY_STYLE_NO",
    "STICKER",
    "STYLE_NO",
    "VIDEO_IN_TEXT",
    "LookRegistry",
    "LookSpec",
    "LookSpecError",
    "ParamSpec",
    "default_registry",
    "load_registry",
    "normalize_look_id",
    "parse_limits",
    "read_kieu",
    "registry_for",
]
