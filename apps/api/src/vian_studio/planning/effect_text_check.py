"""The code's check of the words the planner wrote for an effect (B5; decision 58, 82).

The AI writes the words (from what the scene shows, the approved project knowledge and the
catalogue); the code never writes them and never swaps them for fixed ones. It holds them to the
limits of the look's row (`look_spec`): not empty, characters, words, letters, phrases, and that a
dish or product name is in the APPROVED catalogue or knowledge AND has evidence in the scene. A word
that fails comes back as a `TextProblem` with a stable code; the review (`effect_review`) then drops
the scene to plain text with the warning `<code>:clip_<i>`.

The geometric measures (covered by the picture, size, contrast, room) are the renderer's, not here.
"""

import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from vian_studio.planning.claims import find_dish_mentions, menu_terms
from vian_studio.planning.look_spec import LookSpec, ParamSpec
from vian_studio.planning.schemas import SceneEffect

# stable codes (the part before ":clip_<i>" of a storyboard warning)
TEXT_EMPTY = "effect_text_empty"
TEXT_MISSING_PARAM = "effect_param_missing"
TEXT_CHARS = "effect_text_chars"
TEXT_WORDS = "effect_text_words"
TEXT_LETTERS = "effect_text_letters"
TEXT_ITEMS = "effect_text_items"
TEXT_ITEM_CHARS = "effect_item_chars"
TEXT_ITEM_WORDS = "effect_item_words"
TEXT_TOTAL_CHARS = "effect_text_total_chars"
NAME_NOT_ALLOWED = "effect_name_not_allowed"
NAME_NOT_APPROVED = "effect_name_not_approved"
NAME_NO_EVIDENCE = "dish_name_no_scene_evidence"  # decision 58, the same code as B1
PARAM_UNUSED = "effect_param_unused"
TEXT_CODES: tuple[str, ...] = (
    TEXT_EMPTY, TEXT_MISSING_PARAM, TEXT_CHARS, TEXT_WORDS, TEXT_LETTERS, TEXT_ITEMS,
    TEXT_ITEM_CHARS, TEXT_ITEM_WORDS, TEXT_TOTAL_CHARS, NAME_NOT_ALLOWED, NAME_NOT_APPROVED,
    NAME_NO_EVIDENCE, PARAM_UNUSED,
)  # fmt: skip


def fold(text: str) -> str:
    """A name the way two names are compared: NFC, case-folded, one space."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def word_count(text: str) -> int:
    return len(text.split())


def letter_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


@dataclass(frozen=True)
class TextProblem:
    code: str
    reason: str  # words for a person (Vietnamese); the code is what a test or the web matches


@dataclass(frozen=True)
class NameEvidence:
    """What the scene proves about names (decision 58): a name has evidence when it is among
    the `scene_names` (the scene's own verified or confirmed labels), OR the scene holds a
    main or served box (`has_main_box`) and the whole video is about that one name
    (`video_name`)."""

    scene_names: frozenset[str] = frozenset()
    has_main_box: bool = False
    video_name: str | None = None

    def covers(self, name: str) -> bool:
        key = fold(name)
        if key in {fold(n) for n in self.scene_names}:
            return True
        return bool(self.has_main_box and self.video_name and fold(self.video_name) == key)


@dataclass(frozen=True)
class NameBook:
    """The names a text may carry: the approved catalogue (`menu_terms`: folded term to canonical
    name, `claims.menu_terms`) and the names of the approved project knowledge. Nothing else."""

    menu_terms: Mapping[str, str] = field(default_factory=dict)
    knowledge_names: Collection[str] = ()

    def approved(self) -> frozenset[str]:
        return frozenset(fold(n) for n in (*self.menu_terms.values(), *self.knowledge_names))

    def terms(self) -> dict[str, str]:
        """The catalogue terms and the terms of the approved knowledge names, one map."""
        knowledge = menu_terms([(name, ()) for name in self.knowledge_names if name.strip()])
        return {**knowledge, **self.menu_terms}

    def mentioned_in(self, texts: Iterable[str]) -> set[str]:
        """Names of the catalogue AND of the approved knowledge that appear in `texts`: found by
        the code, whatever the planner declared."""
        terms = self.terms()
        found: set[str] = set()
        for text in texts:
            if terms:
                found |= find_dish_mentions(text, terms)
        return found


def effect_texts(effect: SceneEffect) -> list[str]:
    """Every word the effect would put on screen."""
    return [t for t in (effect.text, effect.sub, *effect.words) if t]


def _problem(code: str, reason: str) -> TextProblem:
    return TextProblem(code, reason)


def _check_text(param: ParamSpec, value: str) -> list[TextProblem]:
    problems: list[TextProblem] = []
    if param.max_chars is not None and len(value) > param.max_chars:
        problems.append(
            _problem(TEXT_CHARS, f"chữ dài {len(value)} ký tự, tối đa {param.max_chars}")
        )
    if param.max_words is not None and word_count(value) > param.max_words:
        problems.append(
            _problem(TEXT_WORDS, f"chữ có {word_count(value)} từ, tối đa {param.max_words}")
        )
    letters = letter_count(value)
    if param.min_letters is not None and letters < param.min_letters:
        problems.append(
            _problem(TEXT_LETTERS, f"chữ có {letters} chữ cái, cần ít nhất {param.min_letters}")
        )
    if param.max_letters is not None and letters > param.max_letters:
        problems.append(
            _problem(TEXT_LETTERS, f"chữ có {letters} chữ cái, tối đa {param.max_letters}")
        )
    return problems


def _check_phrases(param: ParamSpec, phrases: list[str]) -> list[TextProblem]:
    problems: list[TextProblem] = []
    if param.min_items is not None and len(phrases) < param.min_items:
        problems.append(
            _problem(TEXT_ITEMS, f"có {len(phrases)} cụm, cần ít nhất {param.min_items}")
        )
    if param.max_items is not None and len(phrases) > param.max_items:
        problems.append(_problem(TEXT_ITEMS, f"có {len(phrases)} cụm, tối đa {param.max_items}"))
    for phrase in phrases:
        if param.item_max_chars is not None and len(phrase) > param.item_max_chars:
            problems.append(
                _problem(TEXT_ITEM_CHARS, f"cụm '{phrase}' dài quá {param.item_max_chars} ký tự")
            )
        if param.item_max_words is not None and word_count(phrase) > param.item_max_words:
            problems.append(
                _problem(TEXT_ITEM_WORDS, f"cụm '{phrase}' quá {param.item_max_words} từ")
            )
    joined = ", ".join(phrases)
    if param.max_total_chars is not None and len(joined) > param.max_total_chars:
        problems.append(
            _problem(
                TEXT_TOTAL_CHARS, f"các cụm dài {len(joined)} ký tự, tối đa {param.max_total_chars}"
            )
        )
    return problems


def check_effect_text(
    spec: LookSpec,
    effect: SceneEffect,
    *,
    names: NameBook | None = None,
    evidence: NameEvidence | None = None,
) -> list[TextProblem]:
    """Every reason the words of `effect` do not fit the look `spec` ([] = they fit).

    - each parameter of the row: given when required, within its limits;
    - a field the row has no parameter for is not used (`effect_param_unused`): the AI filled a
      field the look does not read, so the plan is not what the AI thought;
    - a dish or product name (declared in `names`, or found in the words by the catalogue) must be
      allowed by the row, be in the approved book, and have evidence in the scene."""
    problems: list[TextProblem] = []
    given: dict[str, object] = {
        "text": effect.text,
        "sub": effect.sub,
        "words": effect.words or None,
        "image_ref": effect.image_ref,
    }
    for param in spec.params:
        value = given.get(param.field)
        if value is None:
            if param.required:
                problems.append(
                    _problem(
                        TEXT_EMPTY if param.field in ("text", "words") else TEXT_MISSING_PARAM,
                        f"thiếu {param.field} (tham số {param.name}) của kiểu {spec.look_id}",
                    )
                )
            continue
        if isinstance(value, list):
            problems += _check_phrases(param, value)
        elif param.kind == "text" and isinstance(value, str):
            problems += _check_text(param, value)
    covered = {p.field for p in spec.params}
    for field_name, value in given.items():
        if value is not None and field_name not in covered:
            problems.append(
                _problem(PARAM_UNUSED, f"kiểu {spec.look_id} không dùng trường {field_name}")
            )
    problems += _name_problems(spec, effect, names or NameBook(), evidence or NameEvidence())
    return problems


def _name_problems(
    spec: LookSpec, effect: SceneEffect, book: NameBook, evidence: NameEvidence
) -> list[TextProblem]:
    found = {fold(n): n for n in effect.names}
    for name in book.mentioned_in(effect_texts(effect)):
        found.setdefault(fold(name), name)
    if not found:
        return []
    word_params = [p for p in spec.params if p.field in ("text", "sub", "words")]
    if word_params and not any(p.names_allowed for p in word_params):
        return [
            _problem(
                NAME_NOT_ALLOWED, f"kiểu {spec.look_id} không nêu tên: {', '.join(found.values())}"
            )
        ]
    approved = book.approved()
    problems: list[TextProblem] = []
    for key, name in found.items():
        if key not in approved:
            problems.append(
                _problem(
                    NAME_NOT_APPROVED,
                    f"tên '{name}' không có trong danh mục hoặc kiến thức đã duyệt",
                )
            )
        elif not evidence.covers(name):
            problems.append(
                _problem(NAME_NO_EVIDENCE, f"tên '{name}' chưa có bằng chứng trong chính cảnh này")
            )
    return problems
