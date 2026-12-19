"""No fixed effect words anywhere in the source, food or general (decision 81, 88, 90, 94).

The planner writes the words of every effect from the scene; the code keeps only HOW (the drawing,
the motion, the checks). This test reads the source and fails when a cry, a sample title or a
sample label of the effects is back, and when a table of looks or scene conditions in words is."""

import ast
import re
from pathlib import Path

SRC = Path(__file__).parents[3] / "apps" / "api" / "src" / "vian_studio"

# the words the earlier rounds hard-coded (the user's cries, the design general set, sample titles)
EFFECT_WORDS = (
    "xèo",
    "giòn rụm",
    "thơm lừng",
    "nóng hổi",
    "đậm đà",
    "vị nhà",
    "Hàng mới",
    "tinh tế",
    "mịn mượt",
    "nhẹ tênh",
    "chuẩn gu",
    "xịn sò",
    "êm ái",
    "đã mắt",
    "sắc nét",
    "đậm vị",
    "ngon tròn vị",
)

# Code that was LIVE before the chu-moi round (6152ac4) and reads these words, kept as it is
# (decision 89; the design notes lists file:line). Neither is a word drawn on a video:
# the first is the description of the sticker named "fire", the second of the colour look "warm".
LIVE_BEFORE_CHU_MOI = (
    ("planning/prompts.py", "đậm đà hơn một chút"),  # 6152ac4 prompts.py:240
)

# scene conditions kept as words: sizes of a free corner, vessel types of the user's clips
SCENE_CONDITION_WORDS = (
    "330×390",
    "330x390",
    "chảo tròn nhìn xiên",
    "nồi đất",
    "góc trên trái trống",
)


def source_files() -> list[Path]:
    return [p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts]


def test_no_fixed_effect_word_is_left_in_the_source() -> None:
    found: list[str] = []
    for path in source_files():
        relative = path.relative_to(SRC).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for word in EFFECT_WORDS:
                if word in line and not any(
                    relative == f and text in line for f, text in LIVE_BEFORE_CHU_MOI
                ):
                    found.append(f"{relative}:{number}: {word}")
    assert found == []


def test_the_allowlist_still_points_at_real_lines() -> None:
    for relative, text in LIVE_BEFORE_CHU_MOI:
        assert text in (SRC / relative).read_text(encoding="utf-8"), (relative, text)


def test_no_scene_condition_written_as_words_is_left() -> None:
    found = [
        f"{p.relative_to(SRC).as_posix()}: {word}"
        for p in source_files()
        for word in SCENE_CONDITION_WORDS
        if word in p.read_text(encoding="utf-8")
    ]
    assert found == []


def _string_collections(tree: ast.AST) -> list[tuple[int, list[str]]]:
    out: list[tuple[int, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            words = [
                e.value
                for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(words) >= 3 and len(words) == len(node.elts):
                out.append((node.lineno, words))
    return out


def test_no_module_holds_a_list_of_short_cries_or_titles() -> None:
    """A collection of 3 or more short Vietnamese phrases of 1-3 words (the shape of a cry set)
    must be a name list the code is not allowed to treat as effect text: the only ones are the
    allowlisted catalogue words, none in the effect modules."""
    modules = ("planning/effect_", "planning/look_spec", "planning/knowledge_gate", "industry")
    cry = re.compile(r"^[a-zà-ỹ]+( [a-zà-ỹ]+){0,2}$")
    found: list[str] = []
    for path in source_files():
        relative = path.relative_to(SRC).as_posix()
        if not relative.startswith(modules):
            continue
        for line, words in _string_collections(ast.parse(path.read_text(encoding="utf-8"))):
            vietnamese = [w for w in words if cry.match(w) and re.search(r"[à-ỹ]", w)]
            if len(vietnamese) >= 3:
                found.append(f"{relative}:{line}: {vietnamese}")
    assert found == []
