"""The effect block after the cut (B5 round 7, decision A, B):

- a READY look costs one line: id, name and ONE line of use / avoid rules (at most 160 characters)
  taken from the effect book as data; parameters and `sub` are not in the prompt;
- the sentences of the old prompt that said the same thing twice are cut, nothing else;
- 10 looks that are ready at once, each with a rule line of exactly 160 characters (the worst case),
  stay inside the hard ceiling `TEST_BUDGET_CHARS_FX` (40,116); at most 6 looks go in, a line is
  never shortened: when the block would pass `EFFECT_BLOCK_MAX_CHARS` looks are dropped (the ones
  feasible on the fewest scenes first) and the board says which;
- every look in `LIVE_LOOKS` must have its rule line in the effects book."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.planning.test_prompt_budget import fixed_request, whole_prompt_length

from vian_studio.planning import effect_ready
from vian_studio.planning import prompts as prompts_module
from vian_studio.planning.effect_prompt import (
    EFFECT_BLOCK_MAX_CHARS,
    MAX_LOOKS_IN_PROMPT,
    STYLE_DROPPED,
    TEST_BUDGET_CHARS,
    TEST_BUDGET_CHARS_FX,
    effect_prompt_input,
    feasible_counts,
    plan_effect_block,
)
from vian_studio.planning.effect_ready import (
    RULE_LINE_MAX,
    RulesBook,
    apply_readiness,
    compose_rule,
    load_rules,
    parse_rules,
)
from vian_studio.planning.look_spec import REGISTERED_LOOKS, load_registry

FIXTURES = Path(__file__).parents[2] / "fixtures" / "planning"
REAL_HANDBOOK = FIXTURES / "hieu_ung_so_tay_that.json"
REAL_BOOK = FIXTURES / "so-hieu-ung.md"
ROOT = Path(__file__).parents[3]


def table(rows: dict[str, tuple[str, str]]) -> str:
    head = ["| Mã | Tên | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |"]
    head.append("|---|---|---|---|---|---|---|")
    body = [f"| {k} | n | n | {use} | {avoid} | 1 | f |" for k, (use, avoid) in rows.items()]
    return "\n".join([*head, *body, ""])


def worst_case_book(ids: list[str], rule: tuple[str, str] | None = None) -> RulesBook:
    """Every look with a rule line of exactly 160 characters (or of the given use / avoid)."""
    # "dùng: " (6) + 72 + "; tránh: " (9) + 73 = 160
    use, avoid = rule or ("a" * 72, "b" * 73)
    book = parse_rules(table({look: (use, avoid) for look in ids}))
    if rule is None:
        assert {len(book.line(look)) for look in ids} == {160}
    return book


def ready_registry(book: RulesBook, ids: list[str]):  # type: ignore[no-untyped-def]
    registry = load_registry(REAL_HANDBOOK)
    return apply_readiness(registry, live=frozenset(ids), rules=book)


# ----------------------------------------------------------------------------- the rule line


def test_the_rule_line_is_use_and_avoid_in_one_line_of_at_most_160() -> None:
    line = compose_rule("cảnh tĩnh, nền sáng", "máy lia mạnh")
    assert line == "dùng: cảnh tĩnh, nền sáng; tránh: máy lia mạnh"
    assert RULE_LINE_MAX == 160


def test_a_long_rule_is_cut_at_a_word_and_keeps_both_halves() -> None:
    use, avoid = "từ " * 80, "khác " * 80
    line = compose_rule(use.strip(), avoid.strip())
    assert len(line) <= 160
    assert line.startswith("dùng: ") and "; tránh: " in line and line.endswith("…")
    assert line.index("; tránh: ") > 20  # the use half did not eat the avoid half (or the reverse)
    assert len(line) - line.index("; tránh: ") > 20


def test_the_book_gives_the_line_as_data() -> None:
    book = parse_rules(table({"m1": ("có chỗ trống", "máy lia"), "m2": ("Thiếu ở nguồn", "x")}))
    assert book.line("m1") == "dùng: có chỗ trống; tránh: máy lia"
    assert book.line("m2") == "" and not book.has("m2")
    assert load_rules(None).line("m1") == ""


# --------------------------------------------------------------------------------- the block


def test_a_ready_look_is_one_line_with_its_name_and_rule_and_no_parameters() -> None:
    book = parse_rules(table({"m1": ("chỗ trống rộng", "máy lia")}))
    registry = ready_registry(book, ["m1"])
    assert registry.specs["m1"].name == "Tiêu đề trộn 2 font"  # "Kiểu 1 — " is dropped
    assert registry.specs["m1"].rule_line == "dùng: chỗ trống rộng; tránh: máy lia"
    inp = effect_prompt_input(registry, knowledge_open=True, seg_enabled=True)
    block = plan_effect_block(inp).blocks[0]
    lines = [x for x in block.splitlines() if x.startswith("- ")]
    assert lines == ["- m1 Tiêu đề trộn 2 font: dùng: chỗ trống rộng; tránh: máy lia"]
    assert "[" not in "\n".join(lines) and "ký tự" not in "\n".join(lines)


def test_the_words_of_the_line_come_from_the_book_not_from_the_code() -> None:
    marker = "điều-kiện-lạ-xyz"
    book = parse_rules(table({"m2": (marker, "tránh-lạ-abc")}))
    inp = effect_prompt_input(ready_registry(book, ["m2"]), knowledge_open=True, seg_enabled=True)
    text = "\n".join(plan_effect_block(inp).blocks)
    assert marker in text and "tránh-lạ-abc" in text


def input_with(  # type: ignore[no-untyped-def]
    count: int, rule: tuple[str, str] | None = None, counts: dict[str, int] | None = None
):
    ids = sorted(REGISTERED_LOOKS)[:count] if count < 10 else sorted(REGISTERED_LOOKS)
    book = worst_case_book(ids, rule)
    registry = ready_registry(book, ids)
    inp = effect_prompt_input(
        registry,
        knowledge_open=True,
        seg_enabled=True,
        scene_feasible={"m8"},
        look_scenes=counts,
    )
    assert set(inp.allowed) == set(ids)
    return inp, book


def request_with(count: int, rule: tuple[str, str] | None = None):  # type: ignore[no-untyped-def]
    inp, _ = input_with(count, rule)
    return replace(fixed_request(), effect_prompt=inp), plan_effect_block(inp)


def block_lines(plan) -> list[str]:  # type: ignore[no-untyped-def]
    return [x for x in plan.blocks[0].splitlines() if x.startswith("- ")]


WORST_CASE_CHARS = 40_016  # at least 100 under the ceiling (39,150 + the ruler's 866)


# The matrix "every format x normal/compact x 0 / 1 / 6 looks stays under the common ceiling
# (38,130)" lives in tests/unit/planning/test_prompt_budget.py
# (test_the_budget_is_a_ceiling_for_every_format_answer_and_style_count): one test, one measure
# (the client's own final prompt, the concept naming the same format as the request).


def test_ten_feasible_looks_with_160_character_rules_put_at_most_six_in_the_prompt() -> None:
    request, plan = request_with(10)
    assert plan.tier == "compact"
    assert plan.chars <= EFFECT_BLOCK_MAX_CHARS + 2
    assert TEST_BUDGET_CHARS_FX == 40_116  # 39,250 + 866: the ruler moved, the words did not
    length = whole_prompt_length(request)
    assert length <= WORST_CASE_CHARS, length
    assert TEST_BUDGET_CHARS_FX - length >= 100
    assert 1 <= len(block_lines(plan)) <= MAX_LOOKS_IN_PROMPT == 6


def test_every_line_that_goes_in_is_the_book_line_word_for_word() -> None:
    """No line is ever shortened or cut in a condition: a look goes in whole or not at all."""
    inp, book = input_with(10)
    plan = plan_effect_block(inp)
    lines = block_lines(plan)
    for line in lines:
        look = line.split()[1]
        assert f": {book.line(look)}" in line, line
        assert "…" not in line
    # the same with rules that fit six looks: exactly six go in, whole
    short = ("điều kiện ngắn", "tránh ngắn")
    inp6, book6 = input_with(10, short)
    plan6 = plan_effect_block(inp6)
    lines6 = block_lines(plan6)
    assert len(lines6) == 6
    assert all(f": {book6.line(line.split()[1])}" in line for line in lines6)
    assert whole_prompt_length(replace(fixed_request(), effect_prompt=inp6)) <= WORST_CASE_CHARS


def test_a_look_that_does_not_fit_is_dropped_and_the_board_says_which() -> None:
    inp, _ = input_with(10)
    plan = plan_effect_block(inp)
    kept = [line.split()[1] for line in block_lines(plan)]
    dropped = [look for look in inp.allowed if look not in kept]
    assert dropped, "10 looks cannot all go in"
    (warning,) = [w for w in plan.warnings if w.startswith(STYLE_DROPPED + ":")]
    assert set(warning.split(":", 1)[1].split(",")) == set(dropped)
    assert STYLE_DROPPED == "effect_style_dropped_budget"
    # nothing is dropped, so nothing is said, when everything fits
    assert not [w for w in plan_effect_block(input_with(3)[0]).warnings if STYLE_DROPPED in w]


def test_the_looks_feasible_on_the_most_scenes_are_kept_ties_by_the_fixed_order() -> None:
    counts = {look: 5 for look in REGISTERED_LOOKS} | {"sticker": 40, "behind": 30}
    inp, _ = input_with(10, counts=counts)
    kept = [line.split()[1] for line in block_lines(plan_effect_block(inp))]
    # most scenes first; equal counts in the fixed order of the styles (m1, m2, video_in_text, ...)
    assert kept[:2] == ["sticker", "behind"]
    assert kept[2:] == ["m1", "m2", "video_in_text"][: len(kept) - 2]
    dropped = plan_effect_block(inp).warnings[0].split(":", 1)[1].split(",")
    assert dropped == [look for look in ("m6", "m7", "m8", "m9", "m12") if look not in kept]


def test_the_same_input_gives_the_same_prompt_whatever_the_order_it_came_in() -> None:
    inp, _ = input_with(10)
    first, second = plan_effect_block(inp), plan_effect_block(inp)
    assert first == second
    shuffled = replace(inp, allowed=tuple(reversed(inp.allowed)))
    assert plan_effect_block(shuffled) == first


def test_equal_looks_take_turns_by_a_stable_hash_of_the_video_id() -> None:
    """Same number of feasible scenes: the order is that of sha256(key|look), so one video always
    gets the same looks and another video gives other looks a turn (never Python's hash(), which
    changes with PYTHONHASHSEED)."""
    inp, _ = input_with(10, ("điều kiện ngắn", "tránh ngắn"))  # short rules: six go in

    def kept_for(key: str) -> list[str]:
        plan = plan_effect_block(replace(inp, rotation_key=key))
        return [line.split()[1] for line in block_lines(plan)]

    def by_hash(key: str) -> list[str]:
        digest = lambda look: hashlib.sha256(f"{key}|{look}".encode()).hexdigest()  # noqa: E731
        return sorted(REGISTERED_LOOKS, key=digest)[:6]

    first, again, other = kept_for("video-a"), kept_for("video-a"), kept_for("video-b")
    assert first == again == by_hash("video-a")  # repeatable, and exactly the sha256 order
    assert other == by_hash("video-b")
    assert first != other  # two fixed ids, two different turns
    # the number of feasible scenes still comes first, the hash only breaks the ties
    boosted = replace(inp, rotation_key="video-a", look_scenes={"m12": 9})
    assert [line.split()[1] for line in block_lines(plan_effect_block(boosted))][0] == "m12"


def test_the_feasible_scene_count_of_each_look_comes_from_the_scene_facts() -> None:
    registry = ready_registry(worst_case_book(sorted(REGISTERED_LOOKS)), sorted(REGISTERED_LOOKS))
    facts = [
        {"kha_thi": ["m8", "m1"]},
        {"hanh_dong": ["x"]},
        None,
        {"kha_thi": ["m8"]},
    ]
    counts = feasible_counts(registry, facts)
    assert counts["m8"] == 2 and counts["m1"] == 1  # only the scenes that list the look
    assert counts["sticker"] == 0  # a look no scene lists is feasible on none


def test_a_few_looks_keep_their_whole_160_character_rule() -> None:
    _, plan = request_with(3)
    for line in [x for x in plan.blocks[0].splitlines() if x.startswith("- ")]:
        assert line.count("a") >= 72 and line.count("b") >= 73  # nothing was cut


def test_the_cut_leaves_room_under_38130_for_the_prompt_with_no_ready_look() -> None:
    """What the cut bought (the old prompt was 38,121, 9 under): the prompt with no look ready."""
    assert whole_prompt_length(fixed_request()) <= TEST_BUDGET_CHARS - 300


# ------------------------------------------------------------------- the sentences that were cut

CUT = [
    "chuyển cảnh mạnh tối đa hai lần mỗi video, xem Tiết chế",  # said again in "Tiết chế"
    "(đều là chuyển cảnh mạnh)",  # the strong kinds are defined in "Tiết chế"
    "(chuyển cảnh mạnh).",
    "punch chỉ cho hook;",  # the punch line of ANIMATION_TEXT says it
    "các chỗ cắt còn lại dùng cut hoặc một kiểu nhẹ được phép",
    "không phải để phô cho đủ bộ",  # said again by "không phải buổi trình diễn mọi hiệu ứng"
    "swing cho món đẹp và chậm",  # the swing line of MOTION_TEXT says it
    "glass_tag cho món đã xác minh",  # the glass_tag line says "không dùng nếu món chưa xác minh"
]


@pytest.mark.parametrize("sentence", CUT)
def test_a_repeated_sentence_is_gone(sentence: str) -> None:
    assert sentence not in prompts_module.EFFECT_RULES


def test_what_each_cut_repeated_is_still_said_once() -> None:
    rules = prompts_module.EFFECT_RULES
    assert rules.count("tối đa 2 chuyển cảnh mạnh") == 1  # the cap itself
    # NOT cut, on purpose: the label / panel rules (the panel's own scene is the evidence, pip and
    # polaroid are named among the multi-panel layouts) are contracts of their own (see STATUS)
    assert "scene_text của chính cảnh trong ô đó" in rules
    assert "(split2/split3/grid4/side2/pip/polaroid) đang chiếu" in rules
    for layout in ("grid4", "side2", "pip", "polaroid"):
        assert "không dùng label" in prompts_module.LAYOUT_TEXT[layout]
    assert "hợp tên món, câu chốt" in prompts_module.ANIMATION_TEXT["marker"]
    assert "chỉ cho hook_primary" in prompts_module.ANIMATION_TEXT["punch"]
    assert "dish_name" in rules  # the one rule about names stays (the last paragraph)


# ----------------------------------------------------------------------- LIVE needs its rules


def books_to_check() -> list[Path]:
    return [REAL_BOOK]


@pytest.mark.parametrize("book_path", books_to_check(), ids=lambda p: p.parent.name)
def test_every_live_look_has_its_rule_line_in_the_effect_book(book_path: Path) -> None:
    """LIVE_LOOKS changes only in the commit that deploys (empty now); a look put there without a
    use / avoid row in the effects book turns this red."""
    book = load_rules(book_path)
    missing = sorted(look for look in effect_ready.LIVE_LOOKS if not book.line(look))
    assert missing == [], f"no use / avoid row in {book_path.name} for {missing}"


# ----------------------------------------------- what the lines no longer say, the schema says


def test_the_answer_schema_tells_what_each_field_of_a_scene_effect_is_for() -> None:
    """The parameters are not in the prompt any more: the schema (not counted in the prompt) is
    where the planner reads what text, sub, words, names, image_ref and basis are."""
    from vian_studio.planning.schemas import TimelineDraft, json_schema_for

    schema = json_schema_for(TimelineDraft, with_effects=True)

    def find(node: object) -> dict[str, object] | None:
        if isinstance(node, dict):
            if "basis" in node.get("properties", {}) and "look_id" in node.get("properties", {}):
                return node["properties"]  # type: ignore[no-any-return]
            for value in node.values():
                if (found := find(value)) is not None:
                    return found
        elif isinstance(node, list):
            for value in node:
                if (found := find(value)) is not None:
                    return found
        return None

    props = find(schema)
    assert props is not None
    for name in ("text", "sub", "words", "names", "image_ref", "basis"):
        assert props[name].get("description"), name  # type: ignore[union-attr]
