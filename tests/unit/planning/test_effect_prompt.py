"""The effect step in the timeline prompt (B5): off by default, byte for byte; on, the compact block
is ALWAYS in (38,130 is the budget of a test, not a limit of the AI); only the wide guard
`runtime_prompt_max_chars` can shrink it (`effect_block_shrunk`) or drop it
(`effect_block_dropped`), never silently (decision 124)."""

import re
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.planning.test_prompt_budget import (
    TIMELINE_PROMPT_BUDGET,
    fixed_request,
    whole_prompt_length,
)
from tests.unit.test_industry import food_words_in

from vian_studio.config import Settings, get_settings
from vian_studio.planning.effect_prompt import (
    BLOCK_DROPPED,
    BLOCK_SHRUNK,
    RUNTIME_PROMPT_MAX_CHARS,
    STYLE_DROPPED,
    TEST_BUDGET_CHARS,
    TEST_BUDGET_CHARS_FX,
    EffectPromptInput,
    allowed_looks,
    effect_prompt_input,
    keyframe_copies,
    keyframe_overhead,
    plan_effect_block,
)
from vian_studio.planning.look_spec import default_registry
from vian_studio.planning.prompts import (
    EFFECT_RULES,
    ShortlistScene,
    render_timeline,
    render_timeline_prompt,
)

REG = default_registry()


# the prompt with no effect step, on `fixed_request()`: 38,121 until B5 round 7 (cuts of
# EFFECT_RULES
# sentences said twice, 37,814); 36,405 after the merge with 59927f9 / zoom / dissolve and the
# approved budget cuts (13 wording cuts, 6 recent timelines instead of 8); 37,196 after
# the budget measure was corrected (review zoom3 point 1): the concept names its format
# (+3) and the listing carries the real 53-character copy folder of the client (+864)
OFF_PROMPT_CHARS = 37_196


def codes(warnings: tuple[str, ...]) -> tuple[str, ...]:
    """The codes of the board without the looks the budget left out (10 looks do not all go in)."""
    return tuple(w for w in warnings if not w.startswith(STYLE_DROPPED))


def input_for(**kwargs: object) -> EffectPromptInput:
    # m8 needs a scene that allows it (kha_thi): the shortlist of these tests has one
    base: dict[str, object] = {
        "knowledge_open": True,
        "seg_enabled": True,
        "scene_feasible": {"m8"},
        "look_scenes": {"m8": 60},  # m8 is the look feasible on the most scenes: it is kept
    }
    return effect_prompt_input(REG, **{**base, **kwargs})  # type: ignore[arg-type]


def small_request(effect: EffectPromptInput | None):  # type: ignore[no-untyped-def]
    request = fixed_request()
    return replace(request, shortlist=request.shortlist[:20], images=(), effect_prompt=effect)


def real_length(request, prompt: str) -> int:  # type: ignore[no-untyped-def]
    """What the CLI client really sends: the prompt, the header and the listing of the copies in a
    folder made the way `complete_json` makes it (`vian-claude-` + 8 characters)."""
    from vian_studio.ai.claude_cli import IMAGE_LISTING_HEADER, image_listing

    if not request.images:
        return len(prompt)
    root = Path(tempfile.gettempdir()).resolve() / "vian-claude-a1b2c3d4"
    copies = [root / f"keyframe_{n:02d}.jpg" for n in range(1, len(request.images) + 1)]
    scenes = tuple(scene_id for scene_id, _ in request.images)
    return len(prompt) + len(IMAGE_LISTING_HEADER) + len(image_listing(copies, scenes))


LONG_ROOT = str(Path(tempfile.gettempdir()).resolve() / ("deep-folder-name-" * 6))


def test_the_test_budgets_and_the_guard() -> None:
    # the ruler moved by 866 with the new way of measuring, the words did not widen
    assert TEST_BUDGET_CHARS == TIMELINE_PROMPT_BUDGET == 38_996
    assert 38_996 < TEST_BUDGET_CHARS_FX <= 40_496  # on: the ceiling the maintainers set + 866
    assert RUNTIME_PROMPT_MAX_CHARS == 120_000 == Settings(_env_file=None).runtime_prompt_max_chars  # type: ignore[call-arg]


# ------------------------------------------------------------------------------ off


def test_without_a_handbook_the_prompt_is_the_one_it_always_was() -> None:
    request = fixed_request()
    assert request.effect_prompt is None
    text, on, warnings = render_timeline(request)
    assert not on and warnings == ()
    assert text == render_timeline_prompt(replace(request))
    assert "scene_effects" not in text and "dk_hieu_ung" not in text
    assert EFFECT_RULES in text  # the old sentences are all there
    assert whole_prompt_length(request) == OFF_PROMPT_CHARS


def test_off_the_scene_facts_add_nothing() -> None:
    request = fixed_request()
    scenes = (
        replace(request.shortlist[0], effect_facts={"hanh_dong": ["move"]}),
        *request.shortlist[1:],
    )
    with_facts = replace(request, shortlist=scenes)
    assert render_timeline_prompt(with_facts) == render_timeline_prompt(request)
    assert whole_prompt_length(with_facts) == OFF_PROMPT_CHARS


def test_the_effect_facts_of_a_scene_are_left_out_while_empty() -> None:
    scene = fixed_request().shortlist[0]
    assert "dk_hieu_ung" not in scene.to_prompt()
    with_facts = replace(scene, effect_facts={"hanh_dong": ["khuấy"]})
    assert "dk_hieu_ung" not in with_facts.to_prompt()  # the step is off: nothing is added
    assert with_facts.to_prompt(facts=True)["dk_hieu_ung"] == {"hanh_dong": ["khuấy"]}
    assert isinstance(with_facts, ShortlistScene)


# ------------------------------------------------------------------------------ on


@pytest.mark.parametrize("industry", ["food", "general"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"knowledge_open": True, "seg_enabled": True},
        {"knowledge_open": True, "seg_enabled": False},
        {"knowledge_open": False, "seg_enabled": True},
    ],
)
def test_with_the_step_on_the_prompt_fits_its_own_test_budget(
    monkeypatch: pytest.MonkeyPatch, industry: str, kwargs: dict[str, bool]
) -> None:
    """decision 126: nothing old is cut; the compact block (without the caps and the numbers the
    code holds) fits the test budget of the step, on the 60-scene, 24-image request."""
    monkeypatch.setenv("VIAN_INDUSTRY", industry)
    get_settings.cache_clear()
    try:
        request = replace(fixed_request(), effect_prompt=input_for(**kwargs))
        text, on, warnings = render_timeline(request)
        assert on and codes(warnings) == () and "scene_effects" in text
        assert whole_prompt_length(request) <= TEST_BUDGET_CHARS_FX
        assert whole_prompt_length(request, compact=True) <= TEST_BUDGET_CHARS_FX
        # the common ceiling holds for general too (a longer wording: 37,913 at the worst cell)
        assert whole_prompt_length(replace(request, effect_prompt=None)) <= TEST_BUDGET_CHARS
    finally:
        get_settings.cache_clear()


def test_the_worst_case_keeps_a_margin_under_the_fx_ceiling() -> None:
    """The worst case (10 looks ready, each with a 160-character rule): the block holds itself to
    EFFECT_BLOCK_MAX_CHARS by shortening the rule lines, so the ceiling is never reached."""
    from tests.unit.planning.test_effect_block_compact import request_with

    measured = whole_prompt_length(request_with(10)[0])
    assert measured <= TEST_BUDGET_CHARS_FX - 100  # a margin of at least 100 under the ceiling


MOOD_LINES = (
    "- Êm, chậm, gợi thèm:",
    "- Nhanh, vui, dồn dập:",
    "- Khoe món hoàn chỉnh:",
    "- Chuyển phân đoạn:",
    "- So sánh hai thứ",
    "Chọn theo tâm trạng và nội dung,",
)


def test_with_the_step_on_every_old_sentence_is_still_there() -> None:
    """decision 89, 126: the old feature keeps its words; the block is only added."""
    on = render_timeline_prompt(replace(fixed_request(), effect_prompt=input_for()))
    for start in MOOD_LINES:
        assert any(line.startswith(start) for line in EFFECT_RULES.split("\n"))
        assert start in on
    assert EFFECT_RULES in on


def test_on_a_big_request_the_compact_block_is_still_there() -> None:
    """60 scenes, 24 pictures, a LONG temp folder: the old rule would drop the block here."""
    request = replace(fixed_request(), effect_prompt=input_for())
    base = fixed_request()
    assert len(base.shortlist) == 60 and len(base.images) == 24
    import unittest.mock as mock

    with mock.patch.object(tempfile, "gettempdir", lambda: LONG_ROOT):
        text, on, warnings = render_timeline(request)
        assert on and codes(warnings) == () and "scene_effects" in text
        assert real_length(request, text) > TIMELINE_PROMPT_BUDGET  # over the test budget: still in
        # every look is either in, whole, or named in the budget warning: none is lost silently
        listed = set(re.findall(rf"^- ({'|'.join(REG.ids)})[ :]", text, re.MULTILINE))
        left_out = {
            i
            for w in warnings
            if w.startswith(STYLE_DROPPED)
            for i in w[len(STYLE_DROPPED) + 1 :].split(",")
        }
        assert listed | left_out == set(REG.ids) and not listed & left_out


def test_on_a_small_request_the_block_is_after_the_rules() -> None:
    off = render_timeline_prompt(small_request(None))
    on = render_timeline_prompt(small_request(input_for()))
    assert "scene_effects" in on and "scene_effects" not in off
    assert on.index("scene_effects") > on.index("Giới hạn cứng của kiểu này")
    assert re.search(r"^- m8[ :].*\(cần basis\)$", on, re.MULTILINE)
    assert "(rộng ≤" not in on  # the width is the renderer's measure, not read by the planner


def test_the_facts_come_with_the_block() -> None:
    base = fixed_request()
    scenes = tuple(replace(s, effect_facts={"hanh_dong": ["move"]}) for s in base.shortlist[:20])
    request = replace(base, shortlist=scenes, images=(), effect_prompt=input_for())
    text, on, _ = render_timeline(request)
    assert on and text.count("dk_hieu_ung") == 20


def test_the_version_says_the_step_is_on() -> None:
    from vian_studio.planning.prompts import TIMELINE_EFFECT_PROMPT_VERSION, TIMELINE_PROMPT_VERSION

    assert (TIMELINE_PROMPT_VERSION, TIMELINE_EFFECT_PROMPT_VERSION) == (
        "timeline-v21",
        "timeline-v22",
    )


# ------------------------------------------------------------------------------ the wide guard


def test_over_the_guard_the_block_shrinks_to_ids_and_says_so() -> None:
    inp = input_for()
    compact = plan_effect_block(inp, base_chars=0, max_chars=10**9)
    ids = plan_effect_block(inp, base_chars=0, max_chars=compact.chars - 1)
    assert compact.tier == "compact" and codes(compact.warnings) == ()
    assert ids.tier == "ids" and ids.chars < compact.chars
    assert codes(ids.warnings) == (BLOCK_SHRUNK,)
    assert BLOCK_SHRUNK == "effect_block_shrunk"


def test_over_the_guard_the_knowledge_lines_go_first() -> None:
    inp = input_for(knowledge_lines=("giọng ngắn gọn", "màu trung tính"))
    compact = plan_effect_block(inp, base_chars=0, max_chars=10**9)
    assert len(compact.blocks) == 2 and "kien_thuc_hieu_ung" in compact.blocks[1]
    ids_with = plan_effect_block(inp, base_chars=0, max_chars=compact.chars - 1)
    assert ids_with.tier == "ids" and codes(ids_with.warnings) == (BLOCK_SHRUNK,)


def test_even_ids_over_the_guard_is_dropped_with_a_code() -> None:
    plan = plan_effect_block(input_for(), base_chars=0, max_chars=50)
    assert plan.blocks == () and plan.warnings == (BLOCK_DROPPED,) and plan.omitted == "too_long"
    assert BLOCK_DROPPED == "effect_block_dropped"


def test_a_small_guard_set_in_the_request_shrinks_the_real_prompt() -> None:
    base = small_request(None)
    free = render_timeline(replace(base, effect_prompt=input_for()))
    assert free.effects_on and codes(free.warnings) == ()
    text = free.text
    tight = input_for(max_prompt_chars=len(text) - 200)  # the compact block does not fit, ids does
    shrunk = render_timeline(replace(base, effect_prompt=tight))
    assert shrunk.effects_on and codes(shrunk.warnings) == (BLOCK_SHRUNK,)
    assert len(shrunk.text) < len(text) and "scene_effects" in shrunk.text
    gone = render_timeline(replace(base, effect_prompt=input_for(max_prompt_chars=5_000)))
    assert not gone.effects_on and gone.warnings == (BLOCK_DROPPED,)
    assert gone.text == render_timeline_prompt(base)  # the old prompt, whole (nothing cut)


def test_no_looks_means_no_step_and_no_code() -> None:
    empty = replace(input_for(), allowed=())
    text, on, warnings = render_timeline(replace(small_request(None), effect_prompt=empty))
    assert not on and warnings == () and "scene_effects" not in text
    assert plan_effect_block(None).omitted == "off"


# ------------------------------------------------------------------------------ the block


def test_only_the_looks_the_review_would_accept_are_offered() -> None:
    assert set(allowed_looks(REG, knowledge_open=False, seg_enabled=True)) == set(REG.safe_ids())
    no_seg = allowed_looks(REG, knowledge_open=True, seg_enabled=False)
    assert "sticker" not in no_seg and "behind" not in no_seg and "m6" in no_seg
    block = plan_effect_block(input_for(knowledge_open=False)).blocks[0]
    assert "- m6" not in block and "- m1" in block


def test_the_block_leaves_out_what_the_code_holds_the_video_to() -> None:
    """decision 126: no caps per video, no pairs, no thresholds in the text the planner reads;
    it keeps the names of the looks, the fields to fill and the principles of the words."""
    block = plan_effect_block(input_for()).blocks[0]
    for left_out in ("Trần", "kề nhau", "m6-m8", "(đến 19 giây)", "tối đa 5", "≤"):
        assert left_out not in block
    for kept in (
        "scene_effects",
        "basis",
        "names",
        "không có chữ mẫu",
        "- m1",
        "- m8",
    ):
        assert kept in block


def test_the_block_has_no_sample_words_and_no_food_words_in_general(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    try:
        prompt = render_timeline_prompt(
            small_request(input_for(knowledge_lines=("giọng thân thiện",)))
        )
        block = prompt[
            prompt.index("scene_effects: cảnh nào") : prompt.index("<<<DATA name=kien_thuc")
        ]
        assert food_words_in(block) == []
    finally:
        get_settings.cache_clear()


# ------------------------------------------------------------------------------ keyframe listing


def test_the_estimate_is_the_real_length_whatever_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    request = fixed_request()
    ids = [scene_id for scene_id, _ in request.images]
    prompt = render_timeline_prompt(request)
    assert keyframe_overhead(ids) == real_length(request, prompt) - len(prompt)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: LONG_ROOT)
    longer = keyframe_overhead(ids)
    assert longer > keyframe_overhead([]) and longer == real_length(request, prompt) - len(prompt)
    assert str(keyframe_copies(1)[0]).startswith(str(Path(LONG_ROOT).resolve()))
