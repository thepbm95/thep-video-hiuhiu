"""A look is READY (offered to the planner, accepted by the review) only when ALL hold (B5 round 6,
decision 19/12, point 3):

1. it is in the registry (the handbook lists it, says `san_sang: true`, a renderer is registered);
2. it is LIVE: its renderer is in the live base (`effect_ready.LIVE_BASE`, `LIVE_LOOKS`);
3. the effect book (the effects book) has a use / avoid rule for it, read as data, yes or no, never
   copied into the prompt;
4. the scene allows it (m8 needs the scene's `people_track`, written by the backfill).

One missing => not in the prompt, and the review turns a planner's choice into plain text."""

import ast
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.helpers.effect_ready import make_ready, rules_text
from tests.unit.planning.test_prompt_budget import fixed_request, whole_prompt_length

from vian_studio.config import Settings
from vian_studio.planning import effect_ready
from vian_studio.planning.effect_guard import (
    SceneInfo,
    handbook_registry,
    review_stored,
    scene_effect_facts,
    scene_effect_info,
)
from vian_studio.planning.effect_prompt import (
    TEST_BUDGET_CHARS,
    allowed_looks,
    effect_prompt_input,
    plan_effect_block,
)
from vian_studio.planning.effect_ready import (
    LIVE_BASE,
    WHY_NO_RULES,
    WHY_NOT_LISTED,
    WHY_NOT_LIVE,
    apply_readiness,
    load_rules,
    parse_rules,
    readiness_report,
    registry_from_settings,
)
from vian_studio.planning.effect_review import (
    SCENE_NOT_READY,
    ReviewContext,
    SceneFacts,
    review_scene_effects,
)
from vian_studio.planning.look_spec import (
    NEED_PEOPLE_TRACK,
    REGISTERED_LOOKS,
    WHY_HANDBOOK,
    WHY_NO_RENDERER,
    default_registry,
    load_registry,
)
from vian_studio.planning.prompts import render_timeline_prompt
from vian_studio.planning.schemas import SceneEffect
from vian_studio.planning.thresholds import DEFAULT_THRESHOLDS

FIXTURES = Path(__file__).parents[2] / "fixtures" / "planning"
REAL_HANDBOOK = FIXTURES / "hieu_ung_so_tay_that.json"
REAL_BOOK = FIXTURES / "so-hieu-ung.md"
SRC = Path(__file__).parents[3] / "apps" / "api" / "src" / "vian_studio"


def write_handbook(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "hieu_ung.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


def settings_for(handbook: Path, rules: Path | None = None) -> Settings:
    return Settings(_env_file=None, effect_handbook=handbook, effect_rules=rules)  # type: ignore[call-arg]


# ------------------------------------------------------------------------ the effect book (rules)


def test_a_look_has_rules_when_a_row_gives_both_a_use_and_an_avoid_cell() -> None:
    book = parse_rules(rules_text({"m1", "m8"}))
    assert book.has("m1") and book.has("m8") and not book.has("m2")


@pytest.mark.parametrize(
    ("use", "avoid"),
    [("", "tránh"), ("dùng", ""), ("Thiếu ở nguồn", "tránh"), ("dùng", "Thiếu ở nguồn")],
)
def test_a_row_with_one_empty_or_missing_cell_gives_no_rule(use: str, avoid: str) -> None:
    text = rules_text({"m1"}, use=use, avoid=avoid)
    assert not parse_rules(text).has("m1")


def test_the_old_numbered_text_looks_are_not_the_new_looks() -> None:
    # the effects book 2.5 numbers the OLD text looks 1-31: "7" is not m7 and "8" is not m8
    text = rules_text({"7", "8", "12"})
    book = parse_rules(text)
    assert not any(book.has(look) for look in REGISTERED_LOOKS)


def test_the_real_book_has_rules_for_none_of_the_new_looks() -> None:
    book = load_rules(REAL_BOOK)
    assert not any(book.has(look) for look in REGISTERED_LOOKS)
    assert book.has("dissolve") and book.has("cut")  # it does read the table


def test_no_book_or_a_broken_one_means_no_rules(tmp_path: Path) -> None:
    assert load_rules(None).ids == frozenset()
    assert load_rules(tmp_path / "missing.md").ids == frozenset()
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00")
    assert load_rules(bad).ids == frozenset()


# ------------------------------------------------------------------ the four conditions, one by one


def ready_ids(registry: object) -> set[str]:
    return {i for i, s in registry.specs.items() if s.ready}  # type: ignore[attr-defined]


def test_each_missing_condition_alone_makes_a_look_not_ready(tmp_path: Path) -> None:
    rows = [
        {"id": "m1", "san_sang": True},
        {"id": "m2", "san_sang": False},
        {"id": "m6", "san_sang": True},
        {"id": "m7", "san_sang": True},
        {"id": "k10", "san_sang": True},
    ]
    reg = load_registry(write_handbook(tmp_path, rows))
    book = parse_rules(rules_text({"m1", "m2", "m7", "k10"}))  # no rules for m6
    live = {"m1", "m2", "m6", "k10"}  # m7 is not live
    done = apply_readiness(reg, live=live, rules=book)
    assert done.specs["m1"].ready and done.specs["m1"].not_ready == ()
    assert WHY_HANDBOOK in done.specs["m2"].not_ready
    assert done.specs["m6"].not_ready == (WHY_NO_RULES,)
    assert done.specs["m7"].not_ready == (WHY_NOT_LIVE,)
    assert WHY_NO_RENDERER in done.specs["k10"].not_ready
    # a registered look the handbook does not list is not ready either
    assert WHY_NOT_LISTED in done.specs["m9"].not_ready and not done.specs["m9"].ready
    report = readiness_report(done)
    assert "m1" not in report and report["m7"] == (WHY_NOT_LIVE,)
    assert ready_ids(done) == {"m1"}


def test_the_prompt_and_the_review_follow_the_same_ready(tmp_path: Path) -> None:
    reg = load_registry(write_handbook(tmp_path, [{"id": "m1", "san_sang": True}]))
    done = apply_readiness(reg, live={"m1"}, rules=parse_rules(rules_text({"m1"})))
    assert allowed_looks(done, knowledge_open=True, seg_enabled=True) == ("m1",)
    assert done.safe_ids() == ("m1",)


# --------------------------------------------------------------------- the production funnel


def test_the_production_funnel_applies_live_and_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    handbook = write_handbook(
        tmp_path, [{"id": "m1", "san_sang": True}, {"id": "m2", "san_sang": True}]
    )
    rules = tmp_path / "book.md"
    rules.write_text(rules_text({"m1", "m2"}), encoding="utf-8")
    assert ready_ids(registry_from_settings(settings_for(handbook, rules))) == set()  # none live
    monkeypatch.setattr(effect_ready, "LIVE_LOOKS", frozenset({"m1"}))
    assert ready_ids(registry_from_settings(settings_for(handbook, rules))) == {"m1"}
    assert ready_ids(registry_from_settings(settings_for(handbook, None))) == set()  # no book


def test_no_handbook_no_registry(tmp_path: Path) -> None:
    assert registry_from_settings(Settings(_env_file=None)) is None  # type: ignore[call-arg]
    assert registry_from_settings(settings_for(tmp_path / "missing.json")) is None
    assert handbook_registry(settings_for(tmp_path / "missing.json")) is None


def test_the_live_set_today_is_empty_and_the_live_base_is_named() -> None:
    assert LIVE_BASE == "59927f9"
    assert effect_ready.LIVE_LOOKS == frozenset()


# the file each look's renderer is in (the lane that added it); it exists in the live base or not
RENDERER_FILE = {
    **dict.fromkeys(("m1", "m2", "m6", "m7", "m9"), "rendering/text_looks_chu_moi.py"),
    **dict.fromkeys(("m8", "m12"), "rendering/text_looks_chu_moi_b.py"),
    "video_in_text": "rendering/text_video_fill.py",
    "sticker": "rendering/seg_sticker.py",
    "behind": "rendering/seg_behind.py",
}


def test_live_looks_are_exactly_the_looks_whose_renderer_is_in_the_live_base() -> None:
    """Evidence, not a claim: the renderer files are looked up in the tree of `LIVE_BASE`."""
    assert set(RENDERER_FILE) == REGISTERED_LOOKS
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )
    if root.returncode != 0:
        pytest.skip("not a git checkout")
    top = root.stdout.strip()
    have = subprocess.run(
        ["git", "cat-file", "-e", f"{LIVE_BASE}^{{commit}}"], cwd=top, capture_output=True
    )
    if have.returncode != 0:
        pytest.skip(f"the live base {LIVE_BASE} is not in this checkout")
    for look, name in RENDERER_FILE.items():
        path = f"apps/api/src/vian_studio/{name}"
        found = subprocess.run(
            ["git", "cat-file", "-e", f"{LIVE_BASE}:{path}"], cwd=top, capture_output=True
        )
        assert (look in effect_ready.LIVE_LOOKS) == (found.returncode == 0), look


def test_only_the_funnel_reads_the_handbook_in_production_code() -> None:
    """Three roads (the prompt, the draft review, every later save) take the table from ONE
    function; none of them may build a registry by itself."""
    allowed = {"look_spec.py", "effect_ready.py"}
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                if name in {"load_registry", "registry_for"}:
                    offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []


# ----------------------------------------------------------------- the real handbook, today


def test_today_nothing_of_the_real_handbook_is_ready() -> None:
    """The real handbook + the real effect book + the live base 59927f9: no look is live and none
    has a use / avoid rule, so none is ready (decision). This test is meant to change
    on purpose, the day a lane is merged and its rules are written."""
    settings = settings_for(REAL_HANDBOOK, REAL_BOOK)
    registry = registry_from_settings(settings)
    assert registry is not None
    assert ready_ids(registry) == set()
    report = readiness_report(registry)
    for look in REGISTERED_LOOKS:
        assert {WHY_NOT_LIVE, WHY_NO_RULES} <= set(report[look]), look
    for look in ("k10", "k11", "k13"):
        assert WHY_NO_RENDERER in report[look]


def test_the_real_handbook_with_nothing_ready_leaves_the_prompt_as_it_was() -> None:
    registry = registry_from_settings(settings_for(REAL_HANDBOOK, REAL_BOOK))
    assert registry is not None
    inp = effect_prompt_input(registry, knowledge_open=True, seg_enabled=True)
    assert inp.allowed == ()
    assert plan_effect_block(inp).blocks == ()
    request = fixed_request()
    assert render_timeline_prompt(replace(request, effect_prompt=inp)) == render_timeline_prompt(
        request
    )


def test_the_prompt_with_the_real_handbook_is_within_the_budget() -> None:
    """decision point 2: with the real handbook the whole prompt is at most the budget
    (38,130 + 866 after the ruler moved with the new way of measuring)."""
    registry = registry_from_settings(settings_for(REAL_HANDBOOK, REAL_BOOK))
    inp = effect_prompt_input(registry, knowledge_open=True, seg_enabled=True)  # type: ignore[arg-type]
    length = whole_prompt_length(replace(fixed_request(), effect_prompt=inp))
    assert TEST_BUDGET_CHARS == 38_996
    assert length <= 38_996, length


def test_with_every_look_ready_the_block_is_built_from_ready_looks_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    book = make_ready(monkeypatch, tmp_path)
    registry = registry_from_settings(settings_for(REAL_HANDBOOK, book))
    assert registry is not None
    assert ready_ids(registry) == REGISTERED_LOOKS
    inp = effect_prompt_input(registry, knowledge_open=True, seg_enabled=True)
    assert not {"k10", "k11", "k13"} & set(inp.allowed)
    assert "m8" not in inp.allowed  # no scene of the shortlist can take it yet
    inp8 = effect_prompt_input(
        registry, knowledge_open=True, seg_enabled=True, scene_feasible={"m8"}
    )
    assert "m8" in inp8.allowed


# ------------------------------------------------------------------- the scene condition (m8)


def test_m8_needs_the_people_track_of_the_scene() -> None:
    assert default_registry().specs["m8"].scene_needs == frozenset({NEED_PEOPLE_TRACK})
    assert all(
        s.scene_needs == frozenset() for i, s in default_registry().specs.items() if i != "m8"
    )


# what makes a scene "measured" for m8 (the lane's own check) is pinned in test_effect_measures.py


def m8_effect() -> SceneEffect:
    return SceneEffect(scene_id="s0", look_id="m8", words=["thơm lừng", "nóng hổi"], basis="xào")


def m8_ctx(measured: frozenset[str]) -> ReviewContext:
    return ReviewContext(
        scenes=[SceneFacts(0, "s0", actions=("xào",), measured=measured)],
        registry=default_registry(),
        thresholds=DEFAULT_THRESHOLDS,
        duration_ms=20_000,
    )


def test_a_scene_that_was_not_backfilled_cannot_wear_m8() -> None:
    result = review_scene_effects([m8_effect()], m8_ctx(frozenset()))
    assert result.accepted == []
    assert result.warnings == (f"{SCENE_NOT_READY}:clip_0",)
    assert SCENE_NOT_READY == "effect_scene_not_ready"


def test_a_backfilled_scene_may_wear_m8() -> None:
    result = review_scene_effects([m8_effect()], m8_ctx(frozenset({NEED_PEOPLE_TRACK})))
    assert len(result.accepted) == 1 and result.warnings == ()


def test_the_scene_facts_tell_the_planner_which_scenes_allow_m8() -> None:
    reg = default_registry()
    nhip = {"dong": [[0, 1000]]}
    plain = scene_effect_facts(["xào"], nhip, measured=frozenset(), registry=reg)
    assert plain == {"hanh_dong": ["xào"]}  # an unbackfilled scene is not invited, not "unknown"
    marked = scene_effect_facts(
        ["xào"], nhip, measured=frozenset({NEED_PEOPLE_TRACK}), registry=reg
    )
    assert marked == {"hanh_dong": ["xào"], "kha_thi": ["m8"]}
    assert scene_effect_facts([], None, measured=frozenset({NEED_PEOPLE_TRACK}), registry=reg) == {
        "kha_thi": ["m8"]
    }
    assert scene_effect_facts([], None) is None


def test_the_lead_says_a_look_is_for_the_scenes_that_list_it_in_kha_thi() -> None:
    inp = effect_prompt_input(
        default_registry(),
        knowledge_open=True,
        seg_enabled=True,
        scene_feasible={"m8"},
        look_scenes={"m8": 5},  # feasible on the most scenes: kept when not all go in
    )
    text = "\n".join(plan_effect_block(inp).blocks)
    lines = [x for x in text.splitlines() if "- m8" in x]
    assert len(lines) == 1 and "cần basis" in lines[0]
    assert "kha_thi của cảnh" in text.splitlines()[0]  # one sentence for every look, not a note


def test_a_scene_row_of_the_database_gives_its_flag_to_the_review() -> None:
    from tests.helpers.effect_ready import tracked_regions

    keyframes = ("scenes/s/keyframe_01.webp", "scenes/s/keyframe_02.webp")
    scene = SimpleNamespace(
        tags=[],
        cut_profile=None,
        regions=tracked_regions(keyframes, 4000, version=-1),
        keyframes=keyframes,
        start_ms=0,
        end_ms=4000,
        ocr=None,
    )
    assert scene_effect_info(scene, None).measured == frozenset({NEED_PEOPLE_TRACK})
    bare = SimpleNamespace(
        tags=[], cut_profile=None, regions=None, keyframes=(), start_ms=0, end_ms=4000, ocr=None
    )
    assert scene_effect_info(bare, None).measured == frozenset()


def test_the_stored_review_drops_m8_on_a_scene_that_was_not_backfilled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    book = make_ready(monkeypatch, tmp_path)
    settings = settings_for(write_handbook(tmp_path, [{"id": "m8", "san_sang": True}]), book)
    data = {
        "tracks": {"video": [{"scene_id": "s0", "source_in_ms": 0, "source_out_ms": 3000}]},
        "scene_effects": [m8_effect().model_dump(mode="json")],
    }
    nhip = {"dong": [[0, 1000]]}
    bare = review_stored(
        data, settings=settings, terms={}, scenes={"s0": SceneInfo(("xào",), nhip)}
    )
    assert bare.effects == [] and f"{SCENE_NOT_READY}:clip_0" in bare.warnings
    tracked = review_stored(
        data,
        settings=settings,
        terms={},
        scenes={"s0": SceneInfo(("xào",), nhip, frozenset({NEED_PEOPLE_TRACK}))},
    )
    assert len(tracked.effects) == 1 and tracked.warnings == []
