"""The seam that puts the effect handbook into the timeline prompt (B5; decision 86, 97, 124).

OFF by default: with no handbook file (`settings.effect_handbook`, the `hieu_ung.json` of lane B8d)
`TimelineRequest.effect_prompt` is None, the prompt is the one it always was, byte for byte, and
so is the answer schema (`scene_effects` stays hidden). With a handbook the prompt gets ONE block,
built here from the look table (`look_spec`), the approved project knowledge and the thresholds:

- what the planner may do: choose per scene an effect look (`scene_effects`) and WRITE its words
  from what the scene shows; the system has no sample words and never swaps the words;
- the looks it may choose: only those the code would accept right now (the knowledge gate and the
  extra `seg` are applied before the AI sees the list), one short line each with the fields it
  fills. NOT the caps per video, the pairs that may not stand side by side, the numbers and the
  measures: the code holds the video to them (`effect_review`, the renderer) and says so on the
  board, so the AI does not read them twice (decision 126);
- the approved knowledge lines (data, fenced).

The scene measures (`ShortlistScene.effect_facts`, key `dk_hieu_ung`) are the other half: the
planner reads them to decide which scene suits which look. They go in with the block and are left
out when the block is.

PROMPT LENGTH. 38,996 (`TEST_BUDGET_CHARS`; 38,130 until 19/12, see below) is the budget of the
TEST that keeps the prompt from swelling (`tests/unit/planning/test_prompt_budget.py`, on
`fixed_request()`). It is NOT a limit of the AI or of the client: the prompt goes to the CLIs
through stdin (`ai/claude_cli.py`, `codex_cli.py`) or a file (agy); the 32k limit of Windows is
the limit of the ARGUMENT line only, which has its own guard. The prompt without the step stays
38,121 (every old sentence stays, decision 89, 126). With the step the test has its own budget,
`TEST_BUDGET_CHARS_FX`. At run time
the effect step is never left out for length:

- the handbook is on: the "compact" block goes in, always, together with the scene facts;
- one wide guard of its own, `settings.runtime_prompt_max_chars` (default 120,000: a guard against a
  huge prompt, not a limit of the AI). Over it the block shrinks to "ids" and the board says
  `effect_block_shrunk`; if even that is over, the block is dropped with `effect_block_dropped`.
  Nothing is ever left out silently.
"""

import hashlib
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from vian_studio.planning.look_spec import STYLE_NO, LookRegistry, LookSpec
from vian_studio.planning.thresholds import DEFAULT_THRESHOLDS, PlanThresholds

# The budget of the TEST that keeps the timeline prompt from swelling (with the keyframe listing the
# client adds), on `fixed_request()`. It mirrors `TIMELINE_PROMPT_BUDGET` of
# tests/unit/planning/test_prompt_budget.py (a test keeps them equal). It is not used at run time.
# Shifted from 38,130 to 38,996: the ruler moved because the way of measuring
# changed (the real 53-character copy folder x 24 images, and the concept naming its format:
# +866 at the least over the 42 cells), not because the words were widened. Live 59927f9
# measured the new way: see the design notes.
TEST_BUDGET_CHARS = 38_996
# The budget of the same test when the effect step is ON, measured on `fixed_request()` after the
# block was cut down to what the code does not already hold the video to (food and general, 10 looks
# with seg: 39,240; the compact answer 39,228), rounded up; the ceiling the maintainers set is
# 39,630.
# 39,250 -> 40,116 and 39,630 -> 40,496: the ruler moved by 866 with the test budget above
#.
# Khối hiệu ứng là tính năng mới (đã duyệt 2026-12-17); câu cũ giữ nguyên theo mục 89; chỉ nâng
# tiếp khi đã duyệt kèm số đo.
TEST_BUDGET_CHARS_FX = 40_116
# The look lines and their lead may take this many characters together (the knowledge lines are a
# block of their own), and at most MAX_LOOKS_IN_PROMPT looks go in. A rule line is NEVER shortened
# (a condition cut in the middle is worse than no condition): when the looks that are ready and
# feasible would pass either limit, the ones feasible on the fewest scenes of this video are left
# out (ties: the fixed order of the styles) and the board says which (`STYLE_DROPPED`). 6 looks with
# 160-character rules and 10 feasible looks both fit the hard ceiling `TEST_BUDGET_CHARS_FX`
# (tests/unit/planning/test_effect_block_compact.py).
EFFECT_BLOCK_MAX_CHARS = 1_300
MAX_LOOKS_IN_PROMPT = 6
STYLE_DROPPED = "effect_style_dropped_budget"  # the board's code, with the ids: `code:m6,m7`
RUNTIME_PROMPT_MAX_CHARS = 120_000  # the default of settings.runtime_prompt_max_chars
BLOCK_SEPARATOR = 2  # "\n\n" between two blocks of the prompt
TIERS: tuple[str, ...] = ("compact", "ids")
BLOCK_SHRUNK = "effect_block_shrunk"  # the board's code: the block went down to "ids"
BLOCK_DROPPED = "effect_block_dropped"  # the board's code: not even "ids" fits the guard


@dataclass(frozen=True)
class EffectPromptInput:
    """What the prompt needs to describe the effect step; None on the request = no effect step."""

    registry: LookRegistry
    allowed: tuple[str, ...]  # look ids the AI may choose now (gate and extra applied)
    knowledge_lines: tuple[str, ...] = ()  # the approved style lines (data)
    thresholds: PlanThresholds = field(default_factory=lambda: DEFAULT_THRESHOLDS)
    duration_ms: int | None = None
    max_prompt_chars: int = RUNTIME_PROMPT_MAX_CHARS  # settings.runtime_prompt_max_chars
    # look id -> on how many scenes of THIS video's shortlist it is feasible (`feasible_counts`):
    # the looks feasible on the most scenes are kept when not all can go in
    look_scenes: Mapping[str, int] = field(default_factory=dict)
    # Looks feasible on the same number of scenes are ordered by a stable hash of this key (the id
    # of the video being scripted): the same video always gets the same looks, another video gives
    # other looks a turn. Empty: the fixed order of the styles.
    rotation_key: str = ""


@dataclass(frozen=True)
class EffectBlockPlan:
    blocks: tuple[str, ...]
    tier: str | None  # None: omitted
    chars: int  # with the separators, what it adds to the prompt
    omitted: str | None = None  # why: "no_looks" | "off" | "too_long"
    warnings: tuple[str, ...] = ()  # codes for the board (shrunk, dropped)


def candidate_looks(
    registry: LookRegistry, *, knowledge_open: bool, seg_enabled: bool
) -> tuple[str, ...]:
    """The looks that may be offered at all, before any scene is looked at: ready (registered, live,
    in the handbook, with rules), past the knowledge gate and the extra `seg`."""
    return tuple(
        look_id
        for look_id, spec in registry.specs.items()
        if spec.ready  # registered, live, in the handbook, with rules (`effect_ready`)
        and (knowledge_open or spec.safe_without_knowledge)
        and (seg_enabled or not spec.needs_seg)
    )


def allowed_looks(
    registry: LookRegistry,
    *,
    knowledge_open: bool,
    seg_enabled: bool,
    scene_feasible: Collection[str] = (),
    feasible_looks: Collection[str] | None = None,
) -> tuple[str, ...]:
    """The looks the AI may be offered: the ones the review would not drop for not being ready, for
    the gate or for the extra `seg`. A look that needs the scene measured (m8) is in only when at
    least one scene of the shortlist allows it (`scene_feasible`). `feasible_looks`: the looks the
    renderer lanes' own checks found feasible on at least one scene of THIS video
    (`effect_feasible`); None = not checked (unit tests of the block), a look not in it is left
    out."""
    return tuple(
        look_id
        for look_id in candidate_looks(
            registry, knowledge_open=knowledge_open, seg_enabled=seg_enabled
        )
        if (not registry.specs[look_id].scene_needs or look_id in scene_feasible)
        and (feasible_looks is None or look_id in feasible_looks)
    )


def _look_name(spec: LookSpec) -> str:
    return spec.look_id + (f" {spec.name}" if spec.name else "")


def _look_note(spec: LookSpec) -> str:
    """What the planner must have beyond the rule: a field to fill (basis). Which scene allows which
    look is said once, in the lead (`kha_thi` of the scene facts)."""
    return " (cần basis)" if spec.needs_action_fact else ""


def _look_line(spec: LookSpec, tier: str, rule: str | None = None) -> str:
    """One look: the "compact" line is its id, its name and ONE line of use / avoid rules taken from
    the effect book (parameters and `sub` are not in the prompt: the answer schema carries them
    and the code holds the words to the limits); the "ids" line only its id."""
    if tier == "ids":
        return f"- {spec.look_id}"
    rule = _rule_of(spec) if rule is None else rule
    return f"- {_look_name(spec)}: {rule}{_look_note(spec)}"


def _rule_of(spec: LookSpec) -> str:
    """The rule line of a ready look (always set through the effect book); the table of the code
    itself, used without a handbook, says what the look is for instead."""
    return spec.rule_line or spec.short or spec.purpose


def _rules(tier: str) -> str:
    """What the planner must know to write: the principles of the words. NOT the caps, the pairs
    that may not stand side by side, the numbers or the measures: the code holds the video to them
    itself (`effect_review`, the renderer) and says so on the board, so the AI is not asked to
    read them again (decision 126)."""
    if tier == "ids":
        return (
            "scene_effects: chọn look_id cho cảnh hợp, tự soạn chữ từ điều thấy trong cảnh, "
            "không nêu tên khi cảnh không cho thấy."
        )
    return (
        "scene_effects: cảnh nào hợp thì chọn một look_id dưới đây có trong kha_thi của cảnh, tự "
        "soạn chữ từ điều thấy trong cảnh (ghi basis, names); không có chữ mẫu; tên chỉ khi có "
        "trong danh mục đã duyệt và cảnh thấy rõ."
    )


def _lines(specs: Sequence[LookSpec], tier: str) -> list[str]:
    return [_look_line(s, tier) for s in specs]


def priority(inp: EffectPromptInput, specs: Sequence[LookSpec]) -> list[LookSpec]:
    """The looks in the order they are kept: feasible on the most scenes first; among equals, the
    order of a stable hash of the rotation key and the look id (sha256, never Python's `hash`,
    which changes with PYTHONHASHSEED), or the fixed order of the styles when there is no key; then
    the id. The same whatever order they came in."""
    return sorted(
        specs,
        key=lambda s: (
            -inp.look_scenes.get(s.look_id, 0),
            rotation(inp.rotation_key, s.look_id) if inp.rotation_key else "",
            STYLE_NO.get(s.look_id, 99),
            s.look_id,
        ),
    )


def rotation(key: str, look_id: str) -> str:
    """The turn of a look among equals for the video `key`: a hex digest, stable across runs."""
    return hashlib.sha256(f"{key}|{look_id}".encode()).hexdigest()


def select_looks(
    inp: EffectPromptInput, specs: Sequence[LookSpec]
) -> tuple[list[LookSpec], list[LookSpec]]:
    """(kept, dropped): at most `MAX_LOOKS_IN_PROMPT` looks and a block of at most
    `EFFECT_BLOCK_MAX_CHARS`; the looks that come last in `priority` go first."""
    ordered = priority(inp, specs)
    kept, dropped = ordered[:MAX_LOOKS_IN_PROMPT], ordered[MAX_LOOKS_IN_PROMPT:]
    while kept and len("\n".join([_rules("compact"), *_lines(kept, "compact")])) > (
        EFFECT_BLOCK_MAX_CHARS
    ):
        dropped.insert(0, kept.pop())
    return kept, dropped


def _blocks(
    inp: EffectPromptInput, specs: Sequence[LookSpec], tier: str, *, knowledge: bool
) -> tuple[str, ...]:
    text = "\n".join([_rules(tier), *_lines(specs, tier)])
    if knowledge and inp.knowledge_lines:
        return (text, _knowledge_block(inp.knowledge_lines))
    return (text,)


def _chars(blocks: Sequence[str]) -> int:
    return sum(len(block) + BLOCK_SEPARATOR for block in blocks)


def plan_effect_block(
    inp: EffectPromptInput | None, *, base_chars: int = 0, max_chars: int | None = None
) -> EffectBlockPlan:
    """The effect block for the prompt. The "compact" block always goes in. `max_chars` is the wide
    guard against a huge prompt (`base_chars`: the length of everything else the client sends):
    over it the block shrinks, first losing the knowledge lines, then to "ids"
    (`effect_block_shrunk`);
    if even that is over, it is dropped with `effect_block_dropped`. Never silent."""
    if inp is None:
        return EffectBlockPlan((), None, 0, "off")
    offered = [inp.registry.specs[i] for i in inp.allowed if i in inp.registry.specs]
    if not offered:
        return EffectBlockPlan((), None, 0, "no_looks")
    specs, left_out = select_looks(inp, offered)
    said = (f"{STYLE_DROPPED}:{','.join(s.look_id for s in left_out)}",) if left_out else ()
    limit = inp.max_prompt_chars if max_chars is None else max_chars

    def fits(blocks: Sequence[str]) -> bool:
        return base_chars + _chars(blocks) <= limit

    compact = _blocks(inp, specs, "compact", knowledge=True)
    if fits(compact):
        return EffectBlockPlan(compact, "compact", _chars(compact), warnings=said)
    for knowledge in (True, False):
        ids = _blocks(inp, specs, "ids", knowledge=knowledge)
        if fits(ids):
            return EffectBlockPlan(ids, "ids", _chars(ids), warnings=(*said, BLOCK_SHRUNK))
    return EffectBlockPlan((), None, 0, "too_long", warnings=(BLOCK_DROPPED,))


def _knowledge_block(lines: Sequence[str]) -> str:
    from vian_studio.planning.prompts import data_block

    return data_block("kien_thuc_hieu_ung", list(lines))


def keyframe_copies(count: int) -> list[Path]:
    """The paths the CLI client gives the keyframe copies: a fresh `vian-claude-xxxxxxxx` folder
    (8 characters after the prefix) of the resolved temp folder, as `ai/claude_cli.py`
    `complete_json` makes it. The length is the real one, not a guess."""
    root = Path(tempfile.gettempdir()).resolve() / ("vian-claude-" + "x" * 8)
    return [root / f"keyframe_{n:02d}.jpg" for n in range(1, count + 1)]


def keyframe_overhead(scene_ids: Sequence[str], count: int | None = None) -> int:
    """What the client appends to the prompt for the keyframes (header + the listing, made by
    `image_listing` itself) with the real path of the copies. At most this much: a picture the
    client cannot read is left out and only shortens it."""
    from vian_studio.ai.claude_cli import IMAGE_LISTING_HEADER, image_listing

    total = count if count is not None else len(scene_ids)
    if not total:
        return 0
    listing = image_listing(keyframe_copies(total), tuple(scene_ids))
    return len(IMAGE_LISTING_HEADER) + len(listing)


def effect_block_plan(
    inp: EffectPromptInput | None, *, prompt_chars: int, scene_ids: Sequence[str]
) -> EffectBlockPlan:
    """The block `render_timeline` adds. `prompt_chars`: the prompt WITHOUT the block (the old
    sentences it replaces already cut, the scene facts in); the keyframe listing is added here with
    its real paths. One plan decides the prompt, the answer schema and the version."""
    if inp is None:
        return EffectBlockPlan((), None, 0, "off")
    return plan_effect_block(inp, base_chars=prompt_chars + keyframe_overhead(scene_ids))


def effect_prompt_input(
    registry: LookRegistry,
    *,
    knowledge_open: bool,
    seg_enabled: bool,
    knowledge_lines: Collection[str] = (),
    thresholds: PlanThresholds | None = None,
    duration_ms: int | None = None,
    max_prompt_chars: int = RUNTIME_PROMPT_MAX_CHARS,
    scene_feasible: Collection[str] = (),
    look_scenes: Mapping[str, int] | None = None,
    feasible_looks: Collection[str] | None = None,
    rotation_key: str = "",
) -> EffectPromptInput:
    return EffectPromptInput(
        registry=registry,
        allowed=allowed_looks(
            registry,
            knowledge_open=knowledge_open,
            seg_enabled=seg_enabled,
            scene_feasible=scene_feasible,
            feasible_looks=feasible_looks,
        ),
        rotation_key=rotation_key,
        knowledge_lines=tuple(knowledge_lines),
        thresholds=thresholds or DEFAULT_THRESHOLDS,
        duration_ms=duration_ms,
        max_prompt_chars=max_prompt_chars,
        look_scenes=dict(look_scenes or {}),
    )


def _listed(facts: Mapping[str, object] | None) -> list[object]:
    named = (facts or {}).get("kha_thi")
    return list(named) if isinstance(named, list | tuple) else []


def kept_look_ids(inp: EffectPromptInput) -> frozenset[str]:
    """The ids of the looks that really go into the prompt (the same choice `plan_effect_block`
    makes): the scene facts list only these."""
    offered = [inp.registry.specs[i] for i in inp.allowed if i in inp.registry.specs]
    return frozenset(spec.look_id for spec in select_looks(inp, offered)[0])


def feasible_counts(
    registry: LookRegistry, scene_facts: Sequence[Mapping[str, object] | None]
) -> dict[str, int]:
    """On how many of the scenes (their `dk_hieu_ung` facts, None for a scene with none) each ready
    look is feasible: the scenes that list it in `kha_thi` (the lanes' own checks,
    `effect_feasible`; a scene whose data is missing lists nothing)."""
    return {
        look_id: sum(1 for facts in scene_facts if look_id in _listed(facts))
        for look_id, spec in registry.specs.items()
        if spec.ready
    }
