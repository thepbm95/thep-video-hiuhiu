"""Size of the whole timeline prompt for one fixed, realistic request (planning/prompts.py).

The fixture is deterministic: 60 shortlist scenes, a 116-item menu of which 4 dishes are
named by the shortlist (`verified_dishes`), 8 negative-feedback items, 8 recent drafts with
14 scene ids each, and 24 keyframes. The length is what the model reads: the rendered
prompt plus the keyframe listing that `ClaudeCliClient.complete_json` appends.
"""

import uuid
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest
from tests.helpers.planning import concept

from vian_studio.ai.claude_cli import final_user_prompt
from vian_studio.config import Settings
from vian_studio.planning.formats import FORMATS
from vian_studio.planning.prompts import (
    ConceptRequest,
    IdeaRequest,
    MenuEntry,
    ShortlistScene,
    StoryboardRequest,
    TimelineRequest,
    render_concept_prompt,
    render_idea_complete_prompt,
    render_storyboard_prompt,
    render_timeline_prompt,
)
from vian_studio.planning.schemas import ConceptDraft

SCENES = 60
MENU = 116
KEYFRAMES = 24
DISHES_NAMED = (0, 1, 2, 3)  # menu indexes of the 4 dishes the shortlist names


def _id(kind: str, index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"studio-budget-{kind}-{index}"))


def _menu() -> tuple[MenuEntry, ...]:
    return tuple(
        MenuEntry(
            id=_id("menu", index),
            name=f"Món số {index:03d} Mẫu A",
            aliases=(f"Món {index:03d}", f"Phần {index:03d} nhà làm"),
        )
        for index in range(MENU)
    )


def _shortlist(menu: tuple[MenuEntry, ...]) -> tuple[ShortlistScene, ...]:
    scenes: list[ShortlistScene] = []
    for index in range(SCENES):
        dish = None
        if index % 10 == 0 and index // 10 < len(DISHES_NAMED):
            dish = menu[DISHES_NAMED[index // 10]].name
        transcript = (
            f"Lời cảnh {index}: múc canh nóng, thơm mùi rau răm. {dish} đây."
            if dish
            else (f"Lời cảnh {index}: múc canh nóng, thơm mùi rau răm." if index % 3 == 0 else None)
        )
        scenes.append(
            ShortlistScene(
                scene_id=_id("scene", index),
                source_video_id=_id("video", index % 6),
                start_ms=index * 6000,
                end_ms=index * 6000 + 3000 + (index % 4) * 1000,
                score=round(0.5 + index / 200, 3),
                transcript=transcript,
                ocr_text=f"Chữ {index}" if index % 7 == 0 else None,
                tags=("canh", "nong", "bep") if index % 2 else ("mam", "com"),
                quality=0.6 + (index % 5) / 10,
                recent_uses=index % 3,
                planned_uses=1 if index % 4 == 0 else 0,
                previously_rejected=index in (3, 9),
                keyframe=Path("data") / "scenes" / _id("scene", index) / "keyframe_01.webp",
                owner_notes=("không phải món Cá kho tộ",) if index == 2 else (),
                verified_dishes=(dish,) if dish else (),
            )
        )
    return tuple(scenes)


def _negative_feedback(shortlist: tuple[ShortlistScene, ...]) -> tuple[dict[str, Any], ...]:
    scene_ids = [scene.scene_id for scene in shortlist]
    items: list[dict[str, Any]] = []
    for index in range(4):
        items.append(
            {
                "kind": "rejected_render",
                "render_id": _id("render", index),
                "title": f"Video bị từ chối số {index}",
                "hook": f"Hook bị chê số {index}: thịt kho nhìn chưa đẹp",
                "notes": "Chữ che món, cắt quá nhanh ở đoạn đầu",
                "scene_ids": scene_ids[index * 5 : index * 5 + 5],
            }
        )
    for index in range(2):
        items.append(
            {
                "kind": "revision_requested",
                "render_id": _id("revision", index),
                "title": f"Video cần sửa số {index}",
                "hook": f"Hook cần sửa số {index}",
                "notes": "Khi quay sang miến thì có chữ",
                "scene_ids": scene_ids[30 + index * 4 : 34 + index * 4],
            }
        )
    for index in range(2):
        items.append(
            {
                "kind": "owner_feedback",
                "feedback_kind": "wrong_dish",
                "reason": "Gọi tên món sai theo chữ trên màn hình",
                "scenes": [
                    {
                        "scene_id": scene_ids[index * 3],
                        "wrong_dish": "Cá kho tộ",
                        "right_dish": "Thịt kho tàu",
                    }
                ],
            }
        )
    return tuple(items)


def _recent_timelines(shortlist: tuple[ShortlistScene, ...]) -> tuple[dict[str, Any], ...]:
    in_shortlist = [scene.scene_id for scene in shortlist]
    items: list[dict[str, Any]] = []
    for index in range(Settings.model_fields["planning_recent_timelines"].default):
        shared = in_shortlist[index * 3 : index * 3 + 7]
        library = [_id("library", index * 7 + n) for n in range(7)]
        items.append(
            {
                "format": "story",
                "hook": f"Kịch bản gần đây số {index}: nồi canh còn sôi",
                "beats": ["hook", "preparation", "food", "food", "experience", "interaction"],
                "scene_ids": shared + library,
            }
        )
    return tuple(items)


def fixed_request(video_format: str = "story") -> TimelineRequest:
    """The request the studio really makes for `video_format`: the concept names the same format
    as the request (the real flow puts the concept, format included, into the prompt's JSON)."""
    menu = _menu()
    shortlist = _shortlist(menu)
    return TimelineRequest(
        concept_id=_id("concept", 1),
        concept=ConceptDraft.model_validate(concept("food_craving", format=video_format)),
        shortlist=shortlist,
        voiceover_allowed=False,
        menu=menu,
        negative_feedback=_negative_feedback(shortlist),
        images=tuple((scene.scene_id, scene.keyframe) for scene in shortlist[:KEYFRAMES]),
        recent_timelines=_recent_timelines(shortlist),
        video_format=video_format,
    )


# What `ClaudeCliClient.complete_json` gives the keyframe copies: a fresh `vian-claude-xxxxxxxx`
# folder (8 characters) in the user's temp folder. FIXED here (the test must not depend on the
# machine): the Windows shape of the real path, 53 characters; each copy adds `\keyframe_NN.jpg`.
# A longer user name or temp folder only lengthens the listing (22 characters per image per
# 1 character of path), so this is a measure, not an upper bound.
COPY_ROOT = PureWindowsPath("C:/Users/user/AppData/Local/Temp/vian-claude-a1b2c3d4")


def _with_keyframes(prompt: str, images: tuple[tuple[str, Path], ...]) -> int:
    """The prompt the model really reads: `final_user_prompt`, the SAME function
    `ClaudeCliClient.complete_json` uses, with the fixed copy paths."""
    copies = [COPY_ROOT / f"keyframe_{n:02d}.jpg" for n in range(1, len(images) + 1)]
    return len(final_user_prompt(prompt, copies, tuple(scene_id for scene_id, _ in images)))


def whole_prompt_length(request: TimelineRequest, *, compact: bool = False) -> int:
    return _with_keyframes(render_timeline_prompt(request, compact=compact), request.images)


def fixed_storyboard_request() -> StoryboardRequest:
    """The storyboard of the same idea and the same 60 candidate scenes, 8 negative-feedback
    items and 24 keyframes; the menu and the recent drafts are not in this prompt."""
    timeline = fixed_request()
    return StoryboardRequest(
        concept_id=timeline.concept_id,
        concept=timeline.concept,
        shortlist=timeline.shortlist,
        negative_feedback=timeline.negative_feedback,
        images=timeline.images,
        video_format=timeline.video_format,
    )


def whole_storyboard_length(request: StoryboardRequest) -> int:
    return _with_keyframes(render_storyboard_prompt(request), request.images)


def fixed_concept_request() -> ConceptRequest:
    """The default settings' idea request: the 116-item menu, 20 recent ideas, 10 negative-feedback
    items, the 30 most used scenes and the 3 formats `Để AI chọn` offers."""
    menu = _menu()
    shortlist = _shortlist(menu)
    return ConceptRequest(
        pillar="food_craving",
        pillar_mix={"food_craving": 0.6, "brand_story": 0.4},
        brand_brief=(
            "Nhà hàng Mẫu (Hà Nội) phục vụ cơm Việt: mâm cơm gia đình, cảm giác như ở nhà, "
            "sự an yên và lòng hiếu khách. Video không bán hàng trực tiếp, không chạy trend; "
            "giọng ấm áp, gần gũi, không quảng cáo quá mức."
        ),
        count=3,
        recent_pillars=tuple(("food_craving", "brand_story")[n % 2] for n in range(20)),
        menu=menu,
        brand_facts=tuple(
            {"id": _id("fact", n), "text": f"Dữ kiện thương hiệu số {n}: bếp mở cửa từ sáng sớm"}
            for n in range(6)
        ),
        recent_concepts=tuple(
            {
                "concept_id": _id("concept", n),
                "pillar": "food_craving",
                "status": "shortlisted",
                "summary": f"Ý tưởng gần đây số {n}: nồi canh còn sôi trên bếp, hơi nóng bốc lên",
            }
            for n in range(20)
        ),
        negative_feedback=_negative_feedback(shortlist),
        scene_usage=tuple(
            {
                "scene_id": _id("scene", n),
                "uses": 3 - n % 3,
                "last_used_at": "2026-12-01T08:00:00+00:00",
            }
            for n in range(30)
        ),
        format_options=("story", "slow_closeup", "kitchen"),
    )


# Budget: 36,198 characters, the length of this fixed request after Đợt A (measured 2026-11-11
# at the last Đợt A commit: 61,015 before), plus 5 % = 38,007.9, rounded up. Raise it only with
# the manager's approval.
# Đợt 4 (timeline-v18, 2026-12-10): 18 new effect lines and mood rules; the budget is NOT raised:
# the lines were cut to fit (36,953 before the rewrite, 38,004 after; compact 37,992).
# timeline-v19 (2026-12-17), at most +300: the one
# rule line about `nhip` (the action stretches of a scene; source_out not inside one) costs ~150
# characters. The image sentence and one default-values line were shortened first (38,002 before,
# 38,121 after; compact 38,109); 38,130 is the measured length rounded up, +122 over the old
# budget. The fixed request has no `nhip` in its scenes: each scene with an action adds
# ~20-45 characters of data, which this budget does not cover.
# WHAT THIS NUMBER IS: the budget of a TEST that keeps the prompt from swelling, measured on the
# fixed request above. It is NOT a limit of the AI or of the client (the CLIs read the prompt from
# stdin or a file; the 32k limit of Windows is the argument line only, which has its own guard).
# At run time the only guard is settings.runtime_prompt_max_chars (default 120,000). The prompt
# WITH the effect step has its own test budget, effect_prompt.TEST_BUDGET_CHARS_FX; the prompt
# without it is exactly what it was (38,121).
# Long dissolve (timeline-v20): the budget is NOT raised. The dissolve rule (about 1 s,
# when it fits, at most 2-3) was added and redundant words cut: 38,123 after; compact 38,111.
# The ruler moved 38,130 -> 38,996: the measure changed (the real 53-character copy folder x 24
# images and the concept naming its format, +866 at the least over the 42 cells), the words were
# NOT widened.
TIMELINE_PROMPT_BUDGET = 38_996


def test_the_whole_timeline_prompt_stays_within_budget() -> None:
    length = whole_prompt_length(fixed_request())
    assert length <= TIMELINE_PROMPT_BUDGET, length


def _request_with_looks(video_format: str, looks: int) -> TimelineRequest:
    """`fixed_request` of the format with the effect step on and `looks` looks ready (0 = off).
    Each look has the worst rule line (160 characters), as test_effect_block_compact makes them."""
    request = fixed_request(video_format)
    if not looks:
        return request
    from tests.unit.planning.test_effect_block_compact import input_with  # no import cycle

    return replace(request, effect_prompt=input_with(looks)[0])


@pytest.mark.parametrize("looks", [0, 1, 6])
@pytest.mark.parametrize("compact", [False, True], ids=["normal", "compact"])
@pytest.mark.parametrize("video_format", sorted(FORMATS))
def test_the_budget_is_a_ceiling_for_every_format_answer_and_style_count(
    video_format: str, compact: bool, looks: int
) -> None:
    """the ceiling is a RELATIVE guard against the prompt
    swelling, measured on the prompt the model reads (text + keyframe listing, the same function
    the client uses), for all 7 formats, normal and compact answer, with 0 / 1 / 6 text styles.
    A cell over it is NOT cut and the ceiling is NOT raised: the test stays red until the
    maintainers cut."""
    request = _request_with_looks(video_format, looks)
    assert request.concept.format == request.video_format == video_format
    length = whole_prompt_length(request, compact=compact)
    assert length <= TIMELINE_PROMPT_BUDGET, (video_format, compact, looks, length)


def test_the_codex_client_adds_no_more_than_the_claude_client() -> None:
    """The studio can run on Codex (settings.ai_provider = "codex", ai/factory.py:_build_codex;
    called from planning/service.py:942, planning/suggest_3d.py:578,
    intelligence/detector_terms.py:453): `CodexCliClient.complete_json` builds its prompt with the
    same `final_user_prompt` and its own, not longer, header: the Claude measure covers it.
    Agy (ai/agy_cli.py:494) builds its prompt file in another shape (the system text and the
    contact sheets, `agy_contact_sheet` on by default): not covered by this measure."""
    from vian_studio.ai.codex_cli import CODEX_IMAGE_LISTING_HEADER

    request = fixed_request()
    copies = [COPY_ROOT / f"keyframe_{n:02d}.jpg" for n in range(1, KEYFRAMES + 1)]
    scenes = tuple(scene_id for scene_id, _ in request.images)
    prompt = render_timeline_prompt(request)
    codex = final_user_prompt(prompt, copies, scenes, header=CODEX_IMAGE_LISTING_HEADER)
    assert len(codex) <= len(final_user_prompt(prompt, copies, scenes))


def test_the_budget_measure_is_the_clients_own_final_prompt() -> None:
    """The listing of the 24 copies is part of the measure and it is the one the client builds:
    a longer path makes the prompt longer (the old test, with a short fake path, did not see it)."""
    request = fixed_request()
    short = len(
        final_user_prompt(
            render_timeline_prompt(request),
            [Path("v") / f"keyframe_{n:02d}.jpg" for n in range(1, KEYFRAMES + 1)],
            tuple(scene_id for scene_id, _ in request.images),
        )
    )
    assert whole_prompt_length(request) > short + 20 * KEYFRAMES


def test_the_recent_timelines_sent_are_six_one_more_than_the_overlap_window() -> None:
    """8 -> 6. The overlap rule compares the 5 latest (planning_overlap_window); the
    sixth stays so the AI can avoid repeating an opening style one step further back."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.planning_recent_timelines == 6
    assert settings.planning_overlap_window == 5
    assert len(fixed_request().recent_timelines) == 6


def test_the_compact_timeline_prompt_stays_within_budget_and_is_not_longer() -> None:
    """With settings.planning_compact_answer on, the prompt is as short or shorter."""
    request = fixed_request()
    compact = whole_prompt_length(request, compact=True)
    assert compact <= TIMELINE_PROMPT_BUDGET, compact
    assert compact <= whole_prompt_length(request)


# Budget: the storyboard prompt (S2, phase B, storyboard-v2) is a prompt of its own; the timeline
# prompt above is not touched (its fixed-request text is byte for byte the one of timeline-v18).
# Measured 2026-12-10: 25,660 characters for the fixed request (23,550 prompt + the keyframe
# listing), plus 5 % = 26,943. Re-measured 2026-12-11 (storyboard-v2: the Flow line no longer
# names a credit count, and says the app shows the cost line): 25,713, plus 5 % = 26,998.65,
# rounded up to 26,999. Of the prompt, 16,370 are the 60 candidate scenes, 4,764 the
# wording (rule, allow-lists of the format, shot count), 1,394 the negative feedback, 451 the
# idea, 345 the look options. It has no menu, no recent drafts and no effect catalogue, hence
# the test below that it stays shorter than the timeline prompt. Raise it only with the
# manager's approval.
STORYBOARD_PROMPT_BUDGET = 26_999

# Budget: the idea prompt (concept-v8) had no budget. Measured 2026-12-10 at the start of phase B:
# 28,011 characters for the fixed request above (116-item menu, 20 recent ideas, 10 negative
# feedback items, 30 scene usages, 3 offered formats), plus 5 % = 29,411.55, rounded up. It must
# stay as it is while the timeline and storyboard steps change; raise it only with the manager's
# approval.
CONCEPT_PROMPT_BUDGET = 29_412


def fixed_idea_request() -> IdeaRequest:
    """The longest idea the owner may type (1,500 characters of Vietnamese, with diacritics), the
    116-item menu and the 3 formats `Để AI chọn` offers."""
    sentence = "Quay nồi cá kho tộ sôi liu riu, hơi nóng bốc lên, bàn tay gắp miếng cá đậm màu. "
    text = (sentence * 20)[:1500]
    return IdeaRequest(
        pillar="food_craving",
        user_idea=text,
        brand_brief=fixed_concept_request().brand_brief,
        menu=_menu(),
        format_options=("story", "slow_closeup", "kitchen"),
    )


def test_the_whole_storyboard_prompt_stays_within_budget() -> None:
    length = whole_storyboard_length(fixed_storyboard_request())
    assert length <= STORYBOARD_PROMPT_BUDGET, length


def test_the_storyboard_prompt_is_shorter_than_the_timeline_prompt() -> None:
    """No menu, no recent drafts and no effect catalogue: it must stay the lighter prompt."""
    assert whole_storyboard_length(fixed_storyboard_request()) < whole_prompt_length(
        fixed_request()
    )


# Budget: the prompt that completes the owner's typed idea (idea-complete-v2, phase B, I1) is a
# prompt of its own; the idea, storyboard and timeline prompts above are not touched. Measured
# 2026-12-11 at idea-complete-v1: 14,648 characters for the fixed request below (the longest typed
# idea, 1,500 characters, the 116-item menu, 3 formats), plus 5 % = 15,380.4, rounded up.
# Re-measured 2026-12-11 at idea-complete-v2: 14,979 characters. The rule now asks for a short
# shot_query (2–6 words, one subject or one action, examples), states the duration range from the
# format constants and forbids a credit count in a suggestion. Plus 5 % = 15,727.95, rounded up to
# 15,728. It has no shortlist, no recent ideas and no feedback.
IDEA_COMPLETE_PROMPT_BUDGET = 15_728


def test_the_whole_idea_complete_prompt_stays_within_budget() -> None:
    length = len(render_idea_complete_prompt(fixed_idea_request()))
    assert length <= IDEA_COMPLETE_PROMPT_BUDGET, length


def test_the_idea_complete_prompt_is_lighter_than_the_idea_prompt() -> None:
    assert len(render_idea_complete_prompt(fixed_idea_request())) < len(
        render_concept_prompt(fixed_concept_request())
    )


def test_the_whole_concept_prompt_stays_within_budget() -> None:
    length = len(render_concept_prompt(fixed_concept_request()))
    assert length <= CONCEPT_PROMPT_BUDGET, length
