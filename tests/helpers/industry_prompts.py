"""Every prompt text the planner builds, for a fixed set of requests (industry profile tests).

`prompt_corpus()` returns name -> text. The "food" snapshot
(tests/unit/planning/industry_food_prompts.json) holds the sha256 of each entry, taken before the
industry profile existed: the food wording must stay the same byte for byte. The "general" tests
read the same corpus with the data blocks cut out and look for words of the food trade.
"""

import dataclasses
import hashlib
import re
from collections.abc import Mapping
from typing import Any

from tests.unit.planning.test_prompt_budget import (
    fixed_concept_request,
    fixed_idea_request,
    fixed_request,
    fixed_storyboard_request,
)

from vian_studio.config import Settings
from vian_studio.industry import adapt_prompt, rewrite_text
from vian_studio.planning import prompts as P
from vian_studio.planning import suggest_3d
from vian_studio.planning.formats import FORMATS, all_formats

_FENCE = re.compile(r"<<<DATA name=(?P<name>[a-z_]+)>>>\n.*?\n<<<END DATA (?P=name)>>>", re.S)


def outside_data(text: str) -> str:
    """The prompt without its fenced data blocks: only the words the code wrote."""
    return _FENCE.sub("", text)


def _constants() -> dict[str, str]:
    """The module-level wordings, as written (the food wording)."""
    out: dict[str, str] = {}
    for module, prefix in ((P, "prompts"), (suggest_3d, "suggest_3d")):
        for name in sorted(dir(module)):
            value = getattr(module, name)
            if not (name.isupper() or name in {"_RULES_TAIL", "_RULES_HEAD"}):
                continue
            if name == "FORMULA_TEXT":  # read now, with the words of the industry in force
                for pillar in value:
                    out[f"{prefix}.{name}[{pillar}]"] = P.formula_text(pillar)
            elif isinstance(value, str):
                out[f"{prefix}.{name}"] = value
            elif isinstance(value, Mapping) and all(isinstance(x, str) for x in value.values()):
                for key, text in value.items():
                    out[f"{prefix}.{name}[{key}]"] = text
    return out


def _format_texts() -> dict[str, str]:
    """Parts of a prompt are read as the model reads them: after the industry's rewrite."""
    out: dict[str, str] = {}
    for key, fmt in all_formats().items():
        out[f"format.{key}.name"] = fmt.name
        out[f"format.{key}.description"] = fmt.description
        out[f"format.{key}.beat_text"] = fmt.beat_text
        for drafting in (False, True):
            for animated in (False, True):
                out[f"format_rules.{key}.{drafting}.{animated}"] = adapt_prompt(
                    P.format_rules_text(fmt, drafting=drafting, has_animated=animated)
                )
        out[f"effects_text.{key}"] = adapt_prompt(P.effects_text(fmt))
    return out


def _requests() -> dict[str, str]:
    out: dict[str, str] = {}
    timeline = fixed_request()
    out["timeline"] = P.render_timeline_prompt(timeline)
    out["timeline_compact"] = P.render_timeline_prompt(timeline, compact=True)
    for key in FORMATS:
        request = dataclasses.replace(timeline, video_format=key)
        out[f"timeline.{key}"] = P.render_timeline_prompt(request)
    out["timeline_revision"] = P.render_timeline_prompt(
        dataclasses.replace(
            timeline,
            revision={"notes": "ghi chú", "qc_issues": [], "previous": {}},
            scene_review={"keep_scene_ids": [], "duration": {"target_ms": 20000}},
            storyboard={
                "shots": [
                    {"scene_id": timeline.shortlist[0].scene_id, "role": "hook", "keep": True},
                    {"scene_id": timeline.shortlist[1].scene_id, "role": "food"},
                ]
            },
            campaign_note="đợt mới",
        )
    )
    storyboard = fixed_storyboard_request()
    out["storyboard"] = P.render_storyboard_prompt(storyboard)
    out["storyboard_revision"] = P.render_storyboard_prompt(
        dataclasses.replace(
            storyboard,
            revision={"previous": {}, "shots": [], "note": "đổi"},
            campaign_note="đợt mới",
        )
    )
    out["storyboard.top3"] = P.render_storyboard_prompt(
        dataclasses.replace(storyboard, video_format="top3")
    )
    concept = fixed_concept_request()
    out["concept"] = P.render_concept_prompt(concept)
    out["concept_all_formats"] = P.render_concept_prompt(
        dataclasses.replace(concept, format_options=tuple(FORMATS), campaign_note="đợt mới")
    )
    out["concept_no_formats"] = P.render_concept_prompt(
        dataclasses.replace(concept, format_options=())
    )
    out["concept_brand_story"] = P.render_concept_prompt(
        dataclasses.replace(concept, pillar="brand_story", format_options=())
    )
    idea = fixed_idea_request()
    out["idea"] = P.render_idea_complete_prompt(idea)
    out["idea_revision"] = P.render_idea_complete_prompt(
        dataclasses.replace(
            idea,
            revision={"previous": {}, "note": "đổi"},
            campaign_note="đợt mới",
            format_options=tuple(FORMATS),
        )
    )
    qc = P.EditorialQcRequest(
        timeline={"clips": []},
        beats=({"role": "hook"},),
        pillar="food_craving",
        final_transcript=None,
        technical_report={},
        recent_hooks=("a",),
        storyboard=(),
        video_format="story",
    )
    out["qc"] = P.render_qc_prompt(qc)
    out["qc_no_format"] = P.render_qc_prompt(dataclasses.replace(qc, video_format=None))
    for min_dishes in (0, 3):
        for compact in (False, True):
            out[f"repair.{min_dishes}.{compact}"] = P.render_repair_prompt(
                "gốc", "đáp án", ["lỗi"], min_dishes=min_dishes, compact=compact
            )
    for silent in (False, True):
        for bed in (False, True):
            note = P.AudioPolicyNote(source_audio_kept=not silent, music_bed=bed)
            out[f"audio.{silent}.{bed}"] = adapt_prompt(P.audio_policy_text(note))
    return out


def prompt_corpus(industry: str | None = None) -> dict[str, str]:
    """All texts, keyed by a stable name. The rendered prompts and the formats follow the industry
    in force (settings); `industry` also puts the module-level wordings through the rewrite of
    that industry, the way the code that sends them does."""
    out: dict[str, str] = {}
    out.update({name: rewrite_text(text, industry) for name, text in _constants().items()})
    out.update(_format_texts())
    out.update(_requests())
    return out


def default_settings_texts() -> dict[str, str]:
    """Defaults of the settings that are prompt input or shown text."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    return {"brand_brief": settings.brand_brief, "tiktok_channel_url": settings.tiktok_channel_url}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snapshot(corpus: Mapping[str, str]) -> dict[str, Any]:
    return {name: {"sha256": digest(text), "chars": len(text)} for name, text in corpus.items()}
