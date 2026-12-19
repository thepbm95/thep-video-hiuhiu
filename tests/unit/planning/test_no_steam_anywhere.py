"""The hot steam is gone from everything the AI reads and from the settings (user 2026-12-19,
59927f9 + the merge of the B4 / industry lanes): no prompt of any video format says steam, hot
vapour or smoke; the 3D suggestion never offers it; the general industry has no switch for it; the
Blender steam loop of lane B4 is gone. What stays is what 59927f9 keeps: a stored draft that
carries `steam` still validates and is read, and the old drawing code is untouched."""

import dataclasses
import importlib.util
import re
from pathlib import Path

import pytest
from tests.unit.planning.test_effect_block_compact import request_with
from tests.unit.planning.test_prompt_budget import fixed_request

from vian_studio.config import Settings
from vian_studio.planning import suggest_3d
from vian_studio.planning.formats import FORMATS
from vian_studio.planning.prompts import (
    EFFECT_RULES,
    effects_text,
    format_rules_text,
    render_timeline_prompt,
    storyboard_allow_text,
)
from vian_studio.planning.suggest_3d import EFFECTS

ROOT = Path(__file__).resolve().parents[3]
STEAM_WORDS = re.compile(r"steam|hơi nóng|khói", re.IGNORECASE)


def static_text(prompt: str) -> str:
    """The words of the prompt without the data blocks (the fixed request's concept and scenes are
    test data and may say anything)."""
    return re.sub(r"<<<DATA name=(\w+)>>>.*?<<<END DATA \1>>>", "", prompt, flags=re.S)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("key", sorted(FORMATS))
@pytest.mark.parametrize("looks", [0, 6])
def test_no_timeline_prompt_of_any_format_says_steam(key: str, compact: bool, looks: int) -> None:
    request = request_with(looks)[0] if looks else fixed_request()
    prompt = render_timeline_prompt(dataclasses.replace(request, video_format=key), compact=compact)
    found = STEAM_WORDS.findall(static_text(prompt))
    assert not found, (key, compact, looks, found)


@pytest.mark.parametrize("key", sorted(FORMATS))
def test_the_format_rules_effects_and_storyboard_lists_say_no_steam(key: str) -> None:
    fmt = FORMATS[key]
    for text in (
        format_rules_text(fmt),
        effects_text(fmt),
        storyboard_allow_text(fmt),
        EFFECT_RULES,
    ):
        assert not STEAM_WORDS.search(text), (key, STEAM_WORDS.findall(text))


def test_even_a_format_object_with_steam_set_never_makes_the_prompt_say_it() -> None:
    forced = dataclasses.replace(FORMATS["story"], steam=True)
    assert not STEAM_WORDS.search(effects_text(forced))


def test_the_3d_suggestion_never_offers_steam() -> None:
    assert "steam3" not in EFFECTS
    row = suggest_3d._prompt([{"index": 0, "can": ["spark3"]}], 2)  # noqa: SLF001
    assert not STEAM_WORDS.search(row)
    assert not hasattr(suggest_3d, "steam_allowed")  # the industry switch is gone


def test_the_general_industry_has_no_steam_switch_and_the_env_var_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIAN_STEAM_IN_GENERAL", "true")
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert "steam_in_general" not in Settings.model_fields
    assert not hasattr(settings, "steam_in_general")
    assert settings.render_steam is False  # nothing is drawn, general or food


def test_the_blender_steam_loop_of_lane_b4_is_gone() -> None:
    assert importlib.util.find_spec("vian_studio.rendering.overlay_library") is None
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "STEAM_IN_GENERAL" not in example


def test_a_stored_draft_that_carries_steam_is_still_read() -> None:
    from vian_studio.planning.schemas import VideoClip

    assert "steam" in VideoClip.model_fields and "steam_open_ms" in VideoClip.model_fields
