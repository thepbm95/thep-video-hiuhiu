"""Industry general plans no Flow scene: the suggestion is dropped and said so (`flow_off_general`),
no prompt mentions Flow, and the coverage offers leave "Tạo bằng AI Flow" out. Food is unchanged."""

import pytest
from tests.unit.planning.test_prompt_budget import (
    fixed_concept_request,
    fixed_idea_request,
    fixed_request,
    fixed_storyboard_request,
)
from tests.unit.test_industry import FOOD_WORD

from vian_studio import industry
from vian_studio.api.routes.storyboard import COVERAGE_OFFERS, coverage_view
from vian_studio.config import get_settings
from vian_studio.planning import prompts as P
from vian_studio.planning.schemas import (
    FLOW_OFF_GENERAL_WARNING,
    IdeaDraft,
    _cut_suggestions,
)

FLOW = {"kind": "flow", "value": "Cận cảnh mở hộp", "reason": "Kho chưa có cảnh này."}
THREEJS = {"kind": "threejs", "value": "swirl", "reason": "Chuyển mượt."}


@pytest.fixture
def general(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _food_unless_general(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("VIAN_INDUSTRY", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_flow_is_allowed_in_food_and_not_in_general() -> None:
    assert industry.flow_allowed() and industry.flow_allowed("food")
    assert not industry.flow_allowed("general")


def test_a_storyboard_shot_keeps_its_flow_suggestion_in_food() -> None:
    shot = {"suggestions": [dict(FLOW), dict(THREEJS)]}
    notes: list[str] = []
    _cut_suggestions(2, shot, notes)
    assert [item["kind"] for item in shot["suggestions"]] == ["flow", "threejs"]
    assert notes == []


def test_a_storyboard_shot_drops_its_flow_suggestion_in_general(general: None) -> None:
    shot = {"suggestions": [dict(FLOW), dict(THREEJS)]}
    notes: list[str] = []
    _cut_suggestions(2, shot, notes)
    assert [item["kind"] for item in shot["suggestions"]] == ["threejs"]
    assert notes == ["flow_off_general:shot_2"]


def test_an_idea_drops_its_flow_suggestion_in_general_and_says_so(general: None) -> None:
    out = IdeaDraft._cut_unknown_suggestions({"suggestions": [dict(FLOW), dict(THREEJS)]})
    assert [item["kind"] for item in out["suggestions"]] == ["threejs"]
    assert out["warnings"] == [FLOW_OFF_GENERAL_WARNING]
    assert FLOW_OFF_GENERAL_WARNING.startswith("flow_off_general: ")


def test_an_idea_keeps_its_flow_suggestion_in_food() -> None:
    out = IdeaDraft._cut_unknown_suggestions({"suggestions": [dict(FLOW), dict(THREEJS)]})
    assert [item["kind"] for item in out["suggestions"]] == ["flow", "threejs"]
    assert "warnings" not in out


def test_no_general_prompt_mentions_flow(general: None) -> None:
    prompts = [
        P.render_timeline_prompt(fixed_request()),
        P.render_timeline_prompt(fixed_request(), compact=True),
        P.render_storyboard_prompt(fixed_storyboard_request()),
        P.render_concept_prompt(fixed_concept_request()),
        P.render_idea_complete_prompt(fixed_idea_request()),
        P.system_prompt(),
    ]
    for prompt in prompts:
        assert not FOOD_WORD.search(industry.adapt_prompt(prompt).split("<<<DATA")[0])
        assert "Flow" not in "".join(P_text for P_text in _outside(prompt))


def _outside(prompt: str) -> list[str]:
    from tests.helpers.industry_prompts import outside_data

    return [outside_data(prompt)]


def test_food_prompts_still_talk_about_flow() -> None:
    assert "Flow" in P.STORYBOARD_RULE and "Flow" in P.IDEA_COMPLETE_RULE


def _raw_coverage() -> dict[str, object]:
    return {
        "ok": False,
        "covered": [],
        "missing": [
            {
                "shot_index": 0,
                "description": "cận cảnh",
                "shot_query": "cận cảnh",
                "reason": "no_match",
            }
        ],
    }


def test_coverage_offers_include_flow_in_food() -> None:
    view = coverage_view({"coverage": _raw_coverage()})
    assert view is not None
    assert [o.action for o in view.offers] == [o.action for o in COVERAGE_OFFERS]


def test_coverage_offers_leave_flow_out_in_general(general: None) -> None:
    view = coverage_view({"coverage": _raw_coverage()})
    assert view is not None
    assert [o.action for o in view.offers] == ["upload", "animated", "edit_idea"]
