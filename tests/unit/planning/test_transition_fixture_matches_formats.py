"""The web fixtures of each video format list the transitions the server really allows it.

`apps/web/src/features/editor/transition/transitionFixtures.ts` writes out `FORMAT_TRANSITION_IDS`
(story, top3, fast_montage) for the vitest tests; this keeps it equal to `FORMATS[key].transitions`
and the API's order (the catalogue order of `TRANSITION_LABELS`). `story` has no zoom."""

import re
from pathlib import Path

import pytest

from vian_studio.planning.formats import FORMATS
from vian_studio.planning.timeline_edit import TRANSITION_LABELS

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "apps"
    / "web"
    / "src"
    / "features"
    / "editor"
    / "transition"
    / "transitionFixtures.ts"
)


def fixture_ids() -> dict[str, list[str]]:
    text = FIXTURE.read_text(encoding="utf-8")
    block = text.split("export const FORMAT_TRANSITION_IDS = {", 1)[1].split("} as const;", 1)[0]
    found: dict[str, list[str]] = {}
    for name, body in re.findall(r"(\w+): \[(.*?)\]", block, flags=re.S):
        found[name] = re.findall(r'"([a-z_0-9]+)"', body)
    return found


@pytest.mark.parametrize("key", ["story", "top3", "fast_montage"])
def test_the_web_fixture_of_a_format_is_what_the_server_allows(key: str) -> None:
    expected = [code for code in TRANSITION_LABELS if code in FORMATS[key].transitions]
    assert fixture_ids()[key] == expected


def test_only_top3_and_fast_montage_have_both_zoom_codes() -> None:
    ids = fixture_ids()
    assert not {"zoom", "zoom_strong"} & set(ids["story"])
    for key in ("top3", "fast_montage"):
        assert {"zoom", "zoom_strong"} <= set(ids[key])
    assert len(ids["story"]) == 13
