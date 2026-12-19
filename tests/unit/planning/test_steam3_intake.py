"""The hot-steam 3D effect (steam3) is off: the storyboard and the idea completion cut it from what
the AI answers, as they cut an unknown code; every other approved code is kept. The set of codes a
saved draft may carry (THREEJS_CODES) still knows it."""

from tests.unit.planning.test_storyboard_schema import board, ctx, shot, suggestion
from tests.unit.planning.test_user_idea import CTX, draft_data

from vian_studio.planning.schemas import (
    PROPOSED_THREEJS_CODES,
    THREEJS_CODES,
    IdeaDraft,
    StoryboardDraft,
    validate_output,
)


def test_the_proposed_codes_are_the_approved_ones_without_steam3() -> None:
    assert "steam3" in THREEJS_CODES  # a saved draft may still carry it
    assert set(PROPOSED_THREEJS_CODES) == set(THREEJS_CODES) - {"steam3"}


def test_the_storyboard_cuts_a_steam3_suggestion_and_keeps_the_others() -> None:
    draft = validate_output(
        StoryboardDraft,
        board(
            shot(
                1,
                suggestions=[
                    suggestion(value="steam3"),
                    suggestion(value="Steam3"),
                    suggestion(value="curl"),
                ],
            ),
            shot(2),
        ),
        ctx(),
    )
    assert [(s.kind, s.value) for s in draft.shots[0].suggestions] == [("threejs", "curl")]
    assert any(note.startswith("suggestion_unknown:shot_0:") for note in draft.trimmed)


def test_the_idea_completion_cuts_a_steam3_suggestion_and_keeps_the_others() -> None:
    data = draft_data(
        suggestions=[
            {"kind": "threejs", "value": "steam3", "reason": "Hơi nóng bốc lên"},
            {"kind": "threejs", "value": "sparks2", "reason": "Tia lửa theo nhịp đảo"},
        ]
    )
    idea = validate_output(IdeaDraft, data, CTX)
    assert [(s.kind, s.value) for s in idea.suggestions] == [("threejs", "sparks2")]


def test_a_stored_storyboard_is_read_with_its_steam3_suggestion_in_place() -> None:
    """No planning context = a stored board being read: it keeps every suggestion where it was
    saved, so the index the web sends back is the stored one."""
    draft = StoryboardDraft.model_validate(
        board(
            shot(1, suggestions=[suggestion(value="steam3"), suggestion(value="curl")]),
            shot(2),
        )
    )
    assert [s.value for s in draft.shots[0].suggestions] == ["steam3", "curl"]
    assert not any(note.startswith("suggestion_unknown") for note in draft.trimmed)
