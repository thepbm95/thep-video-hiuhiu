"""A plan of another industry does not keep the stickers of the food trade, and a detected box is
named in the wording of the industry it is asked for (B5, decision 16, 56)."""

from tests.unit.planning.test_house_rules import FIRST_MOVES, story, tune

from vian_studio.intelligence.regions import RegionBox
from vian_studio.planning.effects import apply_house_rules
from vian_studio.planning.formats import FORMATS


def sticker_timeline(kind: str):  # type: ignore[no-untyped-def]
    draft = story(tune(FIRST_MOVES))
    clips = list(draft.timeline.tracks.video)
    clips[2] = clips[2].model_copy(update={"sticker": kind})
    return draft.timeline.model_copy(
        update={"tracks": draft.timeline.tracks.model_copy(update={"video": clips})}
    )


def stickers(timeline) -> list[str]:  # type: ignore[no-untyped-def]
    return [clip.sticker for clip in timeline.tracks.video]


def test_general_swaps_a_food_sticker_for_the_neutral_one_and_says_so() -> None:
    for kind in ("yum", "drool"):
        timeline, fixes = apply_house_rules(
            sticker_timeline(kind), FORMATS["story"], food_stickers_ok=False
        )
        assert stickers(timeline)[2] == "sparkle"
        assert fixes.count("general_sticker_swapped:clip_2") == 1


def test_general_keeps_the_other_stickers() -> None:
    for kind in ("fire", "heart", "sparkle", "wow"):
        timeline, fixes = apply_house_rules(
            sticker_timeline(kind), FORMATS["story"], food_stickers_ok=False
        )
        assert stickers(timeline)[2] == kind
        assert not any("general_sticker" in code for code in fixes)


def test_food_keeps_every_sticker() -> None:
    for kind in ("yum", "drool"):
        timeline, fixes = apply_house_rules(
            sticker_timeline(kind), FORMATS["story"], food_stickers_ok=True
        )
        assert stickers(timeline)[2] == kind
        assert not any("general_sticker" in code for code in fixes)


def test_the_swapped_sticker_still_meets_the_caps() -> None:
    draft = story(tune(FIRST_MOVES))
    clips = [c.model_copy(update={"sticker": "yum"}) for c in draft.timeline.tracks.video[:4]]
    clips += list(draft.timeline.tracks.video[4:])
    timeline = draft.timeline.model_copy(
        update={"tracks": draft.timeline.tracks.model_copy(update={"video": clips})}
    )
    out, fixes = apply_house_rules(timeline, FORMATS["story"], food_stickers_ok=False)
    assert sum(1 for s in stickers(out) if s != "none") <= 2
    assert sum(code.startswith("general_sticker_swapped") for code in fixes) == 4


def test_a_box_is_named_for_the_industry_it_is_asked_for() -> None:
    wok = RegionBox("wok", (0, 0, 1, 1), 0.5)
    assert wok.label_for("food") == "chảo"
    assert wok.label_for("general") == "vật chính"
    assert wok.to_json("general")["label_vi"] == "vật chính"
    assert wok.to_json("food")["label_vi"] == "chảo"
    person = RegionBox("person", (0, 0, 1, 1), 0.5)
    assert person.label_for("general") == "người"
