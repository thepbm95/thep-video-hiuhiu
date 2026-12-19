"""`known_footage` (what the text timing believes a scene can be read to) is the footage the render
reads (review of the long dissolve): only the dark the render HOLDS (`hold_ms`, a stray
frame) is cut off; a soft fade at the end of the file is read and only warned about."""

from vian_studio.planning.cut_fix import SceneCutFacts, scene_cut_facts
from vian_studio.planning.text_timing import known_footage
from vian_studio.rendering.edge_black import EdgeDark


def test_a_soft_fade_at_the_end_of_the_file_is_still_footage() -> None:
    # a file of 4000 ms that ends in a 500 ms fade (not held): the render reads all of it
    fade = SceneCutFacts("src", 0, 4_000, 4_000, tail_dark_ms=500)
    assert known_footage({"a": fade}) == {"a": 4_000}
    # ... while the cut fixes still keep their clear picture away from it
    assert fade.read_bounds()[1] == 3_500


def test_a_held_stray_frame_at_the_end_is_not_footage() -> None:
    held = SceneCutFacts("src", 0, 4_000, 4_000, tail_dark_ms=100, tail_hold_ms=100)
    assert known_footage({"a": held}) == {"a": 3_900}


def test_the_facts_of_a_scene_keep_the_held_dark_apart_from_the_soft_fade() -> None:
    class Row:  # the fields `scene_cut_facts` reads of the scene and its source
        pass

    source = Row()
    source.id = "src"  # type: ignore[attr-defined]
    source.duration_ms = 4_000  # type: ignore[attr-defined]
    source.origin = "phone"  # type: ignore[attr-defined]
    source.extracted_meta = {  # type: ignore[attr-defined]
        "edge_dark": {
            "version": 1,
            "head_hard_ms": 0,
            "tail_hard_ms": 34,
            "head_soft_ms": 600,
            "tail_soft_ms": 467,
        }
    }
    scene = Row()
    scene.start_ms, scene.end_ms = 0, 4_000  # type: ignore[attr-defined]
    scene.quality_scores = {}  # type: ignore[attr-defined]
    scene.cut_profile = None  # type: ignore[attr-defined]
    facts = scene_cut_facts(scene, source)  # type: ignore[arg-type]
    assert (facts.head_dark_ms, facts.tail_dark_ms) == (600, 467)
    assert (facts.head_hold_ms, facts.tail_hold_ms) == (0, 34)
    assert known_footage({"a": facts}) == {"a": 3_966}
    assert EdgeDark(0, 34, 600, 467).tail_soft_ms == 467
