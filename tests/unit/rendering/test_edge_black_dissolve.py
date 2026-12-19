"""Late fault of the long dissolve (review of 8e4c2fe): the footage a dissolve reads past its
clip counts for the warnings about a source file's dark edge."""

from tests.unit.rendering.test_filtergraph import build as build_plan
from tests.unit.rendering.test_filtergraph import draft_and_assets
from tests.unit.rendering.test_threejs_graph import FPS, builder, layers_for, with_3d

from vian_studio.rendering.edge_black import SceneEdges, render_edge_warnings, scene_use_warnings
from vian_studio.rendering.filtergraph import RenderAssets

EDGES = SceneEdges(
    file_end=4000, lead=0, tail=0, soft_head=0, soft_tail=500, readable_from=0, readable_until=4000
)


def test_the_footage_a_dissolve_reads_past_its_clip_is_checked_for_a_dark_ending() -> None:
    uses = [("clip 0", 1000, 3000)]  # ends 500 ms before the file's last 500 ms fade
    assert scene_use_warnings("sc1", uses, EDGES) == []
    assert scene_use_warnings("sc1", uses, EDGES, {"clip 0": 1000}) == [
        "edge_dark_read: sc1 ending 500"
    ]
    assert scene_use_warnings("sc1", uses, EDGES, {"clip 0": 400}) == []  # stops before the fade


def test_a_panel_keeps_to_its_source_out_and_the_read_is_never_past_the_scene() -> None:
    panel = [("clip 0 panel", 1000, 3000)]
    assert scene_use_warnings("sc1", panel, EDGES, {"clip 0": 1000}) == []
    short = SceneEdges(4000, 0, 0, 0, 500, 0, 3200)  # the scene is readable to 3200 only
    assert scene_use_warnings("sc1", [("clip 0", 1000, 3000)], short, {"clip 0": 1000}) == []


def test_a_message_is_given_once_however_many_uses_read_it() -> None:
    uses = [("clip 0", 1000, 3000), ("clip 2", 1500, 3000)]
    found = scene_use_warnings("sc1", uses, EDGES, {"clip 0": 1000, "clip 2": 1000})
    assert found == ["edge_dark_read: sc1 ending 500"]


# ------------------------------------------------------------------ the joins the graph really has
def test_the_warning_reads_the_overlaps_of_the_graph_not_the_planned_ones() -> None:
    uses = {"sc1": [("clip 0", 1000, 3000)]}
    edges = {"sc1": EDGES}
    assert render_edge_warnings(uses, edges, [400, 0]) == []
    assert render_edge_warnings(uses, edges, [1533, 0]) == ["edge_dark_read: sc1 ending 500"]
    assert render_edge_warnings(uses, edges, []) == []  # nothing known: only what the clip plans


def three_d_plan(effect: str, dissolve_into: int = 2) -> tuple[int, ...]:
    """The overlaps of a plan whose clip 2 is a dissolve with a drawn 3D transition `effect`
    (and, for `dissolve_into`, the overlaps of the same clips without the 3D one)."""
    draft, assets = draft_and_assets()
    marked = with_3d(draft, transition_out={"2": "dissolve"}, transition_3d={"2": effect})
    on = builder(render_threejs=True)
    sites, _ = on.threejs_sites(marked, assets, FPS)
    assert [s.effect for s in sites if s.kind == "transition"] == [effect]
    layers = layers_for([s for s in sites if s.kind == "transition"])
    plan = build_plan(on, marked, RenderAssets(**{**assets.__dict__, "threejs": layers}))
    return plan.overlaps


def test_the_plan_carries_the_overlap_of_a_drawn_3d_transition() -> None:
    plain = build_plan(builder(), *draft_and_assets()).overlaps
    curl, shatter = three_d_plan("curl"), three_d_plan("shatter")
    assert len(curl) == len(shatter) == len(plain)
    assert curl[2] != shatter[2]  # each 3D transition has its own window
    assert curl[2] > 1000 > shatter[2]  # curl reads more than the dissolve, shatter less
