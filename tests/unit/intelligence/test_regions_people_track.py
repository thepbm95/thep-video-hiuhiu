"""The track pass (B1b rounds 7-8): `regions["people_track"]` and `regions["track_cuts_ms"]`.

The detector, the motion pass, the frame grab and the cut finder are fakes: no model, no ffmpeg.
The main pass looks at the middle keyframe only; the track pass looks at EVERY keyframe and at the
frame halfway between each two of them for faces, people and things, and finds the cuts of the clip.
"""

import itertools
import uuid
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy.orm import Session, sessionmaker
from tests.helpers.scenes import add_scene, add_source, make_factory, make_settings

from vian_studio.config import Settings
from vian_studio.intelligence.regions import (
    HAND_MIN_SCORES,
    TRACK_PROMPTS,
    TRACK_VERSION,
    RegionBox,
    RegionsStage,
    SceneRegions,
    TrackFrame,
    people_tracked,
    select_track_targets,
    start_background_track,
    track_points,
)
from vian_studio.intelligence.regions_backfill import run_people_track
from vian_studio.models import Scene, SourceVideo

CURRENT = "owlv2-test"


class FakeDetector:
    version = CURRENT
    model_id = "fake/owlv2"

    def __init__(self, by_name: dict[str, list[RegionBox]] | None = None) -> None:
        self.by_name = by_name or {}
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def detect(self, image: Path, prompts: Any) -> list[RegionBox]:
        self.calls.append((image.name, tuple(prompts)))
        return list(self.by_name.get(image.name, self.by_name.get("*", [])))


class FakeMedia:
    """A frame grab that writes a file named after the moment, and a cut finder with set cuts."""

    def __init__(self, cuts: list[float] | None = None, fail: bool = False) -> None:
        self.cuts = cuts or []
        self.fail = fail
        self.grabs: list[tuple[float, tuple[int, int]]] = []

    def frame(self, video: Path, at_s: float, size: tuple[int, int], dest: Path) -> None:
        if self.fail:
            raise RuntimeError("no frame")
        self.grabs.append((round(at_s, 3), size))
        dest.write_bytes(b"png")

    def find_cuts(self, video: Path, start_s: float, duration_s: float) -> list[float]:
        return list(self.cuts)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path, import_regions=True, regions_version=CURRENT)


@pytest.fixture
def factory(settings: Settings) -> sessionmaker[Session]:
    return make_factory(settings)


def _regions(factory: sessionmaker[Session], scene_id: uuid.UUID) -> Any:
    with factory() as session:
        return session.get(Scene, scene_id).regions  # type: ignore[union-attr]


def _set(factory: sessionmaker[Session], scene_id: uuid.UUID, data: Any) -> None:
    with factory() as session:
        session.get(Scene, scene_id).regions = data  # type: ignore[union-attr]
        session.commit()


def _main(scene_id: uuid.UUID) -> dict[str, Any]:
    return {"version": CURRENT, "keyframe": f"scenes/{scene_id}/keyframe_02.webp", "boxes": []}


def _stage(
    settings: Settings, factory: sessionmaker[Session], detector: FakeDetector, media: FakeMedia
) -> RegionsStage:
    return RegionsStage(
        settings, factory, detector, motion=lambda *_a, **_k: None,
        frame=media.frame, cuts=media.find_cuts,
    )  # fmt: skip


def _scene(settings: Settings, factory: sessionmaker[Session], keyframes: int = 3) -> uuid.UUID:
    source_id = add_source(settings, factory)
    scene_id = add_scene(
        settings, factory, source_id, start_ms=1_000, end_ms=9_000, keyframes=keyframes
    )
    for index in range(1, keyframes + 1):  # real pictures: the pass reads their size
        Image.new("RGB", (27, 48), (10, 10, 10)).save(
            settings.data_root / f"scenes/{scene_id}/keyframe_0{index}.webp"
        )
    video = settings.data_root / "originals" / f"{source_id}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"mp4")
    with factory() as session:
        source = session.get(SourceVideo, source_id)
        assert source is not None
        source.file_path = f"originals/{source_id}.mp4"
        session.commit()
    return scene_id


def test_the_track_survives_a_round_trip_and_old_documents_still_read() -> None:
    frame = TrackFrame(
        "k1.webp", 0,
        faces=(RegionBox("face", (0.1, 0.1, 0.2, 0.2), 0.5),),
        people=(RegionBox("person", (0.0, 0.1, 0.4, 0.9), 0.7),),
        things=(RegionBox("cake", (0.2, 0.5, 0.8, 0.7), 0.6),),
    )  # fmt: skip
    between = TrackFrame("", 2000)
    regions = SceneRegions(
        version="v", keyframe="k2.webp", people_track=(frame, between), track_cuts_ms=(2050,)
    )
    again = SceneRegions.from_json(regions.to_json())
    assert again.people_track == (frame, between) and again.track_cuts_ms == (2050,)
    assert [f.key for f in again.people_track] == ["k1.webp", "@2000"]
    old = SceneRegions.from_json({"version": "v", "keyframe": "k", "boxes": []})
    assert old.people_track == () and old.track_cuts_ms is None
    assert "people_track" not in old.to_json() and "track_cuts_ms" not in old.to_json()
    empty = SceneRegions(version="v", keyframe="k", track_cuts_ms=())
    assert empty.to_json()["track_cuts_ms"] == []  # looked for cuts, found none


def test_the_points_of_a_scene_are_its_keyframes_and_the_frames_between() -> None:
    names = ("a", "b", "c")
    assert track_points(names, 8_000) == [
        ("a", 0), ("@2000", 2000), ("b", 4000), ("@6000", 6000), ("c", 8000)
    ]  # fmt: skip
    assert track_points(("only",), 5_000) == [("only", 0)]
    assert track_points((), 5_000) == []


def test_the_pass_asks_for_every_moment_and_stores_people_things_and_cuts(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    scene_id = _scene(settings, factory)
    _set(factory, scene_id, _main(scene_id))
    detector = FakeDetector(
        {
            "keyframe_01.webp": [
                RegionBox("person", (0.3, 0.2, 0.6, 0.9), 0.4),
                RegionBox("person", (0.0, 0.0, 0.1, 0.1), 0.2),  # under the person floor
                RegionBox("face", (0.4, 0.2, 0.5, 0.3), 0.3),
                RegionBox("cake", (0.1, 0.5, 0.8, 0.7), 0.5),
                RegionBox("cake", (0.0, 0.0, 0.1, 0.1), 0.2),  # under the thing floor
                RegionBox("wok", (0.4, 0.5, 0.9, 0.9), 0.9),  # not asked for: never kept
            ],
            "sweep_2000.png": [RegionBox("person", (0.5, 0.2, 0.9, 0.9), 0.6)],
        }
    )
    media = FakeMedia(cuts=[2.05, 2.2, 5.0])
    targets = select_track_targets(factory, CURRENT)
    assert [t.scene_id for t in targets] == [scene_id]
    result = _stage(settings, factory, detector, media).run_people_track(targets)
    assert (result.scenes, result.tracked, result.skipped) == (1, 1, 0)
    assert sorted(name for name, _ in detector.calls) == [
        "keyframe_01.webp", "keyframe_02.webp", "keyframe_03.webp",
        "sweep_2000.png", "sweep_6000.png",
    ]  # fmt: skip
    assert {prompts for _, prompts in detector.calls} == {TRACK_PROMPTS}
    assert [at for at, _ in media.grabs] == [3.0, 7.0]  # scene start 1 s + 2 s and + 6 s
    data = _regions(factory, scene_id)
    assert data["keyframe"].endswith("keyframe_02.webp") and data["boxes"] == []
    track = {e["keyframe"].rsplit("/", 1)[-1] or f"@{e['at_ms']}": e for e in data["people_track"]}
    assert set(track) == {
        "keyframe_01.webp",
        "@2000",
        "keyframe_02.webp",
        "@6000",
        "keyframe_03.webp",
    }
    first = track["keyframe_01.webp"]
    assert first["at_ms"] == 0
    assert [b["score"] for b in first["people"]] == [0.4]
    assert [b["score"] for b in first["faces"]] == [0.3]
    assert [(b["label"], b["score"]) for b in first["things"]] == [("cake", 0.5)]
    assert [b["score"] for b in track["@2000"]["people"]] == [0.6]
    assert track["keyframe_03.webp"]["people"] == [] and track["keyframe_03.webp"]["things"] == []
    assert data["track_cuts_ms"] == [2050, 2200, 5000]
    assert people_tracked(data, [f"scenes/{scene_id}/keyframe_0{i}.webp" for i in (1, 2, 3)], 8_000)
    assert select_track_targets(factory, CURRENT) == []  # nothing is asked twice


def test_only_scenes_of_the_current_version_not_yet_tracked_are_selected(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    fresh = _scene(settings, factory)
    old = _scene(settings, factory)
    done = _scene(settings, factory)
    nothing = _scene(settings, factory)
    _set(factory, fresh, _main(fresh))
    _set(factory, old, {**_main(old), "version": "owlv2-old"})
    _set(
        factory,
        done,
        {**_main(done), "people_track": [], "track_cuts_ms": [], "track_version": TRACK_VERSION},
    )
    round7 = _scene(settings, factory)  # looked at by the round-7 pass: people only, no cuts
    _set(factory, round7, {**_main(round7), "people_track": []})
    round8 = _scene(settings, factory)  # round 8: cuts, but hands and gloves were never asked for
    _set(factory, round8, {**_main(round8), "people_track": [], "track_cuts_ms": []})
    assert nothing
    got = {t.scene_id for t in select_track_targets(factory, CURRENT)}
    assert got == {fresh, round7, round8}


def test_a_missing_picture_or_a_failed_grab_skips_the_scene_and_writes_nothing(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    lost = _scene(settings, factory)
    _set(factory, lost, _main(lost))
    (settings.data_root / f"scenes/{lost}/keyframe_03.webp").unlink()
    result = _stage(settings, factory, FakeDetector(), FakeMedia()).run_people_track(
        select_track_targets(factory, CURRENT)
    )
    assert (result.tracked, result.skipped) == (0, 1)
    assert "people_track" not in _regions(factory, lost)
    broken = _scene(settings, factory)
    _set(factory, broken, _main(broken))
    stage = _stage(settings, factory, FakeDetector(), FakeMedia(fail=True))
    targets = [t for t in select_track_targets(factory, CURRENT) if t.scene_id == broken]
    result = stage.run_people_track(targets)
    assert (result.tracked, result.skipped) == (0, 1)
    data = _regions(factory, broken)
    assert "people_track" not in data and "track_cuts_ms" not in data


def select_targets_of(factory: sessionmaker[Session]) -> list[Any]:
    from vian_studio.intelligence.regions import select_targets

    return select_targets(factory, CURRENT)


def test_the_import_pass_no_longer_tracks_inline_it_only_detects_the_middle_keyframe(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    scene_id = _scene(settings, factory)
    detector = FakeDetector({"keyframe_02.webp": [RegionBox("person", (0.2, 0.2, 0.6, 0.9), 0.5)]})
    media = FakeMedia()
    _stage(settings, factory, detector, media).run_targets(select_targets_of(factory))
    data = _regions(factory, scene_id)
    assert len(data["people"]) == 1 and "people_track" not in data
    assert [name for name, _ in detector.calls] == ["keyframe_02.webp"] and media.grabs == []


def _with_regions(factory: sessionmaker[Session], scene_id: uuid.UUID, **extra: Any) -> None:
    _set(factory, scene_id, {**_main(scene_id), **extra})


def test_the_background_track_is_queued_for_scenes_with_a_person_or_a_dish_only(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    person = _scene(settings, factory)
    dish = _scene(settings, factory)
    plain = _scene(settings, factory)
    done = _scene(settings, factory)
    box = {"label": "bowl", "box": [0.1, 0.1, 0.5, 0.5], "score": 0.6}
    _with_regions(factory, person, people=[{"label": "person", "box": [0, 0, 1, 1], "score": 0.5}])
    _with_regions(factory, dish, boxes=[box])
    _with_regions(factory, plain)
    _with_regions(
        factory, done, boxes=[box], people_track=[], track_cuts_ms=[], track_version=TRACK_VERSION
    )
    got = {t.scene_id for t in select_track_targets(factory, CURRENT, needs_subject=True)}
    assert got == {person, dish}
    everything = {t.scene_id for t in select_track_targets(factory, CURRENT)}
    assert everything == {person, dish, plain}  # the backfill command looks at all of them


def test_the_background_track_runs_after_the_import_in_its_own_thread_and_never_raises(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    scene_id = _scene(settings, factory)
    _with_regions(
        factory, scene_id, boxes=[{"label": "pot", "box": [0, 0, 0.5, 0.5], "score": 0.7}]
    )
    started: list[Any] = []
    detector = FakeDetector()

    def build(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:
        return _stage(settings, factory, detector, FakeMedia())

    queued = start_background_track(
        settings, factory, uuid_of_source(factory, scene_id), build, pause_s=0.0,
        start=started.append,
    )  # fmt: skip
    assert queued == 1 and detector.calls == []  # nothing ran yet: the import is not held up
    assert "people_track" not in _regions(factory, scene_id)
    started[0]()  # the background thread's body
    assert people_tracked_row(factory, scene_id)

    def broken(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:
        raise RuntimeError("no model")

    other = _scene(settings, factory)
    _with_regions(factory, other, boxes=[{"label": "pot", "box": [0, 0, 0.5, 0.5], "score": 0.7}])
    later: list[Any] = []
    start_background_track(
        settings, factory, uuid_of_source(factory, other), broken, start=later.append
    )
    later[0]()  # a failing stage is logged, never raised into the thread


def uuid_of_source(factory: sessionmaker[Session], scene_id: uuid.UUID) -> uuid.UUID:
    with factory() as session:
        scene = session.get(Scene, scene_id)
        assert scene is not None
        return scene.source_video_id


def people_tracked_row(factory: sessionmaker[Session], scene_id: uuid.UUID) -> bool:
    with factory() as session:
        scene = session.get(Scene, scene_id)
        assert scene is not None
        return people_tracked(scene.regions, scene.keyframes, scene.end_ms - scene.start_ms)


def test_a_scene_not_tracked_yet_is_not_tracked_for_m8_and_the_version_counts() -> None:
    names = ("a", "b", "c")
    full = {
        "people_track": [{"keyframe": k if not k.startswith("@") else "", "at_ms": t}
                         for k, t in track_points(names, 8_000)],
        "track_cuts_ms": [],
    }  # fmt: skip
    assert not people_tracked(full, names, 8_000)  # no track_version
    assert not people_tracked({**full, "track_version": TRACK_VERSION - 1}, names, 8_000)
    assert people_tracked({**full, "track_version": TRACK_VERSION}, names, 8_000)


def test_hands_and_gloves_are_stored_with_the_people_above_their_own_floors(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    scene_id = _scene(settings, factory)
    _with_regions(factory, scene_id)
    keep = HAND_MIN_SCORES["hand"] + 0.02
    weak_hand = HAND_MIN_SCORES["hand"] - 0.02
    weak_glove = HAND_MIN_SCORES["glove"] - 0.02
    detector = FakeDetector(
        {
            "keyframe_01.webp": [
                RegionBox("hand", (0.1, 0.5, 0.3, 0.7), keep),
                RegionBox("hand", (0.5, 0.5, 0.7, 0.7), weak_hand),
                RegionBox("glove", (0.1, 0.1, 0.3, 0.3), HAND_MIN_SCORES["glove"] + 0.01),
                RegionBox("glove", (0.6, 0.1, 0.8, 0.3), weak_glove),
            ]
        }
    )
    _stage(settings, factory, detector, FakeMedia()).run_people_track(
        select_track_targets(factory, CURRENT)
    )
    first = next(e for e in _regions(factory, scene_id)["people_track"] if e["at_ms"] == 0)
    assert sorted(b["label"] for b in first["people"]) == ["glove", "hand"]  # kept off like people
    assert first["faces"] == [] and first["things"] == []
    assert any("a photo of a hand" in p for p in TRACK_PROMPTS)
    assert any("a photo of a glove" in p for p in TRACK_PROMPTS)


def test_the_index_job_queues_the_track_pass_and_it_finishes_in_the_background(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    import time
    import types

    from vian_studio.intelligence.indexing import _run_regions

    scene_id = _scene(settings, factory)
    detector = FakeDetector({"keyframe_02.webp": [RegionBox("person", (0.2, 0.2, 0.6, 0.9), 0.5)]})
    stage = _stage(settings, factory, detector, FakeMedia())
    ctx = types.SimpleNamespace(settings=settings, session_factory=factory)
    out = _run_regions(ctx, uuid_of_source(factory, scene_id), lambda _s, _f: stage)  # type: ignore[arg-type]
    assert out["regions"]["detected"] == 1 and out["people_track_queued"] == 1
    for _ in range(100):  # the pass is a daemon thread: the job did not wait for it
        if people_tracked_row(factory, scene_id):
            break
        time.sleep(0.1)
    assert people_tracked_row(factory, scene_id)


# ---- the background and the nights of the backfill ---------------------------------------------


def _three(settings: Settings, factory: sessionmaker[Session]) -> list[uuid.UUID]:
    ids = [_scene(settings, factory) for _ in range(3)]
    for scene_id in ids:
        _with_regions(factory, scene_id)
    return ids


class BreaksOn:
    """A detector that raises on the n-th scene (a crash, or the power going off)."""

    version = CURRENT
    model_id = "fake/owlv2"

    def __init__(self, scenes_before: int) -> None:
        self.budget = scenes_before * 5
        self.calls = 0

    def detect(self, image: Path, prompts: Any) -> list[RegionBox]:
        self.calls += 1
        if self.calls > self.budget:
            raise KeyboardInterrupt("stopped in the middle of a scene")
        return []


def test_the_backfill_resumes_where_it_stopped_and_never_redoes_a_finished_scene(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    ids = _three(settings, factory)
    lines: list[str] = []
    crash = BreaksOn(scenes_before=1)

    def build_crashing(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:
        return RegionsStage(
            settings, factory, crash, motion=lambda *_a, **_k: None,  # type: ignore[arg-type]
            frame=FakeMedia().frame, cuts=FakeMedia().find_cuts,
        )  # fmt: skip

    stopped = run_people_track(
        settings, factory=factory, stage_factory=build_crashing, report=lines.append,
        server_running=lambda _s: False,
    )  # fmt: skip
    assert stopped == 1 and "chạy lại" in lines[-1]
    done = [i for i in ids if people_tracked_row(factory, i)]
    assert len(done) == 1  # the scene that finished is kept; the one that broke wrote nothing
    detector = FakeDetector()
    media = FakeMedia()

    def build(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:
        return _stage(settings, factory, detector, media)

    code = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append,
        server_running=lambda _s: False,
    )  # fmt: skip
    assert code == 0 and all(people_tracked_row(factory, i) for i in ids)
    assert len(detector.calls) == 2 * 5  # only the two that were left, five moments each


def test_the_backfill_stops_at_its_time_limit_and_the_next_night_goes_on(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    ids = _three(settings, factory)
    detector, lines = FakeDetector(), []  # type: ignore[var-annotated]
    ticks = itertools.count(0, 20 * 60)  # every look at the clock is 20 minutes later

    def build(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:
        return _stage(settings, factory, detector, FakeMedia())

    first = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append,
        server_running=lambda _s: False, max_minutes=30, clock=lambda: float(next(ticks)),
    )  # fmt: skip
    assert first == 0 and "còn" in lines[-1]
    tracked = [i for i in ids if people_tracked_row(factory, i)]
    assert 0 < len(tracked) < 3
    second = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append,
        server_running=lambda _s: False,
    )  # fmt: skip
    assert second == 0 and all(people_tracked_row(factory, i) for i in ids)


def test_the_backfill_refuses_while_the_server_is_running_with_a_clear_code(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    ids = _three(settings, factory)
    lines: list[str] = []
    asked: list[Settings] = []

    def build(_s: Settings, _f: sessionmaker[Session]) -> RegionsStage:  # pragma: no cover
        raise AssertionError("the detector must not even be built")

    def running(s: Settings) -> bool:
        asked.append(s)
        return True

    code = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append, server_running=running
    )
    assert code == 3 and asked and lines[-1].startswith("server_running:")
    assert not any(people_tracked_row(factory, i) for i in ids)
    # a dry run only counts: it is allowed while the server runs
    assert run_people_track(
        settings, factory=factory, dry_run=True, report=lines.append, server_running=running
    ) == 0  # fmt: skip


def test_server_is_running_reads_the_health_route_of_the_configured_port() -> None:
    from vian_studio.intelligence.regions_backfill import server_is_running

    nothing = Settings(_env_file=None, host="127.0.0.1", port=1)  # nobody listens on port 1
    assert server_is_running(nothing) is False


def test_the_backfill_command_runs_the_pass_and_a_dry_run_writes_nothing(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    scene_id = _scene(settings, factory)
    _set(factory, scene_id, _main(scene_id))
    detector = FakeDetector()
    lines: list[str] = []

    def build(_settings: Settings, _factory: sessionmaker[Session]) -> RegionsStage:
        return _stage(settings, factory, detector, FakeMedia(cuts=[1.0]))

    off = {"server_running": lambda _s: False}
    assert (
        run_people_track(settings, factory=factory, dry_run=True, report=lines.append, **off) == 0
    )
    assert "1 cảnh" in lines[-1] and detector.calls == []
    assert "people_track" not in _regions(factory, scene_id)
    code = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append, **off
    )
    assert code == 0 and len(_regions(factory, scene_id)["people_track"]) == 5
    again = run_people_track(
        settings, factory=factory, stage_factory=build, report=lines.append, **off
    )
    assert again == 0 and lines[-1].startswith("Không có cảnh nào")  # nothing is asked twice
