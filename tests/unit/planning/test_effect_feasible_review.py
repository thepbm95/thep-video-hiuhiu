"""A look is checked AGAIN with the real words when the script is reviewed or saved (B5 round 11,
decision 19/12 d2): the renderer lanes' own check is asked about the scene with the words the
planner wrote. A scene that cannot carry the look drops it to plain text and the board says why with
the lane's own code: `effect_scene_not_ready:<code>:clip_<i>`. Saving is never refused."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.helpers.effect_ready import make_ready

from vian_studio.config import Settings
from vian_studio.planning import effect_feasible
from vian_studio.planning.effect_feasible import effect_block, effect_texts
from vian_studio.planning.effect_guard import SceneInfo, review_stored
from vian_studio.planning.effect_review import SCENE_NOT_READY
from vian_studio.planning.look_spec import default_registry
from vian_studio.planning.schemas import SceneEffect

REG = default_registry()


def effect(look: str, scene: str = "s0", **fields: Any) -> SceneEffect:
    return SceneEffect.model_validate({"scene_id": scene, "look_id": look, **fields})


def test_the_real_words_of_each_look_are_what_its_check_gets() -> None:
    assert effect_texts(REG.specs["m1"], effect("m1", text="Xin chào")) == ("Xin chào", None)
    assert effect_texts(REG.specs["m8"], effect("m8", words=["một hai", "ba"])) == (
        "một hai, ba",
        None,
    )
    assert effect_texts(REG.specs["sticker"], effect("sticker", text="Nhãn", sub="phụ")) == (
        "Nhãn",
        "phụ",
    )


def test_effect_block_asks_the_check_with_the_real_words(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict[str, Any]] = []

    def check(scene: Any, specs: Any, settings: Any, labels: Any, texts: Any = None) -> Any:
        asked.append({"looks": [s.look_id for s in specs], "texts": texts})
        return {"m1": "chu_moi_no_room: hết chỗ"}

    monkeypatch.setattr(effect_feasible, "CHECKER", check)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    got = effect_block(SimpleNamespace(), REG.specs["m1"], effect("m1", text="Xin chào"), settings)
    assert got == "chu_moi_no_room: hết chỗ"
    assert asked == [{"looks": ["m1"], "texts": {"m1": ("Xin chào", None)}}]


def test_a_check_that_raises_is_a_block_and_never_stops_the_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(effect_feasible, "CHECKER", broken)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    got = effect_block(SimpleNamespace(), REG.specs["m1"], effect("m1", text="a"), settings)
    assert got is not None and got.startswith("facts_unreadable:")


# ------------------------------------------------------------------- the stored review


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    book = make_ready(monkeypatch, tmp_path, {"m1", "m2"})
    handbook = tmp_path / "hieu_ung.json"
    handbook.write_text(
        json.dumps([{"id": "m1", "san_sang": True}, {"id": "m2", "san_sang": True}]),
        encoding="utf-8",
    )
    return Settings(  # type: ignore[call-arg]
        _env_file=None, effect_handbook=handbook, effect_rules=book, data_root=tmp_path
    )


def stored(*effects: SceneEffect) -> dict[str, Any]:
    clips = [
        {"scene_id": f"s{i}", "source_in_ms": 0, "source_out_ms": 3000, "timeline_in_ms": 0}
        for i in range(3)
    ]
    return {
        "tracks": {"video": clips},
        "scene_effects": [e.model_dump(mode="json") for e in effects],
    }


def rows() -> dict[str, SceneInfo]:
    return {
        f"s{i}": SceneInfo((), None, frozenset(), SimpleNamespace(name=f"row{i}")) for i in range(3)
    }


def test_the_stored_review_checks_each_scene_with_the_real_words(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, Any]] = []

    def check(scene: Any, specs: Any, settings_: Any, labels: Any, texts: Any = None) -> Any:
        seen.append((scene.name, texts))
        return {
            s.look_id: ("chu_moi_no_room: hết chỗ" if scene.name == "row1" else None) for s in specs
        }

    monkeypatch.setattr(effect_feasible, "CHECKER", check)
    data = stored(effect("m1", "s0", text="Xin chào"), effect("m2", "s1", text="Chào bạn"))
    done = review_stored(data, settings=settings, terms={}, scenes=rows())
    assert [e.scene_id for e in done.effects] == ["s0"]
    assert done.warnings == [f"{SCENE_NOT_READY}:chu_moi_no_room:clip_1"]
    assert ("row0", {"m1": ("Xin chào", None)}) in seen
    assert ("row1", {"m2": ("Chào bạn", None)}) in seen
    assert not any(name == "row2" for name, _ in seen)  # a scene with no effect is not asked


def test_a_scene_with_no_row_is_not_judged_by_the_renderer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no scene row, nothing to ask")

    monkeypatch.setattr(effect_feasible, "CHECKER", never)
    data = stored(effect("m1", "s0", text="Xin chào"))
    done = review_stored(data, settings=settings, terms={}, scenes={})
    assert len(done.effects) == 1 and done.warnings == []
