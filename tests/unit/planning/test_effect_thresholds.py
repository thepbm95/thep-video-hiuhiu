"""The numbers of the effect budget (planning/thresholds.py) and the knowledge gate (B5)."""

import json
from pathlib import Path

import pytest

from vian_studio.config import Settings
from vian_studio.planning import knowledge_gate
from vian_studio.planning.knowledge_gate import (
    ApprovedKnowledge,
    approved_knowledge,
    gate_is_open,
    read_knowledge_file,
    set_provider,
)
from vian_studio.planning.thresholds import (
    DEFAULT_THRESHOLDS,
    for_settings,
    gap_scenes,
    prominent_cap,
    thresholds_from,
    with_overrides,
)


def settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg, arg-type]


@pytest.fixture(autouse=True)
def _default_provider() -> object:
    set_provider(None)
    yield
    set_provider(None)


def test_the_standout_cap_by_length() -> None:
    assert prominent_cap(15_000) == 1
    assert prominent_cap(19_999) == 1
    assert prominent_cap(20_000) == 2
    assert prominent_cap(30_999) == 2
    assert prominent_cap(31_000) == 3
    assert prominent_cap(58_000) == 3
    assert prominent_cap(None) == DEFAULT_THRESHOLDS.prominent_cap_default == 2


def test_the_gap_only_counts_in_a_long_video() -> None:
    assert gap_scenes(25_000) == 0 and gap_scenes(None) == 0
    assert gap_scenes(35_000) == 1


def test_overrides_are_checked() -> None:
    assert with_overrides(DEFAULT_THRESHOLDS, {"max_new_scenes": 4}).max_new_scenes == 4
    assert with_overrides(DEFAULT_THRESHOLDS, None) is DEFAULT_THRESHOLDS
    assert thresholds_from({"prominent_cap_mid": 3}).prominent_cap_mid == 3
    for bad in (
        {"nope": 1},
        {"max_new_scenes": "5"},
        {"max_new_scenes": True},
        {"max_new_scenes": 4.5},
    ):
        with pytest.raises(ValueError):
            with_overrides(DEFAULT_THRESHOLDS, bad)


def test_the_defaults_are_the_numbers_of_the_decision() -> None:
    t = DEFAULT_THRESHOLDS
    assert (t.prominent_cap_short, t.prominent_cap_mid, t.prominent_cap_long) == (1, 2, 3)
    assert t.max_new_scenes == 5 and t.prominent_max_same == 1


# ------------------------------------------------------------------------------ the gate


def write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "kien-thuc-du-an.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_food_is_always_open_and_general_needs_approved_knowledge() -> None:
    assert gate_is_open(settings(industry="food"))
    assert not gate_is_open(settings(industry="general"))


def test_a_file_that_is_not_approved_is_not_used(tmp_path: Path) -> None:
    path = write(tmp_path, {"da_duyet": False, "san_pham": ["A"], "phong_cach": ["x"]})
    assert read_knowledge_file(path) is None
    assert read_knowledge_file(write(tmp_path, {"san_pham": ["A"]})) is None
    assert read_knowledge_file(write(tmp_path, {"da_duyet": "true"})) is None  # exactly true
    assert not gate_is_open(settings(industry="general", project_knowledge_file=path))


def test_a_broken_or_missing_file_is_not_knowledge(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    assert read_knowledge_file(bad) is None
    assert read_knowledge_file(tmp_path / "none.json") is None
    assert read_knowledge_file(write(tmp_path, [1, 2])) is None


def test_an_approved_file_opens_the_gate_and_carries_its_parts(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "da_duyet": True,
            "san_pham": ["Alpha", " ", 3],
            "phong_cach": ["  giọng ngắn  ", "", "màu trung tính"],
            "nguong": {"max_new_scenes": 4, "x": "no", "y": True},
        },
    )
    s = settings(industry="general", project_knowledge_file=path)
    knowledge = approved_knowledge(s)
    assert knowledge == ApprovedKnowledge(
        names=frozenset({"Alpha"}),
        style_lines=("giọng ngắn", "màu trung tính"),
        thresholds={"max_new_scenes": 4},
    )
    assert gate_is_open(s)
    assert for_settings(s).max_new_scenes == 4  # the project's measured numbers


def test_for_settings_ignores_knowledge_numbers_of_other_lanes(tmp_path: Path) -> None:
    path = write(tmp_path, {"da_duyet": True, "nguong": {"luma_soft": 120, "max_new_scenes": 3}})
    s = settings(industry="general", project_knowledge_file=path)
    assert for_settings(s).max_new_scenes == 3


def test_the_reader_can_be_replaced_by_b8() -> None:
    set_provider(lambda _settings: ApprovedKnowledge(names=frozenset({"B8"})))
    s = settings(industry="general")
    assert gate_is_open(s) and approved_knowledge(s) == ApprovedKnowledge(names=frozenset({"B8"}))
    set_provider(None)
    assert not gate_is_open(s)
    assert knowledge_gate.KNOWLEDGE_MISSING == "project_knowledge_missing"
