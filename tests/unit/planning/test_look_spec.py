"""The table of effect looks: the default rows match the renderer lanes' parameter names, and the
handbook file (hieu_ung.json of lane B8d) lays over it (B5)."""

import json
from pathlib import Path

import pytest

from vian_studio.planning.look_spec import (
    LOOK_BY_STYLE_NO,
    STYLE_NO,
    LookSpecError,
    default_registry,
    load_registry,
    normalize_look_id,
    parse_limits,
    registry_for,
)

REG = default_registry()


def write_json(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "hieu_ung.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_the_default_rows_cover_the_built_looks() -> None:
    assert set(REG.ids) == {
        "m1", "m2", "m6", "m7", "m8", "m9", "m12", "video_in_text", "sticker", "behind",
    }  # fmt: skip
    assert {STYLE_NO[i] for i in REG.ids} == {1, 2, 3, 4, 5, 6, 7, 8, 9, 12}
    assert LOOK_BY_STYLE_NO[8] == "m8"


def test_the_limits_are_the_ones_the_lanes_enforce() -> None:
    m1 = REG.specs["m1"].param_for("text")
    assert m1 is not None and (m1.max_words, m1.max_chars) == (6, 30)
    m7 = REG.specs["m7"].param_for("text")
    assert m7 is not None and (m7.min_letters, m7.max_letters) == (8, 16)
    m8 = REG.specs["m8"].param_for("words")
    assert m8 is not None
    assert (m8.min_items, m8.max_items, m8.item_max_chars, m8.item_max_words) == (2, 8, 14, 3)
    assert m8.max_total_chars == 120 and m8.name == "text" and not m8.names_allowed
    assert REG.specs["video_in_text"].params[0].max_chars == 10
    behind = REG.specs["behind"]
    text, sub = behind.param_for("text"), behind.param_for("sub")
    assert text is not None and sub is not None
    assert (text.max_chars, sub.max_chars) == (14, 18)
    assert REG.specs["sticker"].param_for("sub") is not None
    assert REG.specs["m12"].needs_scene_ref_image


def test_the_safe_group_is_1_2_9_and_3() -> None:
    assert set(REG.safe_ids()) == {"m1", "m2", "m9", "video_in_text"}


def test_the_standout_looks_are_neons_list_of_the_built_ones() -> None:
    assert {i for i, s in REG.specs.items() if s.prominent} == {
        "video_in_text", "sticker", "behind", "m6", "m12",
    }  # fmt: skip


def test_seg_and_action_needs() -> None:
    assert {i for i, s in REG.specs.items() if s.needs_seg} == {"sticker", "behind"}
    assert {i for i, s in REG.specs.items() if s.needs_action_fact} == {"m8"}


@pytest.mark.parametrize(
    ("first", "second"),
    [("sticker", "m12"), ("video_in_text", "sticker"), ("m6", "m8"),
     ("m6", "m1"), ("m8", "m9")],
)  # fmt: skip
def test_forbidden_neighbours_are_symmetric(first: str, second: str) -> None:
    assert REG.forbidden_pair(first, second) and REG.forbidden_pair(second, first)


def test_allowed_neighbours() -> None:
    assert not REG.forbidden_pair("m1", "m2")
    assert not REG.forbidden_pair("m7", "m9")


def test_there_is_no_sample_text_in_the_table() -> None:
    text = repr(REG.specs)
    for word in ("xèo", "giòn", "thơm", "nóng hổi", "tinh tế", "mịn mượt"):
        assert word not in text


# ------------------------------------------------------------------------------ the file


def test_the_file_lays_over_the_defaults(tmp_path: Path) -> None:
    path = write_json(
        tmp_path,
        [
            {
                "id": "m1",
                "tham_so": [{"ten": "text", "kieu": "chuoi", "gioi_han": "tối đa 20 ký tự, 4 từ"}],
                "tran_moi_video": 1,
                "muc_dich": "một tiêu đề",
                "ban_rut_gon": "tiêu đề hai font",
                "cap_cam": ["m12"],
            },
            {"id": 8, "tham_so": [{"ten": "text", "gioi_han": {"max_items": 5}}]},
        ],
    )
    reg = load_registry(path)
    m1 = reg.specs["m1"]
    param = m1.param_for("text")
    assert param is not None and (param.max_chars, param.max_words) == (20, 4)
    assert m1.max_per_video == 1 and m1.short == "tiêu đề hai font"
    assert reg.forbidden_pair("m1", "m12") and reg.forbidden_pair("m12", "m1")
    m8 = reg.specs["m8"].param_for("words")
    assert m8 is not None and m8.max_items == 5 and m8.min_items == 2  # others kept
    assert reg.source == str(path)
    assert reg.specs["m2"] == REG.specs["m2"]  # a look the file does not name is untouched


def test_a_dict_with_a_list_inside_is_read(tmp_path: Path) -> None:
    reg = load_registry(write_json(tmp_path, {"hieu_ung": [{"id": "m9"}]}))
    assert reg.ids == REG.ids


def test_an_unknown_look_is_added_with_only_its_own_parameters(tmp_path: Path) -> None:
    reg = load_registry(
        write_json(tmp_path, [{"id": "k10", "tham_so": [{"ten": "text", "gioi_han": 12}]}])
    )
    spec = reg.specs["k10"]
    assert spec.params[0].max_chars == 12 and not spec.prominent and spec.target == "overlay"


@pytest.mark.parametrize(
    "bad",
    [
        {"nope": 1},
        [3],
        [{"id": None}],
        [{"id": "m1", "tham_so": [{"gioi_han": 3}]}],
        [{"id": "m1", "tham_so": [{"ten": "text", "gioi_han": {"khong_biet": 3}}]}],
        [{"id": "m1", "tran_moi_video": -1}],
        [{"id": "m1", "tran_moi_video": True}],
    ],
)
def test_a_broken_file_raises_and_is_never_half_read(tmp_path: Path, bad: object) -> None:
    with pytest.raises(LookSpecError):
        load_registry(write_json(tmp_path, bad))


def test_not_json_and_missing_files_raise(tmp_path: Path) -> None:
    broken = tmp_path / "x.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(LookSpecError):
        load_registry(broken)
    with pytest.raises(LookSpecError):
        load_registry(tmp_path / "missing.json")


def test_registry_for_uses_the_file_only_when_it_exists(tmp_path: Path) -> None:
    assert registry_for(None).source == "default"
    assert registry_for(tmp_path / "missing.json").source == "default"
    assert registry_for(write_json(tmp_path, [{"id": "m1"}])).source.endswith("hieu_ung.json")


def test_limits_can_be_stated_in_words() -> None:
    assert parse_limits("tối đa 24 ký tự, 4 từ") == {"max_chars": 24, "max_words": 4}
    assert parse_limits("2-8 cụm", "phrases") == {"min_items": 2, "max_items": 8}
    assert parse_limits("2-3 cụm, 4 ký tự, 1 từ", "phrases") == {
        "min_items": 2,
        "max_items": 3,
        "item_max_chars": 4,
        "item_max_words": 1,
    }
    assert parse_limits("tổng 90 ký tự", "phrases") == {"max_total_chars": 90}
    assert parse_limits({"max_chars": 9}, "phrases") == {"item_max_chars": 9}
    assert parse_limits(14) == {"max_chars": 14}
    assert parse_limits(None) == {}
    assert parse_limits("không nói gì") == {}
    with pytest.raises(LookSpecError):
        parse_limits(True)
    with pytest.raises(LookSpecError):  # a count of phrases does not belong to a text
        parse_limits("2-8 cụm", "text")
    with pytest.raises(LookSpecError):
        parse_limits({"min_letters": 3}, "phrases")
    with pytest.raises(LookSpecError):
        parse_limits(5, "ref")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("m8", "m8"), (8, "m8"), ("8", "m8"), ("kieu-12", "m12"), ("k3", "video_in_text"),
     ("video_in_text", "video_in_text"), (99, None), (True, None), ("Bad Id!", None)],
)  # fmt: skip
def test_ids_are_normalised(raw: object, expected: str | None) -> None:
    assert normalize_look_id(raw) == expected


# ------------------------------------------------------------------------------ round 1 (review)


def test_a_new_look_with_a_phrases_parameter_is_read_as_phrases(tmp_path: Path) -> None:
    reg = load_registry(
        write_json(
            tmp_path,
            [
                {
                    "id": "k10",
                    "tham_so": [
                        {"ten": "words", "kieu": "phrases", "gioi_han": "2-3 cụm, 4 ký tự, 1 từ"}
                    ],
                }
            ],
        )
    )
    param = reg.specs["k10"].param_for("words")
    assert param is not None and param.kind == "phrases" and param.name == "words"
    assert (param.min_items, param.max_items) == (2, 3)
    assert (param.item_max_chars, param.item_max_words) == (4, 1)
    assert param.max_chars is None and param.max_words is None


def test_a_phrases_limit_on_m8_is_per_phrase_and_the_check_reads_it(tmp_path: Path) -> None:
    from vian_studio.planning.effect_text_check import TEXT_ITEM_CHARS, check_effect_text
    from vian_studio.planning.schemas import SceneEffect

    reg = load_registry(
        write_json(
            tmp_path,
            [
                {
                    "id": "m8",
                    "tham_so": [
                        {"ten": "words", "kieu": "phrases", "gioi_han": "2-3 cụm, 4 ký tự, 1 từ"}
                    ],
                }
            ],
        )
    )
    spec = reg.specs["m8"]
    assert len(spec.params) == 1  # the same parameter, not a second one
    effect = SceneEffect(scene_id="s", look_id="m8", words=["Nova Max", "ab"])
    assert TEXT_ITEM_CHARS in [p.code for p in check_effect_text(spec, effect)]


@pytest.mark.parametrize(
    "bad",
    [
        [{"id": "m1", "tham_so": 42}],
        [{"id": "m1", "tham_so": "text"}],
        [{"id": "m1", "tham_so": [{"ten": "text", "kieu": "words"}]}],
        [{"id": "m1", "tham_so": [{"ten": "text", "kieu": 3}]}],
        [{"id": "m1", "tham_so": [{"ten": "text", "gioi_han": "không nói gì"}]}],
        [{"id": "m1", "tham_so": [{"ten": "text", "gioi_han": "2-8 cụm"}]}],
        [{"id": "m1", "cap_cam": 2}],
        [{"id": "m1", "cap_cam": ["???"]}],
        [{"id": "m1", "muc_dich": 5}],
        [{"id": "m1", "be_rong_toi_da": 3}],
    ],
)
def test_a_wrong_shape_is_a_named_look_spec_error_never_a_type_error(
    tmp_path: Path, bad: object
) -> None:
    with pytest.raises(LookSpecError) as caught:
        load_registry(write_json(tmp_path, bad))
    assert "m1" in str(caught.value) or "limit" in str(caught.value)


def test_smoke_and_the_3d_logo_are_overlays_not_looks_of_a_scene(tmp_path: Path) -> None:
    reg = load_registry(
        write_json(
            tmp_path,
            [
                {"id": "khoi", "tran_moi_video": 3},
                {"id": "logo_3d", "tham_so": [{"ten": "x"}]},
                {"id": "m1"},
            ],
        )
    )
    assert "khoi" not in reg.specs and "logo_3d" not in reg.specs
    assert reg.overlays == {"khoi": 1, "logo_3d": 1}  # at most one per video, whatever it says
    assert reg.ids == REG.ids


def test_the_video_in_text_takes_two_words_and_a_width_rule() -> None:
    spec = REG.specs["video_in_text"]
    assert spec.params[0].max_words == 2 and spec.max_width_share == 0.86


def test_the_width_rule_can_come_from_the_file(tmp_path: Path) -> None:
    reg = load_registry(write_json(tmp_path, [{"id": 3, "be_rong_toi_da": 0.8}]))
    assert reg.specs["video_in_text"].max_width_share == 0.8
