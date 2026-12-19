"""The check of the words the planner wrote for an effect (B5)."""

from vian_studio.planning.effect_text_check import (
    NAME_NO_EVIDENCE,
    NAME_NOT_ALLOWED,
    NAME_NOT_APPROVED,
    PARAM_UNUSED,
    TEXT_CHARS,
    TEXT_EMPTY,
    TEXT_ITEM_CHARS,
    TEXT_ITEM_WORDS,
    TEXT_ITEMS,
    TEXT_LETTERS,
    TEXT_MISSING_PARAM,
    TEXT_TOTAL_CHARS,
    TEXT_WORDS,
    NameBook,
    NameEvidence,
    check_effect_text,
    fold,
)
from vian_studio.planning.look_spec import default_registry
from vian_studio.planning.schemas import SceneEffect

REG = default_registry()


def effect(look: str, **fields: object) -> SceneEffect:
    return SceneEffect.model_validate({"scene_id": "s1", "look_id": look, **fields})


def codes(look: str, **fields: object) -> list[str]:
    return [p.code for p in check_effect_text(REG.specs[look], effect(look, **fields))]


def test_a_fitting_text_has_no_problem() -> None:
    assert codes("m1", text="Mua hôm nay") == []
    assert codes("m8", words=["a b", "c d"]) == []


def test_a_missing_text_is_empty() -> None:
    assert codes("m1") == [TEXT_EMPTY]
    assert codes("m8") == [TEXT_EMPTY]


def test_chars_and_words_are_limited() -> None:
    assert codes("m9", text="một hai ba bốn") == [TEXT_WORDS]
    assert TEXT_CHARS in codes("m9", text="abcdefghij klmnopqrs")


def test_the_arc_counts_letters_not_spaces() -> None:
    assert codes("m7", text="ab cd") == [TEXT_LETTERS]
    assert codes("m7", text="abcd efgh") == []
    assert TEXT_LETTERS in codes("m7", text="abcdefgh ijklmnopqr")


def test_phrases_are_counted_and_each_one_is_limited() -> None:
    assert codes("m8", words=["một"]) == [TEXT_ITEMS]
    assert TEXT_ITEM_CHARS in codes("m8", words=["a" * 15, "bb"])
    assert TEXT_ITEM_WORDS in codes("m8", words=["a b c d", "bb"])
    assert TEXT_TOTAL_CHARS in codes("m8", words=["a" * 14] * 8)


def test_a_field_the_look_does_not_read_is_reported() -> None:
    assert codes("m1", text="ok", sub="more") == [PARAM_UNUSED]
    assert codes("m1", text="ok", words=["a", "b"]) == [PARAM_UNUSED]


def test_a_required_picture_is_missing() -> None:
    assert codes("m12", text="ok") == [TEXT_MISSING_PARAM]
    assert codes("m12", text="ok", image_ref="img-1") == []


def test_an_optional_sub_may_be_left_out() -> None:
    assert codes("behind", text="ok") == []
    assert codes("behind", text="ok", sub="x" * 19) == [TEXT_CHARS]


# ------------------------------------------------------------------------------ names

BOOK = NameBook(menu_terms={"alpha one": "Alpha One"}, knowledge_names=("Beta Two",))


def names_problems(look: str, evidence: NameEvidence, **fields: object) -> list[str]:
    return [
        p.code
        for p in check_effect_text(
            REG.specs[look], effect(look, **fields), names=BOOK, evidence=evidence
        )
    ]


def test_a_name_in_the_book_with_scene_evidence_passes() -> None:
    evidence = NameEvidence(scene_names=frozenset({"Alpha One"}))
    assert names_problems("m1", evidence, text="Alpha One") == []
    assert names_problems("m1", evidence, text="đây rồi", names=["alpha  one"]) == []


def test_a_name_without_evidence_in_the_scene_is_refused() -> None:
    assert names_problems("m1", NameEvidence(), text="Alpha One") == [NAME_NO_EVIDENCE]


def test_a_main_box_with_a_one_name_video_is_evidence() -> None:
    ok = NameEvidence(has_main_box=True, video_name="Alpha One")
    assert names_problems("m1", ok, text="Alpha One") == []
    assert names_problems("m1", NameEvidence(has_main_box=True), text="Alpha One") == [
        NAME_NO_EVIDENCE
    ]
    other = NameEvidence(has_main_box=True, video_name="Beta Two")
    assert names_problems("m1", other, text="Alpha One") == [NAME_NO_EVIDENCE]
    assert names_problems("m1", NameEvidence(video_name="Alpha One"), text="Alpha One") == [
        NAME_NO_EVIDENCE
    ]


def test_a_declared_name_outside_the_book_is_not_approved() -> None:
    evidence = NameEvidence(scene_names=frozenset({"Gamma"}))
    assert names_problems("m1", evidence, text="xin chào", names=["Gamma"]) == [NAME_NOT_APPROVED]


def test_a_knowledge_name_is_approved() -> None:
    evidence = NameEvidence(scene_names=frozenset({"Beta Two"}))
    assert names_problems("m1", evidence, text="xin chào", names=["Beta Two"]) == []


def test_a_look_that_takes_no_name_refuses_one() -> None:
    evidence = NameEvidence(scene_names=frozenset({"Alpha One"}))
    assert names_problems("m8", evidence, words=["Alpha One", "bb"]) == [NAME_NOT_ALLOWED]


def test_fold_compares_names_the_way_people_read_them() -> None:
    assert fold("  Phở   Bò ") == fold("phở bò")


def test_the_book_finds_catalogue_and_knowledge_names_by_itself() -> None:
    book = NameBook(menu_terms={"alpha one": "Alpha One"}, knowledge_names=("Nova Max",))
    assert book.mentioned_in(["Nova Max rồi", "x"]) == {"Nova Max"}
    assert book.mentioned_in(["alpha one"]) == {"Alpha One"}
    assert book.mentioned_in(["nothing here"]) == set()
    assert "nova max" in book.approved()


def test_a_knowledge_name_the_planner_did_not_declare_is_still_checked() -> None:
    book = NameBook(knowledge_names=("Nova Max",))
    plain = check_effect_text(REG.specs["m1"], effect("m1", text="Nova Max"), names=book)
    assert [p.code for p in plain] == [NAME_NO_EVIDENCE]
    cries = check_effect_text(REG.specs["m8"], effect("m8", words=["Nova Max", "bb"]), names=book)
    assert [p.code for p in cries] == [NAME_NOT_ALLOWED]
    ok = check_effect_text(
        REG.specs["m1"],
        effect("m1", text="Nova Max"),
        names=book,
        evidence=NameEvidence(scene_names=frozenset({"Nova Max"})),
    )
    assert ok == []
