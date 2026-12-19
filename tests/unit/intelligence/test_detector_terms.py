"""The detector word list of a general project (intelligence/detector_terms.py) and what the
regions stage, the backfill and the library warning do with it. The AI, the detector and the motion
pass are fakes: no model, no network, no real database."""

import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session, sessionmaker
from tests.helpers.brand import seed_snapshot
from tests.helpers.scenes import add_scene, add_source, make_factory, make_settings

from vian_studio.ai.base import AiRequest, AiResult, ProviderUsageLimit
from vian_studio.config import Settings, get_settings
from vian_studio.industry import GENERAL_DEFAULT_MIN_SCORE, region_label, round_keys_for
from vian_studio.intelligence import detector_terms as dt
from vian_studio.intelligence.regions import (
    DETECT_PROMPTS,
    LABEL_MIN_SCORES,
    RegionBox,
    RegionsStage,
    regions_version,
    select_targets,
)
from vian_studio.intelligence.regions_backfill import run_backfill
from vian_studio.models import Scene


class FakeProvider:
    provider = "fake"
    model = "fake-model"

    def __init__(self, answer: Any = None, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.requests: list[AiRequest] = []

    def complete_json(self, request: AiRequest) -> AiResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return AiResult(data=self.answer, text="", model="fake-model", provider="fake")


def _answer(*pairs: tuple[str, str]) -> dict[str, Any]:
    return {"terms": [{"term": t, "role": r} for t, r in pairs]}


GOOD = _answer(
    ("lipstick", "main"),
    ("bottle", "round"),
    ("jar", "round"),
    ("handbag", "main"),
    ("hand", "person"),
    ("face", "person"),
    ("person", "person"),
)


def _names(terms: Sequence[dt.DetectorTerm]) -> list[str]:
    return [t.term for t in terms]


# ------------------------------------------------------------------ the check


def test_abstract_words_are_dropped_and_the_rest_kept() -> None:
    terms, report = dt.sanitize_terms(
        [
            {"term": "product", "role": "main"},
            {"term": "Item", "role": "main"},
            {"term": "cosmetic", "role": "main"},
            {"term": "coffee table", "role": "main"},  # its last word is abstract
            {"term": "furniture", "role": "main"},
            {"term": "a photo of a lipstick", "role": "main"},
            {"term": "bottle", "role": "round"},
        ]
    )
    assert _names(terms)[:2] == ["lipstick", "bottle"]
    assert set(report.abstract) == {"product", "item", "cosmetic", "coffee table", "furniture"}
    assert not any(t.term in dt.ABSTRACT_TERMS for t in terms)


def test_the_neon_banned_words_are_all_in_the_list() -> None:
    for word in ("product", "item", "object", "thing", "device", "furniture", "clothing"):
        assert word in dt.ABSTRACT_TERMS
    for word in ("cosmetic", "table", "goods"):
        assert word in dt.ABSTRACT_TERMS


def test_face_and_person_are_added_when_the_answer_has_none() -> None:
    terms, report = dt.sanitize_terms([{"term": "bottle", "role": "round"}])
    assert _names(terms) == ["bottle", "face", "person"]
    assert report.added == ("face", "person")
    assert {t.term: t.role for t in terms}["face"] == "person"


def test_only_a_missing_one_of_face_and_person_is_added() -> None:
    terms, report = dt.sanitize_terms(
        [{"term": "lamp", "role": "round"}, {"term": "face", "role": "person"}]
    )
    assert _names(terms) == ["lamp", "face", "person"]
    assert report.added == ("person",)


def test_a_list_over_the_cap_is_cut_but_keeps_the_people() -> None:
    many = [{"term": f"abc{chr(97 + i)}", "role": "main"} for i in range(20)]
    terms, report = dt.sanitize_terms(many)
    assert len(terms) == dt.MAX_DETECTOR_TERMS == 14
    assert _names(terms)[-2:] == ["face", "person"]
    assert len(report.cut) == 20 - 12
    assert sum(1 for t in terms if t.role != "person") == 12


def test_the_cap_leaves_room_for_one_extra_person_word() -> None:
    raw = [{"term": f"abc{chr(97 + i)}", "role": "main"} for i in range(16)]
    raw += [{"term": "hand", "role": "person"}, {"term": "wrist", "role": "person"}]
    terms, report = dt.sanitize_terms(raw)
    assert len(terms) == 14
    assert [t.term for t in terms if t.role == "person"] == ["face", "person", "hand"]
    assert "wrist" in report.cut


def test_roles_are_fixed_when_the_answer_mixes_them_up() -> None:
    terms, _ = dt.sanitize_terms(
        [
            {"term": "face", "role": "main"},  # a face is never a product box
            {"term": "bottle", "role": "person"},  # a bottle is no person
            {"term": "lamp", "role": "nonsense"},
        ]
    )
    roles = {t.term: t.role for t in terms}
    assert roles == {"bottle": "main", "lamp": "main", "face": "person", "person": "person"}


def test_repeats_unusable_words_and_odd_shapes_are_survived() -> None:
    terms, report = dt.sanitize_terms(
        ["Bottle", "bottle", " bottle ", "chai thuỷ tinh", "x", "a" * 80, "", None, 7, "jar"]
    )
    assert _names(terms) == ["bottle", "jar", "face", "person"]
    assert report.duplicate == ("bottle", "bottle")
    assert len(report.invalid) == 6
    assert dt.sanitize_terms(None)[0] == (
        dt.DetectorTerm("face", "person"),
        dt.DetectorTerm("person", "person"),
    )
    assert not dt.has_objects(dt.sanitize_terms({"terms": 3})[0])


def test_the_default_list_follows_the_rules_it_is_checked_by() -> None:
    assert len(dt.DEFAULT_TERMS) <= dt.MAX_DETECTOR_TERMS
    terms, report = dt.sanitize_terms([t.to_json() for t in dt.DEFAULT_TERMS])
    assert terms == dt.DEFAULT_TERMS
    assert report == dt.FilterReport()
    assert {"face", "person", "hand"} <= {t.term for t in dt.DEFAULT_TERMS}


def test_the_digest_follows_the_words_and_roles_not_the_order() -> None:
    a = dt.DEFAULT_TERMS
    assert dt.terms_digest(a) == dt.terms_digest(reversed(a))
    assert dt.terms_digest(a) != dt.terms_digest(a[:-1])
    other = (*a[:-1], dt.DetectorTerm("person", "main"))
    assert dt.terms_digest(a) != dt.terms_digest(other)


def test_regions_version_food_is_untouched_and_general_follows_the_list() -> None:
    general = dt.TermSet(dt.DEFAULT_TERMS)
    assert dt.regions_version_for("owlv2-base-v4", "food", general) == "owlv2-base-v4"
    version = dt.regions_version_for("owlv2-base-v4", "general", general)
    assert version == f"owlv2-base-v4+general+{general.digest}"
    changed = dt.TermSet(dt.sanitize_terms([{"term": "lamp", "role": "round"}])[0])
    assert dt.regions_version_for("owlv2-base-v4", "general", changed) != version


def test_the_round_keys_are_the_round_words_of_the_list() -> None:
    terms = dt.TermSet(dt.DEFAULT_TERMS)
    assert terms.round_keys == ("bottle", "jar", "cup", "lamp", "speaker")
    assert round_keys_for("general", terms.terms) == terms.round_keys
    assert round_keys_for("general") == ()
    assert round_keys_for("food") == ("pot", "wok", "bowl", "plate")


def test_every_object_word_has_the_default_floor_and_no_person_word() -> None:
    floors = dt.label_min_scores(dt.TermSet(dt.DEFAULT_TERMS))
    assert set(floors.values()) == {GENERAL_DEFAULT_MIN_SCORE} == {0.25}
    assert not {"face", "person", "hand"} & set(floors)


def test_a_hand_is_a_person_word_not_a_product() -> None:
    assert region_label("hand", "tay", "general") == "tay"
    assert region_label("bottle", "bottle", "general") == "vật chính"


# ------------------------------------------------------------------ the AI


def test_compose_takes_the_checked_answer_of_the_ai() -> None:
    provider = FakeProvider(GOOD)
    got = dt.compose_terms(provider, [dt.CatalogEntry("Son thỏi A", "Môi")])
    assert got.source == dt.SOURCE_AI and got.warnings == ()
    assert _names(got.terms) == ["lipstick", "bottle", "jar", "handbag", "face", "person", "hand"]
    assert got.catalog_hash == dt.catalog_hash([dt.CatalogEntry("Son thỏi A", "Môi")])
    request = provider.requests[0]
    assert request.purpose == "detector_terms" and request.schema["required"] == ["terms"]
    assert "<<<DATA name=catalog>>>" in request.prompt and "Son thỏi A" in request.prompt


def test_an_answer_full_of_abstract_words_is_filtered() -> None:
    provider = FakeProvider(
        _answer(("product", "main"), ("device", "main"), ("smartphone", "main"), ("table", "main"))
    )
    got = dt.compose_terms(provider, [dt.CatalogEntry("Điện thoại X")])
    assert _names(got.terms) == ["smartphone", "face", "person"]


def test_an_answer_with_nothing_usable_falls_back_to_the_default_with_a_warning() -> None:
    provider = FakeProvider(_answer(("product", "main"), ("thing", "main")))
    got = dt.compose_terms(provider, [dt.CatalogEntry("A")])
    assert got.terms == dt.DEFAULT_TERMS and got.source == dt.SOURCE_DEFAULT
    assert got.warnings == ("ai_unusable",) and got.catalog_hash is None
    for bad in (None, "text", {"nope": 1}, {"terms": "x"}):
        assert dt.compose_terms(FakeProvider(bad), [dt.CatalogEntry("A")]).warnings == (
            "ai_unusable",
        )


def test_a_failing_ai_falls_back_to_the_default_with_a_warning() -> None:
    provider = FakeProvider(error=ProviderUsageLimit("het luot"))
    got = dt.compose_terms(provider, [dt.CatalogEntry("A")])
    assert got.terms == dt.DEFAULT_TERMS and got.warnings == ("ai_failed",)


def test_no_catalog_means_the_default_list_and_the_ai_is_not_asked() -> None:
    provider = FakeProvider(GOOD)
    got = dt.compose_terms(provider, [])
    assert got.terms == dt.DEFAULT_TERMS and got.warnings == ("no_catalog",)
    assert provider.requests == []
    assert set(dt.WARNING_TEXTS) >= {"no_catalog", "ai_failed", "ai_unusable"}


# ------------------------------------------------------------------ stored list


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path, industry="general", regions_version="owlv2-test")


@pytest.fixture
def factory(settings: Settings) -> sessionmaker[Session]:
    return make_factory(settings)


def test_without_anything_stored_the_default_is_in_force(
    factory: sessionmaker[Session],
) -> None:
    got = dt.effective_term_set(factory)
    assert got.terms == dt.DEFAULT_TERMS and got.warnings == ("no_catalog",)


def test_a_catalog_change_asks_the_ai_once_and_stores_the_list(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", []), ("Túi xách B", [])])
    provider = FakeProvider(GOOD)
    first = dt.refresh_terms(factory, provider)
    assert first.source == dt.SOURCE_AI
    assert dt.load_term_set(factory) == first
    again = dt.refresh_terms(factory, provider)  # the same catalog: no second call
    assert again == first and len(provider.requests) == 1
    forced = dt.refresh_terms(factory, provider, force=True)
    assert len(provider.requests) == 2 and forced.terms == first.terms
    seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)  # a new catalog
    provider.answer = _answer(("lamp", "round"))
    changed = dt.refresh_terms(factory, provider)
    assert _names(changed.terms) == ["lamp", "face", "person"] and len(provider.requests) == 3
    assert changed.digest != first.digest


def test_a_failed_ai_is_stored_as_default_and_asked_again_next_time(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    failing = FakeProvider(error=RuntimeError("boom"))
    stored = dt.refresh_terms(factory, failing)
    assert stored.warnings == ("ai_failed",) and dt.load_term_set(factory) == stored
    working = FakeProvider(GOOD)
    assert dt.refresh_terms(factory, working).source == dt.SOURCE_AI
    assert len(working.requests) == 1


def test_no_catalog_stores_the_default_but_keeps_a_manual_list(
    factory: sessionmaker[Session],
) -> None:
    stored = dt.refresh_terms(factory, FakeProvider(GOOD))
    assert stored.terms == dt.DEFAULT_TERMS and stored.warnings == ("no_catalog",)
    edited, _ = dt.manual_term_set([{"term": "lamp", "role": "round"}])
    assert edited is not None
    dt.save_term_set(factory, edited)
    assert dt.refresh_terms(factory, FakeProvider(GOOD)) == edited


def test_a_manual_list_is_not_replaced_by_a_changed_catalog_but_raises_the_flag(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    manual, _ = dt.manual_term_set(
        [{"term": "lamp", "role": "round"}], dt.current_catalog_hash(factory)
    )
    assert manual is not None and manual.source == dt.SOURCE_MANUAL
    dt.save_term_set(factory, manual)
    provider = FakeProvider(GOOD)
    assert dt.catalog_changed(factory) is False
    assert dt.refresh_terms(factory, provider) == manual  # the same catalog
    seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)  # the catalog changes
    assert dt.refresh_terms(factory, provider) == manual  # kept
    assert provider.requests == [] and dt.load_term_set(factory) == manual
    assert dt.catalog_changed(factory) is True
    again = dt.refresh_terms(factory, provider, force=True)  # "Soạn lại"
    assert again.source == dt.SOURCE_AI and len(provider.requests) == 1
    assert dt.catalog_changed(factory) is False


def test_a_forced_compose_whose_ai_fails_keeps_the_manual_list(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    manual, _ = dt.manual_term_set([{"term": "lamp", "role": "round"}], "old")
    assert manual is not None
    dt.save_term_set(factory, manual)
    assert dt.catalog_changed(factory) is True
    kept = dt.refresh_terms(factory, FakeProvider(error=RuntimeError("boom")), force=True)
    assert kept == manual and dt.load_term_set(factory) == manual
    assert dt.refresh_terms(factory, None, force=True) == manual


def test_an_ai_list_is_composed_again_by_itself_and_is_never_flagged(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    provider = FakeProvider(GOOD)
    first = dt.refresh_terms(factory, provider)
    seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)
    assert dt.catalog_changed(factory) is False  # only a manual list is flagged
    second = dt.refresh_terms(factory, provider)
    assert len(provider.requests) == 2 and second.catalog_hash != first.catalog_hash


def test_a_default_list_is_composed_as_soon_as_there_is_a_catalog(
    factory: sessionmaker[Session],
) -> None:
    provider = FakeProvider(GOOD)
    assert dt.refresh_terms(factory, provider).source == dt.SOURCE_DEFAULT
    seed_snapshot(factory, [("Son thỏi A", [])])
    assert dt.refresh_terms(factory, provider).source == dt.SOURCE_AI


def test_the_older_source_name_edited_reads_as_manual(factory: sessionmaker[Session]) -> None:
    from vian_studio.repositories import SettingRepository

    with factory() as session:
        SettingRepository(session).set(
            dt.SETTING_KEY, {"terms": [{"term": "lamp", "role": "round"}], "source": "edited"}
        )
        session.commit()
    loaded = dt.load_term_set(factory)
    assert loaded is not None and loaded.source == "manual"


def test_a_list_of_only_people_words_is_not_accepted_as_an_edit() -> None:
    edited, report = dt.manual_term_set([{"term": "face", "role": "person"}])
    assert edited is None and report.added == ("person",)


def test_a_damaged_stored_value_is_ignored(factory: sessionmaker[Session]) -> None:
    from vian_studio.repositories import SettingRepository

    with factory() as session:
        SettingRepository(session).set(dt.SETTING_KEY, {"terms": [{"term": "product"}]})
        session.commit()
    assert dt.load_term_set(factory) is None
    assert dt.effective_term_set(factory).terms == dt.DEFAULT_TERMS


# ------------------------------------------------------------------ a late answer (CHẶN a)


class Interrupted(FakeProvider):
    """A provider whose answer comes late: `during` runs while the AI is "thinking"."""

    def __init__(
        self,
        during: Any,
        answer: Any = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(answer, error)
        self.during = during

    def complete_json(self, request: AiRequest) -> AiResult:
        self.during()
        return super().complete_json(request)


def _manual(*terms: str) -> dt.TermSet:
    edited, _ = dt.manual_term_set([{"term": t, "role": "main"} for t in terms])
    assert edited is not None
    return edited


def test_a_list_saved_by_hand_while_the_ai_thinks_is_not_overwritten(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    provider = Interrupted(
        lambda: dt.save_term_set(factory, _manual("sofa"), stamp_catalog=True), GOOD
    )
    got = dt.refresh_terms_ex(factory, provider)
    stored = dt.load_term_set(factory)
    assert got.outcome == dt.OUTCOME_SUPERSEDED
    assert stored is not None and stored.source == dt.SOURCE_MANUAL
    assert "sofa" in _names(stored.terms) and "lipstick" not in _names(stored.terms)
    assert got.term_set == stored
    assert stored.catalog_hash == dt.current_catalog_hash(factory)
    assert dt.catalog_changed(factory) is False


def test_an_ai_error_that_comes_late_does_not_overwrite_the_manual_list_either(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    provider = Interrupted(
        lambda: dt.save_term_set(factory, _manual("sofa"), stamp_catalog=True),
        error=RuntimeError("boom"),
    )
    got = dt.refresh_terms_ex(factory, provider)
    stored = dt.load_term_set(factory)
    assert got.outcome == dt.OUTCOME_SUPERSEDED
    assert stored is not None and stored.source == dt.SOURCE_MANUAL
    assert stored.warnings == () and "sofa" in _names(stored.terms)  # not the default + ai_failed


def test_catalog_a_answering_after_catalog_b_is_dropped(factory: sessionmaker[Session]) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    b_answer = _answer(("lamp", "round"))

    def import_b_and_compose_it() -> None:
        seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)
        assert dt.refresh_terms_ex(factory, FakeProvider(b_answer)).outcome == dt.OUTCOME_SAVED

    got = dt.refresh_terms_ex(factory, Interrupted(import_b_and_compose_it, GOOD))
    stored = dt.load_term_set(factory)
    assert got.outcome == dt.OUTCOME_SUPERSEDED
    assert stored is not None and stored.source == dt.SOURCE_AI
    assert "lamp" in _names(stored.terms) and "lipstick" not in _names(stored.terms)
    assert stored.catalog_hash == dt.current_catalog_hash(factory)
    assert dt.catalog_changed(factory) is False


def test_catalog_a_answering_while_b_is_not_composed_yet_is_dropped_too(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    provider = Interrupted(
        lambda: seed_snapshot(factory, [("Đèn C", [])], replace_approved=True), GOOD
    )
    assert dt.refresh_terms_ex(factory, provider).outcome == dt.OUTCOME_SUPERSEDED
    assert dt.load_term_set(factory) is None  # nothing stored under B's hash by A's answer
    assert dt.refresh_terms(factory, FakeProvider(_answer(("lamp", "round")))).source == "ai"


def test_a_failing_ai_for_an_old_catalog_does_not_store_the_default_over_a_new_list(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])

    def import_b_and_compose_it() -> None:
        seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)
        dt.refresh_terms(factory, FakeProvider(_answer(("lamp", "round"))))

    provider = Interrupted(import_b_and_compose_it, error=RuntimeError("boom"))
    assert dt.refresh_terms_ex(factory, provider).outcome == dt.OUTCOME_SUPERSEDED
    stored = dt.load_term_set(factory)
    assert stored is not None and stored.source == dt.SOURCE_AI and stored.warnings == ()


def test_a_forced_compose_is_dropped_when_a_person_saves_meanwhile(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    first = _manual("lamp")
    dt.save_term_set(factory, first, stamp_catalog=True)
    second = _manual("sofa")
    provider = Interrupted(lambda: dt.save_term_set(factory, second, stamp_catalog=True), GOOD)
    got = dt.refresh_terms_ex(factory, provider, force=True)  # "Soạn lại"
    assert got.outcome == dt.OUTCOME_SUPERSEDED
    stored = dt.load_term_set(factory)
    assert stored is not None and "sofa" in _names(stored.terms) and stored.source == "manual"


def test_the_save_checks_the_revision_and_the_catalog_in_one_step(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    basis, _entries, _stored = dt._capture(factory)
    assert basis.revision == 0 and basis.catalog == dt.current_catalog_hash(factory)
    ai = dt.TermSet(dt.DEFAULT_TERMS, dt.SOURCE_AI, basis.catalog, "now", ())
    assert dt.save_term_set(factory, ai, basis=basis) is True
    assert dt.save_term_set(factory, ai, basis=basis) is False  # the revision moved on
    fresh, _e, _s = dt._capture(factory)
    assert fresh.revision == 1
    seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)
    assert dt.save_term_set(factory, ai, basis=fresh) is False  # the catalog moved on


def test_a_record_stored_before_revisions_existed_counts_as_revision_zero(
    factory: sessionmaker[Session],
) -> None:
    from vian_studio.repositories import SettingRepository

    with factory() as session:
        SettingRepository(session).set(
            dt.SETTING_KEY, {"terms": [{"term": "lamp", "role": "round"}], "source": "manual"}
        )
        session.commit()
    basis, _entries, stored = dt._capture(factory)
    assert basis.revision == 0 and stored is not None
    assert dt.save_term_set(factory, _manual("sofa"), basis=basis) is True


# ------------------------------------------------------------------ a "Soạn lại" that fails


def test_a_forced_compose_over_a_manual_list_says_why_it_kept_it(
    factory: sessionmaker[Session],
) -> None:
    seed_snapshot(factory, [("Son thỏi A", [])])
    dt.save_term_set(factory, _manual("sofa"), stamp_catalog=True)
    seed_snapshot(factory, [("Đèn C", [])], replace_approved=True)  # the flag is up
    before = dt.load_term_set(factory)
    failed = dt.refresh_terms_ex(factory, FakeProvider(error=RuntimeError("boom")), force=True)
    assert failed.outcome == dt.OUTCOME_KEPT_MANUAL_AI_FAILED and failed.term_set == before
    assert dt.catalog_changed(factory) is True and dt.load_term_set(factory) == before
    unusable = dt.refresh_terms_ex(factory, FakeProvider(_answer(("product", "main"))), force=True)
    assert unusable.outcome == dt.OUTCOME_KEPT_MANUAL_AI_FAILED
    no_tool = dt.refresh_terms_ex(factory, None, force=True)
    assert no_tool.outcome == dt.OUTCOME_KEPT_MANUAL_AI_FAILED
    assert dt.load_term_set(factory) == before and dt.catalog_changed(factory) is True
    warnings = dt.compose_warnings(failed.outcome)
    assert warnings[0]["code"] == "compose_kept_manual_ai_failed"
    assert "bản bạn đã sửa tay" in warnings[0]["message"]


def test_a_forced_compose_without_a_catalog_keeps_the_manual_list_and_says_so(
    factory: sessionmaker[Session],
) -> None:
    dt.save_term_set(factory, _manual("sofa"), stamp_catalog=True)
    got = dt.refresh_terms_ex(factory, FakeProvider(GOOD), force=True)
    assert got.outcome == dt.OUTCOME_KEPT_MANUAL_NO_CATALOG
    assert dt.compose_warnings(got.outcome)[0]["code"] == "compose_kept_manual_no_catalog"
    assert dt.compose_warnings(dt.OUTCOME_SAVED) == []


# ------------------------------------------------------------------ hyphenated abstract words


@pytest.mark.parametrize("word", ["wooden-table", "smart-device", "wooden table", "smart device"])
def test_the_last_word_counts_split_on_a_space_or_a_hyphen(word: str) -> None:
    terms, report = dt.sanitize_terms([{"term": word, "role": "main"}, "lamp"])
    assert word not in _names(terms) and report.abstract == (word,)
    assert "lamp" in _names(terms)
    assert dt.sanitize_terms([{"term": "table-lamp", "role": "main"}])[0][0].term == "table-lamp"


def test_an_ai_answer_with_hyphenated_abstract_words_is_filtered() -> None:
    answer = _answer(("wooden-table", "main"), ("smart-device", "main"), ("lamp", "round"))
    got = dt.compose_terms(FakeProvider(answer), [dt.CatalogEntry("Đèn C")])
    assert _names(got.terms) == ["lamp", "face", "person"]


# ------------------------------------------------------------------ what the AI reads


def _describe_catalog(
    factory: sessionmaker[Session], snapshot_id: uuid.UUID, rows: list[tuple[str, str, str]]
) -> None:
    from vian_studio.models import BrandSnapshot

    with factory() as session:
        snapshot = session.get_one(BrandSnapshot, snapshot_id)
        snapshot.extracted_data = {
            "entries": [
                {
                    "name": n,
                    "kind": "item",
                    "category": c,
                    "details": {"note": note} if note else {},
                }
                for n, c, note in rows
            ]
        }
        session.commit()


def test_the_approved_description_reaches_the_ai_and_the_hash(
    factory: sessionmaker[Session],
) -> None:
    snapshot_id, _ids = seed_snapshot(factory, [("Son A", []), ("Đèn C", [])])
    _describe_catalog(factory, snapshot_id, [("Son A", "Môi", "Son lì màu đỏ"), ("Đèn C", "", "")])
    entries = dt.catalog_entries(factory)
    assert [(e.name, e.category, e.note) for e in entries] == [
        ("Son A", "Môi", "Son lì màu đỏ"),
        ("Đèn C", "", ""),
    ]
    assert "Son lì màu đỏ" in dt.build_request(entries).prompt
    # no description: the hash is the one it always was
    plain = dt.catalog_hash([dt.CatalogEntry("Đèn C", "Đèn")])
    assert plain == hashlib.sha1("Đèn:Đèn C".encode()).hexdigest()[:16]  # noqa: S324
    assert dt.catalog_hash([dt.CatalogEntry("Đèn C", "Đèn", "x")]) != plain


def test_changing_only_the_description_composes_again(factory: sessionmaker[Session]) -> None:
    snapshot_id, _ids = seed_snapshot(factory, [("Son A", [])])
    _describe_catalog(factory, snapshot_id, [("Son A", "Môi", "Son lì")])
    provider = FakeProvider(GOOD)
    first = dt.refresh_terms(factory, provider)
    assert dt.refresh_terms(factory, provider) == first and len(provider.requests) == 1
    _describe_catalog(factory, snapshot_id, [("Son A", "Môi", "Son bóng dạng gel")])
    second = dt.refresh_terms(factory, provider)
    assert len(provider.requests) == 2 and second.catalog_hash != first.catalog_hash
    assert "Son bóng dạng gel" in provider.requests[1].prompt


def test_a_long_catalog_is_sampled_across_its_categories_and_the_hash_covers_all() -> None:
    entries = [dt.CatalogEntry(f"Tên {c}{i:02d}", c) for c in "ABCDEFG" for i in range(12)]
    assert len(entries) == 84 > dt.MAX_CATALOG_NAMES
    shown = dt.sample_entries(entries)
    assert len(shown) == dt.MAX_CATALOG_NAMES
    assert {e.category for e in shown} == set("ABCDEFG")
    assert dt.sample_entries(entries) == shown  # the same sample every time
    request = dt.build_request(entries)
    assert "84 mục; đây là 60 mục đại diện" in request.prompt
    assert dt.catalog_hash(entries) != dt.catalog_hash(entries[:60])
    small = dt.build_request(entries[:10])
    assert "đại diện" not in small.prompt
    # a category at the end of the list is not cut off
    tail = [dt.CatalogEntry(f"Tên {i:02d}", "A") for i in range(70)] + [dt.CatalogEntry("Z", "Z")]
    assert "Z" in {e.name for e in dt.sample_entries(tail)}


# ------------------------------------------------------------------ the score floors


def test_a_term_has_the_floor_of_its_role_and_an_approved_one_replaces_the_default(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    from vian_studio.intelligence.regions import region_profile, term_floors
    from vian_studio.repositories import SettingRepository

    terms = dt.TermSet(dt.DEFAULT_TERMS)
    floors = term_floors(settings, factory, terms)
    assert floors["bottle"].score == 0.25 and floors["bottle"].source == "default"
    assert floors["face"].score == 0.12 and floors["person"].score == 0.25
    assert floors["hand"].score == 0.25 and floors["face"].role == "person"
    raised = settings.model_copy(update={"regions_min_score": 0.3})
    floors = term_floors(raised, factory, terms)
    assert floors["bottle"].score == 0.3  # objects never go under the global floor
    assert floors["face"].score == 0.12  # people do not go through it

    with factory() as session:
        SettingRepository(session).set(
            dt.APPROVED_THRESHOLDS_KEY,
            {
                "scores": {
                    "Bottle": 0.4,
                    "face": 0.2,
                    "lamp": "x",
                    "jar": 0,
                    "cup": True,
                    "box": 1.5,
                }
            },
        )
        session.commit()
    floors = term_floors(settings, factory, terms)
    assert (floors["bottle"].score, floors["bottle"].source) == (0.4, "approved")
    assert (floors["face"].score, floors["face"].source) == (0.2, "approved")
    for ignored in ("jar", "cup", "box", "lamp"):  # not a score between 0 (excluded) and 1
        assert floors.get(ignored) is None or floors[ignored].source == "default"
    assert (
        floors["jar"].score == 0.25 and floors["cup"].score == 0.25 and floors["box"].score == 0.25
    )
    profile = region_profile(settings, factory, "owlv2-test")
    assert profile.label_min_scores["bottle"] == 0.4 and profile.people_min_scores["face"] == 0.2
    assert profile.people_min_scores["person"] == 0.25


def test_an_approved_floor_changes_nothing_for_food(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    from vian_studio.intelligence.regions import region_profile
    from vian_studio.repositories import SettingRepository

    with factory() as session:
        SettingRepository(session).set(dt.APPROVED_THRESHOLDS_KEY, {"scores": {"pot": 0.9}})
        session.commit()
    food = settings.model_copy(update={"industry": "food"})
    profile = region_profile(food, factory, "owlv2-test")
    assert (
        profile.label_min_scores == LABEL_MIN_SCORES == {"pot": 0.30, "bowl": 0.35, "plate": 0.35}
    )
    assert profile.prompts == DETECT_PROMPTS


# ------------------------------------------------------------------ the default list says so


def test_the_default_list_carries_the_sentence_and_its_warning() -> None:
    source = (Path(dt.__file__)).read_text(encoding="utf-8")
    assert "mặc định an toàn khi chưa có bộ từ AI soạn" in source
    assert len(dt.DEFAULT_TERMS) == 14


# ------------------------------------------------------------------ the stage


class FakeDetector:
    version = "owlv2-test"
    model_id = "fake/owlv2"

    def __init__(self, boxes: list[RegionBox] | None = None) -> None:
        self.boxes = boxes or []
        self.prompts: list[tuple[str, ...]] = []

    def detect(self, image: Path, prompts: Sequence[str]) -> list[RegionBox]:
        self.prompts.append(tuple(prompts))
        return list(self.boxes)


def _stage(settings: Settings, factory: sessionmaker[Session], detector: FakeDetector) -> Any:
    return RegionsStage(settings, factory, detector, motion=lambda *_a, **_k: None)


def _regions(factory: sessionmaker[Session], scene_id: uuid.UUID) -> Any:
    with factory() as session:
        return session.get(Scene, scene_id).regions  # type: ignore[union-attr]


def _store(factory: sessionmaker[Session], *pairs: tuple[str, str]) -> dt.TermSet:
    terms, _ = dt.sanitize_terms([{"term": t, "role": r} for t, r in pairs])
    stored = dt.TermSet(terms, dt.SOURCE_AI, "cat", "now", ())
    dt.save_term_set(factory, stored)
    return stored


def test_general_asks_the_list_and_stores_the_scene_under_the_list_version(
    settings: Settings, factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")  # the names people read follow the environment
    get_settings.cache_clear()
    stored = _store(factory, ("bottle", "round"), ("handbag", "main"), ("hand", "person"))
    source = add_source(settings, factory)
    scene = add_scene(settings, factory, source, start_ms=0)
    detector = FakeDetector(
        [
            RegionBox("bottle", (0.2, 0.2, 0.6, 0.8), 0.6),
            RegionBox("handbag", (0.0, 0.0, 0.1, 0.1), 0.20),  # under the 0.25 default floor
            RegionBox("face", (0.7, 0.1, 0.85, 0.25), 0.5),
            RegionBox("hand", (0.6, 0.6, 0.8, 0.9), 0.4),
            RegionBox("hand", (0.1, 0.8, 0.2, 0.9), 0.2),  # under the floor of a person word
        ]
    )
    result = _stage(settings, factory, detector).run_source(source)
    assert result.detected == 1
    assert detector.prompts[0] == (
        "a photo of a bottle",
        "a photo of a handbag",
        "a photo of a face",
        "a photo of a person",
        "a photo of a hand",
    )
    assert detector.prompts[0] != DETECT_PROMPTS
    data = _regions(factory, scene)
    assert data["version"] == f"owlv2-test+general+{stored.digest}"
    assert [b["label"] for b in data["boxes"]] == ["bottle"]
    assert data["boxes"][0]["label_vi"] == "vật chính"
    assert "steam_ok" not in data["boxes"][0]
    assert data["dish_center"] == pytest.approx([0.4, 0.5])
    assert [b["label"] for b in data["faces"]] == ["face"]
    assert [b["label"] for b in data["people"]] == ["hand"]
    assert data["people"][0]["label_vi"] == "tay"
    assert "lid_open_ms" not in data
    get_settings.cache_clear()


def test_a_changed_list_makes_the_next_pass_pick_the_scenes_again(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source = add_source(settings, factory)
    add_scene(settings, factory, source, start_ms=0)
    add_scene(settings, factory, source, start_ms=2000)
    detector = FakeDetector([RegionBox("bottle", (0.2, 0.2, 0.6, 0.8), 0.6)])
    _stage(settings, factory, detector).run_source(source)
    first = regions_version(settings, factory)
    assert select_targets(factory, first) == []

    lines: list[str] = []
    assert run_backfill(settings, factory=factory, dry_run=True, report=lines.append) == 0
    assert "0 cảnh sẽ được dò" in "\n".join(lines)

    _store(factory, ("lamp", "round"))
    second = regions_version(settings, factory)
    assert second != first and second.startswith("owlv2-test+general+")
    lines.clear()
    assert run_backfill(settings, factory=factory, dry_run=True, report=lines.append) == 0
    assert "2 cảnh sẽ được dò" in "\n".join(lines) and second in "\n".join(lines)
    _stage(settings, factory, detector).run_source(source)
    assert select_targets(factory, second) == []


def test_changing_the_industry_picks_the_scenes_again_and_food_is_unchanged(
    settings: Settings, factory: sessionmaker[Session], tmp_path: Path
) -> None:
    source = add_source(settings, factory)
    add_scene(settings, factory, source, start_ms=0)
    food = settings.model_copy(update={"industry": "food"})
    _stage(food, factory, FakeDetector([RegionBox("bowl", (0.2, 0.4, 0.8, 0.9), 0.5)])).run_source(
        source
    )
    assert regions_version(food, factory) == "owlv2-test"
    assert select_targets(factory, regions_version(food, factory)) == []
    general_version = regions_version(settings, factory)
    assert general_version != "owlv2-test"
    assert len(select_targets(factory, general_version)) == 1  # the food scene is redone


def test_food_asks_the_six_prompts_and_keeps_its_floors(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    food = settings.model_copy(update={"industry": "food"})
    source = add_source(settings, factory)
    scene = add_scene(settings, factory, source, start_ms=0)
    detector = FakeDetector(
        [
            RegionBox("pot", (0.0, 0.0, 0.2, 0.2), 0.25),  # under the pot floor
            RegionBox("bowl", (0.2, 0.4, 0.8, 0.9), 0.5),
        ]
    )
    _stage(food, factory, detector).run_source(source)
    assert detector.prompts[0] == DETECT_PROMPTS
    assert LABEL_MIN_SCORES == {"pot": 0.30, "bowl": 0.35, "plate": 0.35}
    data = _regions(factory, scene)
    assert data["version"] == "owlv2-test" and [b["label"] for b in data["boxes"]] == ["bowl"]
    assert data["boxes"][0]["steam_ok"] is True


# ------------------------------------------------------------------ the library warning


def test_half_the_scenes_without_a_main_box_raises_the_warning(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source = add_source(settings, factory)
    for index in range(6):
        add_scene(settings, factory, source, start_ms=index * 2000)
    _stage(settings, factory, FakeDetector()).run_source(source)  # nothing found anywhere
    version = regions_version(settings, factory)
    warnings = dt.library_warnings(factory, version)
    assert [w["code"] for w in warnings] == ["regions_low_main"]
    assert warnings[0]["share"] == 1.0 and warnings[0]["scenes"] == 6
    assert "kiểm lại danh mục" in warnings[0]["message"]
    _store(factory, ("lamp", "round"))  # another list: the old flag does not apply
    assert dt.library_warnings(factory, regions_version(settings, factory)) == []


def test_the_warning_is_cleared_when_enough_scenes_have_a_box(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source = add_source(settings, factory)
    ids = [add_scene(settings, factory, source, start_ms=i * 2000) for i in range(6)]
    empty = _stage(settings, factory, FakeDetector())
    empty.run_source(source)
    version = regions_version(settings, factory)
    assert dt.library_warnings(factory, version)
    found = FakeDetector([RegionBox("bottle", (0.2, 0.2, 0.6, 0.8), 0.6)])
    stage = _stage(settings, factory, found)
    targets = select_targets(factory, version, only_missing=False)
    assert len(targets) == 6
    stage.run_targets(targets[:4])  # four of six now have a box: 2 of 6 are still empty
    assert dt.library_warnings(factory, version) == []
    assert all(_regions(factory, i) is not None for i in ids)


def test_a_small_library_or_an_unfinished_pass_gives_no_warning(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source = add_source(settings, factory)
    for index in range(3):  # under LOW_MAIN_MIN_SCENES
        add_scene(settings, factory, source, start_ms=index * 2000)
    _stage(settings, factory, FakeDetector()).run_source(source)
    version = regions_version(settings, factory)
    assert dt.library_warnings(factory, version) == []
    for index in range(3, 9):
        add_scene(settings, factory, source, start_ms=index * 2000)
    stage = _stage(settings, factory, FakeDetector())
    stage.run_targets(select_targets(factory, version)[:2])  # 4 scenes still wait
    assert dt.library_warnings(factory, version) == []
    stage.run_source(source)
    assert dt.library_warnings(factory, version)


def test_food_never_stores_the_warning(settings: Settings, factory: sessionmaker[Session]) -> None:
    food = settings.model_copy(update={"industry": "food"})
    source = add_source(settings, factory)
    for index in range(6):
        add_scene(settings, factory, source, start_ms=index * 2000)
    _stage(food, factory, FakeDetector()).run_source(source)
    assert dt.library_warnings(factory, "owlv2-test") == []


def _flagged_library(
    settings: Settings, factory: sessionmaker[Session], count: int = 6
) -> tuple[uuid.UUID, list[uuid.UUID], str]:
    source = add_source(settings, factory)
    ids = [add_scene(settings, factory, source, start_ms=i * 2000) for i in range(count)]
    _stage(settings, factory, FakeDetector()).run_source(source)  # nothing found anywhere
    version = regions_version(settings, factory)
    assert dt.library_warnings(factory, version)
    return source, ids, version


def test_a_scene_waiting_for_detection_hides_the_flag_until_the_next_pass(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source, _ids, version = _flagged_library(settings, factory)
    add_scene(settings, factory, source, start_ms=99_000)  # imported after the pass
    assert dt.count_pending(factory, version) == len(select_targets(factory, version)) == 1
    assert dt.library_warnings(factory, version) == []  # not "6 of 6": one scene is unknown
    _stage(settings, factory, FakeDetector()).run_source(source)
    (warning,) = dt.library_warnings(factory, version)
    assert warning["scenes"] == 7 and warning["share"] == 1.0


def test_a_changed_scene_set_hides_the_flag_even_when_nothing_waits(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    _source, ids, version = _flagged_library(settings, factory)
    with factory() as session:  # five scenes of the pass become ineligible (a stale 6/6)
        for scene_id in ids[:5]:
            scene = session.get_one(Scene, scene_id)
            scene.quality_scores = {**(scene.quality_scores or {}), "blocked": True}
        session.commit()
    assert dt.count_pending(factory, version) == 0
    assert dt.library_warnings(factory, version) == []  # 1 scene is under the minimum anyway
    with factory() as session:  # one of the 6 is eligible again but the set differs from the count
        scene = session.get_one(Scene, ids[0])
        scene.quality_scores = {**(scene.quality_scores or {}), "blocked": False}
        session.commit()
    assert dt.library_warnings(factory, version) == []


def test_a_pass_with_nothing_to_detect_still_counts_again(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    from vian_studio.repositories import SettingRepository

    _store(factory, ("bottle", "round"))
    source, ids, version = _flagged_library(settings, factory)
    with factory() as session:  # four scenes now have a main box (a rerun elsewhere)
        for scene_id in ids[:4]:
            scene = session.get_one(Scene, scene_id)
            scene.regions = {**scene.regions, "dish_center": [0.5, 0.5]}
        session.commit()
    assert dt.library_warnings(factory, version) == []  # the old count no longer matches
    stage = _stage(settings, factory, FakeDetector())
    assert stage.run_source(source).detected == 0  # no target: the pass has nothing to detect
    with factory() as session:
        assert SettingRepository(session).get_value(dt.WARNING_KEY) is None  # counted again: clear


def test_the_default_list_and_the_low_main_warning_come_together(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    source = add_source(settings, factory)
    for index in range(6):
        add_scene(settings, factory, source, start_ms=index * 2000)
    _stage(settings, factory, FakeDetector()).run_source(source)
    version = regions_version(settings, factory)
    default = dt.effective_term_set(factory)
    assert default.source == dt.SOURCE_DEFAULT
    found = dt.library_warnings(factory, version, default)
    assert [w["code"] for w in found] == ["regions_low_main", "no_catalog"]
    assert found[0]["share"] == 1.0 and found[1]["share"] is None and found[1]["scenes"] is None
    assert "mặc định" in found[1]["message"]
    assert [w["code"] for w in dt.library_warnings(factory, version)] == ["regions_low_main"]
    ai_failed = dt.TermSet(dt.DEFAULT_TERMS, dt.SOURCE_DEFAULT, None, "now", ("ai_failed",))
    assert [w["code"] for w in dt.default_list_warnings(ai_failed)] == ["ai_failed"]
    unusable = dt.TermSet(dt.DEFAULT_TERMS, dt.SOURCE_DEFAULT, None, "now", ("ai_unusable",))
    assert [w["code"] for w in dt.default_list_warnings(unusable)] == ["ai_unusable"]
    assert dt.default_list_warnings(_manual("sofa")) == []  # a list of its own: no default warning
    ai = dt.TermSet(dt.DEFAULT_TERMS, dt.SOURCE_AI, "h", "now", ())
    assert dt.default_list_warnings(ai) == []


# ------------------------------------------------------------------ the cut profile and the regions


def _scene_data(factory: sessionmaker[Session], scene_id: uuid.UUID, **values: Any) -> None:
    with factory() as session:
        scene = session.get_one(Scene, scene_id)
        for key, value in values.items():
            setattr(scene, key, value)
        session.commit()


def _cut_profile(factory: sessionmaker[Session], scene_id: uuid.UUID) -> Any:
    with factory() as session:
        return session.get_one(Scene, scene_id).cut_profile


def test_a_general_cut_profile_made_on_other_regions_is_measured_again_and_food_is_not(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    import numpy as np

    from vian_studio.intelligence import cut_profile as cut

    frames = np.zeros((20, 192, 108, 3), np.uint8)
    box = {"label": "bottle", "box": [0.1, 0.2, 0.9, 0.9], "score": 0.6}
    bowl = {"label": "bowl", "box": [0.1, 0.2, 0.9, 0.9], "score": 0.6}  # food boxes are dishes
    old = "owlv2-test+general+aaaaaaaa"
    new = "owlv2-test+general+bbbbbbbb"
    general_profile = cut.compute_cut_profile(frames, {"version": old, "boxes": [box]})
    food_profile = cut.compute_cut_profile(frames, {"version": "owlv2-test", "boxes": [bowl]})
    assert general_profile is not None and food_profile is not None
    assert general_profile["regions_version"] == old and general_profile["with_regions"] is True
    assert "regions_version" not in food_profile  # a food profile is exactly what it was

    source = add_source(settings, factory)
    general_scene = add_scene(settings, factory, source, start_ms=0)
    food_scene = add_scene(settings, factory, source, start_ms=2000)
    _scene_data(
        factory,
        general_scene,
        regions={"version": old, "boxes": [box]},
        cut_profile=general_profile,
    )
    _scene_data(
        factory,
        food_scene,
        regions={"version": "owlv2-test", "boxes": [box]},
        cut_profile=food_profile,
    )
    assert cut.select_targets(factory) == []
    # the word list changed and the scene was detected again: the measured box may have moved
    _scene_data(factory, general_scene, regions={"version": new, "boxes": []})
    assert [t.scene_id for t in cut.select_targets(factory)] == [general_scene]
    # a food version in the regions of a food scene never selects it (its profile records none)
    _scene_data(factory, food_scene, regions={"version": "owlv2-other", "boxes": []})
    assert [t.scene_id for t in cut.select_targets(factory)] == [general_scene]
    # the industry changed from general to food: the old general profile is stale too
    _scene_data(factory, general_scene, regions={"version": "owlv2-test", "boxes": [bowl]})
    assert [t.scene_id for t in cut.select_targets(factory)] == [general_scene]
    # a general profile made before the key existed, on general regions: measured again
    _scene_data(factory, general_scene, regions={"version": new, "boxes": [box]})
    legacy = {k: v for k, v in general_profile.items() if k != "regions_version"}
    _scene_data(factory, general_scene, cut_profile=legacy)
    assert [t.scene_id for t in cut.select_targets(factory)] == [general_scene]
    _scene_data(factory, general_scene, cut_profile={**legacy, "regions_version": new})
    assert cut.select_targets(factory) == []


def test_writing_regions_of_another_version_drops_a_profile_measured_on_the_old_ones(
    settings: Settings, factory: sessionmaker[Session]
) -> None:
    _store(factory, ("bottle", "round"))
    source = add_source(settings, factory)
    stale = add_scene(settings, factory, source, start_ms=0)
    food_like = add_scene(settings, factory, source, start_ms=2000)
    current_version = regions_version(settings, factory)
    _scene_data(
        factory,
        stale,
        cut_profile={"version": "cut-profile-v2", "with_regions": True, "regions_version": "old"},
    )
    _scene_data(
        factory,
        food_like,
        cut_profile={"version": "cut-profile-v2", "with_regions": True},  # no key: food-like
    )
    detector = FakeDetector([RegionBox("bottle", (0.2, 0.2, 0.6, 0.8), 0.6)])
    _stage(settings, factory, detector).run_source(source)
    assert _regions(factory, stale)["version"] == current_version
    assert _cut_profile(factory, stale) is None  # dropped: the next cut-profile pass measures it
    assert _cut_profile(factory, food_like) is not None  # nothing recorded, nothing touched
    # a profile measured on exactly these regions stays
    _scene_data(
        factory,
        stale,
        cut_profile={"version": "cut-profile-v2", "regions_version": current_version},
    )
    _stage(settings, factory, detector).run_targets(
        select_targets(factory, current_version, only_missing=False)
    )
    assert _cut_profile(factory, stale) is not None
