"""The detector word list API (api/routes/detector_terms.py), the refresh after a catalog import
and the library warning on GET /api/sources. The AI is a fake; no model, no network."""

import json
from typing import Any

import pytest
from sqlalchemy import select
from tests.helpers.brand import seed_snapshot
from tests.helpers.scenes import add_scene, add_source
from tests.integration.api.conftest import ApiEnv, ApiEnvBuilder

from vian_studio.ai.base import AiRequest, AiResult, ProviderMissing, ProviderUsageLimit
from vian_studio.api.dependencies import get_optional_ai_provider
from vian_studio.intelligence import detector_terms as dt
from vian_studio.intelligence.regions import regions_version
from vian_studio.models import AuditEvent, Scene
from vian_studio.repositories import SettingRepository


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


REFRESH_BUILD = "vian_studio.intelligence.detector_refresh.build_provider"
ANSWER = {
    "terms": [
        {"term": "lipstick", "role": "main"},
        {"term": "bottle", "role": "round"},
        {"term": "product", "role": "main"},
        {"term": "face", "role": "person"},
    ]
}


@pytest.fixture
def general(build_env: ApiEnvBuilder) -> ApiEnv:
    env = build_env(industry="general")
    env.login()
    return env


def _terms(body: dict[str, Any]) -> list[tuple[str, str]]:
    return [(t["term"], t["role"]) for t in body["terms"]]


def test_general_without_a_catalog_shows_the_default_list_and_a_warning(general: ApiEnv) -> None:
    response = general.client.get("/api/detector-terms")
    assert response.status_code == 200
    body = response.json()
    assert body["industry"] == "general" and body["editable"] is True
    assert body["source"] == "default" and body["max_terms"] == 14
    assert _terms(body) == [(t.term, t.role) for t in dt.DEFAULT_TERMS]
    assert [w["code"] for w in body["warnings"]] == ["no_catalog"]
    assert body["min_score"] == 0.25 and "Thiếu ở nguồn" in body["min_score_note"]
    assert body["regions_version"] == regions_version(general.settings, general.factory)
    assert body["regions_version"].startswith("owlv2-base-v4+general+")


def test_food_shows_its_six_fixed_words_and_refuses_edits(build_env: ApiEnvBuilder) -> None:
    env = build_env()
    env.login()
    body = env.client.get("/api/detector-terms").json()
    assert body["industry"] == "food" and body["editable"] is False and body["source"] == "fixed"
    assert [t["term"] for t in body["terms"]] == ["pot", "wok", "bowl", "plate", "face", "person"]
    assert body["regions_version"] == "owlv2-base-v4" and body["min_score"] is None
    for call in (
        lambda: env.client.put(
            "/api/detector-terms", json={"terms": [{"term": "lamp"}]}, headers=env.headers
        ),
        lambda: env.client.post("/api/detector-terms/compose", headers=env.headers),
    ):
        refused = call()
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "detector_terms_fixed"


def test_a_put_goes_through_the_same_check_and_changes_the_version(general: ApiEnv) -> None:
    before = general.client.get("/api/detector-terms").json()
    response = general.client.put(
        "/api/detector-terms",
        json={
            "terms": [
                {"term": "Lamp", "role": "round"},
                {"term": "furniture", "role": "main"},
                {"term": "lamp", "role": "main"},
                {"term": "sofa", "role": "main"},
            ]
        },
        headers=general.headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert _terms(body) == [
        ("lamp", "round"),
        ("sofa", "main"),
        ("face", "person"),
        ("person", "person"),
    ]
    assert body["source"] == "manual" and body["warnings"] == []
    assert body["filtered"]["abstract"] == ["furniture"]
    assert body["filtered"]["duplicate"] == ["lamp"]
    assert body["filtered"]["added"] == ["face", "person"]
    assert body["regions_version"] != before["regions_version"]
    assert general.client.get("/api/detector-terms").json()["terms"] == body["terms"]
    with general.factory() as session:
        assert "detector_terms.update" in {a.action for a in session.scalars(select(AuditEvent))}


def test_a_put_with_only_abstract_words_is_refused_and_changes_nothing(general: ApiEnv) -> None:
    response = general.client.put(
        "/api/detector-terms",
        json={"terms": [{"term": "product"}, {"term": "item"}]},
        headers=general.headers,
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "detector_terms_empty"
    assert general.client.get("/api/detector-terms").json()["source"] == "default"
    bad_role = general.client.put(
        "/api/detector-terms",
        json={"terms": [{"term": "lamp", "role": "x"}]},
        headers=general.headers,
    )
    assert bad_role.status_code == 422


def test_a_put_needs_the_csrf_token(general: ApiEnv) -> None:
    assert general.client.put("/api/detector-terms", json={"terms": []}).status_code in (401, 403)


def test_stale_scenes_count_the_scenes_the_next_rescan_redoes(general: ApiEnv) -> None:
    source = add_source(general.settings, general.factory)
    add_scene(general.settings, general.factory, source, start_ms=0)
    add_scene(general.settings, general.factory, source, start_ms=2000)
    assert general.client.get("/api/detector-terms").json()["stale_scenes"] == 2


def test_compose_asks_the_ai_for_the_approved_catalog(general: ApiEnv) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", []), ("Chai nước hoa B", [])])
    fake = FakeProvider(ANSWER)
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: fake
    response = general.client.post("/api/detector-terms/compose", headers=general.headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "ai" and body["warnings"] == []
    assert _terms(body) == [
        ("lipstick", "main"),
        ("bottle", "round"),
        ("face", "person"),
        ("person", "person"),
    ]
    assert body["catalog_hash"]
    assert "Son thỏi A" in fake.requests[0].prompt


def test_compose_with_a_failing_ai_answers_with_the_default_and_a_warning(
    general: ApiEnv,
) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: FakeProvider(
        error=ProviderUsageLimit("het luot")
    )
    body = general.client.post("/api/detector-terms/compose", headers=general.headers).json()
    assert body["source"] == "default"
    assert [w["code"] for w in body["warnings"]] == ["ai_failed"]
    assert "mặc định" in body["warnings"][0]["message"]


def _menu(*names: str) -> bytes:
    menu = {
        "restaurant": "Thương hiệu X",
        "source": "Danh mục",
        "currency_unit": "nghìn đồng",
        "vat_included": False,
        "notes": [],
        "needs_owner_review": False,
        "owner_approved_on": "2026-12-01",
        "aliases_to_confirm": [],
        "extras": [],
        "items": [{"category": "Môi", "name": name, "price": 100, "page": 1} for name in names],
        "sets": [],
    }
    return json.dumps(menu, ensure_ascii=False).encode()


def _upload(env: ApiEnv, data: bytes) -> Any:
    return env.client.post(
        "/api/brand/menu",
        content=data,
        headers={**env.headers, "Content-Type": "application/json"},
    )


def test_importing_the_catalog_drafts_the_list_once_per_catalog(
    general: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(ANSWER)
    monkeypatch.setattr(
        "vian_studio.intelligence.detector_refresh.build_provider", lambda *_a, **_k: fake
    )
    assert _upload(general, _menu("Son thỏi A", "Son kem B")).status_code == 200
    body = general.client.get("/api/detector-terms").json()
    assert body["source"] == "ai" and ("lipstick", "main") in _terms(body)
    assert len(fake.requests) == 1
    assert "Môi" in fake.requests[0].prompt  # the category travels with the name
    assert _upload(general, _menu("Son thỏi A", "Son kem B")).status_code == 200
    assert len(fake.requests) == 1  # the same catalog: no second call
    assert _upload(general, _menu("Son thỏi A", "Son kem C")).status_code == 200
    assert len(fake.requests) == 2


def test_an_ai_that_fails_never_fails_the_catalog_import(
    general: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(error=RuntimeError("boom"))
    monkeypatch.setattr(
        "vian_studio.intelligence.detector_refresh.build_provider", lambda *_a, **_k: fake
    )
    assert _upload(general, _menu("Son thỏi A")).status_code == 200
    body = general.client.get("/api/detector-terms").json()
    assert body["source"] == "default" and [w["code"] for w in body["warnings"]] == ["ai_failed"]


def test_food_catalog_import_does_not_ask_the_ai(
    build_env: ApiEnvBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env()
    env.login()

    def no_provider(*_a: Any, **_k: Any) -> None:
        raise AssertionError("food must not draft a detector list")

    monkeypatch.setattr("vian_studio.intelligence.detector_refresh.build_provider", no_provider)
    assert _upload(env, _menu("Canh cua")).status_code == 200


def _flag(env: ApiEnv, version: str) -> None:
    with env.factory() as session:
        SettingRepository(session).set(
            dt.WARNING_KEY,
            {
                "code": dt.LOW_MAIN_CODE,
                "share": 0.75,
                "scenes": 8,
                "without_main": 6,
                "version": version,
                "at": "now",
            },
        )
        session.commit()


def _scenes_without_a_main_box(env: ApiEnv, count: int) -> str:
    """`count` detected scenes none of which has a main box; stores the flag the stage stores."""
    source = add_source(env.settings, env.factory)
    version = regions_version(env.settings, env.factory)
    for index in range(count):
        scene = add_scene(env.settings, env.factory, source, start_ms=index * 2000)
        with env.factory() as session:
            session.get_one(Scene, scene).regions = {"version": version, "keyframe": "k"}
            session.commit()
    dt.update_main_warning(env.factory, version)
    return version


def _manual_list(env: ApiEnv) -> None:
    put = env.client.put(
        "/api/detector-terms", json={"terms": [{"term": "sofa"}]}, headers=env.headers
    )
    assert put.status_code == 200


def test_the_clip_library_carries_the_low_main_warning_while_it_is_current(
    general: ApiEnv,
) -> None:
    _manual_list(general)  # a list of its own: no default-list warning in the way
    assert general.client.get("/api/sources").json()["warnings"] == []
    _scenes_without_a_main_box(general, 6)
    warnings = general.client.get("/api/sources").json()["warnings"]
    assert [w["code"] for w in warnings] == ["regions_low_main"]
    assert warnings[0]["share"] == 1.0 and warnings[0]["scenes"] == 6
    assert "kiểm lại danh mục" in warnings[0]["message"]
    general.client.put(
        "/api/detector-terms", json={"terms": [{"term": "lamp"}]}, headers=general.headers
    )
    assert general.client.get("/api/sources").json()["warnings"] == []  # a new list, a new count


def test_the_clip_library_warns_while_the_default_list_is_in_force(
    general: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = general.client.get("/api/sources").json()
    assert [w["code"] for w in body["warnings"]] == ["no_catalog"]
    assert body["warnings"][0]["share"] is None and body["warnings"][0]["scenes"] is None
    assert "mặc định" in body["warnings"][0]["message"]
    # the AI fails on an imported catalog: another code for the same default list
    monkeypatch.setattr(REFRESH_BUILD, lambda *_a, **_k: FakeProvider(error=RuntimeError("x")))
    assert _upload(general, _menu("Son thỏi A")).status_code == 200
    codes = [w["code"] for w in general.client.get("/api/sources").json()["warnings"]]
    assert codes == ["ai_failed"]
    # an answer with only abstract words: unusable
    monkeypatch.setattr(
        REFRESH_BUILD, lambda *_a, **_k: FakeProvider({"terms": [{"term": "product"}]})
    )
    assert _upload(general, _menu("Son thỏi B")).status_code == 200
    codes = [w["code"] for w in general.client.get("/api/sources").json()["warnings"]]
    assert codes == ["ai_unusable"]
    # the AI answers: no default-list warning any more
    monkeypatch.setattr(REFRESH_BUILD, lambda *_a, **_k: FakeProvider(ANSWER))
    assert _upload(general, _menu("Son thỏi C")).status_code == 200
    assert general.client.get("/api/sources").json()["warnings"] == []


def test_the_clip_library_can_carry_both_warnings_at_once(general: ApiEnv) -> None:
    _scenes_without_a_main_box(general, 6)  # the default list is still in force
    warnings = general.client.get("/api/sources").json()["warnings"]
    assert [w["code"] for w in warnings] == ["regions_low_main", "no_catalog"]
    assert warnings[0]["share"] == 1.0 and warnings[0]["scenes"] == 6
    assert warnings[1]["share"] is None and warnings[1]["scenes"] is None


def test_a_scene_waiting_for_detection_hides_the_low_main_warning_in_the_api(
    general: ApiEnv,
) -> None:
    _manual_list(general)
    _scenes_without_a_main_box(general, 6)
    assert [w["code"] for w in general.client.get("/api/sources").json()["warnings"]] == [
        "regions_low_main"
    ]
    source = add_source(general.settings, general.factory)
    add_scene(general.settings, general.factory, source, start_ms=0)  # not detected yet
    assert general.client.get("/api/sources").json()["warnings"] == []


def test_food_library_never_shows_the_warning(build_env: ApiEnvBuilder) -> None:
    env = build_env()
    env.login()
    _flag(env, "owlv2-base-v4")
    assert env.client.get("/api/sources").json()["warnings"] == []


def test_a_manual_list_keeps_through_a_catalog_change_and_flags_it_until_compose(
    general: ApiEnv,
) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])
    put = general.client.put(
        "/api/detector-terms", json={"terms": [{"term": "sofa"}]}, headers=general.headers
    )
    assert put.json()["source"] == "manual" and put.json()["catalog_changed"] is False
    assert put.json()["catalog_hash"]
    seed_snapshot(general.factory, [("Đèn C", [])], replace_approved=True)
    body = general.client.get("/api/detector-terms").json()
    assert body["catalog_changed"] is True and ("sofa", "main") in _terms(body)
    assert body["source"] == "manual"
    fake = FakeProvider(ANSWER)
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: fake
    composed = general.client.post("/api/detector-terms/compose", headers=general.headers).json()
    assert composed["source"] == "ai" and composed["catalog_changed"] is False
    assert general.client.get("/api/detector-terms").json()["catalog_changed"] is False


def test_an_ai_list_is_never_flagged_and_food_neither(
    general: ApiEnv, build_env: ApiEnvBuilder
) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])
    dt.refresh_terms(general.factory, FakeProvider(ANSWER))
    seed_snapshot(general.factory, [("Đèn C", [])], replace_approved=True)
    assert general.client.get("/api/detector-terms").json()["catalog_changed"] is False
    food = build_env()
    food.login()
    assert food.client.get("/api/detector-terms").json()["catalog_changed"] is False


def test_every_word_has_its_real_floor_and_where_it_comes_from(general: ApiEnv) -> None:
    body = general.client.get("/api/detector-terms").json()
    floors = {t["term"]: (t["min_score"], t["min_score_source"]) for t in body["terms"]}
    assert floors["bottle"] == (0.25, "default") and floors["face"] == (0.12, "default")
    assert floors["person"] == (0.25, "default") and floors["hand"] == (0.25, "default")
    assert body["min_score"] == 0.25  # the default of an object word
    assert "mặc định an toàn" in body["min_score_note"].lower()
    with general.factory() as session:  # the user approved other floors (project knowledge)
        SettingRepository(session).set(
            dt.APPROVED_THRESHOLDS_KEY, {"scores": {"bottle": 0.4, "face": 0.2}}
        )
        session.commit()
    floors = {
        t["term"]: (t["min_score"], t["min_score_source"])
        for t in general.client.get("/api/detector-terms").json()["terms"]
    }
    assert floors["bottle"] == (0.4, "approved") and floors["face"] == (0.2, "approved")
    assert floors["person"] == (0.25, "default")


def test_food_words_have_no_general_floor(build_env: ApiEnvBuilder) -> None:
    env = build_env()
    env.login()
    terms = env.client.get("/api/detector-terms").json()["terms"]
    assert all(t["min_score"] is None and t["min_score_source"] is None for t in terms)


def test_hyphenated_abstract_words_are_refused_in_a_put(general: ApiEnv) -> None:
    response = general.client.put(
        "/api/detector-terms",
        json={"terms": [{"term": "wooden-table"}, {"term": "smart-device"}, {"term": "lamp"}]},
        headers=general.headers,
    )
    body = response.json()
    assert response.status_code == 200
    assert body["filtered"]["abstract"] == ["wooden-table", "smart-device"]
    assert [t["term"] for t in body["terms"]] == ["lamp", "face", "person"]


def test_a_compose_that_cannot_produce_a_list_says_so_and_keeps_the_manual_list(
    general: ApiEnv,
) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])
    _manual_list(general)
    seed_snapshot(general.factory, [("Đèn C", [])], replace_approved=True)
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: FakeProvider(
        error=ProviderUsageLimit("het luot")
    )
    body = general.client.post("/api/detector-terms/compose", headers=general.headers).json()
    assert body["source"] == "manual" and ("sofa", "main") in _terms(body)
    assert body["catalog_changed"] is True  # the flag and the hash stay as they were
    assert [w["code"] for w in body["warnings"]] == ["compose_kept_manual_ai_failed"]
    assert "bản bạn đã sửa tay" in body["warnings"][0]["message"]
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: None  # no AI tool
    body = general.client.post("/api/detector-terms/compose", headers=general.headers).json()
    assert body["source"] == "manual" and body["catalog_changed"] is True
    assert [w["code"] for w in body["warnings"]] == ["compose_kept_manual_ai_failed"]


def test_a_compose_whose_answer_comes_after_a_change_says_it_was_dropped(general: ApiEnv) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])

    class PutWhileThinking(FakeProvider):
        def complete_json(self, request: AiRequest) -> AiResult:
            general.client.put(
                "/api/detector-terms", json={"terms": [{"term": "sofa"}]}, headers=general.headers
            )
            return super().complete_json(request)

    general.app.dependency_overrides[get_optional_ai_provider] = lambda: PutWhileThinking(ANSWER)
    body = general.client.post("/api/detector-terms/compose", headers=general.headers).json()
    assert body["source"] == "manual" and ("sofa", "main") in _terms(body)
    assert [w["code"] for w in body["warnings"]] == ["compose_superseded"]


def test_compose_without_an_ai_tool_answers_with_the_default_not_a_503(general: ApiEnv) -> None:
    seed_snapshot(general.factory, [("Son thỏi A", [])])
    general.app.dependency_overrides[get_optional_ai_provider] = lambda: None
    response = general.client.post("/api/detector-terms/compose", headers=general.headers)
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "default" and [w["code"] for w in body["warnings"]] == ["ai_failed"]


def test_food_gets_its_409_even_when_the_ai_tool_is_missing(
    build_env: ApiEnvBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env()
    env.login()

    def missing(*_a: Any, **_k: Any) -> None:
        raise ProviderMissing("no tool on this machine")

    monkeypatch.setattr("vian_studio.api.dependencies.build_provider", missing)
    refused = env.client.post("/api/detector-terms/compose", headers=env.headers)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "detector_terms_fixed"


def test_an_import_with_a_catalog_description_sends_it_to_the_ai(
    general: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(ANSWER)
    monkeypatch.setattr(REFRESH_BUILD, lambda *_a, **_k: fake)
    menu = json.loads(_menu("Son thỏi A"))
    menu["items"][0]["note"] = "Son lì màu đỏ gạch"
    response = general.client.post(
        "/api/brand/menu",
        content=json.dumps(menu, ensure_ascii=False).encode(),
        headers={**general.headers, "Content-Type": "application/json"},
    )
    assert response.status_code == 200
    assert "Son lì màu đỏ gạch" in fake.requests[0].prompt
