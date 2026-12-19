"""`GET /api/session` tells the web UI which industry profile the server runs (VIAN_INDUSTRY)."""

import pytest
from tests.integration.api.conftest import ApiEnvBuilder
from tests.unit.test_industry import food_words_in

from vian_studio.config import get_settings
from vian_studio.planning.formats import FORMATS, all_formats


def test_the_session_says_food_by_default(build_env: ApiEnvBuilder) -> None:
    api = build_env()
    assert api.client.get("/api/session").json()["industry"] == "food"
    assert api.login()["industry"] == "food"


def test_the_session_says_general_for_a_general_install(build_env: ApiEnvBuilder) -> None:
    api = build_env(industry="general")
    assert api.client.get("/api/session").json()["industry"] == "general"
    assert api.login()["industry"] == "general"


def test_the_format_routes_name_the_formats_in_general(
    build_env: ApiEnvBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    api = build_env(industry="general")
    api.login()
    for key in FORMATS:
        for kind in ("animations", "transitions"):
            response = api.client.get(f"/api/formats/{key}/{kind}")
            assert response.status_code == 200, response.text
            name = response.json()["name"]
            assert name == all_formats("general")[key].name
            assert food_words_in(name) == []
    get_settings.cache_clear()


def test_the_format_routes_name_the_formats_in_food(build_env: ApiEnvBuilder) -> None:
    api = build_env()
    api.login()
    response = api.client.get("/api/formats/top3/animations")
    assert response.json()["name"] == "Top 3 nổi bật"  # the neutral wording of this package


def test_the_coverage_offers_of_general_leave_out_flow(build_env: ApiEnvBuilder) -> None:
    from vian_studio.api.routes.storyboard import COVERAGE_OFFERS, flow_allowed

    assert [o.action for o in COVERAGE_OFFERS] == ["upload", "animated", "flow", "edit_idea"]
    assert flow_allowed("food") and not flow_allowed("general")


def test_the_session_tells_the_cut_out_looks_are_off_and_why_to_weigh_them(
    build_env: ApiEnvBuilder,
) -> None:
    from vian_studio.rendering.segmentation import SEG_LICENSE_NOTICE

    off = build_env().client.get("/api/session").json()
    assert off["seg_enabled"] is False and off["seg_notice"] == SEG_LICENSE_NOTICE
    assert "dữ liệu huấn luyện có phần phi thương mại" in off["seg_notice"]
    assert build_env(seg_enabled=True).client.get("/api/session").json()["seg_enabled"] is True
