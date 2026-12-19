"""Industry general plans no Flow scene: every route that MAKES Flow work answers 409
`flow_off_general` (the server's own industry, so a direct call is refused too); reading stays open;
food works as it always did."""

import uuid

from tests.integration.api.conftest import ApiEnv, ApiEnvBuilder
from tests.integration.api.test_coverage_routes import (
    events,
    resolve,
    seed,
    stored,
    stored_coverage,
)
from tests.integration.api.test_flow_routes import (
    body,
    make,
    nothing_written,
    ready,
    with_keyframes,
)


def general(build_env: ApiEnvBuilder) -> ApiEnv:
    api = build_env(industry="general")
    api.login()
    return api


def refused(response: object) -> None:
    status = response.status_code  # type: ignore[attr-defined]
    assert status == 409, response.text  # type: ignore[attr-defined]
    error = response.json()["error"]  # type: ignore[attr-defined]
    assert error["code"] == "flow_off_general"
    assert "Flow" in error["message"] and "hoạt hoạ" in error["message"]


# ---- the choice for the missing shots -----------------------------------------------------------


def test_choosing_flow_for_the_missing_shots_is_refused_in_general(
    build_env: ApiEnvBuilder,
) -> None:
    api = general(build_env)
    concept_id = seed(api, coverage=stored_coverage())
    for payload in ({"action": "flow"}, {"action": "flow", "confirm_cost": True}):
        refused(resolve(api, concept_id, payload))
    assert "choice" not in stored(api, concept_id)["coverage"]
    assert events(api) == []


def test_the_other_ways_to_fill_the_gaps_still_work_in_general(build_env: ApiEnvBuilder) -> None:
    api = general(build_env)
    concept_id = seed(api, coverage=stored_coverage())
    for action in ("upload", "animated", "edit_idea"):
        assert resolve(api, concept_id, {"action": action}).status_code == 200, action


def test_choosing_flow_still_works_in_food(env: ApiEnv) -> None:
    concept_id = seed(env, coverage=stored_coverage())
    response = resolve(env, concept_id, {"action": "flow", "confirm_cost": True})
    assert response.status_code == 200 and response.json()["waiting"] is True


# ---- making a package ---------------------------------------------------------------------------


def test_a_flow_package_for_a_missing_shot_is_refused_in_general(
    build_env: ApiEnvBuilder,
) -> None:
    api = general(build_env)
    ids = with_keyframes(api)
    concept_id = seed(api, coverage=stored_coverage())
    refused(make(api, concept_id, body(ids)))
    nothing_written(api, concept_id)


def test_a_flow_package_is_still_made_in_food(env: ApiEnv) -> None:
    concept_id, ids = ready(env)
    assert make(env, concept_id, body(ids)).status_code == 200


def test_a_flow_package_for_a_place_in_a_video_is_refused_in_general(
    build_env: ApiEnvBuilder,
) -> None:
    api = general(build_env)
    response = api.client.post(
        f"/api/timelines/{uuid.uuid4()}/flow-jobs",
        headers=api.headers,
        json={"insert_at": 1, "situation": "dao_chao", "confirm_cost": True},
    )
    refused(response)
    assert not (api.settings.data_root / "flow-jobs").exists()


def test_the_place_route_is_not_refused_in_food(env: ApiEnv) -> None:
    response = env.client.post(
        f"/api/timelines/{uuid.uuid4()}/flow-jobs",
        headers=env.headers,
        json={"insert_at": 1, "situation": "dao_chao", "confirm_cost": True},
    )
    assert response.status_code == 404  # no such script: the refusal is only for general


# ---- the clip of a package ----------------------------------------------------------------------


def test_importing_a_flow_clip_is_refused_in_general(build_env: ApiEnvBuilder) -> None:
    api = general(build_env)
    concept_id = seed(api, coverage=stored_coverage())
    response = api.client.post(
        f"/api/concepts/{concept_id}/flow-jobs/{uuid.uuid4()}/import",
        headers={**api.headers, "Content-Type": "video/mp4"},
        content=b"not a video",
    )
    refused(response)


# ---- reading and setting aside stay open --------------------------------------------------------


def test_reading_the_options_and_the_packages_stays_open_in_general(
    build_env: ApiEnvBuilder,
) -> None:
    api = general(build_env)
    concept_id = seed(api, coverage=stored_coverage())
    assert api.client.get("/api/flow/options").status_code == 200
    listed = api.client.get(f"/api/concepts/{concept_id}/flow-jobs")
    assert listed.status_code == 200 and listed.json()["jobs"] == []


def test_setting_a_package_aside_is_not_blocked_by_the_rule(build_env: ApiEnvBuilder) -> None:
    api = general(build_env)
    concept_id = seed(api, coverage=stored_coverage())
    response = api.client.post(
        f"/api/concepts/{concept_id}/flow-jobs/{uuid.uuid4()}/cancel", headers=api.headers
    )
    assert response.status_code == 404  # an unknown package, not "flow_off_general"
