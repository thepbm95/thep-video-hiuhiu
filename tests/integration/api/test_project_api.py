"""GET/PUT /api/project and /api/project/questions (the web "Thiết lập dự án" screen)."""

import json
from pathlib import Path

from tests.integration.api.conftest import ApiEnvBuilder

from vian_studio.project_profile import ProjectProfile, load_profile, write_profile


def test_questions_are_the_ones_of_the_install_script(build_env: ApiEnvBuilder) -> None:
    from vian_studio.project_setup import QUESTIONS

    api = build_env()
    api.login()
    body = api.client.get("/api/project/questions").json()
    assert [q["key"] for q in body] == [q.key for q in QUESTIONS]
    assert body[-1]["required"] is True
    assert body[1]["choices"] == ["food", "general"]


def test_without_a_named_file_get_is_empty_and_put_is_refused(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    api = build_env()
    api.login()
    view = api.client.get("/api/project").json()
    assert view["configured"] is False and view["exists"] is False
    assert view["industry_in_force"] == "food" and view["industry_source"] == "default"
    refused = api.client.put("/api/project", json={"name": "A"}, headers=api.headers)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "project_file_not_set"
    assert not (tmp_path / "du-an.json").exists()


def test_put_then_get_round_trip(build_env: ApiEnvBuilder, tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    api = build_env(project_file=path)
    api.login()
    first = api.client.get("/api/project").json()
    assert first["configured"] is True and first["exists"] is False
    body = {
        "name": "Hiệu A",
        "industry": "general",
        "scan_library": True,
        "brand_colors": ["#abcdef"],
    }
    saved = api.client.put("/api/project", json=body, headers=api.headers)
    assert saved.status_code == 200, saved.text
    view = saved.json()
    assert view["exists"] is True and view["file_name"] == "du-an.json"
    assert view["profile"]["name"] == "Hiệu A" and view["profile"]["brand_colors"] == ["#ABCDEF"]
    assert view["profile"]["logo_path"] == ""  # not given: the default
    assert view["knowledge_status"] == "chua-co"
    # the running studio still has the industry it started with: a restart applies the file
    assert view["industry_in_force"] == "food" and view["restart_needed"] is True
    assert load_profile(path) is not None
    assert api.client.get("/api/project").json()["profile"]["name"] == "Hiệu A"


def test_put_body_is_the_profile_model_in_openapi(build_env: ApiEnvBuilder) -> None:
    api = build_env()
    schema = api.app.openapi()
    body = schema["paths"]["/api/project"]["put"]["requestBody"]["content"]["application/json"]
    assert body["schema"]["$ref"].endswith("/ProjectProfile")
    fields = schema["components"]["schemas"]["ProjectProfile"]["properties"]
    assert {"name", "industry", "brand_colors", "thresholds", "knowledge", "scan_library"} <= set(
        fields
    )


def test_put_refuses_an_unknown_field_and_names_it(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    response = api.client.put(
        "/api/project", json={"mau_sac": "gia-tri-rieng-123"}, headers=api.headers
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["loc"] == ["body", "mau_sac"]
    assert "gia-tri-rieng-123" not in response.text
    assert not (tmp_path / "du-an.json").exists()


def test_put_wrong_value_is_a_usual_422_without_the_value(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    response = api.client.put(
        "/api/project", json={"industry": "khach-san-xyz"}, headers=api.headers
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "khach-san-xyz" not in response.text and '"input"' not in response.text


SECRET = "sk-abcdefghijklmnopqrstuvwx"


def test_put_refuses_a_secret_and_never_echoes_it(build_env: ApiEnvBuilder, tmp_path: Path) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    bodies = (
        {"api_key": SECRET},
        {"voice": SECRET},
        {"channels": [f"https://nguoi:{SECRET}@example.com/a"]},
        {"thresholds": {"github_token": 1}, "name": SECRET},
        {"knowledge": {"path": "k.json", "token": SECRET}},
    )
    for body in bodies:
        response = api.client.put("/api/project", json=body, headers=api.headers)
        assert response.status_code == 422, body
        assert response.json()["error"]["code"] == "validation_error"
        assert SECRET not in response.text, body
        assert '"input"' not in response.text, body
        assert "bí mật" in response.text, body
    assert not (tmp_path / "du-an.json").exists()


def test_put_ignores_a_claimed_approval_and_only_the_approve_action_grants_it(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    from vian_studio.project_profile import APPROVALS_FILE_NAME, sha256_of

    path = tmp_path / "du-an.json"
    api = build_env(project_file=path)
    api.login()
    knowledge = tmp_path / "kien-thuc-du-an.json"
    knowledge.write_text("{}", encoding="utf-8")
    claim = {"knowledge": {"approved": True, "approved_sha256": sha256_of(knowledge)}}
    saved = api.client.put("/api/project", json=claim, headers=api.headers)
    assert saved.status_code == 200
    assert saved.json()["knowledge_status"] == "cho-duyet"  # the claim was ignored
    assert "approved" not in path.read_text(encoding="utf-8")
    assert not (tmp_path / APPROVALS_FILE_NAME).exists()
    # the explicit action grants it; an ordinary PUT keeps it while the file is as approved
    approved = api.client.post("/api/project/knowledge/approve", headers=api.headers)
    assert approved.status_code == 200 and approved.json()["knowledge_status"] == "da-duyet"
    kept = api.client.put("/api/project", json={"name": "B"}, headers=api.headers)
    assert kept.json()["knowledge_status"] == "da-duyet"
    # a changed file loses it, and a PUT does not bring it back
    knowledge.write_text('{"x": 1}', encoding="utf-8")
    assert api.client.get("/api/project").json()["knowledge_status"] == "da-sua"
    again = api.client.put("/api/project", json={"name": "C"}, headers=api.headers)
    assert again.json()["knowledge_status"] == "da-sua"
    regranted = api.client.post("/api/project/knowledge/approve", headers=api.headers)
    assert regranted.json()["knowledge_status"] == "da-duyet"


def test_approve_action_needs_a_file_a_profile_and_the_csrf_token(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    unnamed = build_env()
    unnamed.login()
    assert (
        unnamed.client.post("/api/project/knowledge/approve", headers=unnamed.headers).status_code
        == 409
    )
    path = tmp_path / "du-an.json"
    api = build_env(project_file=path)
    api.login()
    none_yet = api.client.post("/api/project/knowledge/approve", headers=api.headers)
    assert none_yet.status_code == 422  # no profile yet
    write_profile(path, ProjectProfile(name="A"))
    no_file = api.client.post("/api/project/knowledge/approve", headers=api.headers)
    assert (
        no_file.status_code == 422 and no_file.json()["error"]["code"] == "project_profile_invalid"
    )
    assert api.client.post("/api/project/knowledge/approve").status_code in (401, 403)


def test_view_shows_where_the_industry_came_from(build_env: ApiEnvBuilder, tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    path.write_text(json.dumps({"industry": "general"}), encoding="utf-8")
    api = build_env(project_file=path)
    api.login()
    view = api.client.get("/api/project").json()
    assert view["industry_in_force"] == "general" and view["industry_source"] == "profile"
    assert view["restart_needed"] is False
    forced = build_env(project_file=path, industry="food")
    forced.login()
    view = forced.client.get("/api/project").json()
    assert view["industry_in_force"] == "food" and view["industry_source"] == "env"
    assert view["restart_needed"] is False  # the environment wins; nothing a restart would change


def test_the_put_is_audited(build_env: ApiEnvBuilder, tmp_path: Path) -> None:
    from sqlalchemy import select

    from vian_studio.models import AuditEvent

    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    assert (
        api.client.put("/api/project", json={"name": "A"}, headers=api.headers).status_code == 200
    )
    with api.factory() as session:
        actions = [row.action for row in session.scalars(select(AuditEvent))]
    assert "project.update" in actions


def test_put_needs_the_csrf_token(build_env: ApiEnvBuilder, tmp_path: Path) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    assert api.client.put("/api/project", json={"name": "A"}).status_code in (401, 403)
