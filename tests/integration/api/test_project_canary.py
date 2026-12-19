"""The canary through PUT /api/project: no 422 body, log line or written file carries it."""

import json
import logging
from pathlib import Path

import pytest
from tests.integration.api.conftest import ApiEnvBuilder

CANARY = "sk-CANARY0123456789abcdefghijKLMN"

BODIES: list[object] = [
    {"voice": CANARY},
    {"voice": {"nested": CANARY}},
    {"voice": {"password": CANARY}},
    {"channels": [{"url": CANARY}]},
    {"channels": [f"https://x.test/p?access_token={CANARY}"]},
    {"channels": [f"https://nguoi:{CANARY}@x.test/a"]},
    {"name": f"password={CANARY}"},
    {"name": f"secret: {CANARY}"},
    {"thresholds": {CANARY: 1}},
    {CANARY: "x"},
    {"brand_colors": [CANARY]},
    {"knowledge": {"path": CANARY}},
    {"knowledge": {"path": "k.json", "approved": True, CANARY: 1}},
    {"industry": CANARY},
    {"ai_provider": CANARY},
    {"scan_library": CANARY},
    {"video_goals": [["a", {"b": CANARY}]]},
    [CANARY],
]


@pytest.mark.parametrize("body", BODIES)
def test_canary_is_in_no_422_body_log_or_file(
    body: object, build_env: ApiEnvBuilder, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "du-an.json"
    api = build_env(project_file=path)
    api.login()
    response = api.client.put("/api/project", json=body, headers=api.headers)
    assert response.status_code == 422, response.text
    assert CANARY not in response.text
    assert '"input"' not in response.text
    assert CANARY not in caplog.text
    assert not path.exists()  # nothing written
    assert not [
        p for p in tmp_path.rglob("*") if p.is_file() and CANARY in p.read_text("utf-8", "ignore")
    ]


def test_a_bad_colour_names_its_position_and_not_the_value(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    response = api.client.put(
        "/api/project",
        json={"brand_colors": ["#112233", "mau-do-tu-nhap-123"], "thresholds": {"Sai Ten": 1}},
        headers=api.headers,
    )
    assert response.status_code == 422
    assert "mau-do-tu-nhap-123" not in response.text and "Sai Ten" not in response.text
    assert "màu thứ 2" in response.text
    assert "tên ngưỡng thứ 1" in response.text


def test_the_studio_refuses_a_hand_written_file_with_the_canary_without_echoing_it(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    path = tmp_path / "du-an.json"
    path.write_text(json.dumps({"voice": f"Bearer {CANARY}"}), encoding="utf-8")
    with pytest.raises(ValueError) as caught:  # the studio refuses to start on such a file
        build_env(project_file=path)
    assert CANARY not in str(caught.value)


def test_an_oversize_body_is_refused_fast_and_without_echoing_it(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    import time

    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    api.client.put("/api/project", json={"name": "A"}, headers=api.headers)  # warm up
    started = time.perf_counter()
    response = api.client.put("/api/project", json={"voice": "a_" * 20000}, headers=api.headers)
    elapsed = time.perf_counter() - started
    assert response.status_code == 422
    assert elapsed < 0.2, elapsed
    assert "a_a_a_" not in response.text
    assert "voice" in response.text and "tối đa 600" in response.text
    big = {f"campo{i}": "x" * 1900 for i in range(40)}
    huge = api.client.put("/api/project", json=big, headers=api.headers)
    assert huge.status_code == 422 and "quá lớn" in huge.text and "xxxx" not in huge.text


def test_the_knowledge_path_cannot_name_other_files_through_put(
    build_env: ApiEnvBuilder, tmp_path: Path
) -> None:
    api = build_env(project_file=tmp_path / "du-an.json")
    api.login()
    for bad in (".env", "du-an.json", "C:foo.json", "x:evil", "..\\kien-thuc-du-an.json"):
        response = api.client.put(
            "/api/project", json={"knowledge": {"path": bad}}, headers=api.headers
        )
        assert response.status_code == 422, bad
        assert "kien-thuc-du-an*.json" in response.text
    assert not (tmp_path / "du-an.json").exists()
