"""The project profile (du-an.json): defaults, closed schema, no secret, settings, approval."""

import json
from pathlib import Path

import pytest
from tests.helpers.scenes import make_settings

from vian_studio.config import Settings, load_project_profile
from vian_studio.project_profile import (
    APPROVALS_FILE_NAME,
    ProfileError,
    ProjectProfile,
    approve_knowledge,
    approved_blocks,
    knowledge_is_approved,
    knowledge_status,
    load_profile,
    parse_profile,
    resolve_profile_path,
    sha256_of,
    write_profile,
)

REPO = Path(__file__).resolve().parents[2]


def write_json(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def problems_of(raw: object) -> dict[str, str]:
    with pytest.raises(ProfileError) as caught:
        parse_profile(raw)
    return {p.field: p.message for p in caught.value.problems}


def test_missing_fields_take_defaults_and_nothing_is_invented() -> None:
    profile = parse_profile({"name": "Hiệu A"})
    assert profile.name == "Hiệu A"
    assert profile.industry is None  # not set: the studio default applies, no guess
    assert profile.ai_provider is None
    assert profile.channels == [] and profile.brand_colors == [] and profile.video_goals == []
    assert profile.catalog_path == "" and profile.logo_path == "" and profile.clips_dir == ""
    assert profile.thresholds == {}
    assert profile.scan_library is None
    assert profile.knowledge.model_dump() == {"path": "kien-thuc-du-an.json"}  # no approval here


def test_an_empty_profile_is_valid() -> None:
    assert parse_profile({}) == ProjectProfile()


def test_unknown_field_is_refused_and_named() -> None:
    found = problems_of({"name": "A", "mau_sac": "do"})
    assert "mau_sac" in found
    assert "trường lạ" in found["mau_sac"]
    nested = problems_of({"knowledge": {"path": "k.json", "nope": 1}})
    assert "knowledge.nope" in nested


def test_values_are_checked_with_plain_messages() -> None:
    assert "industry" in problems_of({"industry": "hotel"})
    assert "brand_colors" in problems_of({"brand_colors": ["red"]})
    assert "ai_provider" in problems_of({"ai_provider": "gpt"})
    assert "thresholds" in problems_of({"thresholds": {"Bad Name": 1}})
    assert "knowledge.path" in problems_of({"knowledge": {"path": "../ngoai.json"}})
    assert "knowledge.path" in problems_of({"knowledge": {"path": "C:/x/k.json"}})
    assert problems_of([1, 2]) == {"": "hồ sơ phải là một đối tượng JSON"}


def test_values_are_normalized() -> None:
    profile = parse_profile(
        {
            "industry": " General ",
            "brand_colors": ["#aabbcc", "#AABBCC", " "],
            "channels": ["tiktok", "", "tiktok"],
            "name": "  Hiệu   A ",
        }
    )
    assert profile.industry == "general"
    assert profile.brand_colors == ["#AABBCC"]
    assert profile.channels == ["tiktok"]
    assert profile.name == "Hiệu A"


@pytest.mark.parametrize(
    "raw",
    [
        {"api_key": "x"},
        {"gemini_api_key": "x"},
        {"token": "x"},
        {"password": "x"},
        {"mat_khau": "x"},
        {"secret": "x"},
        {"thresholds": {"github_token": 1}},
        {"voice": "dùng sk-abcdefghijklmnopqrstuvwx để gọi"},
        {"channels": ["https://user:pw@example.com/a"]},
        {"logo_path": "-----BEGIN RSA PRIVATE KEY-----"},
        {"knowledge": {"path": "k.json", "auth": "x"}},
    ],
)
def test_a_secret_is_refused(raw: dict[str, object]) -> None:
    with pytest.raises(ProfileError) as caught:
        parse_profile(raw)
    text = str(caught.value)
    assert "bí mật" in text or "khoá" in text
    assert "sk-abcdefghijklmnopqrstuvwx" not in text  # the value is never echoed back


def test_writing_a_secret_is_refused_too(tmp_path: Path) -> None:
    # the model refuses it at construction; write_profile still checks what it is handed
    sneaky = ProjectProfile.model_construct(voice="Bearer abcdefghijklmnopqrstuvwxyz0123456789")
    with pytest.raises(ProfileError):
        write_profile(tmp_path / "du-an.json", sneaky)
    assert not (tmp_path / "du-an.json").exists()


def test_write_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    profile = parse_profile({"name": "Hiệu A", "industry": "general", "thresholds": {"luma": 70}})
    write_profile(path, profile)
    assert load_profile(path) == profile
    assert "Hiệu A" in path.read_text(encoding="utf-8")  # not escaped to \u sequences
    assert load_profile(tmp_path / "none.json") is None


def test_a_broken_file_raises_not_silently_default(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ProfileError):
        load_profile(path)


def test_template_is_a_valid_profile_without_owner_content() -> None:
    raw = json.loads((REPO / "du-an.mau.json").read_text(encoding="utf-8"))
    profile = parse_profile(raw)
    assert profile.name == "" and profile.industry is None and profile.channels == []
    assert raw["knowledge"] == {"path": "kien-thuc-du-an.json"}
    assert set(raw) == set(ProjectProfile.model_fields)  # shows every field


def test_profile_path_resolution(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    assert resolve_profile_path(None, repo_root=root, environ={}) == root / "du-an.json"
    assert resolve_profile_path(
        None, repo_root=root, environ={"VIAN_PROJECT_FILE": "x/a.json"}
    ) == (root / "x" / "a.json")
    assert resolve_profile_path("b.json", repo_root=root, environ={"VIAN_PROJECT_FILE": "z"}) == (
        root / "b.json"
    )


# --- the studio reads the profile (settings) -------------------------------------------------


def settings_with(tmp_path: Path, **extra: object) -> Settings:
    return make_settings(tmp_path, **extra)


def test_no_file_named_runs_as_before(tmp_path: Path) -> None:
    settings = settings_with(tmp_path)
    assert settings.industry == "food"
    assert settings.industry_source == "default"
    assert load_project_profile(settings) is None


def test_file_named_but_missing_runs_as_before(tmp_path: Path) -> None:
    settings = settings_with(tmp_path, project_file=tmp_path / "khong-co.json")
    assert settings.industry == "food"
    assert load_project_profile(settings) is None


def test_profile_sets_the_industry_when_the_env_does_not(tmp_path: Path) -> None:
    path = write_json(tmp_path / "du-an.json", {"industry": "general"})
    settings = settings_with(tmp_path, project_file=path)
    assert settings.industry == "general"
    assert settings.industry_source == "profile"
    # general defaults still follow the industry that came from the profile
    assert settings.tiktok_channel_url == ""


def test_environment_industry_wins_over_the_profile(tmp_path: Path) -> None:
    path = write_json(tmp_path / "du-an.json", {"industry": "general"})
    settings = settings_with(tmp_path, project_file=path, industry="food")
    assert settings.industry == "food"
    assert settings.industry_source == "env"


def test_blank_environment_industry_is_not_given(tmp_path: Path) -> None:
    path = write_json(tmp_path / "du-an.json", {"industry": "general"})
    settings = settings_with(tmp_path, project_file=path, industry="")
    assert settings.industry == "general"


def test_profile_without_industry_leaves_the_default(tmp_path: Path) -> None:
    path = write_json(tmp_path / "du-an.json", {"name": "A"})
    assert settings_with(tmp_path, project_file=path).industry == "food"


def test_a_wrong_profile_stops_the_start_with_a_clear_message(tmp_path: Path) -> None:
    path = write_json(tmp_path / "du-an.json", {"nope": 1})
    with pytest.raises(ValueError, match="nope"):
        settings_with(tmp_path, project_file=path)
    secret = write_json(tmp_path / "s.json", {"api_key": "x"})
    with pytest.raises(ValueError, match="bí mật"):
        settings_with(tmp_path, project_file=secret)


def test_blank_project_file_line_means_none(tmp_path: Path) -> None:
    assert settings_with(tmp_path, project_file="").project_file is None


# --- knowledge approval -----------------------------------------------------------------------


def seed_knowledge(tmp_path: Path, text: str = '{"san_pham": []}') -> tuple[Path, Path]:
    profile = tmp_path / "du-an.json"
    write_profile(profile, ProjectProfile(name="A"))
    knowledge = tmp_path / "kien-thuc-du-an.json"
    knowledge.write_text(text, encoding="utf-8")
    return profile, knowledge


def test_knowledge_is_not_approved_until_the_approval_step(tmp_path: Path) -> None:
    profile_path, _ = seed_knowledge(tmp_path)
    profile = load_profile(profile_path)
    assert profile is not None
    assert knowledge_status(profile, tmp_path) == "cho-duyet"
    assert not knowledge_is_approved(profile, tmp_path)


def test_no_knowledge_file_is_chua_co(tmp_path: Path) -> None:
    assert knowledge_status(ProjectProfile(), tmp_path) == "chua-co"


def test_approve_is_recorded_by_the_server_apart_from_the_profile(tmp_path: Path) -> None:
    profile_path, knowledge = seed_knowledge(tmp_path)
    before = profile_path.read_text(encoding="utf-8")
    approved = approve_knowledge(profile_path)
    assert knowledge_is_approved(approved, tmp_path)
    assert profile_path.read_text(encoding="utf-8") == before  # the profile holds no approval
    assert "approved" not in before
    record = json.loads((tmp_path / APPROVALS_FILE_NAME).read_text(encoding="utf-8"))
    assert record["approved"][0]["path"] == "kien-thuc-du-an.json"
    assert record["approved"][0]["sha256"] == sha256_of(knowledge)
    # a changed file is no longer approved; so is a vanished one
    knowledge.write_text('{"san_pham": ["moi"]}', encoding="utf-8")
    assert knowledge_status(approved, tmp_path) == "da-sua"
    assert not knowledge_is_approved(approved, tmp_path)
    knowledge.unlink()
    assert knowledge_status(approved, tmp_path) == "da-sua"


def test_approve_needs_the_file(tmp_path: Path) -> None:
    profile_path = tmp_path / "du-an.json"
    write_profile(profile_path, ProjectProfile())
    with pytest.raises(ProfileError):
        approve_knowledge(profile_path)


def test_an_approval_claimed_in_a_profile_is_ignored_even_with_the_right_sha(
    tmp_path: Path,
) -> None:
    profile_path, knowledge = seed_knowledge(tmp_path)
    claim = {"knowledge": {"approved": True, "approved_sha256": sha256_of(knowledge)}}
    profile = parse_profile(claim)
    assert profile.knowledge.model_dump() == {"path": "kien-thuc-du-an.json"}
    write_profile(profile_path, profile)
    assert "approved" not in profile_path.read_text(encoding="utf-8")
    again = load_profile(profile_path)
    assert again is not None
    assert knowledge_status(again, tmp_path) == "cho-duyet"
    assert not knowledge_is_approved(again, tmp_path)
    # and a file on disk that carries the claim is read without it
    profile_path.write_text(
        json.dumps({"knowledge": {"path": "kien-thuc-du-an.json", **claim["knowledge"]}}),
        encoding="utf-8",
    )
    loaded = load_profile(profile_path)
    assert loaded is not None and not knowledge_is_approved(loaded, tmp_path)


def test_a_forged_or_broken_approval_store_never_approves(tmp_path: Path) -> None:
    profile_path, knowledge = seed_knowledge(tmp_path)
    profile = load_profile(profile_path)
    assert profile is not None
    store = tmp_path / APPROVALS_FILE_NAME
    store.write_text("{ not json", encoding="utf-8")
    assert knowledge_status(profile, tmp_path) == "cho-duyet"
    store.write_text(
        json.dumps({"approved": [{"path": "kien-thuc-du-an.json", "sha256": "a" * 64}]}),
        encoding="utf-8",
    )
    assert knowledge_status(profile, tmp_path) == "da-sua"  # the sha does not match the file
    store.write_text(json.dumps({"approved": "x"}), encoding="utf-8")
    assert knowledge_status(profile, tmp_path) == "cho-duyet"
    assert knowledge.is_file()


def test_the_record_keeps_the_blocks_let_into_the_ai_at_approval(tmp_path: Path) -> None:
    profile_path, knowledge = seed_knowledge(tmp_path)
    profile = load_profile(profile_path)
    assert profile is not None
    assert approved_blocks(profile, tmp_path) is None  # not approved
    approve_knowledge(profile_path, included_blocks=["menu", "giong-van"])
    assert approved_blocks(profile, tmp_path) == ["menu", "giong-van"]
    # approving again replaces the record; "no blocks named" means the file as a whole
    approve_knowledge(profile_path)
    assert approved_blocks(profile, tmp_path) is None and knowledge_is_approved(profile, tmp_path)
    approve_knowledge(profile_path, included_blocks=["menu"])
    knowledge.write_text("{}", encoding="utf-8")
    assert approved_blocks(profile, tmp_path) is None  # the file changed: nothing is trusted
    with pytest.raises(ProfileError):
        approve_knowledge(profile_path, included_blocks=["password=hunter2plain"])


def test_the_model_itself_refuses_a_secret_without_echoing_it() -> None:
    from pydantic import ValidationError

    for raw in ({"voice": "sk-abcdefghijklmnopqrstuvwx"}, {"thresholds": {"api_key": 1}}):
        with pytest.raises(ValidationError) as caught:
            ProjectProfile.model_validate(raw)
        shown = [(item["loc"], item["msg"]) for item in caught.value.errors()]
        assert "bí mật" in str(shown)
        assert "sk-abcdefghijklmnopqrstuvwx" not in str(shown)
