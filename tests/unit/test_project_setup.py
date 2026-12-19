"""The project Q&A (one logic)."""

import io
import json
from pathlib import Path

from vian_studio.project_profile import (
    ProjectProfile,
    approve_knowledge,
    is_machine_path,
    knowledge_is_approved,
    knowledge_status,
    load_profile,
    parse_profile,
    write_profile,
)
from vian_studio.project_setup import (
    QUESTIONS,
    SCAN_QUESTION,
    Ask,
    Question,
    apply_answers,
    main,
    run_questions,
    run_setup,
)


def run_main(
    argv: list[str], tmp_path: Path, *, stdin: str = "", env: dict[str, str] | None = None
) -> tuple[int, str]:
    out = io.StringIO()
    code = main(
        argv,
        stdin=io.StringIO(stdin),
        stdout=out,
        environ=env or {},
        repo_root=tmp_path,
    )
    return code, out.getvalue()


# --- no questions: answers from a file or --set --------------------------------------------


def test_answers_file_writes_the_expected_file(tmp_path: Path) -> None:
    answers = tmp_path / "tra-loi.json"
    answers.write_text(
        json.dumps(
            {
                "name": "Hiệu A",
                "industry": "general",
                "channels": "tiktok, facebook",
                "brand_colors": "#112233",
                "video_goals": ["bán hàng", "giới thiệu"],
                "ai_provider": "codex",
                "scan_library": "có",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    target = tmp_path / "out" / "du-an.json"
    code, text = run_main(["--answers", str(answers), "--file", str(target)], tmp_path)
    assert code == 0, text
    profile = load_profile(target)
    assert profile is not None
    assert profile.name == "Hiệu A" and profile.industry == "general"
    assert profile.channels == ["tiktok", "facebook"]
    assert profile.brand_colors == ["#112233"]
    assert profile.video_goals == ["bán hàng", "giới thiệu"]
    assert profile.ai_provider == "codex"
    assert profile.scan_library is True
    # what was not answered stays empty
    assert profile.logo_path == "" and profile.clips_dir == "" and profile.voice == ""
    assert profile.knowledge.model_dump() == {"path": "kien-thuc-du-an.json"}
    assert not any(tmp_path.glob("out/.*.tmp"))  # no temp file left behind
    assert "chưa quét gì" in text  # only the choice is written


def test_set_options_and_the_env_line_hint(tmp_path: Path) -> None:
    code, text = run_main(["--set", "name=Hiệu B", "--set", "scan_library=không"], tmp_path)
    assert code == 0, text
    profile = load_profile(tmp_path / "du-an.json")
    assert profile is not None and profile.scan_library is False and profile.name == "Hiệu B"
    assert "VIAN_PROJECT_FILE" in text


def test_industry_default_comes_from_the_environment_then_food(tmp_path: Path) -> None:
    run_main(["--set", "scan_library=không"], tmp_path, env={"VIAN_INDUSTRY": "general"})
    first = load_profile(tmp_path / "du-an.json")
    assert first is not None and first.industry == "general"
    other = tmp_path / "b.json"
    run_main(["--set", "scan_library=không", "--file", str(other)], tmp_path)
    second = load_profile(other)
    assert second is not None and second.industry == "food"


def test_the_mandatory_question_cannot_be_skipped_without_input(tmp_path: Path) -> None:
    code, text = run_main(["--set", "name=A"], tmp_path)
    assert code == 2
    assert SCAN_QUESTION in text
    assert not (tmp_path / "du-an.json").exists()


def test_unknown_answer_key_is_refused_and_the_file_is_untouched(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    write_profile(path, parse_profile({"name": "Cũ", "scan_library": True}))
    before = path.read_text(encoding="utf-8")
    code, text = run_main(["--set", "mau_sac=do"], tmp_path)
    assert code == 2 and "mau_sac" in text and "trường lạ" in text
    assert path.read_text(encoding="utf-8") == before


def test_a_wrong_answer_is_refused_with_its_reason(tmp_path: Path) -> None:
    code, text = run_main(["--set", "industry=hotel", "--set", "scan_library=có"], tmp_path)
    assert code == 2 and "industry" in text and "food" in text
    code, text = run_main(["--set", "brand_colors=red", "--set", "scan_library=có"], tmp_path)
    assert code == 2 and "brand_colors" in text
    code, text = run_main(["--set", "scan_library=có thể"], tmp_path)
    assert code == 2 and "scan_library" in text


def test_a_secret_in_an_answer_is_refused(tmp_path: Path) -> None:
    code, text = run_main(
        ["--set", "voice=gọi bằng sk-abcdefghijklmnopqrstuvwx", "--set", "scan_library=có"],
        tmp_path,
    )
    assert code == 2 and "token" in text
    assert "sk-abcdefghijklmnopqrstuvwx" not in text
    assert not (tmp_path / "du-an.json").exists()


def test_knowledge_cannot_be_approved_through_an_answer(tmp_path: Path) -> None:
    for key in ("knowledge", "approved", "knowledge.approved"):
        code, text = run_main(["--set", f"{key}=true", "--set", "scan_library=có"], tmp_path)
        assert code == 2 and "trường lạ" in text
    assert not (tmp_path / "du-an.json").exists()


def test_a_second_run_keeps_the_old_values_and_an_approval(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    run_main(["--set", "name=Hiệu A", "--set", "voice=ấm áp", "--set", "scan_library=có"], tmp_path)
    (tmp_path / "kien-thuc-du-an.json").write_text("{}", encoding="utf-8")
    approve_knowledge(path)
    code, _ = run_main(["--set", "name=Hiệu A2"], tmp_path)
    assert code == 0
    profile = load_profile(path)
    assert profile is not None
    assert profile.name == "Hiệu A2" and profile.voice == "ấm áp" and profile.scan_library is True
    assert knowledge_is_approved(profile, tmp_path)  # still backed by the unchanged file
    # "-" empties a field
    run_main(["--set", "voice=-"], tmp_path)
    emptied = load_profile(path)
    assert emptied is not None and emptied.voice == ""


def test_a_changed_knowledge_file_is_not_approved_after_a_rerun(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    run_main(["--set", "scan_library=có"], tmp_path)
    knowledge = tmp_path / "kien-thuc-du-an.json"
    knowledge.write_text("{}", encoding="utf-8")
    approve_knowledge(path)
    knowledge.write_text('{"x": 1}', encoding="utf-8")
    run_main(["--set", "name=B"], tmp_path)
    profile = load_profile(path)
    assert profile is not None and knowledge_status(profile, tmp_path) == "da-sua"
    assert not knowledge_is_approved(profile, tmp_path)


def test_show_prints_the_file(tmp_path: Path) -> None:
    code, text = run_main(["--show"], tmp_path)
    assert code == 0 and "Chưa có hồ sơ" in text
    run_main(["--set", "name=Hiệu A", "--set", "scan_library=có"], tmp_path)
    code, text = run_main(["--show"], tmp_path)
    assert "Hiệu A" in text


def test_missing_paths_are_a_note_not_a_refusal(tmp_path: Path) -> None:
    code, text = run_main(
        ["--set", "catalog_path=khong-co.json", "--set", "scan_library=không"], tmp_path
    )
    assert code == 0 and "catalog_path" in text


# --- the questions --------------------------------------------------------------------------


def scripted(lines: list[str]) -> tuple[Ask, list[tuple[str, str]]]:
    asked: list[tuple[str, str]] = []
    queue = iter(lines)

    def ask(question: Question, default: str) -> str:
        asked.append((question.key, default))
        try:
            return next(queue)
        except StopIteration:
            return ""

    return ask, asked


def test_questions_are_grouped_by_step_and_the_mandatory_one_is_last() -> None:
    keys = [q.key for q in QUESTIONS]
    assert keys[:5] == ["name", "industry", "industry_description", "channels", "video_goals"]
    assert keys[5:10] == ["catalog_path", "house_rules_path", "brand_colors", "logo_path", "voice"]
    assert keys[10:12] == ["ai_provider", "clips_dir"]
    assert keys[-1] == "scan_library"
    assert QUESTIONS[-1].prompt == SCAN_QUESTION and QUESTIONS[-1].required
    assert set(keys) <= set(ProjectProfile.model_fields)
    assert {"name", "industry", "catalog_path", "channels", "brand_colors", "logo_path"} <= set(
        keys
    )
    assert {"voice", "ai_provider", "clips_dir", "video_goals"} <= set(keys)


def test_run_questions_enter_is_default_and_a_wrong_answer_is_asked_again(tmp_path: Path) -> None:
    said: list[str] = []
    # name, industry (wrong, then right), then Enter for the rest, scan: a wrong word then "có"
    ask, asked = scripted(["Hiệu A", "hotel", "general"] + [""] * 10 + ["có thể", "có"])
    profile = run_questions(None, ask, base_dir=tmp_path, environ={}, say=said.append)
    assert profile.name == "Hiệu A" and profile.industry == "general"
    assert profile.scan_library is True
    assert profile.logo_path == "" and profile.channels == []
    assert any("food" in line for line in said)
    assert sum(1 for key, _ in asked if key == "industry") == 2
    assert sum(1 for key, _ in asked if key == "scan_library") == 2


def test_the_mandatory_question_is_asked_until_answered(tmp_path: Path) -> None:
    said: list[str] = []
    ask, asked = scripted([""] * 12 + ["", "", "không"])
    profile = run_questions(None, ask, base_dir=tmp_path, environ={}, say=said.append)
    assert profile.scan_library is False
    assert sum(1 for key, _ in asked if key == "scan_library") == 3
    assert any("bắt buộc" in line for line in said)


def test_a_rerun_shows_the_old_value_as_the_default(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    write_profile(
        path, parse_profile({"name": "Hiệu A", "industry": "general", "scan_library": False})
    )
    ask, asked = scripted([])
    profile = run_setup(path, ask=ask, environ={})
    defaults = dict(asked)
    assert defaults["name"] == "Hiệu A" and defaults["industry"] == "general"
    assert defaults["scan_library"] == "không"
    assert profile.name == "Hiệu A" and profile.scan_library is False


def test_input_that_ends_early_never_guesses_the_mandatory_answer(tmp_path: Path) -> None:
    code, text = run_main([], tmp_path, stdin="Hiệu A\n")
    assert code == 2 and "bắt buộc" in text
    assert not (tmp_path / "du-an.json").exists()


def test_typed_session_end_to_end(tmp_path: Path) -> None:
    lines = ["Hiệu A", "general"] + [""] * 10 + ["có"]
    code, text = run_main([], tmp_path, stdin="\n".join(lines) + "\n")
    assert code == 0, text
    profile = load_profile(tmp_path / "du-an.json")
    assert profile is not None and profile.name == "Hiệu A" and profile.scan_library is True
    assert SCAN_QUESTION in text


def test_apply_answers_can_leave_the_scan_answer_open_for_a_draft(tmp_path: Path) -> None:
    profile = apply_answers(
        None, {"name": "A"}, base_dir=tmp_path, environ={}, require_scan_answer=False
    )
    assert profile.scan_library is None


# --- the detector of a path of this computer -------------------------------------------------


def test_machine_path_detector() -> None:
    assert is_machine_path("C:\\Users\\someone\\x") and is_machine_path("/home/a/b")
    assert is_machine_path("~/x") and is_machine_path("\\\\may\\chia-se")
    assert not is_machine_path("kien-thuc/menu.json") and not is_machine_path("")
