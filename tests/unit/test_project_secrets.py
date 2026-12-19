"""One secret detector, run on the raw JSON tree before any conversion; refusals that name WHERE and
never WHAT; machine paths anywhere in a string; the CLI reads the server's settings; .gitignore."""

import io
import json
import logging
import os
import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.helpers.scenes import make_settings

from vian_studio import secret_patterns
from vian_studio.project_profile import (
    APPROVALS_FILE_NAME,
    ProfileError,
    ProjectProfile,
    approve_knowledge,
    approved_knowledge_text,
    find_secrets,
    is_machine_path,
    knowledge_status,
    load_profile,
    parse_profile,
    write_profile,
)
from vian_studio.project_setup import SCAN_QUESTION, main
from vian_studio.secret_patterns import KEYS, scan_secrets

REPO = Path(__file__).resolve().parents[2]
VIDEO_ROOT = REPO.parents[1]  # the folder that holds the `goi` folder of the packages
PLAIN = "hunter2plain"  # a value that is not token-shaped: only its context gives it away
CANARY = "sk-CANARY0123456789abcdefghijKLMN"  # ONE canary for every door


def run_main(
    argv: list[str], root: Path, *, stdin: str = "", env: dict[str, str] | None = None
) -> tuple[int, str]:
    out = io.StringIO()
    code = main(argv, stdin=io.StringIO(stdin), stdout=out, environ=env or {}, repo_root=root)
    return code, out.getvalue()


# --- the one detector --------------------------------------------------------------------------

SECRET_SHAPES = [
    f"password={PLAIN}",
    f"secret: {PLAIN}",
    f"api_key = {PLAIN}",
    f"mật khẩu: {PLAIN}",
    f"https://x.vn/a?access_token={PLAIN}",
    f"https://x.vn/a?b=1&token={PLAIN}&c=2",
    f"https://x.vn/a?key={PLAIN}",
    f"https://x.vn/a?password={PLAIN}",
    f"https://x.vn/a?sig={PLAIN}",
    f"https://x.vn/a#access_token={PLAIN}",
    f"https://x.vn/a?access%5Ftoken={PLAIN}",
    f"https://user:{PLAIN}@x.vn/a",
    f"//user:{PLAIN}@x.vn/a",
    "https://hooks.slack.com/services/" + "T0123ABCD/B0123ABCD/" + "A1b2C3d4E5f6G7h8I9j0K1l2",
    "https://api.telegram.org/bot" + "123456789:AAE_abcdefghijklmnopqrstuvwxyz012345" + "/getMe",
    "123456789:AAE_abcdefghijklmnopqrstuvwxyz012345",
    "https://discord.com/api/webhooks/" + "123456789012/" + "A1b2C3d4E5f6G7h8I9j0K1l2",
    f"Authorization: Bearer {PLAIN}xyz",
    "github_pat_" + "A1b2C3d4E5" * 5,
    "ghp_" + "A1b2C3d4E5" * 4,
    "gho_" + "A1b2C3d4E5" * 4,
    "AKIA" + "ABCDEFGH12345678",
    "xoxb-1234567890-abcdefghij",
    "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6",
    "sk-" + "A1b2C3d4E5f6G7h8I9j0",
    "-----BEGIN RSA PRIVATE KEY-----",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghij",
    'token = "abcdefghijklmnop1234"',
]


@pytest.mark.parametrize("shape", SECRET_SHAPES)
def test_every_secret_shape_is_found_in_a_value_at_any_depth(shape: str) -> None:
    for raw, where in (
        ({"voice": shape}, "voice"),
        ({"a": {"b": [{"c": "ok"}, {"c": shape}]}}, "a.b[1].c"),
        ({"channels": ["ok", shape]}, "channels[1]"),
    ):
        found = find_secrets(raw)
        assert [problem.field for problem in found] == [where], shape
        for problem in found:
            assert PLAIN not in problem.message and shape not in problem.message


@pytest.mark.parametrize(
    "text",
    [
        "Nhà hàng Mẫu",
        "https://www.tiktok.com/@ten_kenh",
        "https://a.vn/home/x",
        "Giờ mở cửa: 9h đến 22h",
        "ấm áp, gần gũi, tự nhiên",
        "Tên món: Canh chua",
        "task-oriented, risk-free",
        "Giọng tokenizer: dễ nghe",
        "https://a.vn/p?design=1&author=lan",
        "risk-management-assessment-plan",
        "key_frame_ms",
    ],
)
def test_ordinary_text_is_not_a_secret(text: str) -> None:
    assert find_secrets({"voice": text, "channels": [text]}) == []


def test_a_secret_named_key_is_found_at_any_depth_and_its_name_is_hidden() -> None:
    found = find_secrets({"voice": {"password": "x"}, "channels": [{"api_key": 1}]})
    assert [problem.field for problem in found] == ["voice.<khoá #1>", "channels[0].<khoá #1>"]
    nested = find_secrets({"thresholds": {CANARY: 1}})
    assert [problem.field for problem in nested] == ["thresholds.<khoá #1>"]
    assert CANARY not in str(nested)


def test_a_secret_refusal_names_the_field_and_a_fixed_hint(tmp_path: Path) -> None:
    code, shown = run_main(["--set", f"voice=password={CANARY}"], tmp_path)
    assert code == 2 and CANARY not in shown
    assert "--set số 1" in shown and "bỏ dạng tên=giá trị trông như bí mật" in shown
    with pytest.raises(ProfileError) as caught:
        parse_profile({"channels": ["ok", f"password={PLAIN}"]})
    only = caught.value.problems[0]
    assert only.field == "channels[1]" and "bỏ dạng tên=giá trị trông như bí mật" in only.message
    assert PLAIN not in only.message


def test_an_ordinary_unknown_key_is_still_named() -> None:
    with pytest.raises(ProfileError) as caught:
        parse_profile({"mau_sac": "do"})
    assert {problem.field for problem in caught.value.problems} == {"mau_sac"}


def test_the_detector_reads_the_raw_tree_before_any_conversion() -> None:
    # an object where a text is expected, and one inside a list: str() would have hidden the key
    assert scan_secrets({"voice": {"password": 1}})
    assert scan_secrets({"channels": [{"token": 1}]})
    assert find_secrets(CANARY)  # even a bare value
    assert find_secrets([CANARY])


def test_the_studio_covers_every_pattern_of_the_package_scan() -> None:
    scripts = sorted((VIDEO_ROOT / "goi").glob("*/scripts/quet-rieng-tu.py"))
    if not scripts:
        pytest.skip("the package folders are not next to this worktree")
    for script in scripts:
        namespace: dict[str, object] = {"__name__": "quet_rieng_tu", "__file__": str(script)}
        # read-only: executed from source so no __pycache__ is written into the package
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), namespace)
        theirs = namespace["KEYS"]
        assert isinstance(theirs, list)
        assert [(label, pattern.pattern) for label, pattern in theirs] == [
            (label, pattern.pattern) for label, pattern in KEYS
        ]


def test_patterns_are_listed_in_one_module() -> None:
    labels = {label for label, _ in KEYS + secret_patterns.STUDIO_VALUE_PATTERNS}
    assert {"khoa sk-", "token GitHub github_pat_", "khoa AWS AKIA", "Bearer", "JWT"} <= labels


# --- the canary: one string through every door -------------------------------------------------

CANARY_TREES: list[dict[str, object]] = [
    {"voice": CANARY},
    {"voice": {"nested": CANARY}},
    {"voice": {"password": CANARY}},
    {"channels": [{"url": CANARY}]},
    {"channels": [f"https://x.test/p?access_token={CANARY}"]},
    {"name": f"password={CANARY}"},
    {"thresholds": {CANARY: 1}},
    {CANARY: "x"},
    {"brand_colors": [CANARY]},
    {"knowledge": {"path": CANARY}},
    {"industry": CANARY},
    {"ai_provider": CANARY},
    {"video_goals": [["a", {"b": CANARY}]]},
]


@pytest.mark.parametrize("tree", CANARY_TREES)
def test_canary_through_the_profile_file(
    tree: dict[str, object], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "du-an.json"
    path.write_text(json.dumps(tree), encoding="utf-8")
    with pytest.raises(ProfileError) as caught:
        load_profile(path)
    assert CANARY not in str(caught.value)
    assert CANARY not in repr(caught.value.problems)
    with pytest.raises(ValueError) as settings_error:
        make_settings(tmp_path, project_file=path)  # the studio refuses to start, without it
    assert CANARY not in str(settings_error.value)
    code, shown = run_main(["--show", "--file", str(path)], tmp_path)
    assert code == 2 and CANARY not in shown
    assert CANARY not in caplog.text


@pytest.mark.parametrize("tree", CANARY_TREES)
def test_canary_through_answers_file_and_the_written_file(
    tree: dict[str, object], tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    answers = tmp_path / "tra-loi.json"
    answers.write_text(json.dumps({**tree, "scan_library": False}), encoding="utf-8")
    target = tmp_path / "out" / "du-an.json"
    code, shown = run_main(["--answers", str(answers), "--file", str(target)], tmp_path)
    assert code == 2
    assert CANARY not in shown
    seen = capfd.readouterr()
    assert CANARY not in seen.out + seen.err
    assert not target.exists()  # nothing was written
    assert not [
        p
        for p in tmp_path.rglob("*")
        if p.is_file() and CANARY in p.read_text("utf-8") and p != answers
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--set", f"voice={CANARY}"],
        ["--set", f"voice=password={CANARY}"],
        ["--set", CANARY],  # no "=": a fixed syntax message and the number of the argument
        ["--set", f"{CANARY}=x"],
        ["--set", "name=Hiệu A", "--set", CANARY],
        ["--set", f"channels=a, {CANARY}"],
    ],
)
def test_canary_through_set(arguments: list[str], tmp_path: Path) -> None:
    code, shown = run_main([*arguments, "--set", "scan_library=có"], tmp_path)
    assert code == 2
    assert CANARY not in shown
    assert not (tmp_path / "du-an.json").exists()


def test_set_without_an_equals_sign_names_only_the_argument_number(tmp_path: Path) -> None:
    code, shown = run_main(["--set", "name=A", "--set", CANARY], tmp_path)
    assert code == 2 and "--set số 2" in shown and "khoá=giá trị" in shown
    assert CANARY not in shown


def test_canary_typed_in_a_question_is_refused_and_asked_again(tmp_path: Path) -> None:
    # name, industry, 7 questions skipped, then the canary for "voice" (the 10th question)
    lines = ["Hiệu A", "general", *[""] * 7, CANARY, "", "", "", "", "có"]
    code, shown = run_main([], tmp_path, stdin="\n".join(lines) + "\n")
    assert code == 0, shown
    assert CANARY not in shown
    assert "đừng nhập khoá" in shown
    profile = load_profile(tmp_path / "du-an.json")
    assert profile is not None and profile.name == "Hiệu A" and profile.voice == ""
    assert CANARY not in (tmp_path / "du-an.json").read_text(encoding="utf-8")


def test_canary_in_an_unknown_command_line_argument(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        main([CANARY, "--bogus"], stdin=io.StringIO(""), stdout=io.StringIO(), environ={})
    assert caught.value.code == 2
    seen = capfd.readouterr()
    assert CANARY not in seen.out + seen.err


def test_answers_file_that_is_not_json_does_not_echo_it(tmp_path: Path) -> None:
    broken = tmp_path / "tra-loi.json"
    broken.write_text("{" + CANARY, encoding="utf-8")
    code, shown = run_main(["--answers", str(broken)], tmp_path)
    assert code == 2 and CANARY not in shown and "JSON" in shown


def test_an_object_where_a_text_is_expected_is_refused_not_stringified(tmp_path: Path) -> None:
    answers = tmp_path / "a.json"
    answers.write_text(
        json.dumps({"voice": {"mo-ta": "x"}, "channels": [{"a": 1}], "scan_library": False}),
        encoding="utf-8",
    )
    code, shown = run_main(["--answers", str(answers)], tmp_path)
    assert code == 2
    assert "voice" in shown and "channels" in shown
    assert not (tmp_path / "du-an.json").exists()


def test_the_refusal_of_a_secret_leaves_the_old_file_untouched(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    write_profile(path, parse_profile({"name": "Cũ", "scan_library": True}))
    before = path.read_bytes()
    code, shown = run_main(["--set", f"voice={CANARY}"], tmp_path)
    assert code == 2 and CANARY not in shown
    assert path.read_bytes() == before


def test_write_profile_refuses_a_secret_that_got_past_the_model(tmp_path: Path) -> None:
    sneaky = ProjectProfile.model_construct(voice=f"password={PLAIN}")
    with pytest.raises(ProfileError) as caught:
        write_profile(tmp_path / "du-an.json", sneaky)
    assert PLAIN not in str(caught.value)
    assert not (tmp_path / "du-an.json").exists()


# --- machine paths anywhere in a string --------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "D:\\archive\\private\\name",
        "Quán Ngon tại D:\\archive\\private\\name",
        "ở d:/kho/clip",
        "xem \\\\pc\\share\\folder",
        "\\\\pc\\share",
        "nằm ở /Users/ten/clip",
        "xem /home/ten/clip",
        "xem ~/clip",
        "//may/chia-se/x",
        "/etc/x",
    ],
)
def test_machine_paths_are_found_anywhere_in_a_string(text: str) -> None:
    assert is_machine_path(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "kien-thuc/menu.json",
        "https://a.vn/home/x",
        "https://tiktok.com/@ten_kenh",
        "A: bán hàng",
        "docs/users/guide.md",
        "và/hoặc",
    ],
)
def test_relative_paths_urls_and_prose_are_not_machine_paths(text: str) -> None:
    assert not is_machine_path(text)


# --- the CLI reads the settings like the server ------------------------------------------------


def test_cli_follows_the_env_file_like_the_server(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "VIAN_PROJECT_FILE=vars/du-an.json\nVIAN_INDUSTRY=general\n", encoding="utf-8"
    )
    code, shown = run_main(["--set", "name=A", "--set", "scan_library=không"], tmp_path)
    assert code == 0, shown
    assert not (tmp_path / "du-an.json").exists()
    profile = load_profile(tmp_path / "vars" / "du-an.json")
    assert profile is not None and profile.industry == "general"
    assert "VIAN_PROJECT_FILE" not in shown  # already what the server reads


def test_cli_process_environment_beats_the_env_file_and_file_beats_both(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("VIAN_PROJECT_FILE=vars/du-an.json\n", encoding="utf-8")
    code, _ = run_main(
        ["--set", "scan_library=không"], tmp_path, env={"VIAN_PROJECT_FILE": "env/du-an.json"}
    )
    assert code == 0 and (tmp_path / "env" / "du-an.json").is_file()
    code, shown = run_main(["--set", "scan_library=không", "--file", "tay/b.json"], tmp_path)
    assert code == 0 and (tmp_path / "tay" / "b.json").is_file()
    assert "VIAN_PROJECT_FILE=tay/b.json" in shown  # the hint shows the path that was chosen


def test_cli_hint_when_nothing_names_the_file(tmp_path: Path) -> None:
    code, shown = run_main(["--set", "scan_library=không"], tmp_path)
    assert code == 0 and "VIAN_PROJECT_FILE=du-an.json" in shown


class NoStdin(io.StringIO):
    def readline(self, *args: object) -> str:
        raise AssertionError("stdin must not be read when --answers is given")

    def read(self, *args: object) -> str:
        raise AssertionError("stdin must not be read when --answers is given")


def test_answers_file_never_asks_even_when_empty(tmp_path: Path) -> None:
    empty = tmp_path / "a.json"
    empty.write_text("{}", encoding="utf-8")
    out = io.StringIO()
    code = main(
        ["--answers", str(empty)], stdin=NoStdin(), stdout=out, environ={}, repo_root=tmp_path
    )
    assert code == 2 and SCAN_QUESTION in out.getvalue()  # the mandatory question is reported
    assert not (tmp_path / "du-an.json").exists()
    # with an answer already in the file, {} keeps the defaults and writes
    write_profile(tmp_path / "du-an.json", parse_profile({"name": "Cũ", "scan_library": True}))
    code = main(
        ["--answers", str(empty)], stdin=NoStdin(), stdout=out, environ={}, repo_root=tmp_path
    )
    kept = load_profile(tmp_path / "du-an.json")
    assert code == 0 and kept is not None and kept.name == "Cũ" and kept.scan_library is True


# --- .gitignore --------------------------------------------------------------------------------


def git_ignores(path: str) -> bool:
    done = subprocess.run(
        ["git", "-C", str(REPO), "check-ignore", "-q", "--no-index", "--", path],
        capture_output=True,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "du-an.json",
        "nested/du-an.json",
        "nested/deep/du-an.json",
        "kien-thuc-du-an.txt",
        "kien-thuc-du-an.json",
        "kien-thuc-du-an.md",
        "nested/kien-thuc-du-an.json",
        "nested/kien-thuc-du-an.txt",
        "kien-thuc-duyet.json",
        "nested/kien-thuc-duyet.json",
        "kien-thuc-du-an-b.json",
        "nested/kien-thuc-du-an.v2.json",
        ".du-an.json.tmp",
        ".du-an.json.k3j2h1.tmp",
        "nested/.du-an.json.k3j2h1.tmp",
        ".kien-thuc-duyet.json.k3j2h1.tmp",
    ],
)
def test_the_owners_profile_files_are_ignored_at_any_depth(path: str) -> None:
    assert git_ignores(path)


def test_the_template_stays_tracked() -> None:
    assert not git_ignores("du-an.mau.json")
    assert not git_ignores("nested/du-an.mau.json")
    tracked = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "--error-unmatch", "du-an.mau.json"],
        capture_output=True,
        check=False,
    )
    assert tracked.returncode == 0


def test_knowledge_status_is_not_read_from_the_profile_file(tmp_path: Path) -> None:
    path = tmp_path / "du-an.json"
    (tmp_path / "kien-thuc-du-an.json").write_text("{}", encoding="utf-8")
    write_profile(path, ProjectProfile())
    profile = load_profile(path)
    assert profile is not None and knowledge_status(profile, tmp_path) == "cho-duyet"


# --- linear time: the size is checked first, and no pattern is quadratic -----------------------

LONG_VALUES = {
    "a_": "a_" * 20000,
    "token": "token" * 6000,
    "eyJ": "eyJ" * 10000,
    "sk-": "sk-" * 10000,
    "query": "?a" * 15000,
    "separators": "=:" * 15000,
    "colons": ":" * 30000,
    "spaces": " " * 30000 + "=",
    "api key": "api key" * 4000,
    "pairs": "a=" * 15000,
    "dots": "a." * 15000,
    "user": "://a:" * 6000,
    "url words": "https://x.vn/" + "token/" * 5000,
}


def seconds(call: Callable[[], object]) -> float:
    started = time.perf_counter()
    call()
    return time.perf_counter() - started


def test_a_text_over_its_limit_is_refused_by_size_before_any_pattern_runs() -> None:
    value = "a_" * 20000
    assert seconds(lambda: find_secrets({"voice": value})) < 0.2
    found = find_secrets({"voice": value})
    assert [(p.field, "tối đa 600" in p.message) for p in found] == [("voice", True)]
    assert "a_a_" not in str(found)  # no data in the message
    assert [p.field for p in find_secrets({"channels": [value]})] == ["channels[0]"]


def test_a_tree_over_64_kb_is_refused_without_looking_inside() -> None:
    raw = {f"campo{i}": "x" * 1900 for i in range(40)}  # each text is within the default limit
    elapsed = seconds(lambda: find_secrets(raw))
    found = find_secrets(raw)
    assert elapsed < 0.2 and len(found) == 1
    assert found[0].field == "" and "quá lớn" in found[0].message and "64 KB" in found[0].message


@pytest.mark.parametrize("name", sorted(LONG_VALUES))
def test_every_pattern_is_linear_on_adversarial_text(name: str) -> None:
    """With the size gate opened wide the patterns alone must still be linear (< 0.2 s)."""
    value = LONG_VALUES[name]
    assert len(value) <= 65536
    elapsed = seconds(lambda: scan_secrets({"x": value}, default_limit=60000))
    assert elapsed < 0.2, (name, elapsed)


def test_the_secret_detector_cost_does_not_grow_faster_than_the_text() -> None:
    small = seconds(lambda: scan_secrets({"x": "a_" * 5000}, default_limit=60000))
    large = seconds(lambda: scan_secrets({"x": "a_" * 20000}, default_limit=60000))
    assert large < max(0.05, small * 40)  # 4x the text: nowhere near 16x


# --- Unicode: read as NFKC without format characters, only to detect ---------------------------

UNICODE_SHAPES = [
    "pass\N{ZERO WIDTH SPACE}word=" + PLAIN,  # zero-width space inside the name
    "pass\N{SOFT HYPHEN}word=" + PLAIN,  # soft hyphen
    "pass\N{ZERO WIDTH NO-BREAK SPACE}word: " + PLAIN,
    "ｐａｓｓｗｏｒｄ=" + PLAIN,  # full-width letters
    "password＝" + PLAIN,  # full-width equals sign
    unicodedata.normalize("NFD", "mật khẩu: " + PLAIN),
    "s\N{ZERO WIDTH SPACE}k-" + "CANARY0123456789abcdefghij",  # zero-width space inside a token
    "sk\N{WORD JOINER}-" + "CANARY0123456789abcdefghij",
    "ｓｋ－" + "CANARY0123456789abcdefghij",  # full-width token prefix
    "Bea\N{ZERO WIDTH SPACE}rer " + PLAIN + "xyz",
    "https://x.vn/a?acc\N{ZERO WIDTH SPACE}ess_token=" + PLAIN,
]


@pytest.mark.parametrize("shape", UNICODE_SHAPES)
def test_disguised_secrets_are_found(shape: str) -> None:
    found = find_secrets({"voice": shape})
    assert [problem.field for problem in found] == ["voice"], ascii(shape)
    assert PLAIN not in found[0].message


def test_disguised_key_names_are_found_and_hidden() -> None:
    for name in (
        "pass\N{ZERO WIDTH SPACE}word",
        "ｔｏｋｅｎ",
        unicodedata.normalize("NFD", "mật khẩu"),
    ):
        found = find_secrets({"voice": {name: 1}})
        assert [problem.field for problem in found] == ["voice.<khoá #1>"], ascii(name)


def test_the_stored_value_is_what_was_typed_when_it_is_clean() -> None:
    typed = "Giọng\N{ZERO WIDTH SPACE} ấm áp"  # a clean text with a zero-width space
    nfd = unicodedata.normalize("NFD", "Phở bò")
    profile = parse_profile({"voice": typed, "name": nfd})
    assert profile.voice == typed and profile.name == nfd  # nothing was normalized in place


# --- the name of the knowledge file ------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        ".env",
        "du-an.json",
        "kien-thuc-duyet.json",
        "C:foo.json",
        "C:/kien-thuc-du-an.json",
        "x:evil",
        "kien-thuc-du-an.json:evil",
        "kien-thuc-du-an.txt",
        "..\\kien-thuc-du-an.json",
        "../kien-thuc-du-an.json",
        "sub/../kien-thuc-du-an.json",
        "\\\\pc\\share\\kien-thuc-du-an.json",
        "//pc/share/kien-thuc-du-an.json",
        "/kien-thuc-du-an.json",
        "~/kien-thuc-du-an.json",
        "NUL/kien-thuc-du-an.json",
        "kien-thuc-du-an.json\n.env",
        "a" * 130 + "/kien-thuc-du-an.json",
    ],
)
def test_knowledge_path_takes_only_the_knowledge_file_name(bad: str) -> None:
    with pytest.raises(ProfileError) as caught:
        parse_profile({"knowledge": {"path": bad}})
    assert [p.field for p in caught.value.problems] == ["knowledge.path"]
    assert "kien-thuc-du-an*.json" in caught.value.problems[0].message


@pytest.mark.parametrize(
    "good",
    [
        "kien-thuc-du-an.json",
        "kien-thuc-du-an-b.json",
        "kien-thuc-du-an.v2.json",
        "sub/kien-thuc-du-an.json",
    ],
)
def test_knowledge_path_accepts_the_knowledge_file_name(good: str) -> None:
    assert parse_profile({"knowledge": {"path": good}}).knowledge.path == good
    assert parse_profile({"knowledge": {"path": good.replace("/", "\\")}}).knowledge.path == good


def make_link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        if sys.platform == "win32" and target.is_dir():
            done = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True,
                check=False,
            )
            if done.returncode == 0:
                return
        pytest.skip("this system cannot make a link")


def test_a_link_that_leads_out_of_the_project_folder_is_not_a_knowledge_file(
    tmp_path: Path,
) -> None:
    project = tmp_path / "du-an"
    outside = tmp_path / "ngoai"
    project.mkdir()
    outside.mkdir()
    (outside / "kien-thuc-du-an.json").write_text("{}", encoding="utf-8")
    make_link(project / "nho", outside)
    profile_path = project / "du-an.json"
    write_profile(profile_path, parse_profile({"knowledge": {"path": "nho/kien-thuc-du-an.json"}}))
    profile = load_profile(profile_path)
    assert profile is not None
    assert knowledge_status(profile, project) == "chua-co"
    with pytest.raises(ProfileError) as caught:
        approve_knowledge(profile_path)
    assert caught.value.problems[0].field == "knowledge.path"
    assert not (project / APPROVALS_FILE_NAME).exists()
    assert approved_knowledge_text(profile, project) is None


def test_a_link_inside_the_folder_to_another_file_is_not_a_knowledge_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("VIAN_SECRET_THING=1\n", encoding="utf-8")
    try:
        os.symlink(tmp_path / ".env", tmp_path / "kien-thuc-du-an.json")
    except (OSError, NotImplementedError):
        pytest.skip("this system cannot make a file link")
    profile_path = tmp_path / "du-an.json"
    write_profile(profile_path, ProjectProfile())
    profile = load_profile(profile_path)
    assert profile is not None
    assert knowledge_status(profile, tmp_path) == "chua-co"
    with pytest.raises(ProfileError):
        approve_knowledge(profile_path)


def test_a_name_that_resolves_to_another_file_is_not_a_knowledge_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same as a file link to .env, without needing the right to make one."""
    (tmp_path / ".env").write_text("X=1\n", encoding="utf-8")
    profile_path = tmp_path / "du-an.json"
    write_profile(profile_path, ProjectProfile())
    (tmp_path / "kien-thuc-du-an.json").write_text("{}", encoding="utf-8")
    real = Path.resolve

    def resolve(self: Path, strict: bool = False) -> Path:
        done = real(self, strict=strict)
        return done.with_name(".env") if done.name == "kien-thuc-du-an.json" else done

    monkeypatch.setattr(Path, "resolve", resolve)
    profile = load_profile(profile_path)
    assert profile is not None
    assert knowledge_status(profile, tmp_path) == "chua-co"
    with pytest.raises(ProfileError):
        approve_knowledge(profile_path)
    assert approved_knowledge_text(profile, tmp_path) is None


def test_the_approved_text_is_read_once_and_only_if_it_is_the_approved_bytes(
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "du-an.json"
    write_profile(profile_path, ProjectProfile())
    knowledge = tmp_path / "kien-thuc-du-an.json"
    knowledge.write_text('{"san_pham": ["a"]}', encoding="utf-8")
    profile = load_profile(profile_path)
    assert profile is not None
    assert approved_knowledge_text(profile, tmp_path) is None  # not approved yet
    approve_knowledge(profile_path)
    assert approved_knowledge_text(profile, tmp_path) == '{"san_pham": ["a"]}'
    knowledge.write_text('{"san_pham": ["b"]}', encoding="utf-8")
    assert approved_knowledge_text(profile, tmp_path) is None


# --- the temp file of an atomic write ------------------------------------------------------------


def test_each_write_has_a_temp_file_of_its_own_and_none_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real = os.replace

    def spy(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        seen.append(Path(source).name)
        real(source, target)

    monkeypatch.setattr(os, "replace", spy)
    path = tmp_path / "du-an.json"
    write_profile(path, ProjectProfile(name="A"))
    write_profile(path, ProjectProfile(name="B"))
    assert len(set(seen)) == 2 and ".du-an.json.tmp" not in seen
    assert all(name.startswith(".du-an.json.") and name.endswith(".tmp") for name in seen)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["du-an.json"]

    def broken(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        raise PermissionError("busy")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(PermissionError):
        write_profile(path, ProjectProfile(name="C"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["du-an.json"]  # the temp file is gone
    monkeypatch.undo()
    loaded = load_profile(path)
    assert loaded is not None and loaded.name == "B"


def test_key_frame_and_pin_names_are_ordinary_thresholds() -> None:
    profile = parse_profile({"thresholds": {"key_frame_ms": 3, "pin_top": 1.5}})
    assert profile.thresholds == {"key_frame_ms": 3, "pin_top": 1.5}
    assert find_secrets({"gemini_key": 1, "key": 1, "pin": 1, "auth": 1})  # the real ones stay
