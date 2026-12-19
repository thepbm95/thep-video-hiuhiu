"""The project Q&A: ONE logic that writes `du-an.json` (the file of `project_profile`).

    uv run python -m vian_studio.project_setup                      # asks, one question at a time
    uv run python -m vian_studio.project_setup --answers a.json     # no questions, a JSON file
    uv run python -m vian_studio.project_setup --set name="Hiệu A" --set scan_library=không
    uv run python -m vian_studio.project_setup --yes                # keep every default

The install scripts and the web screen call the same functions (`QUESTIONS`, `apply_answers`,
`run_questions`, `run_setup`), so they ask the same things and write the same file.

- Enter keeps the default: the value already in the file (a second run shows the old values), else
  the studio default. A "-" empties a field. A skipped question is never filled with a guess.
- The mandatory question is "scan the whole library?" (`scan_library`): it is asked until answered
  (or already answered in the file). Only the CHOICE is written here; the scan is another step.
- An answer can never mark the project knowledge as approved (an unknown field such as
  `knowledge` is refused; the profile holds no approval at all, see `approve_knowledge`).
- `--answers FILE` (even `{}`) never asks and never reads stdin: it takes the defaults or reports
  the mandatory question that is missing.
- The profile file and the defaults are found as the server finds them: `--file`, else
  `VIAN_PROJECT_FILE` / `VIAN_INDUSTRY` from the process environment, else from `.env` of the repo.
- A refusal names WHERE (a safe location) and the expected format, never what was typed.
- Exit codes: 0 written, 2 answers refused (the file is not touched).
"""

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, TextIO

from dotenv import dotenv_values

from vian_studio.industry import DEFAULT_INDUSTRY, INDUSTRIES
from vian_studio.project_profile import (
    MACHINE_PATH_NOTE,
    PROFILE_ENV,
    ProfileError,
    ProfileProblem,
    ProjectProfile,
    find_secrets,
    load_profile,
    parse_profile,
    resolve_profile_path,
    write_profile,
)
from vian_studio.secret_patterns import safe_part

Kind = Literal["text", "choice", "bool", "list", "colors"]
AI_CHOICES = ("claude", "codex", "agy")
_YES = {"có", "co", "c", "yes", "y", "true", "1", "ok", "đồng ý"}
_NO = {"không", "khong", "k", "no", "n", "false", "0"}
CLEAR = "-"


@dataclass(frozen=True)
class Question:
    key: str
    prompt: str
    kind: Kind = "text"
    choices: tuple[str, ...] = ()
    required: bool = False
    hint: str = ""


SCAN_QUESTION = "Quét toàn bộ kho clip để xây kiến thức riêng cho ngành này?"

QUESTIONS: tuple[Question, ...] = (
    # Step 1: who the project is and where it posts.
    Question("name", "Tên thương hiệu hoặc dự án?"),
    Question(
        "industry",
        "Ngành: food (nhà hàng, đồ ăn) hay general (sản phẩm, thương hiệu khác)?",
        "choice",
        INDUSTRIES,
    ),
    Question("industry_description", "Mô tả ngành bằng vài chữ của bạn (có thể bỏ qua):"),
    Question("channels", "Kênh đăng video (cách nhau bằng dấu phẩy):", "list"),
    Question("video_goals", "Mục tiêu video (cách nhau bằng dấu phẩy):", "list"),
    # Step 2: what the brand has and how it looks and sounds.
    Question("catalog_path", "Đường dẫn tệp danh mục sản phẩm (hoặc thực đơn):"),
    Question("house_rules_path", "Đường dẫn tệp luật nhà, nếu có:"),
    Question("brand_colors", "Màu thương hiệu, dạng #RRGGBB (cách nhau bằng dấu phẩy):", "colors"),
    Question("logo_path", "Đường dẫn tệp logo:"),
    Question("voice", "Giọng văn của thương hiệu (vài câu):"),
    # Step 3: the AI and the clip library.
    Question(
        "ai_provider", "AI dùng để viết kịch bản: claude, codex hay agy?", "choice", AI_CHOICES
    ),
    Question("clips_dir", "Thư mục kho clip gốc:"),
    # Last, mandatory.
    Question(
        "scan_library",
        SCAN_QUESTION,
        "bool",
        required=True,
        hint="Có: bước sau sẽ nhập và phân tích cả kho, rồi AI soạn Kiến thức dự án để bạn duyệt. "
        "Không: dùng mặc định của ngành, quét dần khi nhập clip mới. "
        "Ở đây chỉ ghi lựa chọn, chưa quét gì.",
    ),
)
QUESTION_KEYS = tuple(question.key for question in QUESTIONS)
_BY_KEY = {question.key: question for question in QUESTIONS}


class AnswerError(ValueError):
    """One answer that cannot be read."""


_PLAIN = (str, int, float)


def _as_list(value: object) -> list[str]:
    if isinstance(value, list):
        items: list[str] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, _PLAIN):
                raise AnswerError("mỗi mục của danh sách phải là chữ")
            if str(item).strip():
                items.append(str(item).strip())
        return items
    if isinstance(value, bool) or not isinstance(value, _PLAIN):
        raise AnswerError("phải là chữ hoặc một danh sách chữ")
    text = str(value).replace(";", ",")
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_answer(question: Question, value: object) -> object:
    """The value of one answer (typed text or a native value). Raises `AnswerError`; the message
    names the expected format, never the value."""
    if question.kind in ("list", "colors"):
        return _as_list(value)
    if question.kind == "bool" and isinstance(value, bool):
        return value
    if isinstance(value, bool) or not isinstance(value, _PLAIN):
        raise AnswerError("phải là chữ" if question.kind != "bool" else "trả lời có hoặc không")
    if question.kind == "bool":
        text = str(value).strip().lower()
        if text in _YES:
            return True
        if text in _NO:
            return False
        raise AnswerError("trả lời có hoặc không")
    text = " ".join(str(value).split())
    if question.kind == "choice":
        lowered = text.lower()
        if lowered not in question.choices:
            raise AnswerError(f"chọn một trong: {', '.join(question.choices)}")
        return lowered
    return text


def _default_industry(environ: Mapping[str, str]) -> str:
    named = environ.get("VIAN_INDUSTRY", "").strip().lower()
    return named if named in INDUSTRIES else DEFAULT_INDUSTRY


def _emptied(question: Question) -> object:
    if question.kind in ("list", "colors"):
        return []
    if question.kind in ("bool", "choice"):
        return None
    return ""


def merge_answers(
    existing: ProjectProfile | None,
    answers: Mapping[str, object],
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The profile as plain data after `answers` (key -> typed text or value). A blank answer keeps
    the current value; "-" empties it. An unknown key raises `ProfileError` naming it."""
    secrets = find_secrets(answers)  # the raw tree first, before any conversion
    if secrets:
        raise ProfileError(secrets)
    unknown = [key for key in answers if key not in _BY_KEY]
    if unknown:
        raise ProfileError(
            [
                ProfileProblem(
                    field=safe_part(key),
                    message="trường lạ, không có trong câu hỏi thiết lập; hồ sơ chỉ nhận: "
                    + ", ".join(QUESTION_KEYS),
                )
                for key in unknown
            ]
        )
    data: dict[str, Any] = (existing or ProjectProfile()).model_dump(mode="json")
    if existing is None and not answers.get("industry"):
        data["industry"] = _default_industry(os.environ if environ is None else environ)
    problems: list[ProfileProblem] = []
    for key, raw in answers.items():
        question = _BY_KEY[key]
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, str) and raw.strip() == CLEAR:
            data[key] = _emptied(question)
            continue
        try:
            data[key] = parse_answer(question, raw)
        except AnswerError as exc:
            problems.append(ProfileProblem(field=key, message=str(exc)))
    if problems:
        raise ProfileError(problems)
    return data


def apply_answers(
    existing: ProjectProfile | None,
    answers: Mapping[str, object],
    *,
    base_dir: Path,
    environ: Mapping[str, str] | None = None,
    require_scan_answer: bool = True,
) -> ProjectProfile:
    """The profile after `answers`: defaults kept, nothing invented, no secret (the raw answers
    are checked first), no approval (the profile holds none). Raises `ProfileError` (the file
    stays as it was)."""
    data = merge_answers(existing, answers, environ=environ)
    profile = parse_profile(data)
    if require_scan_answer and profile.scan_library is None:
        raise ProfileError(
            [
                ProfileProblem(
                    field="scan_library",
                    message=f'câu bắt buộc chưa trả lời: "{SCAN_QUESTION}" (có hoặc không)',
                )
            ]
        )
    return profile


def current_text(profile: ProjectProfile | None, question: Question) -> str:
    """The old value as a short text for "[mặc định: ...]"; "" when there is none."""
    if profile is None:
        return ""
    value = getattr(profile, question.key)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, list):
        return ", ".join(value)
    return str(value)


def path_warnings(profile: ProjectProfile, base_dir: Path) -> list[ProfileProblem]:
    """Paths of the profile that point at nothing yet (a hint, never a refusal)."""
    problems: list[ProfileProblem] = []
    for key in ("catalog_path", "house_rules_path", "logo_path", "clips_dir"):
        text = getattr(profile, key)
        if text and not (base_dir / text).exists():
            problems.append(ProfileProblem(field=key, message="chưa thấy tệp hoặc thư mục này"))
    return problems


Ask = Callable[[Question, str], str]


def run_questions(
    existing: ProjectProfile | None,
    ask: Ask,
    *,
    base_dir: Path,
    environ: Mapping[str, str] | None = None,
    say: Callable[[str], None] = print,
) -> ProjectProfile:
    """Ask every question through `ask(question, default_text) -> typed text` (blank = default).
    A wrong answer is explained and the same question is asked again. The mandatory question is
    asked until answered."""
    answers: dict[str, object] = {}
    seed = merge_answers(existing, {}, environ=environ)
    working = parse_profile(seed)
    for question in QUESTIONS:
        default = current_text(working, question)
        while True:
            try:
                text = ask(question, default)
            except EOFError:  # the input ended: a skipped question, never a guess
                text = ""
                if question.required and not default:
                    raise ProfileError(
                        [
                            ProfileProblem(
                                field=question.key,
                                message=f'câu bắt buộc chưa trả lời: "{question.prompt}"',
                            )
                        ]
                    ) from None
            if not text.strip() and not default and question.required:
                say("Câu này bắt buộc, hãy trả lời có hoặc không.")
                continue
            try:
                if find_secrets({question.key: text}):  # the typed text, as it came in
                    raise AnswerError(
                        "đừng nhập khoá, token hay mật khẩu vào hồ sơ; để trong tệp .env"
                    )
                trial = merge_answers(working, {question.key: text}, environ=environ)
                working = parse_profile(trial)
            except (AnswerError, ProfileError) as exc:
                say(f"Chưa nhận được: {exc}")
                continue
            if text.strip():
                answers[question.key] = text
            break
    return apply_answers(existing, answers, base_dir=base_dir, environ=environ)


def run_setup(
    path: Path,
    *,
    answers: Mapping[str, object] | None = None,
    ask: Ask | None = None,
    environ: Mapping[str, str] | None = None,
    say: Callable[[str], None] = print,
) -> ProjectProfile:
    """Read the file at `path` (if any), take the answers from `answers` (no questions) or ask
    through `ask`, write the file. The write happens only when everything is accepted."""
    existing = load_profile(path)
    if ask is not None:
        profile = run_questions(existing, ask, base_dir=path.parent, environ=environ, say=say)
    else:
        profile = apply_answers(existing, answers or {}, base_dir=path.parent, environ=environ)
    write_profile(path, profile)
    return profile


def _typed_ask(source: TextIO, out: TextIO) -> Ask:
    def ask(question: Question, default: str) -> str:
        if default:
            suffix = f" [mặc định: {default}]"
        elif question.required:
            suffix = " [bắt buộc: có hoặc không]"
        else:
            suffix = " [Enter để bỏ qua]"
        if question.hint:
            out.write(question.hint + "\n")
        out.write(f"{question.prompt}{suffix} ")
        out.flush()
        line = source.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")

    return ask


def _say_problems(error: ProfileError, out: TextIO) -> None:
    out.write("Chưa ghi hồ sơ, còn lỗi:\n")
    for problem in error.problems:
        where = f"{problem.field}: " if problem.field else ""
        out.write(f"  - {where}{problem.message}\n")


def _refusal(message: str, field: str = "") -> ProfileError:
    return ProfileError([ProfileProblem(field=field, message=message)])


def _read_answers(args: argparse.Namespace) -> dict[str, object]:
    """The answers of `--answers FILE` and `--set key=value`. Every refusal here is a fixed text
    with a position (the number of the argument), never the text that was typed."""
    answers: dict[str, object] = {}
    if args.answers is not None:
        try:
            loaded = json.loads(Path(args.answers).read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise _refusal(
                f"tệp câu trả lời không phải JSON hợp lệ (dòng {exc.lineno}, cột {exc.colno})",
                "--answers",
            ) from None
        except UnicodeDecodeError:
            raise _refusal("tệp câu trả lời phải lưu bằng UTF-8", "--answers") from None
        except OSError:
            raise _refusal("không đọc được tệp câu trả lời", "--answers") from None
        if not isinstance(loaded, dict):
            raise _refusal("tệp câu trả lời phải là một đối tượng JSON", "--answers")
        found = find_secrets(loaded)  # the whole tree, nested objects and list items included
        if found:
            raise ProfileError(found)
        answers.update(loaded)
    for number, item in enumerate(args.set or [], 1):
        key, sep, value = item.partition("=")
        if not sep:
            raise _refusal("viết dạng khoá=giá trị (ví dụ name=Hiệu A)", f"--set số {number}")
        found = find_secrets({key.strip(): value})
        if found:
            raise ProfileError(
                [ProfileProblem(field=f"--set số {number}", message=found[0].message)]
            )
        answers[key.strip()] = value
    return answers


def _utf8(stream: TextIO) -> None:
    """Vietnamese text must survive a pipe on Windows (the default code page is not UTF-8)."""
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse would print the offending text back; a fixed line is enough.
        sys.stderr.write("Tham số không hợp lệ; xem --help.\n")
        raise SystemExit(2)


_SERVER_VARS = (PROFILE_ENV, "VIAN_INDUSTRY")


def server_environment(environ: Mapping[str, str], repo_root: Path) -> dict[str, str]:
    """The two variables the server's Settings reads here (`VIAN_PROJECT_FILE`, `VIAN_INDUSTRY`),
    from the same places and in the same order: the process environment, else the `.env` of the
    repository. A blank value means "not set"."""
    merged: dict[str, str] = {}
    dotenv_file = repo_root / ".env"
    try:
        if dotenv_file.is_file():
            for key, value in dotenv_values(dotenv_file, encoding="utf-8").items():
                if key.upper() in _SERVER_VARS and value is not None:
                    merged[key.upper()] = value
    except (OSError, ValueError):
        pass
    for key, value in environ.items():
        if key.upper() in _SERVER_VARS:
            merged[key.upper()] = value
    return merged


def _env_line_value(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> int:
    parser = _Parser(prog="vian_studio.project_setup", description=__doc__)
    parser.add_argument("--file", help=f"hồ sơ cần ghi (mặc định: {PROFILE_ENV} hoặc du-an.json)")
    parser.add_argument("--answers", help="tệp JSON câu trả lời: không hỏi, không đọc stdin")
    parser.add_argument("--set", action="append", metavar="KHOÁ=GIÁ TRỊ", help="một câu trả lời")
    parser.add_argument("--yes", action="store_true", help="giữ mọi mặc định, không hỏi")
    parser.add_argument("--show", action="store_true", help="chỉ in hồ sơ hiện có")
    args = parser.parse_args(argv)
    if stdout is None:
        _utf8(sys.stdout)
    if stdin is None:
        _utf8(sys.stdin)
    out = stdout or sys.stdout
    if repo_root is None:
        from vian_studio.config import REPO_ROOT

        repo_root = REPO_ROOT
    env = server_environment(os.environ if environ is None else environ, repo_root)

    def say(text: str) -> None:
        out.write(text + "\n")

    path = resolve_profile_path(args.file, repo_root=repo_root, environ=env)
    try:
        if args.show:
            current = load_profile(path)
            out.write("Chưa có hồ sơ.\n" if current is None else current.model_dump_json(indent=2))
            return 0
        if args.answers is not None or args.set or args.yes:
            # An answers file, even `{}`, never asks and never reads stdin.
            profile = run_setup(path, answers=_read_answers(args), environ=env, say=say)
        else:
            profile = run_setup(
                path,
                ask=_typed_ask(stdin or sys.stdin, out),
                environ=env,
                say=say,
            )
    except ProfileError as exc:
        _say_problems(exc, out)
        return 2
    except OSError:
        out.write("Chưa ghi hồ sơ: không đọc hoặc ghi được tệp.\n")
        return 2
    except ValueError:
        out.write("Chưa ghi hồ sơ: dữ liệu không hợp lệ.\n")
        return 2
    out.write(f"Đã ghi hồ sơ dự án: {path.name}\n")
    for warning in path_warnings(profile, path.parent):
        out.write(f"  Lưu ý: {warning.field}: {warning.message}\n")
    for note in profile.missing_at_source:
        if MACHINE_PATH_NOTE in note:
            out.write(f"  Lưu ý: {note}\n")
    if profile.scan_library:
        out.write("Bạn chọn quét kho clip: bước quét chạy riêng, ở đây chưa quét gì.\n")
    named = env.get(PROFILE_ENV, "").strip()
    if not named or resolve_profile_path(None, repo_root=repo_root, environ=env) != path:
        out.write(
            f"Để studio đọc hồ sơ này, thêm vào .env dòng: "
            f"{PROFILE_ENV}={_env_line_value(path, repo_root)}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
