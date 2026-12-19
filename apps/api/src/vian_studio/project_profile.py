"""The project profile (`du-an.json`): ONE file that says what this install is for.

A fresh install for another brand has nothing of the restaurant in it, so the studio needs
a small file of its own: the project name, the industry, the product catalog, the channels, the
brand colours, the logo, the voice, which AI to use, the folder of source clips, the goals of the
videos, thresholds the user overrode, and where the project knowledge stands.

Rules of the file (same for the Q&A in `project_setup`, the web screen and the API):
- A missing field takes its default. Nothing is invented: an unknown industry stays unset, a
  missing colour stays empty.
- An unknown field is refused with a message that names it (the schema is closed).
- The file carries NO secret. A field that looks like a key, token or password, or a value that
  looks like one, is refused (secrets belong in `.env`). ONE function looks for them
  (`secret_patterns.scan_secrets`, via `find_secrets`) on the raw JSON tree, before any conversion;
  a refusal names only WHERE (a safe location), never what was sent.
- The profile holds NO approval. Whether the project knowledge is approved is kept by the server in
  a file of its own next to the profile (`kien-thuc-duyet.json`: path + sha256 of the knowledge
  file), written only by `approve_knowledge` (the API action `POST /api/project/knowledge/approve`).
  `approved` / `approved_sha256` in a profile or in an input are ignored. A knowledge file changed
  or gone after approval is no longer approved (`knowledge_status` says "da-sua").

Where it is read (authority for the industry): the environment `VIAN_INDUSTRY` (or the same line of
`.env`) wins over the file, the file wins over the default "food". The file is found through
`VIAN_PROJECT_FILE`; without it the studio behaves exactly as before.

This module imports nothing of the studio but `industry` (config imports it).
"""

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from vian_studio.industry import Industry
from vian_studio.secret_patterns import TOTAL_LIMIT, SecretHit, safe_part, scan_secrets

SCHEMA_VERSION = 1
PROFILE_FILE_NAME = "du-an.json"
TEMPLATE_FILE_NAME = "du-an.mau.json"
KNOWLEDGE_FILE_NAME = "kien-thuc-du-an.json"
APPROVALS_FILE_NAME = "kien-thuc-duyet.json"  # written by the server only, never part of a profile
PROFILE_ENV = "VIAN_PROJECT_FILE"
MISSING_AT_SOURCE = "Thiếu ở nguồn"
SECRET_HINT = "bỏ dạng tên=giá trị trông như bí mật; bí mật để trong tệp .env"  # fixed, no data
MACHINE_PATH_NOTE = "có đường dẫn gắn với một máy"  # tail of a missing_at_source note (generator)
AiName = Literal["claude", "codex", "agy"]
KnowledgeStatus = Literal["chua-co", "cho-duyet", "da-duyet", "da-sua"]

_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
# The knowledge file: kien-thuc-du-an*.json inside the project folder (plain folder names allowed).
_KNOWLEDGE_NAME = re.compile(r"^kien-thuc-du-an[A-Za-z0-9._\-]*\.json$")
_KNOWLEDGE_PATH = re.compile(r"^(?:[A-Za-z0-9_\-]+/)*kien-thuc-du-an[A-Za-z0-9._\-]*\.json$")
_DEVICE_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{n}" for n in range(1, 10)),
        *(f"lpt{n}" for n in range(1, 10)),
    }
)
_IGNORED_APPROVAL_KEYS = frozenset({"approved", "approved_sha256"})
_THRESHOLD_KEY = re.compile(r"^[a-z][a-z0-9_]{0,59}$")


class ProfileProblem(BaseModel):
    field: str
    message: str


class ProfileError(ValueError):
    """The profile cannot be used; `problems` say which field and why, in plain Vietnamese."""

    def __init__(self, problems: list[ProfileProblem]) -> None:
        self.problems = problems
        super().__init__(
            "; ".join(f"{p.field}: {p.message}" if p.field else p.message for p in problems)
        )


def _clean_text(value: object) -> object:
    return " ".join(value.split()) if isinstance(value, str) else value


# A path tied to one computer, ANYWHERE in a string: "tại D:\kho\a", "xem \\pc\share\x", "ở
# /Users/ten/x", "~/x". A relative path ("kien-thuc/menu.json") or a URL ("https://a.vn/home/x")
# is not.
_MACHINE_PATH = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:(?:\\|/(?!/))"  # X:\ or X:/
    r"|(?<![\\\w.:])\\\\[^\\/\s]"  # \\machine
    r"|(?<![:/\w.])//[\w.\-]+/[\w.$\-]+"  # //machine/share
    r"|(?<![\w.\-])[\\/](?:users|home|documents and settings)[\\/][^\\/\s]"  # /Users/x, /home/x
    r"|(?<![\w.\-])~[\\/])",  # ~/x
    re.IGNORECASE,
)


def is_machine_path(text: str) -> bool:
    """True when the string IS or CONTAINS a path tied to one computer: a drive letter with a
    slash after it, a UNC share, /Users/, /home/, ~/, or it starts with a slash."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("/", "\\", "~")):
        return True
    return bool(_MACHINE_PATH.search(stripped))


class KnowledgeState(BaseModel):
    """Where the project knowledge file is. Whether it is approved is NOT here (see
    `approve_knowledge`): `approved` and `approved_sha256` of an old file or an input are dropped.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    path: str = KNOWLEDGE_FILE_NAME  # relative to the folder of the profile file

    @model_validator(mode="before")
    @classmethod
    def _ignore_claimed_approval(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            return {k: v for k, v in data.items() if k not in _IGNORED_APPROVAL_KEYS}
        return data

    @field_validator("path")
    @classmethod
    def _knowledge_file_name(cls, value: str) -> str:
        text = (value.strip() or KNOWLEDGE_FILE_NAME).replace("\\", "/")
        folders = text.split("/")[:-1]
        if (
            len(text) > 120
            or not _KNOWLEDGE_PATH.match(text)
            or any(part.lower() in _DEVICE_NAMES for part in folders)
        ):
            raise ValueError(
                "phải là tên tệp kien-thuc-du-an*.json nằm trong thư mục của hồ sơ "
                "(không ổ đĩa, không '..', không dấu ':')"
            )
        return text


class ProjectProfile(BaseModel):
    """What one install is for. Every field has a default; none is invented."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: int = Field(default=SCHEMA_VERSION, ge=1, le=SCHEMA_VERSION)
    ghi_chu: str = Field(default="", max_length=400)
    name: str = Field(default="", max_length=80)  # brand or project name
    industry: Industry | None = None  # None = not set: the studio default (food) applies
    industry_description: str = Field(default="", max_length=300)  # free words for the industry
    catalog_path: str = Field(default="", max_length=300)  # the products / menu file
    house_rules_path: str = Field(default="", max_length=300)  # the user's house rules, if any
    channels: list[str] = Field(default_factory=list, max_length=10)  # where videos are posted
    brand_colors: list[str] = Field(default_factory=list, max_length=8)  # "#RRGGBB"
    logo_path: str = Field(default="", max_length=300)
    voice: str = Field(default="", max_length=600)  # tone of the texts
    ai_provider: AiName | None = None  # None = the studio default
    clips_dir: str = Field(default="", max_length=300)  # the folder of source clips
    video_goals: list[str] = Field(default_factory=list, max_length=10)
    # The user's own thresholds (name -> number); they override the safe defaults and are
    # proposed by the library scan (B8b), not typed in the Q&A.
    thresholds: dict[str, float] = Field(default_factory=dict, max_length=50)
    knowledge: KnowledgeState = Field(default_factory=KnowledgeState)
    # The mandatory question "scan the whole library?": None = not answered yet. Only the choice
    # is stored here; the scan itself is another step.
    scan_library: bool | None = None
    # What the source did not give ("Thiếu ở nguồn: <field>"); written by a generator.
    missing_at_source: list[str] = Field(default_factory=list, max_length=40)

    @model_validator(mode="before")
    @classmethod
    def _no_secret(cls, data: Any) -> Any:
        """A key, token or password never enters a profile, whoever builds it (the file, the Q&A,
        the API body). The message names the fields, never the values."""
        found = find_secrets(data)
        if found:
            raise ValueError(
                "; ".join(f"{problem.field or '(hồ sơ)'}: {problem.message}" for problem in found)
            )
        return data

    @field_validator("name", "industry_description", "voice", "ghi_chu", mode="before")
    @classmethod
    def _squash(cls, value: object) -> object:
        return _clean_text(value)

    @field_validator("industry", "ai_provider", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        if isinstance(value, str):
            text = value.strip().lower()
            return text or None
        return value

    @field_validator("channels", "video_goals", mode="before")
    @classmethod
    def _clean_list(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        seen: list[object] = []
        for item in value:
            text = _clean_text(item)
            if isinstance(text, str) and not text:
                continue
            if text not in seen:
                seen.append(text)
        return seen

    @field_validator("channels", "video_goals")
    @classmethod
    def _short_items(cls, value: list[str]) -> list[str]:
        for item in value:
            if len(item) > 200:
                raise ValueError("mỗi mục tối đa 200 ký tự")
        return value

    @field_validator("brand_colors", mode="before")
    @classmethod
    def _colors(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        out: list[object] = []
        for position, item in enumerate(value, 1):
            text = item.strip() if isinstance(item, str) else item
            if text == "":
                continue
            if not isinstance(text, str) or not _HEX_COLOR.match(text):
                raise ValueError(f"màu thứ {position} phải có dạng #RRGGBB (ví dụ #1A2B3C)")
            if text.upper() not in out:
                out.append(text.upper())
        return out

    @field_validator("catalog_path", "house_rules_path", "logo_path", "clips_dir")
    @classmethod
    def _plain_path(cls, value: str) -> str:
        if "\x00" in value or "\n" in value:
            raise ValueError("đường dẫn không hợp lệ")
        return value.strip()

    @field_validator("thresholds")
    @classmethod
    def _thresholds(cls, value: dict[str, float]) -> dict[str, float]:
        for position, (key, number) in enumerate(value.items(), 1):
            if not _THRESHOLD_KEY.match(key):
                raise ValueError(
                    f"tên ngưỡng thứ {position} không hợp lệ (chữ thường, số, dấu gạch dưới)"
                )
            if not math.isfinite(number):
                raise ValueError(f"ngưỡng thứ {position} phải là số hữu hạn")
        return value


def _walk(value: object, path: str = "") -> Iterator[tuple[str, str, object]]:
    """(path of the field, its key, the value) for every dict entry and list item, any depth."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            yield where, str(key), item
            yield from _walk(item, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            where = f"{path}[{index}]"
            yield where, "", item
            yield from _walk(item, where)


def _text_limits() -> dict[str, int]:
    """Longest text of each text field of the profile (read from the model, one source)."""
    limits: dict[str, int] = {}
    for name, info in ProjectProfile.model_fields.items():
        if info.annotation is str:
            for meta in info.metadata:
                cap = getattr(meta, "max_length", None)
                if isinstance(cap, int):
                    limits[name] = cap
    return limits


TEXT_LIMITS = _text_limits()
MAX_PROFILE_BYTES = TOTAL_LIMIT


def _problem_of(hit: SecretHit) -> ProfileProblem:
    if hit.kind == "toolarge":
        return ProfileProblem(
            field="", message=f"hồ sơ quá lớn (tối đa {hit.limit // 1024} KB); rút gọn lại"
        )
    if hit.kind == "toolong":
        return ProfileProblem(field=hit.location, message=f"quá dài (tối đa {hit.limit} ký tự)")
    if hit.kind == "key":
        return ProfileProblem(
            field=hit.location,
            message="hồ sơ không được chứa bí mật (khoá, token, mật khẩu); " + SECRET_HINT,
        )
    return ProfileProblem(
        field=hit.location,
        message="giá trị trông như khoá, token hoặc mật khẩu; " + SECRET_HINT,
    )


def find_secrets(raw: object) -> list[ProfileProblem]:
    """Where the tree `raw` holds a key or a value that looks like a secret (any depth), a text over
    its field's limit, or a tree over 64 KB. The ONE detector (secret_patterns.scan_secrets); call
    it on the raw decoded JSON, before any conversion. The sizes are checked first, so the time is
    linear. The result names locations only, never the data."""
    return [_problem_of(hit) for hit in scan_secrets(raw, limits=TEXT_LIMITS)]


def find_machine_paths(profile: ProjectProfile) -> list[ProfileProblem]:
    """Strings that name this computer (for a profile that is meant to travel in a package)."""
    problems: list[ProfileProblem] = []
    for where, _key, value in _walk(profile.model_dump(mode="json")):
        if isinstance(value, str) and is_machine_path(value):
            problems.append(
                ProfileProblem(
                    field=where, message="đường dẫn gắn với một máy; dùng đường dẫn tương đối"
                )
            )
    return problems


def _vietnamese(error: Mapping[str, Any]) -> ProfileProblem:
    loc = ""
    for part in error.get("loc", ()):
        label = safe_part(part)
        loc = f"{loc}{label}" if label.startswith("[") else (f"{loc}.{label}" if loc else label)
    kind = error.get("type", "")
    if kind == "extra_forbidden":
        message = "trường lạ, không có trong hồ sơ dự án (xem du-an.mau.json)"
    elif kind == "missing":
        message = "thiếu trường"
    else:
        message = str(error.get("msg", "giá trị không hợp lệ")).removeprefix("Value error, ")
    return ProfileProblem(field=loc, message=message)


def parse_profile(raw: object) -> ProjectProfile:
    """The profile in `raw` (a decoded JSON object), or a `ProfileError` naming each problem."""
    if not isinstance(raw, dict):
        raise ProfileError([ProfileProblem(field="", message="hồ sơ phải là một đối tượng JSON")])
    secrets = find_secrets(raw)
    if secrets:
        raise ProfileError(secrets)
    try:
        return ProjectProfile.model_validate(raw)
    except ValidationError as exc:
        raise ProfileError([_vietnamese(item) for item in exc.errors()]) from exc


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def knowledge_file(profile: ProjectProfile, base_dir: Path) -> Path | None:
    """The knowledge file, resolved; None unless it lies INSIDE `base_dir` (a symlink that leads out
    is outside) and is still named kien-thuc-du-an*.json after the links are followed."""
    try:
        resolved = (base_dir / profile.knowledge.path).resolve()
        root = base_dir.resolve()
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root) or not _KNOWLEDGE_NAME.match(resolved.name):
        return None
    return resolved


def _approval_key(profile: ProjectProfile) -> str:
    return PurePosixPath(profile.knowledge.path.replace("\\", "/")).as_posix()


def _read_approvals(base_dir: Path) -> dict[str, dict[str, Any]]:
    """path -> {sha256, included_blocks} of every approval the server recorded next to the profile.
    A missing or unreadable store means nothing is approved (it never fails open)."""
    store = base_dir / APPROVALS_FILE_NAME
    try:
        raw = json.loads(store.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    items = raw.get("approved") if isinstance(raw, dict) else None
    approvals: dict[str, dict[str, Any]] = {}
    for item in items if isinstance(items, list) else []:
        if (
            isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and isinstance(item.get("sha256"), str)
        ):
            blocks = item.get("included_blocks")
            approvals[item["path"]] = {
                "sha256": item["sha256"],
                "included_blocks": (
                    [b for b in blocks if isinstance(b, str)] if isinstance(blocks, list) else None
                ),
            }
    return approvals


def knowledge_status(profile: ProjectProfile, base_dir: Path) -> KnowledgeStatus:
    """chua-co (no file), cho-duyet (file, no approval recorded), da-duyet (the server recorded an
    approval of this path with the sha256 the file has now), da-sua (approved, then the file
    changed or vanished: not approved any more). Only "da-duyet" lets knowledge into a prompt.
    The profile itself is never consulted for an approval."""
    path = knowledge_file(profile, base_dir)
    recorded = _read_approvals(base_dir).get(_approval_key(profile))
    if path is None or not path.is_file():
        return "da-sua" if recorded else "chua-co"
    if recorded is None:
        return "cho-duyet"
    return "da-duyet" if sha256_of(path) == recorded["sha256"] else "da-sua"


def knowledge_is_approved(profile: ProjectProfile, base_dir: Path) -> bool:
    return knowledge_status(profile, base_dir) == "da-duyet"


def approved_knowledge_text(profile: ProjectProfile, base_dir: Path) -> str | None:
    """The text of the knowledge file, read ONCE and returned only if those very bytes are the ones
    that were approved (so there is no gap between the check and the use); None otherwise."""
    target = knowledge_file(profile, base_dir)
    recorded = _read_approvals(base_dir).get(_approval_key(profile))
    if target is None or recorded is None:
        return None
    try:
        data = target.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != recorded["sha256"]:
        return None
    return data.decode("utf-8-sig", errors="replace")


def approved_blocks(profile: ProjectProfile, base_dir: Path) -> list[str] | None:
    """The blocks of the knowledge file the user let into the AI AT THE MOMENT of approval, read
    from the server's record; None when the knowledge is not "da-duyet" or the approval named no
    blocks (the approval then covers the file as a whole). The gate trusts this record only: a
    per-block "send to AI" choice inside the knowledge file is the user's choice, not an approval.
    """
    if knowledge_status(profile, base_dir) != "da-duyet":
        return None
    blocks = _read_approvals(base_dir)[_approval_key(profile)]["included_blocks"]
    return list(blocks) if blocks is not None else None


def load_profile(path: Path) -> ProjectProfile | None:
    """The profile at `path`; None when there is no such file (the studio then runs as it did).
    A file that is there but wrong raises `ProfileError`."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ProfileError(
            [
                ProfileProblem(
                    field="", message=f"không đọc được hồ sơ {path.name}: {type(exc).__name__}"
                )
            ]
        ) from exc
    return parse_profile(raw)


def render_profile(profile: ProjectProfile) -> str:
    return json.dumps(profile.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    """Write through a temp file of its own (a unique name, so two writers never share one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(name)
        raise


def write_profile(path: Path, profile: ProjectProfile) -> None:
    """Write atomically. Refuses a secret (the same detector as every other door). The profile
    carries no approval, so nothing written here can grant one."""
    secrets = find_secrets(profile.model_dump(mode="json"))
    if secrets:
        raise ProfileError(secrets)
    _write_atomic(path, render_profile(profile))


def approve_knowledge(
    profile_path: Path, included_blocks: list[str] | None = None
) -> ProjectProfile:
    """The one door to "approved": reads the knowledge file named by the profile and records, in the
    server's own store next to the profile, its path, the sha256 of the whole file and the blocks
    that were let into the AI at that moment (`included_blocks`; None = not block by block).
    Call it only from an explicit action (the API `POST /api/project/knowledge/approve`); nothing in
    a profile or an input does."""
    profile = load_profile(profile_path)
    if profile is None:
        raise ProfileError([ProfileProblem(field="", message="chưa có hồ sơ dự án")])
    target = knowledge_file(profile, profile_path.parent)
    if target is None:
        raise ProfileError(
            [
                ProfileProblem(
                    field="knowledge.path",
                    message="tệp kiến thức phải là kien-thuc-du-an*.json trong thư mục của hồ sơ",
                )
            ]
        )
    if not target.is_file():
        raise ProfileError(
            [ProfileProblem(field="knowledge.path", message="chưa có tệp kiến thức để duyệt")]
        )
    if included_blocks is not None:
        found = find_secrets(included_blocks)
        if found:
            raise ProfileError(found)
    approvals = _read_approvals(profile_path.parent)
    approvals[_approval_key(profile)] = {
        "sha256": sha256_of(target),
        "included_blocks": None if included_blocks is None else list(included_blocks),
    }
    body = {
        "schema_version": SCHEMA_VERSION,
        "approved": [
            {"path": key, "sha256": rec["sha256"], "included_blocks": rec["included_blocks"]}
            for key, rec in sorted(approvals.items())
        ],
    }
    _write_atomic(
        profile_path.parent / APPROVALS_FILE_NAME,
        json.dumps(body, indent=2, ensure_ascii=False) + "\n",
    )
    return profile


def resolve_profile_path(
    explicit: str | Path | None, *, repo_root: Path, environ: Mapping[str, str] | None = None
) -> Path:
    """The profile file: `explicit`, else VIAN_PROJECT_FILE, else `du-an.json` in the repo root.
    A relative path is anchored at the repo root, never at the current directory."""
    env = os.environ if environ is None else environ
    chosen = str(explicit) if explicit else env.get(PROFILE_ENV, "").strip()
    path = Path(chosen) if chosen else Path(PROFILE_FILE_NAME)
    return path if path.is_absolute() else repo_root / path
