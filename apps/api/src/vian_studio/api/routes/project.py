"""Hồ sơ dự án (du-an.json): read and save the project profile (the web "Thiết lập dự án" screen).

The body of a PUT is the profile model itself (a closed schema: the OpenAPI file and the generated
TypeScript carry its real fields); a wrong body is the usual 422 `validation_error` (locations and
messages only, never the submitted values: the handler drops pydantic's `input`). The file is the
one named by `VIAN_PROJECT_FILE` (project_profile.py); the questions are the ones
of `project_setup.QUESTIONS`, so the install script and the screen ask the same things. A PUT is
checked like the Q&A is: a closed schema, no secret, and it can never approve the project
knowledge: an `approved` in the body is ignored. The approval is its own action,
`POST /api/project/knowledge/approve`, which the server records apart from the profile (path +
sha256 of the knowledge file, project_profile.approve_knowledge).
The industry in force is read at start: a change shows
`restart_needed`. Without `VIAN_PROJECT_FILE` a PUT is refused (409): nothing is written to a place
nobody chose.
"""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from vian_studio.api.dependencies import AuditDep, PrincipalDep, SettingsDep
from vian_studio.api.errors import ApiError
from vian_studio.config import Settings, project_profile_path
from vian_studio.industry import DEFAULT_INDUSTRY
from vian_studio.project_profile import (
    ProfileError,
    ProfileProblem,
    ProjectProfile,
    approve_knowledge,
    knowledge_status,
    load_profile,
    write_profile,
)
from vian_studio.project_setup import QUESTIONS, path_warnings

router = APIRouter(tags=["project"])

IndustrySource = Literal["env", "profile", "default"]


class QuestionOut(BaseModel):
    key: str
    prompt: str
    kind: Literal["text", "choice", "bool", "list", "colors"]
    choices: list[str]
    required: bool
    hint: str


class ProjectView(BaseModel):
    configured: bool  # VIAN_PROJECT_FILE names a file
    exists: bool  # and the file is there
    file_name: str | None = None
    profile: ProjectProfile = Field(default_factory=ProjectProfile)
    knowledge_status: Literal["chua-co", "cho-duyet", "da-duyet", "da-sua"] = "chua-co"
    industry_in_force: Literal["food", "general"]
    industry_source: IndustrySource
    # The profile says another industry than the running studio uses (it applies after a restart).
    restart_needed: bool = False
    warnings: list[ProfileProblem] = Field(default_factory=list)


def _file(settings: Settings) -> Path | None:
    return project_profile_path(settings)


def _view(settings: Settings) -> ProjectView:
    path = _file(settings)
    profile: ProjectProfile | None = None
    if path is not None:
        try:
            profile = load_profile(path)
        except ProfileError as exc:
            raise _refused(exc, 500, "project_profile_unreadable") from exc
    shown = profile or ProjectProfile()
    base = path.parent if path else Path()
    wanted = shown.industry or DEFAULT_INDUSTRY
    source: IndustrySource = settings.industry_source
    return ProjectView(
        configured=path is not None,
        exists=profile is not None,
        file_name=path.name if path else None,
        profile=shown,
        knowledge_status=knowledge_status(shown, base) if path else "chua-co",
        industry_in_force=settings.industry,
        industry_source=source,
        restart_needed=source != "env" and wanted != settings.industry,
        warnings=path_warnings(shown, base) if path else [],
    )


def _refused(
    exc: ProfileError, status: int = 422, code: str = "project_profile_invalid"
) -> ApiError:
    return ApiError(
        status,
        code,
        "Hồ sơ dự án chưa hợp lệ: "
        + "; ".join(f"{p.field}: {p.message}" if p.field else p.message for p in exc.problems),
        details=[p.model_dump() for p in exc.problems],
    )


def _unwritable() -> ApiError:
    return ApiError(500, "project_file_unwritable", "Không ghi được hồ sơ dự án; thử lại sau.")


@router.get("/project/questions", response_model=list[QuestionOut])
def get_project_questions() -> list[QuestionOut]:
    return [
        QuestionOut(
            key=q.key,
            prompt=q.prompt,
            kind=q.kind,
            choices=list(q.choices),
            required=q.required,
            hint=q.hint,
        )
        for q in QUESTIONS
    ]


@router.get("/project", response_model=ProjectView)
def get_project(settings: SettingsDep) -> ProjectView:
    return _view(settings)


@router.put("/project", response_model=ProjectView)
def save_project(
    body: ProjectProfile, settings: SettingsDep, audit: AuditDep, who: PrincipalDep
) -> ProjectView:
    path = _file(settings)
    if path is None:
        raise ApiError(
            409,
            "project_file_not_set",
            "Chưa đặt VIAN_PROJECT_FILE trong tệp .env nên chưa biết ghi hồ sơ vào đâu.",
        )
    try:
        write_profile(path, body)
    except ProfileError as exc:
        raise _refused(exc) from exc
    except OSError as exc:
        raise _unwritable() from exc
    audit.record(who, "project.update", "settings", "project", {"name": body.name})
    return _view(settings)


@router.post("/project/knowledge/approve", response_model=ProjectView)
def approve_project_knowledge(
    settings: SettingsDep, audit: AuditDep, who: PrincipalDep
) -> ProjectView:
    """Approve the knowledge file as it is now. The server records its path and sha256 apart from
    the profile; a changed or missing file is no longer approved."""
    path = _file(settings)
    if path is None:
        raise ApiError(
            409,
            "project_file_not_set",
            "Chưa đặt VIAN_PROJECT_FILE trong tệp .env nên chưa biết hồ sơ nằm ở đâu.",
        )
    try:
        approve_knowledge(path)
    except ProfileError as exc:
        raise _refused(exc) from exc
    except OSError as exc:
        raise _unwritable() from exc
    audit.record(who, "project.knowledge_approve", "settings", "project", {})
    return _view(settings)
