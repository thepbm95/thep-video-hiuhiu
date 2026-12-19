"""The detector word list of the project (general industry): view it, edit it, ask the AI again.

`GET /api/detector-terms` says what the region detector is asked for. Food: the six fixed words of
the restaurant pack (read only). General: the project's own list (intelligence/detector_terms.py),
the default one with a warning while no catalog has produced a list. `PUT` puts a person's list
through the same check the AI's answer goes through (abstract words dropped, `face` and `person`
always there, at most MAX_DETECTOR_TERMS) and stores it; the response says what was dropped.
`POST /api/detector-terms/compose` asks the AI chosen in the settings again for the catalog now
approved. A changed list changes the regions version, so `stale_scenes` counts the scenes the next
rescan will detect again (`quet-lai-kho --only regions`). The screen itself is lane B0b.
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session, sessionmaker

from vian_studio.api.dependencies import (
    AuditDep,
    FactoryDep,
    OptionalAiProviderDep,
    PrincipalDep,
    SettingsDep,
)
from vian_studio.api.errors import ApiError
from vian_studio.config import Settings
from vian_studio.industry import GENERAL_DEFAULT_MIN_SCORE
from vian_studio.intelligence import detector_terms as dt
from vian_studio.intelligence.regions import (
    LABELS,
    PEOPLE_LABELS,
    region_profile,
    select_targets,
    term_floors,
)

router = APIRouter(tags=["detector-terms"])

Role = Literal["main", "round", "person"]


class TermBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    term: str
    role: Role = "main"


class TermsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terms: list[TermBody]


class TermOut(TermBody):
    """A word of the list as the detector uses it. `min_score` is the score a box needs to be
    kept: the real floor of this word (an object 0,25 or the global floor when higher, a face 0,12,
    a person 0,25, or the floor the user approved), `min_score_source` says whether it is a
    "default" (mặc định an toàn, not measured on this project's clips) or "approved". Null for
    food (its own floors are in the restaurant pack)."""

    min_score: float | None = None
    min_score_source: Literal["default", "approved"] | None = None


class WarningOut(BaseModel):
    code: str
    message: str


class FilterOut(BaseModel):
    """What the check dropped or added to a list that was sent (PUT)."""

    abstract: list[str] = []
    invalid: list[str] = []
    duplicate: list[str] = []
    cut: list[str] = []
    added: list[str] = []


class DetectorTermsOut(BaseModel):
    industry: str
    editable: bool
    terms: list[TermOut]
    # "ai", "default", "manual" for general; "fixed" for food
    source: str
    max_terms: int
    # The default floor of an OBJECT term ("mặc định an toàn", "Thiếu ở nguồn"); None for food. The
    # floor each word really has (face 0,12, person 0,25, an approved override, the global floor)
    # is `terms[].min_score`.
    min_score: float | None = None
    min_score_note: str | None = None
    regions_version: str
    # Scenes whose regions are of another version: the next rescan of regions redoes them
    stale_scenes: int
    catalog_hash: str | None = None
    # A manual list was made for another catalog than the one now approved: the screen says
    # "Danh mục đã đổi — bấm Soạn lại" (POST /detector-terms/compose clears it). Never true for an
    # AI list (it is composed again by itself) or for food.
    catalog_changed: bool = False
    composed_at: str | None = None
    warnings: list[WarningOut] = []
    filtered: FilterOut | None = None


def _view(
    settings: Settings,
    factory: sessionmaker[Session],
    *,
    filtered: dt.FilterReport | None = None,
    extra: list[WarningOut] | None = None,
) -> DetectorTermsOut:
    extra = extra or []
    profile = region_profile(settings, factory, settings.regions_version)
    stale = len(select_targets(factory, profile.version))
    out = FilterOut(**{k: list(v) for k, v in vars(filtered).items()}) if filtered else None
    if settings.industry != "general":
        fixed = [TermOut(term=s.key, role="round") for s in LABELS] + [
            TermOut(term=s.key, role="person") for s in PEOPLE_LABELS
        ]
        return DetectorTermsOut(
            industry="food",
            editable=False,
            terms=fixed,
            source="fixed",
            max_terms=len(fixed),
            regions_version=profile.version,
            stale_scenes=stale,
        )
    current = dt.effective_term_set(factory)
    floors = term_floors(settings, factory, current)
    return DetectorTermsOut(
        industry="general",
        editable=True,
        terms=[
            TermOut(
                term=t.term,
                role=t.role,  # type: ignore[arg-type]
                min_score=floors[t.term].score,
                min_score_source=floors[t.term].source,  # type: ignore[arg-type]
            )
            for t in current.terms
        ],
        source=current.source,
        max_terms=dt.MAX_DETECTOR_TERMS,
        min_score=GENERAL_DEFAULT_MIN_SCORE,
        min_score_note=dt.MIN_SCORE_NOTE,
        regions_version=profile.version,
        stale_scenes=stale,
        catalog_hash=current.catalog_hash,
        catalog_changed=dt.catalog_changed(factory, current),
        composed_at=current.composed_at,
        warnings=[WarningOut(**w) for w in dt.warnings_of(current)] + extra,
        filtered=out,
    )


def _general_only(settings: Settings) -> None:
    if settings.industry != "general":
        raise ApiError(
            409,
            "detector_terms_fixed",
            "Bộ từ của máy dò ở ngành này là cố định, không sửa được.",
        )


@router.get("/detector-terms", response_model=DetectorTermsOut)
def get_detector_terms(settings: SettingsDep, factory: FactoryDep) -> DetectorTermsOut:
    return _view(settings, factory)


@router.put("/detector-terms", response_model=DetectorTermsOut)
def put_detector_terms(
    body: TermsIn,
    settings: SettingsDep,
    factory: FactoryDep,
    audit: AuditDep,
    who: PrincipalDep,
) -> DetectorTermsOut:
    _general_only(settings)
    edited, report = dt.manual_term_set([t.model_dump() for t in body.terms])
    if edited is None:
        raise ApiError(
            422,
            "detector_terms_empty",
            "Bộ từ cần ít nhất một vật thể cụ thể (tránh từ chung như product, item, device).",
            details=[{"abstract": list(report.abstract), "invalid": list(report.invalid)}],
        )
    # the list takes the hash of the catalog approved at the moment of the write; it also raises
    # the record's revision, so an AI answer still on its way is dropped (detector_terms.py)
    dt.save_term_set(factory, edited, stamp_catalog=True)
    audit.record(
        who,
        "detector_terms.update",
        "settings",
        None,
        {"terms": [t.to_json() for t in edited.terms]},
    )
    return _view(settings, factory, filtered=report)


@router.post("/detector-terms/compose", response_model=DetectorTermsOut)
def compose_detector_terms(
    settings: SettingsDep,
    factory: FactoryDep,
    provider: OptionalAiProviderDep,
    audit: AuditDep,
    who: PrincipalDep,
) -> DetectorTermsOut:
    """Ask the AI again for the catalog now approved (one call). An error of the AI, or no AI tool
    on this machine, is not an error here: the list falls back to the default (or a person's list
    stays) and the response carries the warning. The industry is checked first (409 for food).

    A composition that does not produce a new list has a warning of its own (`compose_*`): the
    AI failed and the person's list stays, there was no catalog to compose from, or the list or
    the catalog changed while the AI was thinking and its answer was dropped."""
    _general_only(settings)
    result = dt.refresh_terms_ex(factory, provider, force=True)
    audit.record(
        who,
        "detector_terms.compose",
        "settings",
        None,
        {"source": result.term_set.source, "outcome": result.outcome},
    )
    return _view(
        settings,
        factory,
        extra=[WarningOut(**w) for w in dt.compose_warnings(result.outcome)],
    )
