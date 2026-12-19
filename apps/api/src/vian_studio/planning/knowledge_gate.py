"""The project-knowledge gate of the effect planner (decision 65-68, 74, 85; B5).

The rule the user set: a GENERAL install has no word of its own in any effect, so until the person
has scanned the library and APPROVED the project knowledge (B8) only the safe looks may be chosen
(`look_spec.LookSpec.safe_without_knowledge`: m1, m2, m9 and the video in the text), with a
storyboard warning (`KNOWLEDGE_MISSING`). Food has its own knowledge in the pack (menu, dish
labels, house rules), so the gate is open for every look there. What is not approved is never used.

THE SEAM FOR B8: `approved_knowledge(settings)` returns the approved part of the project
knowledge or None. Today it reads a JSON file named by `settings.project_knowledge_file`
(VIAN_PROJECT_KNOWLEDGE_FILE) with only these keys, which B8 may replace by its own reader through
`set_provider`:

    {"da_duyet": true, "san_pham": ["..."], "phong_cach": ["..."], "nguong": {"<name>": <number>}}

- `da_duyet` must be exactly true, or the file counts as "not approved" and nothing of it is read;
- `san_pham`: product or dish names the person verified (the catalogue names stay the first source);
- `phong_cach`: the approved lines of "Phong cach hieu ung va chu" (voice, colours, cries, do and
  don't) that go into the prompt (planning/effect_prompt.py);
- `nguong`: threshold overrides measured on this machine's library (planning/thresholds.py).
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vian_studio.config import Settings, get_settings

log = logging.getLogger(__name__)

KNOWLEDGE_MISSING = "project_knowledge_missing"  # the storyboard warning, stable
MAX_NAME_CHARS = 120
MAX_STYLE_LINES = 40
MAX_STYLE_LINE_CHARS = 300


@dataclass(frozen=True)
class ApprovedKnowledge:
    """The part of the project knowledge a person approved (nothing else gets here)."""

    names: frozenset[str] = frozenset()
    style_lines: tuple[str, ...] = ()
    thresholds: Mapping[str, float] = field(default_factory=dict)


KnowledgeProvider = Callable[[Settings], ApprovedKnowledge | None]


def _clean_lines(raw: Any, limit: int, width: int) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    lines = [" ".join(item.split()) for item in raw if isinstance(item, str) and item.strip()]
    return tuple(line[:width] for line in lines[:limit])


def read_knowledge_file(path: Path) -> ApprovedKnowledge | None:
    """The approved knowledge of one file, or None: missing, unreadable, not JSON, not approved."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("da_duyet") is not True:
        return None
    thresholds = data.get("nguong")
    numbers = (
        {
            str(k): v
            for k, v in thresholds.items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        }
        if isinstance(thresholds, dict)
        else {}
    )
    return ApprovedKnowledge(
        names=frozenset(_clean_lines(data.get("san_pham"), 500, MAX_NAME_CHARS)),
        style_lines=_clean_lines(data.get("phong_cach"), MAX_STYLE_LINES, MAX_STYLE_LINE_CHARS),
        thresholds=numbers,
    )


def _file_provider(settings: Settings) -> ApprovedKnowledge | None:
    path = getattr(settings, "project_knowledge_file", None)
    return read_knowledge_file(Path(path)) if path else None


_provider: KnowledgeProvider = _file_provider


def set_provider(provider: KnowledgeProvider | None) -> None:
    """B8 plugs its reader in here (None: back to the file reader)."""
    global _provider
    _provider = provider or _file_provider


def approved_knowledge(settings: Settings | None = None) -> ApprovedKnowledge | None:
    """The approved project knowledge of this install, or None."""
    return _provider(settings or get_settings())


def gate_is_open(settings: Settings | None = None) -> bool:
    """May the looks that need the project's own words be chosen? Food: always. General: only with
    approved project knowledge."""
    settings = settings or get_settings()
    if settings.industry != "general":
        return True
    return approved_knowledge(settings) is not None
