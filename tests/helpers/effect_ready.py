"""Helpers for tests that go through the production road of the effect step (B5 round 6).

A look is offered and accepted only when it is READY: a renderer is registered, the handbook
says so, it is LIVE (`effect_ready.LIVE_LOOKS`) and the effect book has its use / avoid rules.
Tests that are about something else than readiness use `make_ready` to say "all of that holds" for
the looks they name.
"""

from collections.abc import Collection
from pathlib import Path

import pytest

from vian_studio.planning import effect_feasible, effect_ready
from vian_studio.planning.look_spec import REGISTERED_LOOKS

RULES_HEADER = "| Mã | Tên | Làm gì | Nên dùng khi | Tránh khi | Tối đa/video | File code |"


def rules_text(look_ids: Collection[str], *, avoid: str = "x", use: str = "x") -> str:
    """An effect book (the shape of the effects book) with a use / avoid row for each look."""
    rows = [RULES_HEADER, "|---|---|---|---|---|---|---|"]
    rows += [f"| {look} | n | n | {use} | {avoid} | 1 | f |" for look in sorted(look_ids)]
    return "\n".join(["## 2.x", "", *rows, ""])


def write_rules(tmp_path: Path, look_ids: Collection[str] | None = None) -> Path:
    path = tmp_path / "so-hieu-ung.md"
    path.write_text(
        rules_text(REGISTERED_LOOKS if look_ids is None else look_ids), encoding="utf-8"
    )
    return path


def make_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, look_ids: Collection[str] | None = None
) -> Path:
    """Make the given looks (default: every registered look) live and give them rules; returns
    the path of the effect book to put in `Settings.effect_rules`."""
    ids = frozenset(REGISTERED_LOOKS if look_ids is None else look_ids)
    monkeypatch.setattr(effect_ready, "LIVE_LOOKS", ids)
    # every scene can carry every look (the renderer lanes' checks are tested on their own,
    # tests/unit/planning/test_effect_feasible*.py)
    monkeypatch.setattr(
        effect_feasible,
        "CHECKER",
        lambda scene, specs, settings, labels, texts=None: {s.look_id: None for s in specs},
    )
    return write_rules(tmp_path, ids)


def tracked_regions(
    keyframes: tuple[str, ...], duration_ms: int, *, version: int | None = None, **extra: object
) -> dict[str, object]:
    """Stored `Scene.regions` of a scene the track pass has looked at on every moment (what
    `intelligence.regions.people_tracked` asks for): one `people_track` entry per point of
    `track_points`, `track_cuts_ms` and `track_version` (the current one unless `version` says
    otherwise; `None` leaves the mark out, like a scene tracked in the old format)."""
    from vian_studio.intelligence.regions import TRACK_VERSION, track_points

    data: dict[str, object] = {
        "version": "test",
        "keyframe": keyframes[len(keyframes) // 2] if keyframes else "k.webp",
        "boxes": [],
        "people_track": [
            {"keyframe": key, "at_ms": at, "faces": [], "people": [], "things": []}
            for key, at in track_points(keyframes, duration_ms)
        ],
        "track_cuts_ms": [],
        **extra,
    }
    if version is not None:
        data["track_version"] = TRACK_VERSION if version == -1 else version
    return data
