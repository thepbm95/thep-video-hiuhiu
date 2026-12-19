"""Dò vùng (đĩa, nồi, chảo, bát, đĩa) cho các cảnh đã có sẵn, chạy tay.

`python -m vian_studio.intelligence.regions_backfill [--only-missing | --no-only-missing]
[--people-track] [--limit N] [--dry-run] [--db-url URL] [--data-root DIR]`

The import pass runs the regions stage only for new sources, and only with
`VIAN_IMPORT_REGIONS=true`. This command runs the same stage (`RegionsStage`, the same detector and
the same scene selection, `select_targets`) for the scenes already in the library. The flag is not
needed here.
- default `--only-missing`: scenes with no regions, or regions of another `regions_version`;
  `--no-only-missing` also redoes the scenes of the current version;
- one scene at a time, one commit per scene: a stopped run (Ctrl+C, a crash) keeps what it
  finished, and the next run selects only what is left;
- `--dry-run` counts the scenes and writes nothing (the detector is not loaded).

- `--people-track` (B1b rounds 7-8): instead of the dishes, run the TRACK pass over the scenes that
  have regions of the current version and no `track_cuts_ms` yet: faces, people and things (cake,
  food, dish, plate, bowl, pot) on every keyframe and on the frame halfway between each two (taken
  from the clip), and the cuts of the clip inside the scene; stored in `regions`
  (`RegionsStage.run_people_track`). m8 keeps its words off them on every moment of the word's
  window and is NOT feasible on a scene that this pass has not looked at
  (`regions.people_tracked`), so this is the pass that makes m8 possible for scenes detected
  before. About five detector calls per scene of 3 keyframes. It runs only while the server is
  down (it refuses with `server_running`, exit 3, when `/api/health` answers) and can run over
  many nights: every finished scene is marked, `--max-minutes N` (or Ctrl+C, or a crash) stops it,
  and the next run takes only the scenes that are left. A scene imported later is queued
  automatically to a low-priority background pass AFTER the import when the main pass found a
  person or a dish in it (`regions.start_background_track`); the others wait for this command.

It runs in this process, not through the job queue: the job kinds are a CHECK constraint in the
schema, and a new kind would need a table-rebuilding migration.

Exit codes: 0 done (or nothing to do, or stopped at `--max-minutes`), 1 stopped by an error or
Ctrl+C (run it again), 2 cannot start (missing `ml` extra, the detector's version differs from
`regions_version`, bad arguments), 3 `--people-track` refused because the server is running.
"""

import argparse
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from vian_studio.config import Settings, get_settings
from vian_studio.db import create_db_engine, session_factory
from vian_studio.domain.errors import IntelligenceDependencyError
from vian_studio.intelligence.regions import (
    RegionsFactory,
    build_regions_stage,
    regions_version,
    select_targets,
    select_track_targets,
)


def _format_seconds(seconds: float) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes} phút {rest} giây" if minutes else f"{rest} giây"


def run_backfill(
    settings: Settings,
    *,
    factory: sessionmaker[Session],
    source_id: uuid.UUID | None = None,
    only_missing: bool = True,
    limit: int | None = None,
    dry_run: bool = False,
    stage_factory: RegionsFactory = build_regions_stage,
    report: Callable[[str], None] = print,
) -> int:
    """Select the scenes, then detect them one by one. Returns the exit code (see the module
    docstring)."""
    # food: settings.regions_version; general: that plus the hash of the project's detector list
    version = regions_version(settings, factory)
    targets = select_targets(
        factory, version, source_id=source_id, only_missing=only_missing, limit=limit
    )
    scope = (
        "cảnh chưa có vùng hoặc có vùng phiên bản cũ"
        if only_missing
        else "mọi cảnh đủ điều kiện (kể cả đã đúng phiên bản)"
    )
    report(f"Phiên bản vùng: {version}. Chọn: {scope}.")
    if dry_run:
        report(f"Chạy thử: {len(targets)} cảnh sẽ được dò. Không ghi gì.")
        return 0
    if not targets:
        report("Không có cảnh nào cần dò.")
        return 0
    try:
        stage = stage_factory(settings, factory)
    except IntelligenceDependencyError as exc:
        report(f"Không chạy được: {exc}")
        return 2
    if stage.detector.version != settings.regions_version:
        report(
            f"Bộ dò có phiên bản {stage.detector.version}, khác regions_version "
            f"{settings.regions_version}: "
            "dừng, không ghi gì."
        )
        return 2

    report(f"Bắt đầu dò {len(targets)} cảnh.")
    started = time.monotonic()

    def progress(done: int, total: int) -> None:
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        left = elapsed / done * (total - done)
        report(
            f"[{done}/{total}] {rate:.2f} cảnh/giây, đã chạy {elapsed:.0f} s, "
            f"còn khoảng {_format_seconds(left)}"
        )

    try:
        result = stage.run_targets(targets, on_scene=progress)
    except Exception as exc:
        report(
            f"Dừng giữa chừng: {type(exc).__name__}: {exc}. "
            "Cảnh đã xong được giữ; chạy lại lệnh để dò tiếp."
        )
        return 1
    report(
        f"Xong: dò {result.detected} cảnh, bỏ qua {result.skipped} "
        f"(thiếu ảnh khung), không đo được chuyển động {result.motion_failed}."
    )
    return 0


def server_is_running(settings: Settings) -> bool:
    """True when something answers `/api/health` on the studio's own host and port: the backfill
    must not run beside the server (AGENTS.md rule 1: the live copy is updated and loaded only
    while it is down; the pass also takes the machine for hours)."""
    import urllib.error
    import urllib.request

    host = "127.0.0.1" if settings.host in ("0.0.0.0", "::", "") else settings.host
    url = f"http://{host}:{settings.port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as answer:  # noqa: S310 (a fixed http URL)
            return bool(answer.status < 500)
    except urllib.error.HTTPError:
        return True  # it answered, so something is there
    except (urllib.error.URLError, OSError, ValueError):
        return False


def run_people_track(
    settings: Settings,
    *,
    factory: sessionmaker[Session],
    source_id: uuid.UUID | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    stage_factory: RegionsFactory = build_regions_stage,
    report: Callable[[str], None] = print,
    server_running: Callable[[Settings], bool] = server_is_running,
    max_minutes: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    pause_s: float = 0.0,
) -> int:
    """`--people-track`: the track pass over the scenes that have regions and that it has not
    finished. Returns the exit code (see the module docstring; 3: the server is running).

    It can run over many nights: each scene is marked finished when its regions are written
    (`track_cuts_ms` + `track_version`), a stop at any moment (`--max-minutes`, Ctrl+C, a crash)
    keeps what was finished, and the next run takes only the scenes that are left. It refuses to
    run while the server is up; `--dry-run` only counts and is allowed."""
    version = settings.regions_version
    targets = select_track_targets(factory, version, source_id=source_id, limit=limit)
    report(f"Phiên bản vùng: {version}. Chọn: cảnh có vùng, chưa dò xong người và vật chính.")
    if dry_run:
        report(f"Chạy thử: {len(targets)} cảnh sẽ được dò người. Không ghi gì.")
        return 0
    if not targets:
        report("Không có cảnh nào cần dò người.")
        return 0
    if server_running(settings):
        report(
            "server_running: server đang chạy (/api/health trả lời), không dò: tắt server rồi "
            "chạy lại; cảnh đã dò xong được giữ."
        )
        return 3
    try:
        stage = stage_factory(settings, factory)
    except IntelligenceDependencyError as exc:
        report(f"Không chạy được: {exc}")
        return 2
    if stage.detector.version != version:
        report(
            f"Bộ dò có phiên bản {stage.detector.version}, khác regions_version {version}: "
            "dừng, không ghi gì."
        )
        return 2
    report(f"Bắt đầu dò người trên {len(targets)} cảnh.")
    started = clock()

    def progress(done: int, count: int) -> None:
        elapsed = clock() - started
        left = elapsed / done * (count - done) if done else 0.0
        report(f"[{done}/{count}] đã chạy {elapsed:.0f} s, còn khoảng {_format_seconds(left)}")

    def out_of_time() -> bool:
        return max_minutes is not None and clock() - started >= max_minutes * 60

    try:
        result = stage.run_people_track(
            targets, on_scene=progress, pause_s=pause_s, should_stop=out_of_time
        )
    except KeyboardInterrupt:
        report("Dừng giữa chừng (Ctrl+C). Cảnh đã xong được giữ; chạy lại lệnh để dò tiếp.")
        return 1
    except Exception as exc:
        report(
            f"Dừng giữa chừng: {type(exc).__name__}: {exc}. "
            "Cảnh đã xong được giữ; chạy lại lệnh để dò tiếp."
        )
        return 1
    if result.left:
        report(
            f"Hết giờ ({max_minutes:g} phút): dò xong {result.tracked}, còn {result.left} cảnh; "
            "chạy lại lệnh để dò tiếp (không dò lại cảnh đã xong)."
        )
        return 0
    report(f"Xong: dò người {result.tracked} cảnh, bỏ qua {result.skipped} (thiếu ảnh hoặc clip).")
    return 0


def _utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vian_studio.intelligence.regions_backfill",
        description="Dò vùng đĩa/nồi/chảo/bát/đĩa cho các cảnh đã có sẵn",
    )
    parser.add_argument(
        "--only-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "mặc định: chỉ cảnh chưa có vùng hoặc vùng phiên bản cũ; "
            "--no-only-missing dò lại cả cảnh đúng phiên bản"
        ),
    )
    parser.add_argument(
        "--people-track",
        action="store_true",
        help="dò người (mặt, người) trên các keyframe khác của cảnh đã có vùng, cho kiểu chữ m8",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        help="với --people-track: dừng sau chừng này phút (chạy lại để tiếp)",
    )
    parser.add_argument(
        "--limit", type=int, help="chỉ dò N cảnh đầu (theo nguồn, rồi theo thời gian)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="chỉ đếm số cảnh, không dò, không ghi"
    )
    parser.add_argument("--db-url", help="ghi đè VIAN_DATABASE_URL")
    parser.add_argument("--data-root", type=Path, help="ghi đè VIAN_DATA_ROOT")
    _utf8_streams()  # before parsing: --help prints here
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit phải lớn hơn 0")

    settings: Settings = get_settings()
    overrides: dict[str, object] = {}
    if args.db_url:
        overrides["database_url"] = args.db_url
    if args.data_root:
        overrides["data_root"] = args.data_root
    if overrides:
        settings = settings.model_copy(update=overrides)

    engine = create_db_engine(settings)
    try:
        factory = session_factory(settings, engine=engine)
        if args.people_track:
            return run_people_track(
                settings,
                factory=factory,
                limit=args.limit,
                dry_run=args.dry_run,
                report=lambda line: print(line, flush=True),
                max_minutes=args.max_minutes,
            )
        return run_backfill(
            settings,
            factory=factory,
            only_missing=args.only_missing,
            limit=args.limit,
            dry_run=args.dry_run,
            report=lambda line: print(line, flush=True),
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
