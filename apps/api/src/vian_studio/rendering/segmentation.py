"""Cut-out of what a frame shows (BiRefNet General Lite through rembg), for the text looks that need
it: style 4 (a sticker cut from one frozen frame) and style 5 (the word behind the dish).

Everything heavy is imported lazily, and only while a render draws one of these looks: a studio
without the optional extra `seg` (`uv sync --inexact --extra seg`) never imports rembg or
onnxruntime
and never picks these looks (`extra_missing`, code seg_extra_missing). The model file (ONNX, about
224 MB) is NOT part of the package: rembg downloads it the first time a render needs it into
data_root/models/rembg (docs/models-birefnet.md).

What is here, with no look in it:
- the segmenter (a callable image -> alpha, so tests put a fake in its place), the mask cache on
  disk keyed by (scene, source moment, picture size, model version), the clean-up of a raw mask;
- the masks of a window of frames: only every STEP-th frame goes through the model, the frames
  between are the nearest two masks carried along the optical flow (DIS) of the picture;
- the clock: seconds per mask and per second of video, kept in data_root/cache/seg/timing.json, and
  the answer to "is this look too slow to be planned" (MAX_SECONDS_PER_SECOND, code seg_too_slow).
"""

import functools
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vian_studio.config import Settings
from vian_studio.media.ffmpeg import run_tool
from vian_studio.rendering import seg_worker, thresholds

MODEL_NAME = "birefnet-general-lite"
CLEAN_VERSION = 1  # bump when clean_mask changes: it is part of the cache key
CACHE_VERSION = 2  # bump when the layout or the meaning of the cache key changes

# The checksum rembg pins for the weights file (docs/models-birefnet.md): other weights give
# other masks.
MODEL_WEIGHTS_ID = "md5:4fab47adc4ff364be1713e97b7e66334"
# The SHA-256 of the same file (docs/models-birefnet.md): the child checks it before loading the
# weights; other weights, however they got there, are seg_failed.
MODEL_SHA256 = "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333"
MODEL_VERSION = f"{MODEL_NAME}-c{CLEAN_VERSION}-{MODEL_WEIGHTS_ID.split(':')[1][:8]}"
EXTRA_NAME = "seg"
REQUIRED_MODULES = ("rembg", "onnxruntime")

# The ceiling of the planner (seconds of work for each second of the clip that wears the look), and
# the default cost of a mask, live in thresholds.py (work_*): over the ceiling the planner does not
# pick the look (seg_too_slow).
# What one mask costs and what the FFmpeg part costs per second of video, until a render has
# measured them on this machine (the design notes: about 4 s a frame with one worker on the studio's
# PC;
# the demo's FFmpeg part was 1-5 s per second).
TIMING_KEEP = 6  # the last measures kept for the mean

MASK_SIZE = (720, 1280)  # the picture the model sees and the masks are kept at (9:16)
FLOW_SIZE = (360, 640)  # the picture the optical flow is computed on
MASK_FPS = 8  # frames a second that go through the model; the rest is carried along the flow
SPIKE_RATIO = 1.25  # a key mask this much bigger than its neighbours' median is cut down to it


# What the user is told (docs, settings screen, session): the weights are MIT, but the training data
# has non-commercial parts.
SEG_LICENSE_NOTICE = (
    "Tách nền dùng BiRefNet (MIT, tác giả cho dùng thương mại); dữ liệu huấn luyện có phần phi thương mại — người dùng tự cân nhắc."
)


# ---------------------------------------------------------------------- is the extra there
def unavailable(settings: Settings) -> str | None:
    """None when the cut-out looks may be planned and drawn, else the reason (code first): off
    (VIAN_SEG_ENABLED, the default), the extra is not installed, or too little RAM is free for the
    model (seg_low_memory)."""
    if not settings.seg_enabled:
        return (
            "seg_disabled: kiểu chữ tách nền đang tắt (VIAN_SEG_ENABLED=false); "
            f"{SEG_LICENSE_NOTICE}"
        )
    return extra_missing() or low_memory(settings)


def available_ram_gb() -> float:
    """RAM free right now, in GiB (psutil). Tests put a number in its place."""
    import psutil

    return float(psutil.virtual_memory().available) / 2**30


def low_memory(settings: Settings) -> str | None:
    """None, or "seg_low_memory: ..." when less than settings.seg_min_available_gb is free: the
    model's child process peaks at about 6 GB (docs/models-birefnet.md). 0 turns it off."""
    need = settings.seg_min_available_gb
    if need <= 0:
        return None
    free = available_ram_gb()
    if free >= need:
        return None
    return (
        f"seg_low_memory: RAM trống {free:.1f} GB, kiểu chữ tách nền cần ít nhất {need:g} GB "
        "(đóng bớt chương trình khác, hoặc đổi VIAN_SEG_MIN_AVAILABLE_GB)"
    )


def extra_missing() -> str | None:
    """None when rembg and onnxruntime can be imported, else the warning (code first)."""
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if not missing:
        return None
    return (
        f"seg_extra_missing: thiếu {', '.join(missing)}; cài extra {EXTRA_NAME} "
        f"(uv sync --inexact --extra {EXTRA_NAME}) để dùng kiểu chữ tách nền"
    )


def cache_root(settings: Settings) -> Path:
    return settings.data_root / "cache" / "seg"


def models_dir(settings: Settings) -> Path:
    """The folder rembg gets as REMBG_HOME (the model is models/<name>/<name>.onnx under it)."""
    if settings.seg_model_dir is not None:
        return settings.seg_model_dir
    return settings.data_root / "models" / "rembg"


# ---------------------------------------------------------------------- the clock
def _timing_file(settings: Settings) -> Path:
    return cache_root(settings) / "timing.json"


def load_timing(settings: Settings) -> dict[str, Any]:
    try:
        data = json.loads(_timing_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _mean(values: object, default: float) -> float:
    numbers = (
        [
            float(v)
            for v in values
            if isinstance(v, int | float) and not isinstance(v, bool) and v >= 0
        ]
        if isinstance(values, list)
        else []
    )
    return sum(numbers) / len(numbers) if numbers else default


def _limits(
    settings: Settings, limits: thresholds.SegThresholds | None
) -> thresholds.SegThresholds:
    return limits if limits is not None else thresholds.for_settings(settings)


def measured_seconds_per_mask(
    settings: Settings, limits: thresholds.SegThresholds | None = None
) -> float:
    return _mean(
        load_timing(settings).get("seconds_per_mask"),
        _limits(settings, limits).work_default_seconds_per_mask,
    )


def measured_compose_s_per_s(
    settings: Settings, style: str, limits: thresholds.SegThresholds | None = None
) -> float:
    entry = load_timing(settings).get("compose", {})
    values = entry.get(style) if isinstance(entry, dict) else None
    return _mean(values, _limits(settings, limits).work_default_compose_s_per_s)


def record_timing(
    settings: Settings,
    style: str,
    *,
    masks_computed: int,
    mask_s: float,
    compose_s_per_s: float | None,
) -> None:
    """Keep what a render measured: the seconds one mask took (only when the model ran) and the
    seconds of FFmpeg per second of video of this style. A disk that cannot be written is not an
    error: the next plan then reads the defaults."""
    data = load_timing(settings)
    if masks_computed > 0:
        per_mask = data.get("seconds_per_mask")
        history = (
            [v for v in per_mask if isinstance(v, int | float)]
            if isinstance(per_mask, list)
            else []
        )
        history.append(round(mask_s / masks_computed, 3))
        data["seconds_per_mask"] = history[-TIMING_KEEP:]
    if compose_s_per_s is not None:
        compose = data.get("compose")
        compose = dict(compose) if isinstance(compose, dict) else {}
        history = [v for v in compose.get(style, []) if isinstance(v, int | float)]
        history.append(round(compose_s_per_s, 3))
        compose[style] = history[-TIMING_KEEP:]
        data["compose"] = compose
    try:
        cache_root(settings).mkdir(parents=True, exist_ok=True)
        _timing_file(settings).write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        return


def estimate_seconds_per_second(
    settings: Settings,
    style: str,
    *,
    masks: int,
    clip_s: float,
    limits: thresholds.SegThresholds | None = None,
) -> float:
    """Seconds of work per second of the clip for a look that needs `masks` masks, from what this
    machine measured (else the defaults). A mask already on the disk costs nothing, but the
    planner does not count on it."""
    if clip_s <= 0:
        return math.inf
    return masks * measured_seconds_per_mask(settings, limits) / clip_s + measured_compose_s_per_s(
        settings, style, limits
    )


def too_slow(
    settings: Settings,
    style: str,
    *,
    masks: int,
    clip_s: float,
    limits: thresholds.SegThresholds | None = None,
) -> str | None:
    """None, or "seg_too_slow: ..." when the look would take more than the ceiling
    (work_max_seconds_per_second)."""
    cap = _limits(settings, limits).work_max_seconds_per_second
    estimate = estimate_seconds_per_second(
        settings, style, masks=masks, clip_s=clip_s, limits=limits
    )
    if estimate <= cap:
        return None
    return f"seg_too_slow: ước {estimate:.0f} giây máy cho mỗi giây video, trần {cap:.0f}"


def mask_step(fps: int) -> int:
    """Every how many frames a mask goes through the model."""
    return max(1, round(fps / MASK_FPS))


def planned_masks(fps: int, frames: int, first: int, last: int, reach: int) -> int:
    """How many masks a word window [first, last] (clip frames) costs, with the word free to move
    `reach` frames either way inside a clip of `frames` frames: the SAME start, end and key
    frames the runtime uses (window_masks), so the planner's estimate and the render agree."""
    start, end = max(0, first - reach), min(frames - 1, last + reach)
    return len(key_indices(end - start + 1, mask_step(fps)))


# ---------------------------------------------------------------------- the segmenter
Segmenter = Callable[[Image.Image], np.ndarray]  # RGB picture -> float32 alpha 0..1, same size

_SESSIONS: dict[str, Any] = {}
_SESSION_LOCK = threading.Lock()


def _rembg_session(directory: Path) -> Any:
    key = str(directory)
    with _SESSION_LOCK:
        if key not in _SESSIONS:
            directory.mkdir(parents=True, exist_ok=True)
            os.environ["REMBG_HOME"] = str(directory)
            os.environ.pop("U2NET_HOME", None)
            from vian_studio.rendering.seg_worker import new_low_memory_session

            _SESSIONS[key] = new_low_memory_session(directory, MODEL_NAME)
        return _SESSIONS[key]


def rembg_segmenter(settings: Settings) -> Segmenter:
    """The real segmenter, IN THIS PROCESS (tests with the model, tools). A render does not use it:
    the runtime asks `isolated_alphas`, whose child process gives the RAM back. Nothing is
    imported or loaded until its first call."""
    directory = models_dir(settings)

    def segment(image: Image.Image) -> np.ndarray:
        session = _rembg_session(directory)
        from rembg import remove

        mask = remove(image.convert("RGB"), session=session, only_mask=True)
        return np.asarray(mask, dtype=np.float32) / 255.0

    return segment


class SegWorkerError(RuntimeError):
    """The child process could not cut the pictures out (timeout, died, no masks). The message
    starts with its code; plan_clip_segs turns it into a seg_failed warning: the clip is drawn as
    before and the job goes on."""


def worker_env(settings: Settings) -> dict[str, str]:
    """The child's environment: this process's, with rembg's home set from the settings (the ONE
    place) and U2NET_HOME removed (rembg lets it override REMBG_HOME and change the layout)."""
    env = dict(os.environ)
    env["REMBG_HOME"] = str(models_dir(settings))
    env.pop("U2NET_HOME", None)
    return env


def _worker_argv(settings: Settings, in_dir: Path, out_dir: Path) -> list[str]:
    """The child's command line (tests put their own in its place)."""
    return [
        sys.executable, "-m", "vian_studio.rendering.seg_worker",
        str(models_dir(settings)), MODEL_NAME, str(in_dir), str(out_dir), MODEL_SHA256,
    ]  # fmt: skip


def isolated_alphas(
    settings: Settings, images: Sequence[Image.Image], *, work: Path | None = None
) -> list[np.ndarray]:
    """The raw alphas (float32 0..1, the size of each picture) of a batch, cut out by ONE child
    process that loads the model, runs the batch and exits (its RAM, about 6 GB at the peak, goes
    back to the system). Over settings.seg_worker_timeout_s the child is killed. SegWorkerError when
    it times out, dies, or leaves a mask out."""
    if not images:
        return []
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="seg-child-", dir=work) as raw:
        base = Path(raw)
        in_dir, out_dir = base / "in", base / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        for number, image in enumerate(images):
            image.convert("RGB").save(in_dir / f"{number:05d}.png", format="PNG", compress_level=1)
        timeout = settings.seg_worker_timeout_s
        try:
            done = subprocess.run(  # noqa: S603
                _worker_argv(settings, in_dir, out_dir),
                capture_output=True,
                timeout=timeout,
                cwd=base,
                env=worker_env(settings),
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:  # run() has killed the child
            raise SegWorkerError(
                f"seg_worker_timeout: bộ tách nền chạy quá {timeout:g} giây, đã dừng"
            ) from None
        except OSError as exc:
            raise SegWorkerError(
                f"seg_worker_start: không chạy được tiến trình con: {exc}"
            ) from exc
        if done.returncode != 0:
            tail = done.stderr.decode("utf-8", "replace").strip()[-300:]
            if done.returncode == seg_worker.EXIT_CHECKSUM:
                raise SegWorkerError(tail or "seg_model_sha256: tệp mô hình không đúng bản đã ghim")
            raise SegWorkerError(f"seg_worker_died: mã thoát {done.returncode}: {tail}")
        alphas: list[np.ndarray] = []
        for number, image in enumerate(images):
            path = out_dir / f"{number:05d}.png"
            try:
                with Image.open(path) as opened:
                    mask = np.asarray(opened.convert("L"), dtype=np.float32) / 255.0
            except (OSError, ValueError) as exc:
                raise SegWorkerError(
                    f"seg_worker_incomplete: thiếu mặt nạ {number + 1}/{len(images)}"
                ) from exc
            if mask.shape != (image.size[1], image.size[0]):
                raise SegWorkerError(f"seg_worker_incomplete: mặt nạ {number + 1} sai cỡ")
            alphas.append(mask)
        return alphas


# ---------------------------------------------------------------------- cleaning a mask
def _kernel(size: int) -> np.ndarray:
    import cv2

    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def clean_mask(alpha: np.ndarray, *, largest_only: bool = False) -> np.ndarray:
    """A raw model alpha (0..1) as a clean mask (uint8): specks dropped (a piece smaller than
    1.5 % of the biggest goes; `largest_only` keeps the biggest alone and fills its holes), small
    gaps closed, the alpha kept only near what was kept and ramped so that no dark halo is left
    round the edge."""
    import cv2

    binary = (alpha > 0.42).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if largest_only:
            keep = [int(np.argmax(areas)) + 1]
        else:
            keep = [int(i) + 1 for i in np.flatnonzero(areas >= areas.max() * 0.015)]
        binary = np.isin(labels, keep).astype(np.uint8)
    if largest_only and binary.any():
        height, width = binary.shape
        flood = np.pad(binary, 1)
        filled = flood.copy()
        cv2.floodFill(filled, np.zeros((height + 4, width + 4), np.uint8), (0, 0), 1)
        holes = (filled[1:-1, 1:-1] == 0) & (binary == 0)
        binary = (binary | holes).astype(np.uint8)
    binary = np.asarray(
        cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _kernel(5), iterations=2), dtype=np.uint8
    )
    near = cv2.dilate(binary, _kernel(5), iterations=2) > 0
    ramp = np.clip((np.where(near, alpha, 0.0) - 0.10) / 0.80, 0.0, 1.0)
    if largest_only:
        ramp = np.maximum(ramp, binary.astype(np.float32))
    return np.asarray(np.rint(ramp * 255), dtype=np.uint8)


def suppress_spikes(
    masks: Mapping[int, np.ndarray], *, ratio: float = SPIKE_RATIO
) -> dict[int, np.ndarray]:
    """Key masks with a one-frame false positive (a pot's rim the model took for part of the
    dish) cut down: a mask whose area is over `ratio` times the median area of the keys round it
    becomes the smaller of itself and their median mask. Others are returned as they are."""
    order = sorted(masks)
    areas = {i: float(masks[i].sum()) for i in order}
    result: dict[int, np.ndarray] = dict(masks)
    for position, index in enumerate(order):
        near = order[max(0, position - 2) : position + 3]
        others = [i for i in near if i != index]
        if len(others) < 2:
            continue
        median_area = float(np.median([areas[i] for i in others]))
        if median_area > 0 and areas[index] > median_area * ratio:
            median_mask = np.median(np.stack([masks[i] for i in others]), axis=0)
            result[index] = np.minimum(masks[index], median_mask.astype(np.uint8))
    return result


# ---------------------------------------------------------------------- frames in between
def key_indices(count: int, step: int) -> list[int]:
    """The frames (0..count-1) that go through the model: every `step`-th, and always the last."""
    if count <= 0:
        return []
    keys = list(range(0, count, max(1, step)))
    if keys[-1] != count - 1:
        keys.append(count - 1)
    return keys


def _warp(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    import cv2

    height, width = mask.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    warped = cv2.remap(
        mask,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.asarray(warped)


def interpolate_masks(
    frames: Sequence[np.ndarray], keys: Mapping[int, np.ndarray]
) -> list[np.ndarray]:
    """A mask for every frame: `frames` are grey pictures (uint8) of the window, `keys` the masks
    (uint8, the same size) of some of them, always including the first and the last. A frame
    between two keys gets both masks carried to it along the picture's optical flow (DIS, from
    the frame to the key) and mixed by distance; a key stays as it is."""
    import cv2

    if not keys:
        raise ValueError("no key mask")
    order = sorted(keys)
    flow_engine = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    result: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        if index in keys:
            result.append(np.asarray(keys[index], dtype=np.uint8))
            continue
        before = max((k for k in order if k < index), default=None)
        after = min((k for k in order if k > index), default=None)
        carried: list[tuple[float, np.ndarray]] = []
        for key in (before, after):
            if key is None:
                continue
            flow = flow_engine.calc(frame, frames[key], None)  # type: ignore[call-overload]
            carried.append((1.0 / abs(index - key), _warp(keys[key], flow)))
        total = sum(weight for weight, _ in carried)
        mixed = sum(weight / total * picture.astype(np.float32) for weight, picture in carried)
        result.append(np.asarray(np.clip(np.rint(mixed), 0, 255), dtype=np.uint8))
    return result


# ---------------------------------------------------------------------- the cache on disk
def _safe(name: str) -> str:
    """A folder name for `name` that no other name shares: readable part + a hash of the exact
    name (so "A.B" and "A_B", and "ABC" and "abc" on a case-blind disk, never meet)."""
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:40] or "x"
    return f"{readable}-{hashlib.sha1(name.encode('utf-8')).hexdigest()[:12]}"


@functools.lru_cache(maxsize=64)
def _fingerprint(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as handle:  # noqa: PTH123
        digest.update(handle.read(_FINGERPRINT_BYTES))
        if size > 2 * _FINGERPRINT_BYTES:
            handle.seek(size - _FINGERPRINT_BYTES)
            digest.update(handle.read(_FINGERPRINT_BYTES))
    return digest.hexdigest()[:20]


_FINGERPRINT_BYTES = 1 << 20


def source_fingerprint(path: Path) -> str:
    """A key for the CONTENT of a source file: its size and its first and last MiB hashed (a hash
    of a whole video would cost seconds of disk). An unreadable file falls back to its path."""
    try:
        stat = path.stat()
        return _fingerprint(str(path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return "path-" + hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]


class MaskCache:
    """Masks kept on the disk by (scene, moment of the source in ms, picture size, model version):
    the next render of the same scene reads them back instead of running the model."""

    def __init__(self, root: Path, version: str = MODEL_VERSION) -> None:
        self.root = root / f"v{CACHE_VERSION}" / _safe(version)

    def path(
        self,
        scene_id: str,
        source_ms: int,
        size: tuple[int, int],
        variant: str = "",
        source: str = "",
    ) -> Path:
        """Keyed by the model and its weights (in the folder), the source file's content
        (`source`), the scene, the REAL moment of the source in ms, the size and the variant."""
        name = f"{max(source_ms, 0):09d}_{size[0]}x{size[1]}{variant}.png"
        return self.root / _safe(source or "no-source") / _safe(scene_id) / name

    def get(
        self,
        scene_id: str,
        source_ms: int,
        size: tuple[int, int],
        variant: str = "",
        source: str = "",
    ) -> np.ndarray | None:
        path = self.path(scene_id, source_ms, size, variant, source)
        try:
            with Image.open(path) as picture:
                mask = np.asarray(picture.convert("L"), dtype=np.uint8)
        except (OSError, ValueError):
            return None
        return mask if mask.shape == (size[1], size[0]) else None

    def put(
        self,
        scene_id: str,
        source_ms: int,
        size: tuple[int, int],
        mask: np.ndarray,
        variant: str = "",
        source: str = "",
    ) -> None:
        path = self.path(scene_id, source_ms, size, variant, source)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            Image.fromarray(mask, "L").save(tmp, format="PNG", compress_level=3)
            os.replace(tmp, path)
        except OSError:  # a cache that cannot be written only costs time
            return


# ---------------------------------------------------------------------- one clip's frames
@dataclass(frozen=True)
class SegRequest:
    """What the runtime needs to read the frames of ONE clip exactly as the render's own chain
    makes them (same read window, crop and frame rate; no motion, which these looks refuse)."""

    clip: int
    scene_id: str
    source_in_ms: int
    head_ms: int  # the clip's first frame is held this long before the source starts
    length_ms: int
    fps: int
    input_args: tuple[str, ...]  # -ss .. -t .. (guard) -i <source>
    chain_for: Callable[[int, int], str]  # (width, height) -> "[0:v:0]...[o]"
    ffmpeg: str = "ffmpeg"
    seek_ms: int | None = None  # where the read starts in the source (after the edge guard)
    read_ms: int | None = None  # how far it reads: past that the last frame is held
    source_key: str = ""  # source_fingerprint of the file: part of the cache key

    @property
    def frames(self) -> int:
        return math.ceil(self.length_ms * self.fps / 1000 - 1e-6)

    def source_ms(self, frame: int) -> int:
        """The moment of the SOURCE FILE that frame `frame` of the clip really shows: the read
        starts at `seek_ms` (the scene's edge guard may be past the clip's source_in), the first
        `head_ms` of the clip hold the first frame, and past `read_ms` the last frame is held."""
        start = self.source_in_ms if self.seek_ms is None else self.seek_ms
        played = max(0, round(frame * 1000 / self.fps) - self.head_ms)
        if self.read_ms is not None:
            played = min(played, self.read_ms)
        return start + played

    def command(self, size: tuple[int, int], tail: str, *output: str) -> list[str]:
        graph = f"{self.chain_for(*size)};[o]{tail}[x]"
        return [
            self.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            *self.input_args, "-filter_complex", graph, "-map", "[x]", *output,
        ]  # fmt: skip


@dataclass(frozen=True)
class SegEntry:
    """One clip a cut-out look was prepared for."""

    clip: int
    kind: str
    length_ms: int
    prepared_s: float


@dataclass
class SegClock:
    """What the runtime spent (seconds) and how many masks it made or read back."""

    masks_computed: int = 0
    masks_cached: int = 0
    mask_s: float = 0.0  # the model
    extract_s: float = 0.0  # FFmpeg reading frames
    encode_s: float = 0.0  # FFmpeg writing the mask video
    prepared_s: float = 0.0  # everything the runtime did before the render's own FFmpeg
    by_clip: dict[int, float] = field(default_factory=dict)  # clip -> prepared_s


@dataclass(frozen=True)
class WindowMasks:
    """The masks of frames first..first+count-1 of a clip."""

    first: int
    small: list[np.ndarray]  # FLOW_SIZE, one per frame
    keys: Mapping[int, np.ndarray]  # frame offset (0-based inside the window) -> MASK_SIZE mask

    def full(self, offset: int) -> np.ndarray:
        import cv2

        if offset in self.keys:
            return np.asarray(self.keys[offset])
        return np.asarray(cv2.resize(self.small[offset], MASK_SIZE, interpolation=cv2.INTER_LINEAR))


class SegRuntime:
    """Makes the pictures a cut-out look needs, for the filter graph builder: reads frames, runs
    the model (or reads the cache), writes the mask video. One per render; `work` is a folder of
    the render's own that is deleted with it."""

    def __init__(
        self,
        settings: Settings,
        work: Path,
        segmenter: Segmenter | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        self.settings = settings
        self.work = work
        self.cache = MaskCache(cache_root(settings))
        self._segmenter = segmenter
        self.clock = SegClock()
        self.entries: list[SegEntry] = []
        self.timeout = timeout if timeout is not None else float(settings.render_timeout_s)

    def note(self, clip: int, kind: str, length_ms: int, prepared_s: float) -> None:
        self.entries.append(SegEntry(clip, kind, length_ms, prepared_s))
        self.clock.prepared_s += prepared_s
        self.clock.by_clip[clip] = prepared_s

    def report(self, run_s: float, total_ms: int) -> list[str]:
        """After the render's own FFmpeg run took `run_s` seconds for `total_ms` of video: one
        "seg_timing" line for each clip that wore a look (seconds of work for each second of its
        clip: its masks and pictures, plus its share of the run by length), the same numbers kept
        for the planner (record_timing), and "seg_too_slow" when a clip went over the ceiling."""
        lines: list[str] = []
        if not self.entries or total_ms <= 0:
            return lines
        run_per_s = run_s / (total_ms / 1000)
        cap = thresholds.for_settings(self.settings).work_max_seconds_per_second
        per_mask = (
            self.clock.mask_s / self.clock.masks_computed if self.clock.masks_computed else None
        )
        for entry in self.entries:
            seconds = entry.length_ms / 1000
            spent = entry.prepared_s / seconds + run_per_s
            lines.append(
                f"seg_timing: clip {entry.clip} {entry.kind}: {spent:.1f} giây máy cho mỗi giây "
                "video "
                f"(tách nền và ảnh {entry.prepared_s:.1f} giây, dựng {run_per_s:.1f} giây/giây)"
            )
            if spent > cap:
                lines.append(
                    f"seg_too_slow: clip {entry.clip} {entry.kind} tốn {spent:.0f} giây máy cho "
                    f"mỗi giây video, trên trần {cap:.0f}: "
                    "kịch bản sau sẽ không chọn"
                )
            record_timing(
                self.settings,
                entry.kind,
                masks_computed=0,
                mask_s=0.0,
                compose_s_per_s=run_per_s,
            )
        if per_mask is not None:
            record_timing(
                self.settings,
                self.entries[0].kind,
                masks_computed=self.clock.masks_computed,
                mask_s=self.clock.mask_s,
                compose_s_per_s=None,
            )
        lines.append(
            f"seg_masks: {self.clock.masks_computed} mask tính mới ({self.clock.mask_s:.1f} giây), "
            f"{self.clock.masks_cached} đọc lại từ bộ nhớ đệm"
        )
        return lines

    @property
    def segmenter(self) -> Segmenter:
        if self._segmenter is None:
            self._segmenter = rembg_segmenter(self.settings)
        return self._segmenter

    # -- frames
    def _read_gray(self, req: SegRequest, first: int, count: int) -> list[np.ndarray]:
        width, height = FLOW_SIZE
        tail = (
            f"trim=start_frame={first}:end_frame={first + count},setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:flags=area,format=gray"
        )
        started = time.perf_counter()
        raw = run_tool(
            req.command(MASK_SIZE, tail, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"),
            timeout=self.timeout,
        )
        self.clock.extract_s += time.perf_counter() - started
        size = width * height
        got = len(raw) // size
        if got == 0:
            raise ValueError(f"clip {req.clip}: no frame read at {first}")
        frames = [
            np.frombuffer(raw, dtype=np.uint8, count=size, offset=i * size).reshape(height, width)
            for i in range(got)
        ]
        while len(frames) < count:  # the chain ended early: its last picture is held
            frames.append(frames[-1])
        return frames[:count]

    def read_frames(
        self, req: SegRequest, wanted: Sequence[int], size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        """The frames (numbers inside the clip) as pictures of `size`, read in one pass."""
        if not wanted:
            return {}
        started = time.perf_counter()
        order = sorted(set(wanted))
        pick = "+".join(f"eq(n,{n})" for n in order)
        with tempfile.TemporaryDirectory(prefix="seg-frames-", dir=self._temp_root()) as raw:
            folder = Path(raw)
            run_tool(
                req.command(
                    size, f"select='{pick}'", "-fps_mode", "passthrough", str(folder / "f_%04d.png")
                ),
                timeout=self.timeout,
            )
            files = sorted(folder.glob("f_*.png"))
            frames: dict[int, Image.Image] = {}
            for number, path in zip(order, files, strict=False):
                with Image.open(path) as picture:
                    frames[number] = picture.convert("RGB")
        self.clock.extract_s += time.perf_counter() - started
        for number in order:
            if number not in frames:  # past the last frame the chain has: hold its last
                frames[number] = frames[max(frames)] if frames else Image.new("RGB", size)
        return frames

    def _temp_root(self) -> Path:
        self.work.mkdir(parents=True, exist_ok=True)
        return self.work

    # -- masks
    def _model_masks(
        self, images: Sequence[Image.Image], *, largest_only: bool = False
    ) -> list[np.ndarray]:
        """The clean masks of a batch: one child process for all of them (isolated_alphas), or, when
        a segmenter was given (tests), that function in this process."""
        if not images:
            return []
        started = time.perf_counter()
        if self._segmenter is not None:
            alphas = [self._segmenter(image) for image in images]
        else:
            alphas = isolated_alphas(self.settings, images, work=self._temp_root())
        self.clock.mask_s += time.perf_counter() - started
        self.clock.masks_computed += len(images)
        return [clean_mask(alpha, largest_only=largest_only) for alpha in alphas]

    def _model_mask(self, image: Image.Image, *, largest_only: bool = False) -> np.ndarray:
        return self._model_masks([image], largest_only=largest_only)[0]

    def single_mask(
        self, req: SegRequest, frame: int, size: tuple[int, int], image: Image.Image | None = None
    ) -> tuple[np.ndarray, Image.Image]:
        """(the mask, the frame) of one frame of the clip at `size`, cached (largest piece only:
        the look draws one object)."""
        source_ms = req.source_ms(frame)
        picture = image if image is not None else self.read_frames(req, [frame], size)[frame]
        cached = self.cache.get(req.scene_id, source_ms, size, "-one", req.source_key)
        if cached is not None:
            self.clock.masks_cached += 1
            return cached, picture
        mask = self._model_mask(picture, largest_only=True)
        self.cache.put(req.scene_id, source_ms, size, mask, "-one", req.source_key)
        return mask, picture

    def window_masks(self, req: SegRequest, first: int, last: int) -> WindowMasks:
        """The masks of frames first..last of the clip (both included)."""
        count = last - first + 1
        if count <= 0:
            raise ValueError("empty window")
        step = mask_step(req.fps)
        key_offsets = key_indices(count, step)
        small = self._read_gray(req, first, count)
        have: dict[int, np.ndarray] = {}
        missing: list[int] = []
        for offset in key_offsets:
            cached = self.cache.get(
                req.scene_id,
                req.source_ms(first + offset),
                MASK_SIZE,
                source=req.source_key,
            )
            if cached is None:
                missing.append(offset)
            else:
                have[offset] = cached
                self.clock.masks_cached += 1
        if missing:
            images = self.read_frames(req, [first + offset for offset in missing], MASK_SIZE)
            fresh = self._model_masks([images[first + offset] for offset in missing])
            for offset, mask in zip(missing, fresh, strict=True):
                have[offset] = mask
                self.cache.put(
                    req.scene_id,
                    req.source_ms(first + offset),
                    MASK_SIZE,
                    mask,
                    source=req.source_key,
                )
        cleaned = suppress_spikes(have)
        import cv2

        small_keys = {
            offset: np.asarray(cv2.resize(mask, FLOW_SIZE, interpolation=cv2.INTER_AREA))
            for offset, mask in cleaned.items()
        }
        return WindowMasks(first, interpolate_masks(small, small_keys), cleaned)

    # -- the mask video
    def write_mask_video(
        self, req: SegRequest, out: Path, frames: Iterator[bytes] | Sequence[bytes]
    ) -> None:
        """`frames` (grey, MASK_SIZE, in order) as a lossless FFV1 video of the clip's length at
        `out`: the filter graph reads it like any clip."""
        self.write_gray_video(req, out, frames, MASK_SIZE)

    def write_gray_video(
        self,
        req: SegRequest,
        out: Path,
        frames: Iterator[bytes] | Sequence[bytes],
        size: tuple[int, int],
    ) -> None:
        """Grey frames of `size` as a lossless FFV1 video at the clip's frame rate: the masks, and
        the opacity track (one flat grey frame for each frame of the clip)."""
        width, height = size
        started = time.perf_counter()
        argv = [
            req.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "gray", "-video_size", f"{width}x{height}",
            "-framerate", str(req.fps), "-i", "pipe:0",
            "-c:v", "ffv1", "-pix_fmt", "gray", str(out),
        ]  # fmt: skip
        out.parent.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
        assert process.stdin is not None and process.stderr is not None
        try:
            for frame in frames:
                process.stdin.write(frame)
            process.stdin.close()
            error = process.stderr.read().decode("utf-8", "replace")
            if process.wait(timeout=self.timeout) != 0:
                raise ValueError(f"the mask video was not written: {error.strip()[-300:]}")
        finally:
            process.kill() if process.poll() is None else None
        self.clock.encode_s += time.perf_counter() - started
