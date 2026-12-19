"""How far a thing can move on screen while a text that stands still is shown (B1b round 3).

The detector found the dishes and faces on ONE keyframe of a scene (`scenes.regions`); a text that
stands still for a second or two must keep clear of where those things are at EVERY moment of its
window, not only on that keyframe (round 2: the camera panned from a pot to a bowl and the words
fell on both). The cut profile (`scenes.cut_profile.camera`) says how far the picture shifted
between two frames (the size of the shift, px of the 108 px proxy; its direction is not kept), so
the thing may have gone anywhere within that much of where the keyframe saw it. Two numbers:

- `window_px`: how far the camera travelled during the window (frame px): over a threshold the look
  is refused (`chu_moi_camera_moves`);
- `reach_px`: the most the thing can be from its place on the keyframe at any moment of the window:
  the planner grows the boxes it keeps off by this much (the union of the thing over the window).

No profile, or one that does not say, is "unknown": nothing is guessed (`chu_moi_motion_unknown`).
A keyframe whose time is not known counts the whole path of the camera as the reach.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vian_studio.rendering.chu_moi_opts import CAMERA_PROXY_TO_FRAME


@dataclass(frozen=True)
class Drift:
    window_px: float  # the camera's path inside the window, frame px
    reach_px: float  # the most a thing can be from its place on the keyframe in the window


def keyframe_time_ms(
    keyframes: Sequence[str] | None, regions_keyframe: object, duration_ms: int
) -> int | None:
    """When (ms from the start of the scene) the keyframe that `scenes.regions` was found on is:
    the scene's keyframes are spread evenly from its start to its end
    (`text_scrim.nearest_keyframes`);
    None when the scene or the regions do not name them."""
    if not keyframes or not isinstance(regions_keyframe, str) or regions_keyframe not in keyframes:
        return None
    last = len(keyframes) - 1
    index = list(keyframes).index(regions_keyframe)
    return round(duration_ms * (index / last if last else 0.0))


def _cumulative(profile: Mapping[str, object] | None) -> tuple[list[float], float] | None:
    camera = None if profile is None else profile.get("camera")
    fps = None if profile is None else profile.get("fps")
    if (
        not isinstance(camera, list)
        or not camera
        or isinstance(fps, bool)
        or not isinstance(fps, int | float)
        or fps <= 0
    ):
        return None
    total = 0.0
    sums = [0.0]
    for value in camera:
        total += (
            abs(float(value)) * CAMERA_PROXY_TO_FRAME if isinstance(value, int | float) else 0.0
        )
        sums.append(total)
    return sums, float(fps)


def _at(sums: list[float], fps: float, t_ms: float) -> float:
    """The camera's path (frame px) from the start of the scene to `t_ms`."""
    index = max(0, min(len(sums) - 1, int(t_ms * fps / 1000)))
    return sums[index]


def drift_over(
    profile: Mapping[str, object] | None,
    window: tuple[float, float],
    keyframe_ms: int | None,
    duration_ms: int,
) -> Drift | None:
    """The drift of a text shown from `window[0]` to `window[1]` ms of the scene, or None when the
    cut profile does not say how the camera moved (unknown)."""
    cumulative = _cumulative(profile)
    if cumulative is None:
        return None
    sums, fps = cumulative
    start, end = window
    path = abs(_at(sums, fps, end) - _at(sums, fps, start))
    if keyframe_ms is None:
        return Drift(path, _at(sums, fps, duration_ms))  # nothing known: the whole path
    key = _at(sums, fps, keyframe_ms)
    reach = max(abs(_at(sums, fps, start) - key), abs(_at(sums, fps, end) - key))
    return Drift(path, reach)
