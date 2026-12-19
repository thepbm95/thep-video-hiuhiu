"""Real FFmpeg: the studio's `zoom` transition (`cgi_transitions.zoom_blend`), at both strengths
("nhe": 1.4x out on the last frame / 1.25x in; "manh": 2.2x out / 1.4x in, crossfade in the second
half).

FFmpeg's own `xfade=zoomin` ends on one pixel of the outgoing picture stretched over the frame (the
flat brown layer of the TONG demo). The studio's zoom must never have a flat frame, must really
zoom (a known rectangle and a known line are measured), must go from A to B, and must look like
the slow per-pixel reference (tests/helpers/zoom_reference.py) it replaces."""

import statistics
import subprocess
from dataclasses import replace
from functools import cache

import pytest
from tests.helpers.media_factory import ffmpeg_binary
from tests.helpers.zoom_reference import REFERENCE_LEVELS, reference_option

from vian_studio.rendering import cgi_transitions
from vian_studio.rendering.cgi_transitions import ZOOM_LEVELS, zoom_builder
from vian_studio.rendering.filtergraph import ZOOM_BLEND, FilterGraphBuilder, TransitionJoin

FPS = 30
W, H = 270, 480
OFFSET_S = 0.7
DURATION_S = 0.3
FIRST = round(OFFSET_S * FPS)  # the first frame of the transition
N = round(DURATION_S * FPS)  # its frames
OVERLAP_MS = round(DURATION_S * 1000)
LAST = FIRST + N  # the first frame after it: only B
LEVELS = ["nhe", "manh"]


def run_gray(graph: str, scale: tuple[int, int]) -> list[bytes]:
    """The grey frames (`scale` wide x high) of the graph's `[o]`, as many as it makes."""
    result = subprocess.run(
        [
            ffmpeg_binary(),
            "-nostdin",
            "-loglevel",
            "error",
            "-filter_complex",
            f"{graph};[o]scale={scale[0]}:{scale[1]},format=gray[g]",
            "-map",
            "[g]",
            "-f",
            "rawvideo",
            "-",
        ],  # fmt: skip
        capture_output=True,
        timeout=120,
        check=True,
    )
    size = scale[0] * scale[1]
    assert len(result.stdout) % size == 0
    return [result.stdout[i : i + size] for i in range(0, len(result.stdout), size)]


def sources(a: str, b: str) -> str:
    return f"{a},format=yuv420p,setsar=1[a];{b},format=yuv420p,setsar=1[b]"


def studio(
    a: str,
    b: str,
    scale: tuple[int, int] = (54, 96),
    *,
    strength: str,
    focus_a: tuple[float, float] | None = None,
    focus_b: tuple[float, float] | None = None,
) -> list[bytes]:
    """A -> B (1 s each) joined by the studio's zoom over the same frames as the xfade."""
    custom = replace(ZOOM_BLEND, builder=zoom_builder(focus_a, focus_b, strength))
    chains = FilterGraphBuilder._custom_chains(  # noqa: SLF001
        "zm_", "a", "b", "o", FIRST, TransitionJoin(OVERLAP_MS, "zoomin", None, 0, N, 0),
        custom, FPS, (W, H),
    )  # fmt: skip
    return run_gray(sources(a, b) + ";" + ";".join(chains), scale)


def reference(a: str, b: str, strength: str) -> list[bytes]:
    graph = (
        sources(a, b)
        + f";[a][b]xfade=transition={reference_option(strength)}"
        + f":duration={DURATION_S}:offset={OFFSET_S}[o]"
    )
    return run_gray(graph, (54, 96))


def plain_fade(a: str, b: str) -> list[bytes]:
    graph = (
        sources(a, b) + f";[a][b]xfade=transition=fade:duration={DURATION_S}:offset={OFFSET_S}[o]"
    )
    return run_gray(graph, (54, 96))


TEXTURED_A = f"testsrc2=s={W}x{H}:r={FPS}:d=1"
TEXTURED_B = f"testsrc=s={W}x{H}:r={FPS}:d=1"
BLACK = f"color=c=black:s={W}x{H}:r={FPS}:d=1"
WHITE = f"color=c=white:s={W}x{H}:r={FPS}:d=1"
BOX = BLACK + ",drawbox=x=iw/4:y=ih/4:w=iw/2:h=ih/2:color=white:t=6"
LINE_X = 0.3  # a thin white vertical line at 0.3 of the width


def line_at(x: float) -> str:
    return BLACK + f",drawbox=x={x}*iw:y=0:w=4:h=ih:color=white:t=fill"


@cache
def textured_studio(strength: str) -> list[bytes]:
    return studio(TEXTURED_A, TEXTURED_B, strength=strength)


def distance(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def test_the_builder_without_a_strength_is_the_gentle_one() -> None:
    assert not hasattr(
        cgi_transitions, "ZOOM_STRENGTH"
    )  # `zoom` / `zoom_strong` pick, not a constant
    assert set(ZOOM_LEVELS) == {"nhe", "manh"}
    a, b = TEXTURED_A, TEXTURED_B
    custom = replace(ZOOM_BLEND, builder=zoom_builder())  # no strength: the gentle one
    chains = FilterGraphBuilder._custom_chains(  # noqa: SLF001
        "zm_", "a", "b", "o", FIRST, TransitionJoin(OVERLAP_MS, "zoomin", None, 0, N, 0),
        custom, FPS, (W, H),
    )  # fmt: skip
    default = run_gray(sources(a, b) + ";" + ";".join(chains), (54, 96))
    assert default == textured_studio("nhe")


@pytest.mark.parametrize("strength", LEVELS)
def test_the_studio_zoom_keeps_the_planned_length(strength: str) -> None:
    # A + B - the overlap (FFmpeg 7.1 ends a 1 s lavfi source one frame early: 50, 9.0.2 gives 51)
    planned = round((1 + OFFSET_S) * FPS)
    assert len(textured_studio(strength)) in (planned - 1, planned)


@pytest.mark.parametrize("strength", LEVELS)
def test_no_frame_of_the_zoom_transition_is_flat(strength: str) -> None:
    spreads = [statistics.pstdev(f) for f in textured_studio(strength)[FIRST:LAST]]
    assert len(spreads) == N
    assert min(spreads) > 15, spreads


@pytest.mark.parametrize("strength", LEVELS)
def test_the_zoom_transition_goes_from_a_to_b(strength: str) -> None:
    frames = textured_studio(strength)
    pure_a = plain_fade(TEXTURED_A, TEXTURED_B)[FIRST - 1]  # A alone, the frame before
    pure_b = frames[LAST]  # B alone
    assert distance(frames[FIRST - 1], pure_a) < 1  # nothing changes before the transition
    assert distance(frames[FIRST], pure_a) < distance(frames[FIRST], pure_b)  # starts on A
    assert distance(frames[LAST - 1], pure_b) < distance(frames[LAST - 1], pure_a)  # ends on B


@pytest.mark.parametrize("strength", LEVELS)
def test_it_looks_like_the_per_pixel_reference(strength: str) -> None:
    """The two draw the same zoom and the same crossfade: what differs is half a frame of timing
    and the interpolation (cubic against nearest)."""
    ours = textured_studio(strength)[FIRST:LAST]
    theirs = reference(TEXTURED_A, TEXTURED_B, strength)[FIRST:LAST]
    gaps = [distance(x, y) for x, y in zip(ours, theirs, strict=True)]
    assert max(gaps) < 6, gaps  # a plain fade would be 11-25 away


def edge_distance(frame: bytes, width: int, height: int) -> float:
    """From the middle of the frame to the left edge of the white box, on the middle row."""
    row = frame[(height // 2) * width : (height // 2 + 1) * width]
    half = width // 2
    top = max(row[:half])
    left = next(x for x in range(half) if row[x] >= top / 2)  # the first half-bright sample
    return half - left


@pytest.mark.parametrize("strength", LEVELS)
def test_the_outgoing_picture_really_zooms_while_it_fades(strength: str) -> None:
    """A is a white box (x from a quarter to three quarters of the width) on black, B is black:
    the box's edge must follow the level's zoom away from the middle (never stay put)."""
    level = REFERENCE_LEVELS[strength]
    frames = studio(BOX, BLACK, scale=(W, H), strength=strength)
    start = W / 4  # the edge's distance from the middle before the zoom
    seen = 0
    for k in range(1, N):
        d = k / N
        weight_b = max(0.0, min(1.0, (d - level.mix_from) / (level.mix_to - level.mix_from)))
        if weight_b > 0.6:  # too faint to find the edge
            continue
        expected = start * (1 + level.out * d * d)
        measured = edge_distance(frames[FIRST + k], W, H)
        assert abs(measured - expected) <= 4 + 0.03 * expected, (k, measured, expected)
        seen += 1
    assert seen >= 4
    assert edge_distance(frames[FIRST + 4], W, H) > start * (1 + level.out * 0.15)


@pytest.mark.parametrize("strength", LEVELS)
def test_the_incoming_picture_settles_from_a_zoom(strength: str) -> None:
    """B is the white box and A black: B's edge starts further out and settles at its place."""
    level = REFERENCE_LEVELS[strength]
    frames = studio(BLACK, BOX, scale=(W, H), strength=strength)
    start = W / 4
    seen = 0
    for k in range(1, N):
        d = k / N
        weight_b = max(0.0, min(1.0, (d - level.mix_from) / (level.mix_to - level.mix_from)))
        if weight_b < 0.08:  # B not there yet (A is black: the edge is relative, faint is enough)
            continue
        expected = start * (1 + level.into * (1 - d) * (1 - d))
        measured = edge_distance(frames[FIRST + k], W, H)
        assert abs(measured - expected) <= 3, (k, measured, expected)
        seen += 1
    assert seen >= 4
    assert abs(edge_distance(frames[LAST], W, H) - start) <= 2


def line_x(frame: bytes) -> float:
    """The middle of the white vertical line, on the middle row (the half-bright run)."""
    row = frame[(H // 2) * W : (H // 2 + 1) * W]
    top = max(row)
    bright = [x for x in range(W) if row[x] >= top / 2]
    return (bright[0] + bright[-1]) / 2


def aimed_x(point: float, z: float, focus: float) -> float:
    """Where a point (a fraction of the width) lands when the window 1/z of the frame is aimed at
    `focus` and kept inside the frame (the zoom's own clamp)."""
    half = 0.5 / z
    centre = min(max(focus, half), 1 - half)
    return W * (0.5 + (point - centre) * z)


@pytest.mark.parametrize("strength", LEVELS)
def test_the_outgoing_zoom_aims_at_the_focus_and_stays_inside_the_frame(strength: str) -> None:
    """A line at 0.3 of the width, focus 0.3: the line stays put once the window may be centred
    on it and moves less than a centred zoom would before; without a focus it flies outwards."""
    level = REFERENCE_LEVELS[strength]
    aimed = studio(line_at(LINE_X), BLACK, scale=(W, H), strength=strength, focus_a=(LINE_X, 0.5))
    plain = studio(line_at(LINE_X), BLACK, scale=(W, H), strength=strength)
    checked = 0
    for k in range(2, N):
        d = k / N
        weight_b = max(0.0, min(1.0, (d - level.mix_from) / (level.mix_to - level.mix_from)))
        if weight_b > 0.6:
            continue
        z = 1 + level.out * d * d
        centre_x = LINE_X * W + 2  # the line is 4 px wide
        want_aimed = aimed_x((centre_x) / W, z, LINE_X)
        want_plain = aimed_x((centre_x) / W, z, 0.5)
        assert abs(line_x(aimed[FIRST + k]) - want_aimed) <= 5, (k, "aimed")
        assert abs(line_x(plain[FIRST + k]) - want_plain) <= 5, (k, "plain")
        checked += 1
    assert checked >= 4
    # at the last checked frame the aim has really moved the picture
    assert abs(line_x(aimed[FIRST + 5]) - line_x(plain[FIRST + 5])) > 5


@pytest.mark.parametrize("strength", LEVELS)
def test_the_incoming_zoom_aims_at_its_own_focus(strength: str) -> None:
    level = REFERENCE_LEVELS[strength]
    aimed = studio(BLACK, line_at(LINE_X), scale=(W, H), strength=strength, focus_b=(LINE_X, 0.5))
    plain = studio(BLACK, line_at(LINE_X), scale=(W, H), strength=strength)
    checked = 0
    for k in range(2, N):
        d = k / N
        weight_b = max(0.0, min(1.0, (d - level.mix_from) / (level.mix_to - level.mix_from)))
        if weight_b < 0.4:
            continue
        z = 1 + level.into * (1 - d) * (1 - d)
        centre_x = LINE_X * W + 2
        assert abs(line_x(aimed[FIRST + k]) - aimed_x(centre_x / W, z, LINE_X)) <= 5, k
        assert abs(line_x(plain[FIRST + k]) - aimed_x(centre_x / W, z, 0.5)) <= 5, k
        checked += 1
    assert checked >= 2


@pytest.mark.parametrize("shown", [FIRST - 1, LAST])
@pytest.mark.parametrize("strength", LEVELS)
def test_outside_the_transition_the_clips_are_untouched(shown: int, strength: str) -> None:
    ours = textured_studio(strength)[shown]
    plain = plain_fade(TEXTURED_A, TEXTURED_B)[shown]
    assert distance(ours, plain) < 1


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# How much of B shows at the transition's frames 4-8 (frame k of N = 9, progress k / 9), worked out
# here from the levels' written-out windows: "nhe" crossfades over progress 0.2-0.8, "manh" is held
# back to 0.45-0.95 (so at frame 4 the gentle one is already about a third into B and the strong
# one has not started). Measured on a black A and a white B: every frame is a flat colour, so its
# brightness is the mix and nothing else (the zoom of a flat picture changes nothing).
MIX_WINDOWS = {"nhe": (0.2, 0.8), "manh": (0.45, 0.95)}


def b_weight(frame: bytes, black: bytes, white: bytes) -> float:
    mean = sum(frame) / len(frame)
    return (mean - sum(black) / len(black)) / (sum(white) / len(white) - sum(black) / len(black))


@pytest.mark.parametrize("strength", LEVELS)
def test_the_crossfade_follows_the_levels_own_window(strength: str) -> None:
    frames = studio(BLACK, WHITE, strength=strength)
    black, white = frames[FIRST - 1], frames[LAST]
    start, end = MIX_WINDOWS[strength]
    for k in range(4, 9):
        expected = smoothstep((k / N - start) / (end - start))
        measured = b_weight(frames[FIRST + k], black, white)
        assert abs(measured - expected) <= 0.06, (strength, k, measured, expected)


def test_the_two_levels_change_picture_at_different_frames() -> None:
    gentle = studio(BLACK, WHITE, strength="nhe")
    strong = studio(BLACK, WHITE, strength="manh")
    black, white = gentle[FIRST - 1], gentle[LAST]
    at4 = [b_weight(f[FIRST + 4], black, white) for f in (gentle, strong)]
    at6 = [b_weight(f[FIRST + 6], black, white) for f in (gentle, strong)]
    at8 = [b_weight(f[FIRST + 8], black, white) for f in (gentle, strong)]
    assert at4[0] > 0.25 and at4[1] < 0.05  # frame 4: gentle is a third into B, strong not yet
    assert at6[0] > 0.8 and at6[1] < 0.55  # frame 6: gentle nearly on B, strong about 40%
    assert at8[0] > 0.98 and at8[1] < 0.98  # frame 8: gentle is on B, strong still finishing
    assert at8[1] > at6[1] + 0.3  # but strong does get there
