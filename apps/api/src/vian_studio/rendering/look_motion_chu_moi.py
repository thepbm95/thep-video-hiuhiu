"""The motion of the four chu-moi looks (B1): filter chains for `look_motion.piece_chains`, which
hands a look in CHU_MOI_LOOKS to `chu_moi_piece_chains` here.

Every look is a set of pictures (`text_looks_chu_moi.chu_moi_pieces`), each from its own input,
overlaid one after the other on the video. What moves them, with the times of the demos (seconds
after the overlay starts):

- m1: word k comes at 0.25 + 0.38 k and takes 0.45: it rises 32 px, grows from 0.78 with an
  overshoot, fades in;
- m2: word k comes at 0.2 + 0.5 k, takes 0.4 (rise 9 px, grow from 0.79); the hand-drawn stroke is
  wiped in from the left 0.35 s after the last word comes, in 0.55 s;
- m7: letter k comes at 0.2 + 0.1 k, takes 0.4: it slides 29 px outward along its radius, grows from
  0.6 with an overshoot, fades in;
- m9: the bold words fly in from the left at 0.12 s and the key word from the right at 0.45 s, 0.4 s
  of flight (distance FLY_PX, easing power 1.43), then a damped bounce (34 px, 17 rad/s, decay 5.5
  per s). The blur is the picture that fits the speed: five copies (sharp, four blurred), each
  shown only in the windows where the speed needs it (`enable`), so no filter runs per frame.

All of them hold still for at least HOLD_MIN_MS (the entrance shrinks to make room when the overlay
is short; `min_overlay_ms` is what the planner asks for) and end with a soft exit: they fade for
FADE_OUT_MS and sink EXIT_DRIFT_PX. Times are on the overlay's clock and shift by the overlay's
start in the expressions; nothing here puts text into an expression.
"""

import math
from collections.abc import Sequence

from vian_studio.rendering.chu_moi_opts import (
    EXIT_DRIFT_PX,
    FADE_OUT_MS,
    HOLD_MIN_MS,
    M1,
    M2,
    M7,
    M9,
    M9_BLUR_K,
)
from vian_studio.rendering.look_motion import (
    Wipe,
    _n,
    _out_back,
    _out_cubic,
    _overlay,
    _p,
    _s,
    _source,
    layer_chains,
)
from vian_studio.rendering.look_motion_chu_moi_b import (
    NEW_LOOKS,
    chains_b,
    entrance_ms_b,
    min_overlay_ms_b,
)
from vian_studio.rendering.text_looks_more import LookPiece
from vian_studio.rendering.thresholds import Thresholds

M1_FIRST, M1_STEP, M1_DUR = 250, 380, 450
M2_FIRST, M2_STEP, M2_DUR = 200, 500, 400
M2_STROKE_AFTER, M2_STROKE_DUR = 350, 550
M7_FIRST, M7_STEP, M7_DUR = 200, 100, 400
M9_STARTS = (120, 450)
M9_FLY_MS, M9_SETTLE_MS = 400, 450
FLY_PX, FLY_POWER = 1110.0, 1.43  # how far the words start off their place, and the easing
BOUNCE_PX, BOUNCE_RATE, BOUNCE_DECAY = 34.0, 17.0, 5.5
BLUR_SAMPLE_S = 0.005  # the speed is sampled this often to cut the flight into blur windows
SPEED_SPAN_S = 0.023  # half the time over which the speed is measured (the demo's 2 x 0.023 s)
MIN_BLUR_K = 1.5  # a speed that blurs less than this many px is shown sharp


# ---- timing ------------------------------------------------------------------------------------
def entrance_ms(look: str, units: int) -> int:
    """How long the look takes to come in for `units`: words (m1), lines (m2, the stroke counts as
    one more step), letters (m7) or flying words (m9); m6, m8 and m12: `look_motion_chu_moi_b`."""
    if look in NEW_LOOKS:
        return entrance_ms_b(look, units)
    n = max(1, units)
    if look == M1:
        return M1_FIRST + M1_STEP * (n - 1) + M1_DUR
    if look == M2:
        last_at = M2_FIRST + M2_STEP * (n - 1)
        return last_at + M2_STROKE_AFTER + M2_STROKE_DUR
    if look == M7:
        return M7_FIRST + M7_STEP * (n - 1) + M7_DUR
    if look == M9:
        return M9_STARTS[min(n, 2) - 1] + M9_FLY_MS + M9_SETTLE_MS
    raise ValueError(f"{look!r} is not a chu-moi look")


def min_overlay_ms(look: str, units: int, limits: Thresholds | None = None) -> int:
    """The shortest overlay in which the text comes in, stands still HOLD_MIN_MS and leaves."""
    if look in NEW_LOOKS:
        return min_overlay_ms_b(look, units, limits)
    return entrance_ms(look, units) + HOLD_MIN_MS + FADE_OUT_MS


def entrance_factor(look: str, units: int, life_ms: int) -> float:
    """The factor (at most 1) that the starts of the pieces shrink by, so the entrance ends
    HOLD_MIN_MS + FADE_OUT_MS before the overlay does."""
    room = life_ms - HOLD_MIN_MS - FADE_OUT_MS
    return max(0.2, min(1.0, room / entrance_ms(look, units)))


def piece_starts(look: str, pieces: Sequence[LookPiece], factor: float) -> list[tuple[int, int]]:
    """(start, duration) in ms of every piece on the overlay's clock; the scrim comes at 0."""
    out: list[tuple[int, int]] = []
    steps = [p for p in pieces if p.kind not in ("scrim", "stroke")]
    ordinals = {order: i for i, order in enumerate(sorted({p.order for p in steps}))}
    last_word = max((p.order for p in steps), default=0)
    for piece in pieces:
        if piece.kind == "scrim":
            at, dur = 0, 300
        elif look == M1:
            at, dur = M1_FIRST + M1_STEP * piece.order, M1_DUR
        elif look == M2 and piece.kind == "stroke":
            at = M2_FIRST + M2_STEP * last_word + M2_STROKE_AFTER
            dur = M2_STROKE_DUR
        elif look == M2:
            at, dur = M2_FIRST + M2_STEP * piece.order, M2_DUR
        elif look == M7:
            at, dur = M7_FIRST + M7_STEP * piece.order, M7_DUR
        else:  # m9: by the word (its sharp and blurred copies come together)
            at, dur = M9_STARTS[min(ordinals.get(piece.order, 0), 1)], M9_FLY_MS
        out.append((round(at * factor), max(1, round(dur * factor))))
    return out


# ---- the flight of m9 --------------------------------------------------------------------------
def fly_offset(u: float) -> float:
    """How far a word with direction +1 is from its place `u` seconds after it started: it comes
    from -FLY_PX to 0 in M9_FLY_MS, then bounces and settles (px, 1080 frame)."""
    fly = M9_FLY_MS / 1000
    if u <= 0:
        return -FLY_PX
    if u < fly:
        return float(-FLY_PX * (1 - u / fly) ** FLY_POWER)
    after = u - fly
    return float(BOUNCE_PX * math.sin(after * BOUNCE_RATE) * math.exp(-after * BOUNCE_DECAY))


def fly_expression(t0: float, scale: float, sign: float) -> str:
    """The same flight as an ffmpeg expression of the clock `t` (a word that starts at t0 s)."""
    fly = M9_FLY_MS / 1000
    u = f"(t-{_n(t0)})"
    flying = f"-{_n(FLY_PX)}*pow(1-{u}/{_n(fly)},{_n(FLY_POWER)})"
    after = f"({u}-{_n(fly)})"
    bounce = f"{_n(BOUNCE_PX)}*sin({after}*{_n(BOUNCE_RATE)})*exp(-{after}*{_n(BOUNCE_DECAY)})"
    return f"{_n(sign * scale)}*if(lt({u},{_n(fly)}),{flying},{bounce})"


def blur_level(u: float) -> int:
    """Which copy shows at `u` seconds into the flight: 0 sharp, 1..4 the blurred copies, by the
    distance the word crosses in 2 x SPEED_SPAN_S (half of it is the half width of the blur)."""
    span = abs(fly_offset(u + SPEED_SPAN_S) - fly_offset(max(0.0, u - SPEED_SPAN_S)))
    need = span / 2
    if need < MIN_BLUR_K:
        return 0
    best = min(range(len(M9_BLUR_K)), key=lambda i: abs(math.log(M9_BLUR_K[i] / need)))
    return best + 1


def blur_windows(duration_s: float) -> dict[int, list[tuple[float, float]]]:
    """For every blur level 1..4 the windows (seconds from the start of the flight) in which that
    copy shows; the sharp copy shows everywhere else."""
    windows: dict[int, list[tuple[float, float]]] = {}
    steps = int(duration_s / BLUR_SAMPLE_S)
    start, level = 0.0, blur_level(0.0)
    for i in range(1, steps + 1):
        u = i * BLUR_SAMPLE_S
        now = blur_level(u)
        if now != level:
            if level:
                windows.setdefault(level, []).append((start, u))
            start, level = u, now
    if level:
        windows.setdefault(level, []).append((start, steps * BLUR_SAMPLE_S))
    return windows


# ---- the chains --------------------------------------------------------------------------------
def _enable(windows: list[tuple[float, float]], t0: float) -> str:
    return "+".join(f"gte(t,{_n(t0 + a)})*lt(t,{_n(t0 + b)})" for a, b in windows)


def _grow(width: int, height: int, k: str) -> str:
    return (
        f"scale=w='max(2,round({width}*{k}))':h='max(2,round({height}*{k}))':"
        "eval=frame:flags=lanczos"
    )


def chu_moi_piece_chains(
    *,
    number: int,
    sources: Sequence[int],
    pieces: Sequence[LookPiece],
    look: str,
    union: tuple[int, int],
    centre: tuple[float, float],
    scale: float,
    fps: int,
    head: str,
    life_ms: int,
    start_ms: int,
) -> tuple[list[str], str]:
    """One chain and one overlay per picture of the look (in the order of `pieces`); returns them
    and the label of the last overlaid video (vlk<number>), as `look_motion.piece_chains`."""
    if look in NEW_LOOKS:  # m6, m8, m12 (B1b)
        return chains_b(
            number=number, sources=sources, pieces=pieces, look=look, union=union, centre=centre,
            scale=scale, fps=fps, head=head, life_ms=life_ms, start_ms=start_ms,
        )  # fmt: skip
    units = len({p.order for p in pieces if p.kind in ("word", "script", "char", "fly")})
    factor = entrance_factor(look, units, life_ms)
    timing = piece_starts(look, pieces, factor)
    left, top = centre[0] - union[0] / 2, centre[1] - union[1] / 2
    exit_start = life_ms - FADE_OUT_MS
    kept = [i for i, (at, _) in enumerate(timing) if life_ms - at > FADE_OUT_MS]
    chains: list[str] = []
    shown = head
    fly_windows = blur_windows(M9_FLY_MS / 1000 + M9_SETTLE_MS / 1000) if look == M9 else {}
    for rank, index in enumerate(kept):
        piece, (at, dur), source = pieces[index], timing[index], sources[index]
        is_last = rank == len(kept) - 1
        out = f"vlk{number}" if is_last else f"cm{number}_{rank}"
        life = life_ms - at
        t0 = (start_ms + at) / 1000
        pcx = left + piece.x + piece.width / 2
        pcy = top + piece.y + piece.height / 2
        if piece.kind == "stroke":  # wiped in from the left (the one picture that is a wipe)
            wipe = Wipe("x", 18, 0.0, 0, dur, "lin")
            own, _ = layer_chains(
                number=number, source=source, ref=(piece.width, piece.height), centre=(pcx, pcy),
                scale=scale, fps=fps, head=shown, life_ms=life, start_ms=start_ms + at,
                motion="wipe", wipe=wipe, shine=None,
            )  # fmt: skip
            chains += own
            shown = f"vlk{number}"
            continue
        steps, (width, height) = _source(source, life, fps, (piece.width, piece.height), scale)
        x = f"{_n(pcx * scale)}-overlay_w/2"
        y = f"{_n(pcy * scale)}-overlay_h/2"
        enable = ""
        grown = _p("t", 0, dur / 1000)  # in the picture's own clock (the scale filter)
        e = _out_cubic(_p("t", t0, dur / 1000))  # in the video's clock (the overlay position)
        if piece.kind == "scrim":  # a still under-layer, whatever the look does: no fly, no enable
            steps.append(f"fade=t=in:st=0:d={_s(300)}:alpha=1")
        elif look == M1:
            steps.append(_grow(width, height, f"(0.78+0.22*{_out_back(grown, 1.35)})"))
            steps.append(f"fade=t=in:st=0:d={_s(min(280, dur))}:alpha=1")
            y += f"+{_n(32 * scale)}*(1-{e})"
        elif look == M2:
            steps.append(_grow(width, height, f"(0.79+0.21*{_out_back(grown, 1.4)})"))
            steps.append(f"fade=t=in:st=0:d={_s(min(240, dur))}:alpha=1")
            y += f"+{_n(9 * scale)}*(1-{e})"
        elif look == M7:
            theta = piece.meta_value("theta")
            steps.append(_grow(width, height, f"(0.6+0.4*{_out_back(grown, 1.4)})"))
            steps.append(f"fade=t=in:st=0:d={_s(min(220, dur))}:alpha=1")
            x += f"+({_n(-29 * scale * math.sin(theta))})*(1-{e})"
            y += f"+({_n(29 * scale * math.cos(theta))})*(1-{e})"
        elif look == M9:
            sign = piece.meta_value("sign", 1.0)
            x += f"+({fly_expression(t0, scale, sign)})"
            level = round(piece.meta_value("k"))
            if level == 0:
                windows = [w for ws in fly_windows.values() for w in ws]
                busy = _enable(sorted(windows), t0)
                enable = f"1-({busy})" if busy else "1"
            else:
                ws = fly_windows.get(M9_BLUR_K.index(level) + 1, [])
                if not ws:
                    continue  # this copy is never needed
                enable = _enable(ws, t0)
        fade_out = f"fade=t=out:st={_s(life - FADE_OUT_MS)}:d={_s(FADE_OUT_MS)}:alpha=1"
        steps.append(fade_out)
        sink = _out_cubic(_p("t", (start_ms + exit_start) / 1000, FADE_OUT_MS / 1000))
        y += f"+{_n(EXIT_DRIFT_PX * scale)}*{sink}"
        label = f"pc{number}_{rank}"
        chains.append(",".join([*steps, f"setpts=PTS+{_s(start_ms + at)}/TB[{label}]"]))
        chains.append(_chain_overlay(shown, label, out, x, y, enable, is_last))
        shown = out
    return chains, shown


def _chain_overlay(head: str, label: str, out: str, x: str, y: str, enable: str, last: bool) -> str:
    if not enable:
        return _overlay(head, label, out, x, y, last=last)
    tail = ",format=yuv420p" if last else ""
    return (
        f"[{head}][{label}]overlay=x='{x}':y='{y}':enable='{enable}':"
        f"eof_action=pass:format=auto{tail}[{out}]"
    )
