"""The motion of the three chu-moi looks of B1b (m6, m8, m12): filter chains for
`look_motion_chu_moi.chu_moi_piece_chains`, which hands them over. Same contract: one chain and
one overlay per picture (`text_looks_chu_moi_b`), times on the overlay's clock (seconds after the
overlay starts, the demos' times), every look holds still at least HOLD_MIN_MS (the entrance
shrinks to make room) and ends with the soft exit (fade FADE_OUT_MS, sink EXIT_DRIFT_PX) - except
m8, whose words each live and leave on their own.

- m6: the title comes at 0.13 s (rises 26 px, grows from 0.82 with an overshoot, fades in 0.28 s),
  the hand line at 0.58 s (rises 12 px), the glints at 0.22 s: each twinkles (its size from 0.44
  to 1, its turn from -7 to +9 degrees, its opacity from 0.58 to 1, with its own period and phase)
  and the sheen sweeps the title from 1.2 s for 0.8 s (a slanted band, 23 % white, only over the
  letters);
- m8: word k comes at 0.45 k and lives 1.8 s: it pops from 0.75 to 1.08 to 1 in 0.29 s, fades in
  0.115 s, climbs its own rise (42-55 px), sways 5 px and fades out 0.225 s. A word that has less
  than 1.5 s of the overlay left is not shown; one cut short by the end of the overlay fades 0.3 s;
- m12: the three dots come at 0.14 s + 0.155 s each (grow with an overshoot, bob 3 px), the cloud
  at 0.65 s: it unfurls from the dots' end in 0.35 s (overshoot 1.35), is opaque after 0.11 s
  (design: 0.10-0.12 s, so it is cream from its first frames, not grey), floats 7 px and sways 1.5
  degrees.

Nothing here puts text into an expression.
"""

import math
from collections.abc import Sequence

from vian_studio.rendering.chu_moi_opts import (
    EXIT_DRIFT_PX,
    FADE_OUT_MS,
    HOLD_MIN_MS,
    M6,
    M6_GLOSS_AT_MS,
    M6_GLOSS_MS,
    M8,
    M8_LIFE_MS,
    M8_STEP_MS,
    M12,
    M12_CLOUD_FADE_IN_MS,
)
from vian_studio.rendering.look_motion import (
    Shine,
    _n,
    _out_back,
    _out_cubic,
    _overlay,
    _p,
    _s,
    _source,
    shine_geq,
)
from vian_studio.rendering.text_looks_more import LookPiece
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds

NEW_LOOKS = (M6, M8, M12)
M6_TITLE_AT, M6_TITLE_MS = 130, 550
M6_HAND_AT, M6_HAND_MS = 580, 500
M6_STAR_AT = 220
M6_FADE_IN_MS = 280
M6_SHEEN = Shine(M6_GLOSS_AT_MS, M6_GLOSS_MS, 46, -0.46, 0.23)  # band half width, slant, peak
M8_POP_MS, M8_SETTLE_MS = 140, 150  # the demo's 0.14 s up, 0.15 s back
M8_FADE_IN_MS, M8_FADE_OUT_MS = 115, 225
M8_SWAY_PX = 5.0
M8_READ_MS = 1500  # a word is shown only if it has this much of the overlay (1.2 s to read + exit)
M12_DOT_AT, M12_DOT_STEP, M12_DOT_MS = 140, 155, 230
M12_CLOUD_AT_MS, M12_CLOUD_MS = 650, 350
M12_FLOAT_PX, M12_FLOAT_S, M12_SWAY_DEG = 7.0, 2.8, 1.5
M12_DOT_BOB_PX = 3.0


# ---- timing ------------------------------------------------------------------------------------
def entrance_ms_b(look: str, units: int) -> int:
    """How long the look takes to come in: m6 `units` 1 (a title) or 2 (a title and a hand line);
    m8 and m12 do not shrink their entrance (their shortest overlay covers it)."""
    if look == M6:
        return M6_TITLE_AT + M6_TITLE_MS if units < 2 else M6_HAND_AT + M6_HAND_MS
    if look == M8:
        return M8_STEP_MS * 3 + M8_POP_MS + M8_SETTLE_MS  # the first four words are in
    if look == M12:
        return M12_CLOUD_AT_MS + M12_CLOUD_MS
    raise ValueError(f"{look!r} is not a B1b look")


def min_overlay_ms_b(look: str, units: int, limits: Thresholds | None = None) -> int:
    """The shortest overlay for the look: m6 comes in, stands HOLD_MIN_MS and leaves; m8 and m12 are
    the design's 3.0 s and 2.8 s."""
    limits = limits or DEFAULT_THRESHOLDS
    if look == M8:
        return limits.m8_min_life_ms
    base = entrance_ms_b(look, units) + HOLD_MIN_MS + FADE_OUT_MS
    return max(base, limits.m12_min_life_ms) if look == M12 else base


def piece_starts_b(look: str, pieces: Sequence[LookPiece], factor: float) -> list[tuple[int, int]]:
    """(start, duration) in ms of every piece on the overlay's clock (the nominal ones: m8 also cuts
    a word short when the overlay ends)."""
    out: list[tuple[int, int]] = []
    for piece in pieces:
        if piece.kind == "scrim" and look != M8:
            at, dur = 0, 300
        elif look == M6 and piece.kind == "title":
            at, dur = M6_TITLE_AT, M6_TITLE_MS
        elif look == M6 and piece.kind == "hand":
            at, dur = M6_HAND_AT, M6_HAND_MS
        elif look == M6 and piece.kind == "star":
            at, dur = M6_STAR_AT, M6_FADE_IN_MS
        elif look == M6:  # the sheen
            at, dur = M6_GLOSS_AT_MS, M6_GLOSS_MS
        elif look == M8:
            at, dur = M8_STEP_MS * piece.order, M8_LIFE_MS
        elif piece.kind == "dot":
            at, dur = M12_DOT_AT + M12_DOT_STEP * piece.order, M12_DOT_MS
        else:  # the cloud
            at, dur = M12_CLOUD_AT_MS, M12_CLOUD_MS
        out.append((round(at * factor), max(1, round(dur * factor))))
    return out


def _factor(look: str, units: int, life_ms: int) -> float:
    room = life_ms - HOLD_MIN_MS - FADE_OUT_MS
    return max(0.2, min(1.0, room / entrance_ms_b(look, units)))


# ---- expressions -------------------------------------------------------------------------------
def pulse(period: float, phase: float, at_s: float, var: str = "t") -> str:
    """0..1..0, the glint's twinkle: 0.5 - 0.5 cos(2 pi ((t + at) / period + phase))."""
    return f"(0.5-0.5*cos(2*PI*(({var}+{_n(at_s)})/{_n(period)}+{_n(phase)})))"


def m8_pop(local: str = "t") -> str:
    """The size of a word of m8 `local` seconds after it came: 0.75 to 1.08 in 0.14 s, back to 1."""
    up = f"clip({local}/{_n(M8_POP_MS / 1000)},0,1)"
    down = f"clip(({local}-{_n(M8_POP_MS / 1000)})/{_n(M8_SETTLE_MS / 1000)},0,1)"
    smooth_up, smooth_down = f"(0.5-0.5*cos(PI*{up}))", f"(0.5-0.5*cos(PI*{down}))"
    return f"if(lt({local},{_n(M8_POP_MS / 1000)}),0.75+0.33*{smooth_up},1.08-0.08*{smooth_down})"


def _grow(width: int, height: int, k: str) -> str:
    return (
        f"scale=w='max(2,round({width}*{k}))':h='max(2,round({height}*{k}))':"
        "eval=frame:flags=lanczos"
    )


def _square(width: int, height: int) -> int:
    """The side of the square a `rotate` of this picture needs (its diagonal)."""
    return math.ceil(math.hypot(width, height)) + 2


# ---- the chains --------------------------------------------------------------------------------
def chains_b(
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
    """One chain and one overlay per picture of m6, m8 or m12 (in the order of `pieces`); returns
    them and the label of the last overlaid video (vlk<number>)."""
    units = 2 if any(p.kind == "hand" for p in pieces) else 1
    factor = 1.0 if look == M8 else _factor(look, units, life_ms)
    timing = piece_starts_b(look, pieces, factor)
    left, top = centre[0] - union[0] / 2, centre[1] - union[1] / 2
    exit_start = life_ms - FADE_OUT_MS
    plan: list[tuple[int, int, int]] = []  # (piece index, start, duration) of the ones that show
    for index, (at, dur) in enumerate(timing):
        piece = pieces[index]
        if look == M8:
            if life_ms - at < M8_READ_MS:
                continue
        elif piece.kind == "gloss":
            dur = min(dur, exit_start - at)
            if dur < 400:
                continue
        elif life_ms - at <= FADE_OUT_MS:
            continue
        plan.append((index, at, dur))
    chains: list[str] = []
    shown = head
    for rank, (index, at, dur) in enumerate(plan):
        piece, source = pieces[index], sources[index]
        is_last = rank == len(plan) - 1
        out = f"vlk{number}" if is_last else f"cm{number}_{rank}"
        life = life_ms - at
        if look == M8:
            life = min(life, M8_LIFE_MS)
        t0 = (start_ms + at) / 1000
        pcx, pcy = left + piece.x + piece.width / 2, top + piece.y + piece.height / 2
        steps, (width, height) = _source(source, life, fps, (piece.width, piece.height), scale)
        x = f"{_n(pcx * scale)}-overlay_w/2"
        y = f"{_n(pcy * scale)}-overlay_h/2"
        grown = _p("t", 0, dur / 1000)  # on the picture's own clock (scale, rotate)
        e = _out_cubic(_p("t", t0, dur / 1000))  # on the video's clock (the overlay position)
        fade_in = M6_FADE_IN_MS
        window: tuple[int, int] | None = None  # only the sheen: trim to this window of its life
        sink = True
        if piece.kind == "scrim" and look != M8:
            steps.append(f"fade=t=in:st=0:d={_s(300)}:alpha=1")
        elif look == M6:
            if piece.kind == "title":
                steps.append(_grow(width, height, f"(0.82+0.18*{_out_back(grown, 1.4)})"))
                y += f"+{_n(26 * scale)}*(1-{e})"
            elif piece.kind == "hand":
                y += f"+{_n(12 * scale)}*(1-{e})"
            elif piece.kind == "star":
                period, phase = piece.meta_value("period", 1.0), piece.meta_value("phase")
                twinkle = pulse(period, phase, at / 1000)
                steps.append(
                    "geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                    f"a='alpha(X,Y)*(0.58+0.42*{pulse(period, phase, at / 1000, 'T')})'"
                )
                side = _square(width, height)
                steps.append(f"rotate=a='(-7+16*{twinkle})*PI/180':c=none:ow={side}:oh={side}")
                steps.append(_grow(side, side, f"(0.44+0.56*{twinkle})"))
            else:  # the sheen
                window = (at, dur)
                sink = False
        elif look == M8:
            age = f"clip((t-{_n(t0)})/{_n(M8_LIFE_MS / 1000)},0,1)"
            sway = f"{_n(M8_SWAY_PX * scale)}*sin(PI*{age}+{_n(piece.order)})"
            rise = f"{_n(piece.meta_value('rise') * scale)}*{age}"
            steps.append(_grow(width, height, m8_pop()))
            x += f"+{sway}"
            y += f"-{rise}"
            fade_in = M8_FADE_IN_MS
            sink = False
        elif piece.kind == "dot":
            j = piece.order
            steps.append(_grow(width, height, f"max(0.02,{_out_back(grown, 1.4)})"))
            y += f"+{_n(M12_DOT_BOB_PX * scale)}*sin(3*(t-{_n(start_ms / 1000)})+{_n(0.7 * j)})"
            fade_in = 100
        else:  # the cloud
            side = _square(width, height)
            turn = f"2*(2*PI*((t+{_n(at / 1000)})-1)/{_n(M12_FLOAT_S)})+0.3"
            steps.append(
                f"rotate=a='{_n(M12_SWAY_DEG)}*sin({turn})*PI/180':c=none:ow={side}:oh={side}"
            )
            steps.append(_grow(side, side, f"max(0.02,{_out_back(grown, 1.35)})"))
            unfurl = _out_back(_p("t", t0, dur / 1000), 1.35)
            ax, ay = piece.meta_value("ax"), piece.meta_value("ay")
            x += f"+{_n(ax * scale)}*(1-{unfurl})"
            y += f"+{_n(ay * scale)}*(1-{unfurl})"
            since = f"(t-{_n(t0)}+{_n(at / 1000)}-1)"  # seconds since the overlay began, less 1
            y += f"+{_n(M12_FLOAT_PX * scale)}*sin(2*PI*{since}/{_n(M12_FLOAT_S)})"
            fade_in = M12_CLOUD_FADE_IN_MS
        label = f"pc{number}_{rank}"
        if window is not None:  # the sheen: only its window of the picture, painted by geq
            win_at, win_dur = window
            sheen = Shine(win_at, win_dur, M6_SHEEN.band, M6_SHEEN.slant, M6_SHEEN.peak)
            chains.append(
                ",".join(
                    [
                        *steps,
                        f"trim=start=0:duration={_s(win_dur)}",
                        "setpts=PTS-STARTPTS",
                        shine_geq(sheen, scale, win_dur, fps),
                        f"setpts=PTS+{_s(start_ms + win_at)}/TB[{label}]",
                    ]
                )
            )
            chains.append(_overlay(shown, label, out, x, y, last=is_last))
            shown = out
            continue
        if piece.kind != "scrim" or look == M8:  # an m8 patch comes and goes with its word
            steps.append(f"fade=t=in:st=0:d={_s(min(fade_in, dur))}:alpha=1")
        if look == M8:
            out_ms = M8_FADE_OUT_MS if life >= M8_LIFE_MS else FADE_OUT_MS
            out_ms = min(out_ms, life // 2)
            steps.append(f"fade=t=out:st={_s(life - out_ms)}:d={_s(out_ms)}:alpha=1")
        else:
            steps.append(f"fade=t=out:st={_s(life - FADE_OUT_MS)}:d={_s(FADE_OUT_MS)}:alpha=1")
        if sink:
            drift = _out_cubic(_p("t", (start_ms + exit_start) / 1000, FADE_OUT_MS / 1000))
            y += f"+{_n(EXIT_DRIFT_PX * scale)}*{drift}"
        chains.append(",".join([*steps, f"setpts=PTS+{_s(start_ms + at)}/TB[{label}]"]))
        chains.append(_overlay(shown, label, out, x, y, last=is_last))
        shown = out
    return chains, shown
