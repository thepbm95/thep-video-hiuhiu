"""The first drawing of the `zoom` transition: ONE xfade expression evaluated per pixel.

Slow (about 10 s for the 9 frames of a 0.3 s overlap at 1080x1920: FFmpeg's expression
interpreter runs it for every sample of every plane), so the studio draws the same picture with
per-frame `perspective` + a per-frame crossfade mask instead (`cgi_transitions.zoom_blend`).
This stays as the reference the tests compare the studio's frames with: out grows to
1 + the level's `out` gain while it crossfades (smoothstep over the level's mix window) into the
incoming picture, which settles from 1 + its `into` gain (levels: `REFERENCE_LEVELS` below).
No st()/ld(): they share one slot table between FFmpeg's slice threads and draw noise."""

from typing import NamedTuple


class ReferenceLevel(NamedTuple):
    out: float
    into: float
    mix_from: float
    mix_to: float


# The numbers written out here ON PURPOSE, not read from `cgi_transitions.ZOOM_LEVELS`: a wrong
# edit of the studio's table must make the tests fail, not move their expectations with it
# (tests/unit/rendering/test_zoom_transition.py pins the table to these).
REFERENCE_LEVELS: dict[str, ReferenceLevel] = {
    "nhe": ReferenceLevel(out=0.5, into=0.25, mix_from=0.2, mix_to=0.8),
    "manh": ReferenceLevel(out=1.5, into=0.4, mix_from=0.45, mix_to=0.95),
}


def reference_expression(strength: str = "nhe") -> str:
    level = REFERENCE_LEVELS[strength]
    done = "(1-P)"  # xfade's P runs 1 -> 0 over the transition
    zoom_a = f"(1+{level.out:g}*{done}*{done})"
    zoom_b = f"(1+{level.into:g}*P*P)"
    ramp = f"clip(({done}-{level.mix_from:g})/{level.mix_to - level.mix_from:g},0,1)"
    mix = f"({ramp}*{ramp}*(3-2*{ramp}))"

    def centred(zoom: str) -> tuple[str, str]:
        return f"(W/2+(X-W/2)/{zoom})", f"(H/2+(Y-H/2)/{zoom})"

    ax, ay = centred(zoom_a)
    bx, by = centred(zoom_b)

    def plane(n: int) -> str:
        return f"a{n}({ax},{ay})*(1-{mix})+b{n}({bx},{by})*{mix}"

    # plane 3 is alpha (yuva): the same mix of the two alphas, never a colour plane
    return (
        f"if(eq(PLANE,0),{plane(0)},if(eq(PLANE,1),{plane(1)},"
        f"if(eq(PLANE,2),{plane(2)},{plane(3)})))"
    )


def reference_option(strength: str = "nhe") -> str:
    """The value of xfade's `transition=` option."""
    return f"custom:expr='{reference_expression(strength)}'"
