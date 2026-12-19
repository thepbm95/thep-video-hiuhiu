"""The motion of the chu-moi looks (B1): the entrance leaves room for the hold and the soft exit,
the flight of m9 is the same in Python and in the ffmpeg expression, its blur copies tile the
flight."""

import math

import pytest
from tests.helpers.drawexpr import evaluate

from vian_studio.rendering.chu_moi_opts import (
    EXIT_DRIFT_PX,
    FADE_OUT_MS,
    HOLD_MIN_MS,
    M9_BLUR_K,
    ChuMoiOpts,
)
from vian_studio.rendering.look_motion import OWN_MOTION
from vian_studio.rendering.look_motion_chu_moi import (
    FLY_PX,
    M9_FLY_MS,
    blur_level,
    blur_windows,
    entrance_factor,
    entrance_ms,
    fly_expression,
    fly_offset,
    min_overlay_ms,
    piece_starts,
)
from vian_studio.rendering.text_looks import LookRequest
from vian_studio.rendering.text_looks_chu_moi import chu_moi_pieces


def pieces_of(look: str, text: str):  # type: ignore[no-untyped-def]
    return chu_moi_pieces(LookRequest(look, (text,), opts=ChuMoiOpts()))


def test_every_look_moves_piece_by_piece() -> None:
    assert {OWN_MOTION[look] for look in ("m1", "m2", "m7", "m9")} == {"pieces"}


def test_the_soft_exit_is_between_a_quarter_and_a_third_of_a_second() -> None:
    assert 250 <= FADE_OUT_MS <= 350
    assert 10 <= EXIT_DRIFT_PX <= 16
    assert HOLD_MIN_MS >= 1200


@pytest.mark.parametrize("look", ("m1", "m2", "m7", "m9"))
@pytest.mark.parametrize("life_ms", (2_800, 3_500, 5_000, 8_000))
def test_the_entrance_ends_at_least_1_2_s_plus_the_exit_before_the_overlay_does(
    look: str, life_ms: int
) -> None:
    text = {"m1": "Bò nướng lá lốt", "m2": "Chả Tôm Cốm nóng hổi",
            "m7": "NGON TRÒN VỊ", "m9": "Giòn rụm!"}[look]  # fmt: skip
    pieces = pieces_of(look, text)
    units = len({p.order for p in pieces if p.kind in ("word", "script", "char", "fly")})
    factor = entrance_factor(look, units, life_ms)
    assert 0.2 <= factor <= 1.0
    starts = piece_starts(look, pieces, factor)
    last_end = max(at + dur for at, dur in starts)
    if look == "m9":  # the flight (not the damped settling, a few px) is what has to be over
        assert last_end <= life_ms - HOLD_MIN_MS + 500
    else:
        assert last_end <= life_ms - HOLD_MIN_MS - FADE_OUT_MS + 5
    if life_ms >= min_overlay_ms(look, units):
        assert factor == 1.0  # a long enough overlay keeps the times of the demos


def test_the_two_flying_words_start_one_after_the_other_each_with_all_its_copies() -> None:
    pieces = pieces_of("m9", "Giòn rụm!")
    starts = piece_starts("m9", pieces, 1.0)
    by_word: dict[int, set[int]] = {}
    for piece, (at, _) in zip(pieces, starts, strict=True):
        by_word.setdefault(piece.order, set()).add(at)
    assert by_word == {0: {120}, 1: {450}}  # the sharp and the blurred copies of a word agree


def test_the_demo_times_are_kept_for_a_long_overlay() -> None:
    pieces = pieces_of("m1", "Bò nướng lá lốt")
    words = [p for p in pieces if p.kind in ("word", "script")]
    starts = piece_starts("m1", pieces, 1.0)
    assert [starts[pieces.index(p)][0] for p in words] == [250, 630, 1010, 1390][: len(words)]
    assert entrance_ms("m7", 12) == 200 + 100 * 11 + 400
    assert min_overlay_ms("m9", 2) == 450 + 400 + 450 + 1200 + 300


def test_the_flight_comes_from_far_away_lands_and_settles() -> None:
    assert fly_offset(0) == -FLY_PX
    assert fly_offset(M9_FLY_MS / 1000) == pytest.approx(0, abs=1e-9)
    assert abs(fly_offset(M9_FLY_MS / 1000 + 0.05)) > 5  # it bounces ...
    assert abs(fly_offset(M9_FLY_MS / 1000 + 0.9)) < 1  # ... and the bounce dies away
    assert all(fly_offset(u / 100) <= 0 for u in range(0, 40))  # only from one side before landing


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_the_ffmpeg_expression_of_the_flight_is_the_python_flight(sign: float) -> None:
    expression = fly_expression(1.5, 0.5, sign)  # a word that starts at 1.5 s, frame scale 0.5
    assert "pow(" in expression and "exp(" in expression and "text" not in expression
    # the eager python evaluation cannot take pow of a negative base (ffmpeg's if skips it): the
    # branch that is not taken gets nan there, as in ffmpeg
    safe_pow = lambda a, b: math.pow(a, b) if a >= 0 else float("nan")  # noqa: E731
    expression = expression.replace("if(", "ffif(")
    for u in (0.02, 0.1, 0.25, 0.39, 0.41, 0.5, 0.8):
        value = evaluate(expression, t=1.5 + u, pow=safe_pow, ffif=lambda c, a, b: a if c else b)
        assert value == pytest.approx(0.5 * sign * fly_offset(u), abs=1e-3)


def test_the_blur_copies_tile_the_flight_and_the_fastest_is_the_blurriest() -> None:
    assert blur_level(0.03) == len(M9_BLUR_K)  # off screen and fastest
    assert blur_level(0.9) == 0  # settled: sharp
    levels = [blur_level(u / 200) for u in range(0, 80)]
    assert levels[0] >= levels[-1] and max(levels) == len(M9_BLUR_K)
    windows = blur_windows(0.85)
    covered = sum(b - a for ws in windows.values() for a, b in ws)
    assert 0.3 < covered < 0.85
    for level, ws in windows.items():
        assert 1 <= level <= len(M9_BLUR_K)
        for a, b in ws:
            assert 0 <= a < b <= 0.85
    flat = sorted(w for ws in windows.values() for w in ws)
    for (_, end), (start, _) in zip(flat, flat[1:], strict=False):
        assert start >= end - 1e-9  # no two copies at once
