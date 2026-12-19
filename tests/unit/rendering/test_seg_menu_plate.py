"""The plate fit of the menu effect (K3): synthetic pictures only, no model."""

import numpy as np
import pytest

from vian_studio.rendering import seg_menu_plate as plate

W, H = 1080, 1920


def _blank(grey: int = 28) -> np.ndarray:
    return np.full((H, W, 3), grey, np.uint8)


def _food(cx: int, cy: int, rx: int, ry: int) -> tuple[np.ndarray, np.ndarray]:
    """(a brown blob in the picture, its mask)."""
    import cv2

    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask, mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 127, b > 127
    return float((a & b).sum() / max(1, (a | b).sum()))


def _round_plate() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    rgb = _blank()
    truth = np.zeros((H, W), np.uint8)
    cv2.circle(truth, (540, 900), 330, 255, -1)
    rgb[truth > 0] = (238, 238, 232)
    mask, _ = _food(540, 900, 190, 170)
    rgb[mask > 0] = (150, 90, 40)
    return rgb, mask, truth


def _square_plate(tilt: float = 12.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    rgb = _blank()
    truth = np.zeros((H, W), np.uint8)
    box = cv2.boxPoints(((540.0, 960.0), (820.0, 540.0), tilt)).astype(np.int32)
    cv2.fillPoly(truth, [box], 255)
    rgb[truth > 0] = (236, 236, 230)
    mask, _ = _food(540, 960, 260, 150)
    rgb[mask > 0] = (160, 100, 50)
    return rgb, mask, truth


def test_a_round_plate_is_fitted_with_an_ellipse() -> None:
    rgb, food, truth = _round_plate()
    fit = plate.fit_plate(rgb, food)
    assert fit is not None and fit.kind == "ellipse"
    assert fit.score >= plate.PLATE_MIN_SCORE
    assert _iou(fit.mask((W, H)), truth) > 0.93


@pytest.mark.parametrize("tilt", [0.0, 12.0, -20.0])
def test_a_rectangular_plate_is_fitted_with_a_quad(tilt: float) -> None:
    rgb, food, truth = _square_plate(tilt)
    fit = plate.fit_plate(rgb, food)
    assert fit is not None and fit.kind == "quad"
    assert len(fit.outline) == 4
    assert _iou(fit.mask((W, H)), truth) > 0.9
    # the card picture is levelled by the tilt of the plate's sides (mod 90)
    assert abs(((fit.tilt - tilt) + 45) % 90 - 45) <= 3


def test_the_shape_with_the_better_edge_score_wins() -> None:
    rgb, food, _ = _round_plate()
    edges, strength, distance = plate._edges(rgb)
    points = plate.rim_candidates(food, edges, strength)
    ellipse = plate.fit_ellipse(points)
    assert ellipse is not None
    ellipse_score = plate.outline_score(plate._ellipse_outline(*ellipse), distance)
    _, quad_score, _ = plate._best_quad(rgb, food, distance)
    assert ellipse_score > quad_score + 0.2


def test_food_with_no_plate_is_not_given_one() -> None:
    mask, _ = _food(540, 900, 190, 170)
    rgb = _blank()
    rgb[mask > 0] = (150, 90, 40)
    assert plate.fit_plate(rgb, mask) is None  # nothing but the food's own edge


def test_a_busy_background_without_a_rim_is_not_a_plate() -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    mask, _ = _food(540, 900, 190, 170)
    rgb[mask > 0] = (150, 90, 40)
    assert plate.fit_plate(rgb, mask) is None


def test_a_shape_that_does_not_hold_the_food_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb, food, _ = _round_plate()
    far = plate.PlateFit(
        "ellipse", ((10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)), 0.9, 0.0
    )
    monkeypatch.setattr(plate, "fit_ellipse", lambda points: None)
    monkeypatch.setattr(
        plate, "_best_quad", lambda rgb, food, distance, min_area=0.0: (far.outline, 0.9, 0.0)
    )
    assert plate.fit_plate(rgb, food) is None


def test_the_mask_is_the_food_united_with_the_plate() -> None:
    rgb, food, truth = _round_plate()
    alpha, fit = plate.menu_mask(rgb, food)
    assert fit is not None and alpha.dtype == np.uint8 and alpha.shape == (H, W)
    assert _iou(alpha, truth) > 0.9  # the plate is in
    assert (alpha[food > 0] > 200).mean() > 0.99  # and so is all of the food
    only_food = plate.finish_mask(food)
    assert (alpha > 127).sum() > 1.4 * (only_food > 127).sum()


def test_with_no_plate_found_only_the_food_is_kept() -> None:
    mask, _ = _food(540, 900, 190, 170)
    rgb = _blank()
    rgb[mask > 0] = (150, 90, 40)
    alpha, fit = plate.menu_mask(rgb, mask)
    assert fit is None
    assert _iou(alpha, mask) > 0.93


def test_the_finish_keeps_the_biggest_piece_and_fills_holes() -> None:
    import cv2

    union = np.zeros((H, W), np.uint8)
    cv2.circle(union, (540, 900), 300, 255, -1)
    cv2.circle(union, (540, 900), 40, 0, -1)  # a hole
    cv2.circle(union, (100, 100), 50, 255, -1)  # a speck far away
    alpha = plate.finish_mask(union)
    assert alpha[900, 540] > 200 and alpha[100, 100] == 0


def test_a_mask_that_runs_off_the_frame_gets_round_corners() -> None:
    union = np.zeros((H, W), np.uint8)
    union[500:1500, 200:W] = 255  # touches the right edge
    alpha = plate.finish_mask(union)
    assert alpha[500, W - 1] < 128  # the corner at the frame's edge is rounded off
    assert alpha[1000, W - 1] > 200


def test_a_plate_in_perspective_is_a_quad_that_is_not_a_rectangle() -> None:
    import cv2

    rgb = _blank()
    truth = np.zeros((H, W), np.uint8)
    corners = np.array([(120, 520), (980, 470), (1040, 1420), (60, 1500)], np.int32)  # a trapezoid
    cv2.fillPoly(truth, [corners], 255)
    rgb[truth > 0] = (232, 232, 224)
    food, _ = _food(540, 1000, 260, 220)
    rgb[food > 0] = (160, 100, 50)
    fit = plate.fit_plate(rgb, food)
    assert fit is not None and fit.kind == "quad"
    assert _iou(fit.mask((W, H)), truth) > 0.9


def test_a_mask_that_already_holds_the_plate_is_kept_as_it_is() -> None:
    rgb, _, truth = _round_plate()  # the model cut the whole plate out with the food
    fit = plate.fit_plate(rgb, truth)
    assert fit is not None and fit.kind == "mask" and fit.score >= plate.PLATE_SELF_SCORE
    alpha, _ = plate.menu_mask(rgb, truth)
    assert _iou(alpha, truth) > 0.93


def test_stray_edges_far_from_the_dish_do_not_spoil_the_round_fit() -> None:
    import cv2

    rgb, food, truth = _round_plate()
    for x in range(0, W, 90):  # a stack of trays' edges along the top, within the search band
        cv2.line(rgb, (x, 330), (x + 60, 300), (220, 200, 180), 4)
    fit = plate.fit_plate(rgb, food)
    assert fit is not None and fit.kind == "ellipse"
    assert _iou(fit.mask((W, H)), truth) > 0.9


# ------------------------------------------------------------- a real spring-roll plate (fixture)
def _nem() -> tuple[np.ndarray, np.ndarray]:
    """The frozen frame of the spring-roll plate of the demo and the food mask the model made."""
    from pathlib import Path

    from PIL import Image

    folder = Path(__file__).parents[2] / "fixtures" / "seg_menu"
    if not (folder / "nem-rgb.jpg").is_file():  # a real photo: not shipped in this package
        pytest.skip("the real spring-roll plate photo is not in this package")
    rgb = np.asarray(Image.open(folder / "nem-rgb.jpg").convert("RGB"))
    food = np.asarray(Image.open(folder / "nem-food.png").convert("L"))
    return rgb, food


def test_a_square_plate_is_exactly_four_convex_corners() -> None:
    """The user's rule: a rectangular plate's outline has four corners, never a spike (the demo's
    plate had a fifth, sharp corner on its upper edge)."""
    import cv2

    rgb, food = _nem()
    fit = plate.fit_plate(rgb, food)
    assert fit is not None and fit.kind == "quad"
    assert len(fit.outline) == 4
    assert cv2.isContourConvex(np.asarray(fit.outline, np.float32).reshape(-1, 1, 2))
    shape = fit.mask((rgb.shape[1], rgb.shape[0])) > 127
    assert shape.sum() > 1.1 * (food > 127).sum()  # it is the plate, not the food again


def test_a_hull_of_five_corners_is_forced_to_four_by_extending_its_sides() -> None:
    five = ((0.0, 0.0), (100.0, 0.0), (130.0, 40.0), (100.0, 100.0), (0.0, 100.0))
    four = plate._force_quad(five)
    assert four is not None and len(four) == 4
    assert plate._area(four) >= plate._area(five)  # nothing of the hull is lost
    assert plate._force_quad(((0.0, 0.0), (10.0, 0.0), (5.0, 8.0))) is None  # three: no quad


def test_a_hull_that_cannot_be_made_a_quad_is_no_plate() -> None:
    """The neighbours of the only edge that lies on the picture's border run parallel (to a
    thousandth), so extending them never gives a corner worth having: exactly None, no quad (the
    old test accepted a quad as well, so it proved nothing)."""
    shape = ((4.0, 0.0), (1000.0, 0.0), (1001.0, 600.0), (500.0, 900.0), (3.0, 600.0))
    assert plate._force_quad(shape, (1080, 1920)) is None
    # while the same pentagon with a tilted pair is forced to four corners that hold it
    tilted = ((0.0, 0.0), (1000.0, 0.0), (1100.0, 600.0), (500.0, 900.0), (-100.0, 600.0))
    four = plate._force_quad(tilted, (1080, 1920))
    assert four is not None and len(four) == 4
    assert plate._area(four) >= plate._area(tilted)


def test_codex_c1_a_nearly_parallel_pair_is_not_extended_to_a_far_meeting_point() -> None:
    """review K3 C1: the pentagon's neighbours of the top edge meet at (800900, -800800000) on a
    1080x1920 picture (determinant 1 passed the old 1e-9 test): no quad, at once."""
    import time

    pentagon = ((100.0, 0.0), (900.0, 0.0), (899.0, 1001.0), (500.0, 1400.0), (99.0, 1000.0))
    started = time.perf_counter()
    assert plate._force_quad(pentagon, (W, H)) is None
    without_frame = plate._force_quad(pentagon)  # no frame: bounded by the polygon's own diagonal
    assert without_frame is None or all(
        np.isfinite(x) and abs(x) < 5000 and abs(y) < 5000 for x, y in without_frame
    )
    assert time.perf_counter() - started < 1.0


def test_codex_c1_a_meeting_point_is_never_past_a_picture_diagonal() -> None:
    """The extension of a side is bounded by the picture's diagonal; a moderate one still works."""
    far = ((100.0, 0.0), (900.0, 0.0), (850.0, 1000.0), (500.0, 1400.0), (150.0, 1000.0))
    four = plate._force_quad(far, (W, H))
    if four is not None:
        diagonal = float(np.hypot(W, H))
        assert all(
            np.isfinite(x) and np.isfinite(y) and abs(x) < 3 * diagonal and abs(y) < 3 * diagonal
            for x, y in four
        )
    four = plate._force_quad(
        ((0.0, 0.0), (100.0, 0.0), (130.0, 40.0), (100.0, 100.0), (0.0, 100.0)), (W, H)
    )
    assert four is not None and len(four) == 4


def test_codex_c1_scoring_an_outline_with_a_huge_side_allocates_nothing_big() -> None:
    """The number of samples is capped BEFORE they are made (an edge of 20 million pixels would
    otherwise be 5 million samples, a 200 million pixel one the whole RAM)."""
    import tracemalloc

    distance = np.full((H, W), 100.0, np.float32)
    huge = ((0.0, 0.0), (2.0e7, 0.0), (2.0e7, 800.0), (0.0, 800.0))
    tracemalloc.start()
    try:
        assert plate.outline_score(huge, distance) == 0.0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20_000_000
    nan = ((0.0, 0.0), (float("nan"), 0.0), (50.0, 800.0), (0.0, 800.0))
    assert plate.outline_score(nan, distance) == 0.0
    inf = ((0.0, 0.0), (float("inf"), 0.0), (50.0, 800.0), (0.0, 800.0))
    assert plate.outline_score(inf, distance) == 0.0


# ---------------------------------------------------------------- a round plate cut by the picture
def _cut_disc() -> np.ndarray:
    import cv2

    mask = np.zeros((H, W), np.uint8)
    cv2.circle(mask, (300, 900), 330, 255, -1)  # its left 30 px are outside the picture
    return mask


def test_a_round_plate_cut_flat_by_the_picture_is_trimmed_to_a_whole_ellipse() -> None:
    alpha = plate.finish_mask(_cut_disc())
    assert (alpha[:, 0] > 127).sum() > 200  # a flat cut along the left edge
    trimmed = plate.trim_clipped_round(alpha, 0.02)
    assert trimmed is not None
    ys, xs = np.nonzero(trimmed > 127)
    assert xs.min() >= 0.02 * W - 2 and ys.min() >= 0.02 * H - 2
    assert xs.max() <= W - 1 - 0.02 * W + 2
    # still a round plate: its box is nearly as high as it is wide, and it is full
    assert abs((xs.max() - xs.min()) - (ys.max() - ys.min())) < 40
    assert (trimmed > 127).sum() > 0.6 * (alpha > 127).sum()


def test_a_cut_that_is_not_round_is_left_as_it_is() -> None:
    square = np.zeros((H, W), np.uint8)
    square[600:1400, 0:700] = 255
    assert plate.trim_clipped_round(plate.finish_mask(square), 0.02) is None
    whole = plate.finish_mask(np.asarray(_round_plate()[2]))
    assert plate.trim_clipped_round(whole, 0.02) is None  # nothing to trim


# ------------------------------------------------------- a square plate cut by the picture
def test_a_quad_with_one_corner_outside_is_shrunk_toward_the_opposite_corner() -> None:
    quad = ((100.0, 200.0), (1300.0, 500.0), (900.0, 1500.0), (50.0, 1000.0))  # 2nd corner outside
    shrunk = plate.shrink_into_picture(quad, (W, H), 0.02)
    assert shrunk is not None and len(shrunk) == 4
    for x, y in shrunk:
        assert (
            0.02 * W - 1 <= x <= W - 1 - 0.02 * W + 1 and 0.02 * H - 1 <= y <= H - 1 - 0.02 * H + 1
        )
    assert shrunk[3] == quad[3]  # the opposite corner (index + 2 from the outside one) stays put
    # its sides keep their directions (a homothety)
    side = np.subtract(quad[1], quad[0]) / np.linalg.norm(np.subtract(quad[1], quad[0]))
    now = np.subtract(shrunk[1], shrunk[0]) / np.linalg.norm(np.subtract(shrunk[1], shrunk[0]))
    assert abs(float(np.dot(side, now))) > 0.999


def test_the_spring_roll_plate_cut_by_the_picture_is_trimmed_to_four_corners() -> None:
    rgb, food = _nem()
    alpha, fit = plate.menu_mask(rgb, food)
    assert fit is not None and fit.kind == "quad"
    trimmed = plate.trim_clipped_quad(alpha, fit.outline, 0.02)
    assert trimmed is not None
    ys, xs = np.nonzero(trimmed > 127)
    assert xs.max() <= W - 1 - 0.02 * W + 2 and xs.min() >= 0.02 * W - 2
    assert ys.max() <= H - 1 - 0.02 * H + 2
    assert (trimmed > 127).sum() > 0.6 * (alpha > 127).sum()  # most of the dish is kept
