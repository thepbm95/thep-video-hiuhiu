"""The plate under a dish, for the menu card (K3): the model (BiRefNet General Lite,
rendering/segmentation.py) cuts out the FOOD; the plate it sits on is not part of what it finds, so
the rim is added from geometry: an ELLIPSE or a QUAD (a spring-roll plate is a rectangle) fitted to
the rim edges of the frozen frame. Nothing here loads a model: it takes the food mask the
segmenter made.

How the rim is found (all numbers are the named constants below):
1. Rays leave the food's centre; on each ray the STRONGEST Canny edge that lies at least
   PLATE_MIN_GAP_PX past the food's edge and within PLATE_BAND_GROW of the food's size is a rim
   candidate (the strongest, so that a garnish line nearer the food does not win).
2. An ellipse is fitted to the candidates, the ones far from it are dropped, and it is fitted again
   (PLATE_ROBUST_ROUNDS); a quad is the best of the rectangles that the candidates' extents give at
   each tilt (PLATE_ANGLE_STEP) and at each trim of the extremes (PLATE_TRIMS).
3. (First of all: a food mask whose own outline already lies on an edge, PLATE_SELF_SCORE, holds the
   plate already: the model cut a bowl out with its rim, nothing is added, kind "mask".)
   Each shape is scored: the share of its outline (the part inside the frame) that lies within
   PLATE_EDGE_TOL_PX of a Canny edge. The better score wins; under PLATE_MIN_SCORE, or a shape that
   does not hold the food (PLATE_MIN_CONTAIN) or is no bigger than it (PLATE_MIN_GROWTH), is no
   plate: the dish keeps only its own mask (and the white border), warning k3_plate_fit_failed.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

PLATE_FIT_VERSION = 9  # bump when the fit changes: it is part of the cache key of the menu masks
FINISH_VERSION = 1  # bump when finish_mask changes (same reason)

CANNY_LOW, CANNY_HIGH = 50, 150
EDGE_BLUR_SIGMA = 1.6
PLATE_RAYS = 120
PLATE_MIN_GAP_PX = 14  # a rim edge lies at least this far past the food's edge
PLATE_BAND_GROW = 0.5  # ... and within this share of the food's larger side past it
PLATE_MIN_POINTS = 12
PLATE_ROBUST_ROUNDS = 4
PLATE_INLIER_FACTOR = 2.5  # residuals over this times the median are dropped
PLATE_ANGLE_STEP = 1.5  # degrees between the tilts tried for a quad
PLATE_LIGHT_VALUE = 130  # a plate is bright (HSV value over this; a tray is mostly under 100) ...
PLATE_LIGHT_SATURATION = 130  # ... and not strongly coloured (HSV saturation under this)
PLATE_MAX_CORNERS = (
    5  # the hull may have this many corners (the frame cut one off); then forced to four
)
PLATE_CLOSE_PX = 61  # gaps in the plate (garnish over its rim) are closed up to this size
PLATE_RIM_PX = 31  # the band inside the mask's edge that is looked at ...
PLATE_RIM_PALE_SHARE = 0.4  # ... must be this much pale (a plate's rim)
PLATE_ROUND_RESIDUAL = 0.05  # a cut plate is trimmed to an ellipse only if the free part fits one
PLATE_SELF_SCORE = 0.6  # a food mask whose own outline is this much on an edge, and no ellipse or
# quad fits better, already holds the plate (the model cut the bowl out with its rim)
PLATE_SAMPLE_STEP_PX = 4.0  # distance between outline samples when a shape is scored
PLATE_MAX_SAMPLES = 20_000  # an outline that would need more samples than this is no plate (it is
# counted BEFORE the samples are made: a side of 10^8 pixels must not allocate)
PLATE_MIN_SIN = 0.1  # two sides that are extended to meet cross at least at this sine (about 6 deg)
PLATE_MAX_EXTEND = 1.0  # a side is extended by at most this many picture diagonals
PLATE_EDGE_TOL_PX = 5.0
PLATE_MIN_SCORE = 0.55
PLATE_MIN_INSIDE = 0.4  # at least this share of the outline must be inside the frame to be scored
PLATE_MIN_CONTAIN = 0.85  # the plate holds at least this share of the food
PLATE_MIN_GROWTH = 1.1  # and is at least this much bigger than the food
PLATE_MAX_FRAME_SHARE = 0.9  # a "plate" that fills the frame is the table, not a plate
SOLID = 127  # a mask value over this is "in"

Kind = Literal["ellipse", "quad", "mask"]
Point = tuple[float, float]


@dataclass(frozen=True)
class PlateFit:
    kind: Kind
    outline: tuple[Point, ...]  # the closed outline (an ellipse as a 180-gon)
    score: float  # share of the outline on an edge (PLATE_EDGE_TOL_PX)
    tilt: float  # degrees (-90..90]: how far the quad's longest side is turned from the horizontal

    def mask(self, size: tuple[int, int]) -> np.ndarray:
        """The filled plate (uint8 0/255) in a picture of `size` = (width, height)."""
        import cv2

        shape = np.zeros((size[1], size[0]), np.uint8)
        polygon = np.rint(np.asarray(self.outline, np.float32) * 16).astype(np.int32)
        cv2.fillPoly(shape, [polygon.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_AA, shift=4)
        return shape


# ---------------------------------------------------------------------- edges and rim candidates
def _edges(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(edge pixels (bool), gradient strength, distance of every pixel to the nearest edge)."""
    import cv2

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey, (0, 0), EDGE_BLUR_SIGMA)
    edges = cv2.Canny(grey, CANNY_LOW, CANNY_HIGH) > 0
    flat = grey.astype(np.float32)
    strength = np.hypot(
        cv2.Sobel(flat, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3)
    )
    distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)
    return edges, np.asarray(strength), np.asarray(distance)


def rim_candidates(food: np.ndarray, edges: np.ndarray, strength: np.ndarray) -> np.ndarray:
    """One point (x, y) for each ray that found a rim edge: shape (n, 2), float32."""
    height, width = food.shape
    ys, xs = np.nonzero(food > SOLID)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    cx, cy = float(xs.mean()), float(ys.mean())
    size = float(max(np.ptp(xs), np.ptp(ys)) + 1)
    angles = np.linspace(0.0, 2 * math.pi, PLATE_RAYS, endpoint=False)
    radii = np.arange(0.0, math.hypot(width, height), 1.0)
    px = np.rint(cx + np.outer(np.cos(angles), radii)).astype(np.int64)
    py = np.rint(cy + np.outer(np.sin(angles), radii)).astype(np.int64)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    qx, qy = np.clip(px, 0, width - 1), np.clip(py, 0, height - 1)
    is_food = (food[qy, qx] > SOLID) & inside
    last_food = np.where(is_food.any(axis=1), (is_food * radii).max(axis=1), 0.0)
    near = radii[None, :] >= (last_food + PLATE_MIN_GAP_PX)[:, None]
    far = radii[None, :] <= (last_food + PLATE_BAND_GROW * size)[:, None]
    candidates = edges[qy, qx] & inside & near & far
    found: list[tuple[float, float]] = []
    for ray in range(PLATE_RAYS):
        if not candidates[ray].any():
            continue
        best = int(np.argmax(np.where(candidates[ray], strength[qy[ray], qx[ray]], -1.0)))
        found.append((float(px[ray, best]), float(py[ray, best])))
    return np.asarray(found, np.float32).reshape(-1, 2)


# ---------------------------------------------------------------------- shapes
def _ellipse_outline(centre: Point, axes: Point, angle: float) -> tuple[Point, ...]:
    theta = np.linspace(0.0, 2 * math.pi, 180, endpoint=False)
    t = math.radians(angle)
    u, v = axes[0] / 2 * np.cos(theta), axes[1] / 2 * np.sin(theta)
    xs = centre[0] + u * math.cos(t) - v * math.sin(t)
    ys = centre[1] + u * math.sin(t) + v * math.cos(t)
    return tuple(zip(xs.tolist(), ys.tolist(), strict=True))


def fit_ellipse(points: np.ndarray) -> tuple[Point, Point, float] | None:
    """A robust ellipse (centre, axes, angle) through the rim candidates, or None."""
    import cv2

    pts = points
    ellipse = None
    for _ in range(PLATE_ROBUST_ROUNDS):
        if len(pts) < PLATE_MIN_POINTS:
            return None
        ellipse = cv2.fitEllipse(pts.reshape(-1, 1, 2))
        (cx, cy), (a, b), angle = ellipse
        if min(a, b) < 2:
            return None
        t = math.radians(angle)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u = (dx * math.cos(t) + dy * math.sin(t)) / (a / 2)
        v = (-dx * math.sin(t) + dy * math.cos(t)) / (b / 2)
        residual = np.abs(np.sqrt(u * u + v * v) - 1.0)
        pts = pts[residual < max(float(np.median(residual)) * PLATE_INLIER_FACTOR, 0.02)]
    if ellipse is None:
        return None
    (cx, cy), (a, b), angle = ellipse
    return (float(cx), float(cy)), (float(a), float(b)), float(angle)


def outline_score(outline: tuple[Point, ...], distance: np.ndarray) -> float:
    """The share of the outline (inside the frame) within PLATE_EDGE_TOL_PX of an edge; 0 when too
    little of it is inside the frame to say."""
    height, width = distance.shape
    ring = np.asarray([*outline, outline[0]], np.float64)
    if not np.isfinite(ring).all():
        return 0.0
    lengths = np.hypot(*(ring[1:] - ring[:-1]).T)
    counts = np.maximum(2, (lengths / PLATE_SAMPLE_STEP_PX).astype(np.int64))
    if int(counts.sum()) > PLATE_MAX_SAMPLES:  # decided before anything is allocated
        return 0.0
    parts = []
    for start, end, count in zip(ring[:-1], ring[1:], counts, strict=True):
        t = np.linspace(0.0, 1.0, int(count), endpoint=False)[:, None]
        parts.append(start + (end - start) * t)
    samples = np.concatenate(parts)
    x, y = np.rint(samples[:, 0]).astype(np.int64), np.rint(samples[:, 1]).astype(np.int64)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if inside.sum() < PLATE_MIN_INSIDE * len(samples) or inside.sum() < 8:
        return 0.0
    return float((distance[y[inside], x[inside]] <= PLATE_EDGE_TOL_PX).mean())


def _pale(hsv: np.ndarray) -> np.ndarray:
    """The pixels of a plate: bright and not strongly coloured (uint8 0/1)."""
    return np.asarray(
        ((hsv[:, :, 2] > PLATE_LIGHT_VALUE) & (hsv[:, :, 1] < PLATE_LIGHT_SATURATION)).astype(
            np.uint8
        )
    )


def _on_border(a: np.ndarray, b: np.ndarray, frame: tuple[int, int]) -> bool:
    """Both ends of the edge lie on the same side of the picture (the frame cut the hull there)."""
    width, height = frame
    return bool(
        (a[0] <= 1 and b[0] <= 1)
        or (a[0] >= width - 2 and b[0] >= width - 2)
        or (a[1] <= 1 and b[1] <= 1)
        or (a[1] >= height - 2 and b[1] >= height - 2)
    )


def _force_quad(
    polygon: tuple[Point, ...], frame: tuple[int, int] | None = None
) -> tuple[Point, ...] | None:
    """A convex polygon as exactly FOUR corners, by dropping the edge whose two neighbours, run on,
    meet closest (the least area added; first the edges that run along the picture's border, which
    are only where the frame cut the plate off), until four are left: a rectangular plate has four
    corners, and the extra ones of its hull are where the frame cut one off (its corner then lies
    outside the picture). None when there are fewer than four, or no edge can be dropped
    (neighbours that never meet on the outside)."""
    points = [np.asarray(p, np.float64) for p in polygon]
    if len(points) < 4:
        return None
    if frame is not None:
        diagonal = math.hypot(*frame)
    else:
        spread = np.ptp(np.asarray(points), axis=0)
        diagonal = math.hypot(float(spread[0]), float(spread[1]))
    limit = PLATE_MAX_EXTEND * diagonal
    while len(points) > 4:
        count = len(points)
        signed = sum(
            points[k][0] * points[(k + 1) % count][1] - points[(k + 1) % count][0] * points[k][1]
            for k in range(count)
        )
        side = 1.0 if signed > 0 else -1.0  # which side of an edge is the inside
        best: tuple[float, int, np.ndarray] | None = None
        on_border = [
            k
            for k in range(count)
            if frame is not None and _on_border(points[k], points[(k + 1) % count], frame)
        ]
        for k in on_border or range(count):
            before, first = points[k - 1], points[k]
            second, after = points[(k + 1) % count], points[(k + 2) % count]
            along_a, along_b = first - before, after - second
            length_a, length_b = float(np.hypot(*along_a)), float(np.hypot(*along_b))
            if length_a < 1e-9 or length_b < 1e-9:
                continue
            matrix = np.array([along_a, along_b]).T
            # the sine between the two sides: a near-parallel pair meets far away, or never
            if abs(float(np.linalg.det(matrix))) / (length_a * length_b) < PLATE_MIN_SIN:
                continue
            reach_a, reach_b = np.linalg.solve(matrix, second - first)
            # the neighbours meet beyond the dropped edge: ahead of the first, behind the second
            if reach_a <= 0 or reach_b <= 0:
                continue
            if not (math.isfinite(reach_a) and math.isfinite(reach_b)):
                continue
            if reach_a * length_a > limit or reach_b * length_b > limit:
                continue  # a side is run on by more than the picture is wide
            meet = first + reach_a * along_a
            cross = (second[0] - first[0]) * (meet[1] - first[1]) - (second[1] - first[1]) * (
                meet[0] - first[0]
            )
            if cross * side >= 0:  # not outside the edge: it would cut the polygon
                continue
            added = abs(cross) / 2
            if best is None or added < best[0]:
                best = (added, k, meet)
        if best is None:
            return None
        _, k, meet = best
        points[k] = meet
        del points[(k + 1) % count]
    return tuple((float(p[0]), float(p[1])) for p in points)


def _long_side_tilt(corners: tuple[Point, ...]) -> float:
    """The turn (degrees, -90..90) of the quadrilateral's longest side from the horizontal,
    clockwise in the picture: turned back by it, the plate lies long side across."""
    ring = np.asarray([*corners, corners[0]], np.float64)
    edges = ring[1:] - ring[:-1]
    longest = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    angle = math.degrees(math.atan2(longest[1], longest[0]))
    angle = (angle + 90) % 180 - 90  # a line has no direction: -90 < angle <= 90
    return float(angle)


def _area(outline: tuple[Point, ...]) -> float:
    xs, ys = np.asarray(outline, np.float64).T
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2)


def _best_quad(
    rgb: np.ndarray, food: np.ndarray, distance: np.ndarray, min_area: float = 0.0
) -> tuple[tuple[Point, ...], float, float]:
    """A quadrilateral (not only a rectangle: a plate in a photo is a trapezoid) round the food:
    the light, unsaturated pixels (PLATE_LIGHT_VALUE, PLATE_LIGHT_SATURATION) that touch the food
    are grown into one piece (closed by PLATE_CLOSE_PX), their convex hull is simplified to four
    corners, and the result is scored on the edges like the ellipse. (corners, score, tilt of its
    longer sides); () when no such quadrilateral (or under `min_area`)."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    light = _pale(hsv)
    light = np.asarray(cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    seed = (food > SOLID).astype(np.uint8)
    count, labels, _, _ = cv2.connectedComponentsWithStats(np.maximum(seed, light), connectivity=8)
    touching = np.unique(labels[seed > 0])
    grown = np.isin(labels, touching[touching > 0]).astype(np.uint8)
    closed = np.asarray(cv2.morphologyEx(grown, cv2.MORPH_CLOSE, _ellipse_kernel(PLATE_CLOSE_PX)))
    grown = _fill_holes(_keep_main(closed))
    points = cv2.findNonZero(grown)
    if points is None:
        return (), 0.0, 0.0
    hull = cv2.convexHull(points)
    perimeter = cv2.arcLength(hull, True)
    corners_px = None
    for share in np.arange(0.01, 0.15, 0.005):
        approx = cv2.approxPolyDP(hull, share * perimeter, True)
        if len(approx) <= PLATE_MAX_CORNERS:
            corners_px = approx[:, 0, :] if len(approx) >= 4 else None
            break
    if corners_px is None:
        return (), 0.0, 0.0
    forced = _force_quad(
        tuple((float(x), float(y)) for x, y in corners_px), (rgb.shape[1], rgb.shape[0])
    )
    if forced is None:  # no four convex corners: this is no rectangular plate
        return (), 0.0, 0.0
    corners = forced
    if _area(corners) < min_area:
        return (), 0.0, 0.0
    return corners, outline_score(corners, distance), _long_side_tilt(corners)


def _own_outline(rgb: np.ndarray, food: np.ndarray, distance: np.ndarray) -> PlateFit | None:
    """The food mask's own outline as a "mask" fit when it already lies on an edge (score at least
    PLATE_SELF_SCORE) and the band just inside it is mostly pale (PLATE_RIM_PALE_SHARE: a plate's
    rim): the model cut out the plate with the dish, nothing is to be added. A food blob with no
    plate round it has an outline on an edge too, but a coloured one."""
    import cv2

    solid = (food > SOLID).astype(np.uint8)
    rim = solid.astype(bool) & ~cv2.erode(solid, _ellipse_kernel(PLATE_RIM_PX)).astype(bool)
    if not rim.any():
        return None
    pale = _pale(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)).astype(bool)
    if float(pale[rim].mean()) < PLATE_RIM_PALE_SHARE:
        return None

    contours, _ = cv2.findContours(
        (food > SOLID).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(biggest, 2.0, True)[:, 0, :]
    if len(polygon) < 3:
        return None
    outline = tuple((float(x), float(y)) for x, y in polygon)
    score = outline_score(outline, distance)
    return PlateFit("mask", outline, score, 0.0) if score >= PLATE_SELF_SCORE else None


def fit_plate(rgb: np.ndarray, food: np.ndarray) -> PlateFit | None:
    """The plate under `food` (uint8 mask, same size as `rgb`, the frozen frame): the mask itself
    when it already holds the plate, else an ellipse or a quad, whichever has the better edge
    score; None when neither is a plate (see the module)."""
    food_solid = food > SOLID
    food_area = int(food_solid.sum())
    if food_area == 0:
        return None
    edges, strength, distance = _edges(rgb)
    own = _own_outline(rgb, food, distance)
    points = rim_candidates(food, edges, strength)
    if len(points) < PLATE_MIN_POINTS:
        return own
    options: list[PlateFit] = []
    ellipse = fit_ellipse(points)
    if ellipse is not None:
        outline = _ellipse_outline(*ellipse)
        options.append(PlateFit("ellipse", outline, outline_score(outline, distance), 0.0))
    corners, score, tilt = _best_quad(rgb, food, distance, PLATE_MIN_GROWTH * food_area)
    if corners:
        options.append(PlateFit("quad", corners, score, tilt))
    size = (food.shape[1], food.shape[0])
    for fit in sorted(options, key=lambda option: -option.score):
        if fit.score < PLATE_MIN_SCORE:
            return own
        shape = fit.mask(size) > SOLID
        area = int(shape.sum())
        held = int((shape & food_solid).sum())
        if (
            held >= PLATE_MIN_CONTAIN * food_area
            and area >= PLATE_MIN_GROWTH * food_area
            and area <= PLATE_MAX_FRAME_SHARE * shape.size
        ):
            return fit
    return own


# ---------------------------------------------------------------------- the dish's mask
def _keep_main(binary: np.ndarray) -> np.ndarray:
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 2:
        return binary
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.asarray((labels == keep).astype(np.uint8))


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    import cv2

    height, width = binary.shape
    flood = (1 - binary).astype(np.uint8)
    work = np.zeros((height + 2, width + 2), np.uint8)
    for seed in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)):
        if flood[seed[1], seed[0]] == 1:
            cv2.floodFill(flood, work, seed, 2)
    return np.asarray(np.where(flood == 1, 1, binary).astype(np.uint8))


def _ellipse_kernel(size: int) -> np.ndarray:
    import cv2

    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def finish_mask(union: np.ndarray) -> np.ndarray:
    """The union of food and plate (uint8 0/255) as the alpha of the cut-out (uint8): the biggest
    piece only, small gaps closed, holes filled, specks and spurs opened, the edge rounded, drawn in
    3 px (no dark rim from the tray), the corners rounded where it meets the frame, softened."""
    import cv2

    binary = _keep_main((union > SOLID).astype(np.uint8))
    if not binary.any():
        return np.zeros_like(union)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _ellipse_kernel(25))
    binary = _fill_holes(binary)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _ellipse_kernel(9))
    binary = _keep_main(binary)
    binary = (cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 7) > 0.5).astype(np.uint8)
    binary = cv2.erode(binary, _ellipse_kernel(7))
    height, width = binary.shape
    if binary[:3].any() or binary[-3:].any() or binary[:, :3].any() or binary[:, -3:].any():
        pad = 80  # zeros past the frame, then an opening: the corners at the frame's edge round off
        padded = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        padded = cv2.morphologyEx(padded, cv2.MORPH_OPEN, _ellipse_kernel(61))
        binary = _keep_main(np.asarray(padded[pad : pad + height, pad : pad + width]))
    alpha = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 1.3)
    return np.asarray(np.rint(np.clip(alpha, 0.0, 1.0) * 255), dtype=np.uint8)


def trim_clipped_round(alpha: np.ndarray, margin_share: float) -> np.ndarray | None:
    """A round plate cut flat by the edge of the picture, made a whole ellipse: the ellipse that
    fits the part of its outline that is free of the edge (PLATE_ROUND_RESIDUAL: it must be round),
    shrunk about its centre until it lies `margin_share` of the picture inside every side; the
    cut-out is what lies inside it. None when the cut-out is not near an edge, most of its outline
    is on the edge, or what is free is not an ellipse (a rectangle cut by the frame stays cut)."""
    import cv2

    height, width = alpha.shape
    solid = (alpha > SOLID).astype(np.uint8)
    if not solid.any():
        return None
    ys, xs = np.nonzero(solid)
    left, top = margin_share * width, margin_share * height
    if (
        xs.min() >= left
        and ys.min() >= top
        and xs.max() <= width - 1 - left
        and (ys.max() <= height - 1 - top)
    ):
        return None
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    free = points[
        (points[:, 0] > 3)
        & (points[:, 0] < width - 4)
        & (points[:, 1] > 3)
        & (points[:, 1] < height - 4)
    ]
    if len(free) < 0.5 * len(points) or len(free) < PLATE_MIN_POINTS:
        return None
    (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(free.reshape(-1, 1, 2))
    t = math.radians(angle)
    dx, dy = free[:, 0] - cx, free[:, 1] - cy
    u = (dx * math.cos(t) + dy * math.sin(t)) / (axis_a / 2)
    v = (-dx * math.sin(t) + dy * math.cos(t)) / (axis_b / 2)
    if float(np.abs(np.sqrt(u * u + v * v) - 1.0).mean()) > PLATE_ROUND_RESIDUAL:
        return None

    def inside(scale: float) -> bool:
        ring = np.asarray(_ellipse_outline((cx, cy), (axis_a * scale, axis_b * scale), angle))
        return bool(
            ring[:, 0].min() >= left
            and ring[:, 0].max() <= width - 1 - left
            and ring[:, 1].min() >= top
            and ring[:, 1].max() <= height - 1 - top
        )

    low, high = 0.3, 1.0
    if not inside(low):
        return None
    for _ in range(18):
        middle = (low + high) / 2
        low, high = (middle, high) if inside(middle) else (low, middle)
    ring = _ellipse_outline((cx, cy), (axis_a * low, axis_b * low), angle)
    shape = PlateFit("ellipse", ring, 1.0, 0.0).mask((width, height)).astype(np.float32) / 255.0
    return np.asarray(np.rint(alpha.astype(np.float32) * shape), dtype=np.uint8)


def shrink_into_picture(
    outline: tuple[Point, ...], size: tuple[int, int], margin_share: float
) -> tuple[Point, ...] | None:
    """A four-cornered plate with a corner outside the picture (or closer than `margin_share` of it
    to a side) as the same four-cornered shape, smaller, inside: a homothety about the corner
    opposite the one that is out (the two sides that meet there keep their place), or about the
    centre when several corners are out. None when no shrinking (down to 0.3) brings it inside."""
    width, height = size
    left, top = margin_share * width, margin_share * height
    right, bottom = width - 1 - left, height - 1 - top
    points = np.asarray(outline, np.float64)

    def inside(shape: np.ndarray) -> bool:
        return bool(
            shape[:, 0].min() >= left - 1e-6
            and shape[:, 0].max() <= right + 1e-6
            and shape[:, 1].min() >= top - 1e-6
            and shape[:, 1].max() <= bottom + 1e-6
        )

    if inside(points):
        return outline
    out = [i for i, (x, y) in enumerate(points) if not (left <= x <= right and top <= y <= bottom)]
    fixed = points[(out[0] + 2) % len(points)] if len(out) == 1 else points.mean(axis=0)
    low, high = 0.3, 1.0
    if not inside(fixed + low * (points - fixed)):
        return None
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if inside(fixed + middle * (points - fixed)) else (low, middle)
    shrunk = fixed + low * (points - fixed)
    return tuple((float(x), float(y)) for x, y in shrunk)


def trim_clipped_quad(
    alpha: np.ndarray, outline: tuple[Point, ...], margin_share: float
) -> np.ndarray | None:
    """A rectangular plate cut flat by the picture's edge, made a whole four-cornered plate: the
    cut-out inside `outline` shrunk by shrink_into_picture. None when it is not near an edge, or
    cannot be shrunk inside."""
    height, width = alpha.shape
    ys, xs = np.nonzero(alpha > SOLID)
    if len(xs) == 0:
        return None
    left, top = margin_share * width, margin_share * height
    if (
        xs.min() >= left
        and ys.min() >= top
        and xs.max() <= width - 1 - left
        and ys.max() <= height - 1 - top
    ):
        return None
    shrunk = shrink_into_picture(outline, (width, height), margin_share)
    if shrunk is None:
        return None
    shape = PlateFit("quad", shrunk, 1.0, 0.0).mask((width, height)).astype(np.float32) / 255.0
    return np.asarray(np.rint(alpha.astype(np.float32) * shape), dtype=np.uint8)


def menu_mask(rgb: np.ndarray, food: np.ndarray) -> tuple[np.ndarray, PlateFit | None]:
    """(the alpha of the dish with its plate (uint8), the plate fit or None): the FOOD mask the
    model made, united with the plate's shape. No plate found: the food alone, finished."""
    fit = fit_plate(rgb, food)
    union = food.copy()
    if fit is not None:
        union = np.maximum(union, fit.mask((food.shape[1], food.shape[0])))
    return finish_mask(union), fit
