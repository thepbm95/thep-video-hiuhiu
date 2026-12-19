"""The menu drawn by FFmpeg from still pictures and expressions of the time (seg_menu.MenuScene)
against what the first version drew frame by frame in Python.

The references in tests/fixtures/seg_menu were taken from that first version BEFORE the change
(the same synthetic dish and plate as test_seg_menu._animation, stops at frames 0, 60 and 120):
layer-gNNN.png is its picture layer at frame NNN over mid grey (128), half size; glass-gNNN.png
is its glass mask (half size); ramp.json how far its wash had come (0..255).

Thresholds (the new picture is not the same bytes: FFmpeg scales and turns with bilinear
filters, rounds positions to whole pixels, and fades the border linearly):
LAYER_MEAN = 2.5 grey levels on average over the picture (LAYER_MEAN_SLIDING = 3.5 while the
cards slide and the glass changes tint: there FFmpeg fades the tints linearly, the first version
eased them out), and no more than LAYER_BAD_SHARE = 0.8 %
of its pixels off by more than 60 levels; GLASS_MEAN = 3 levels; RAMP_TOL = 6 levels of 255."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.helpers.media_factory import ffmpeg_binary
from tests.unit.rendering.test_seg_menu import FPS, _animation

from vian_studio.media.ffmpeg import IMAGE_INPUT_ARGS

FIXTURES = Path(__file__).parents[2] / "fixtures" / "seg_menu"
MARKS = (2, 10, 22, 40, 70, 90, 130, 150, 170, 200)
FRAMES = 240
SIZE = (540, 960)
LAYER_MEAN = 2.5
LAYER_MEAN_SLIDING = 3.5
SLIDING = range(125, 141)  # frames in which the cards slide and the tint changes
LAYER_BAD_SHARE = 0.008
LAYER_BAD_LEVEL = 60
GLASS_MEAN = 3.0
RAMP_TOL = 6


def _run(
    tmp: Path,
    graph: list[str],
    extra_inputs: list[str],
    names_files: dict[str, bytes],
    pix: str,
    shape: tuple[int, int] = SIZE,
) -> np.ndarray:
    """The frames at MARKS of the stream [out] as an array (n, h, w, channels); `shape` is the
    (width, height) of the stream."""
    for name, data in names_files.items():
        (tmp / name).write_bytes(data)
    pick = "+".join(f"eq(n\\,{n})" for n in MARKS)
    full = ";".join([*graph, f"[out]select='{pick}'[sel]"])
    argv = [
        ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x808080:s={SIZE[0]}x{SIZE[1]}:r={FPS}:d={FRAMES / FPS}",
        *extra_inputs, "-filter_complex", full, "-map", "[sel]", "-fps_mode", "passthrough",
        "-pix_fmt", pix, "-f", "rawvideo", "-",
    ]  # fmt: skip
    raw = subprocess.run(argv, cwd=tmp, capture_output=True, timeout=300)
    assert raw.returncode == 0, raw.stderr.decode("utf-8", "replace")[-1500:]
    channels = 3 if pix == "rgb24" else 1
    return np.frombuffer(raw.stdout, np.uint8).reshape(len(MARKS), shape[1], shape[0], channels)


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> dict[str, np.ndarray]:
    tmp = tmp_path_factory.mktemp("menu_ref")
    scene, _ = _animation()
    files = dict(scene.pictures())
    from vian_studio.rendering.seg_text import png_bytes

    staged = {name: png_bytes(image) for name, image in files.items()}
    inputs: list[str] = []
    for name in scene.names():
        inputs += [*IMAGE_INPUT_ARGS, "-i", name]
    layer = _run(
        tmp,
        ["[0:v:0]format=yuv420p[bg]", *scene.sprite_chains("bg", "out", 1, FPS, SIZE, FRAMES)],
        inputs, staged, "rgb24",
    )  # fmt: skip
    glass = _run(
        tmp,
        [*scene.glass_chains("gm", 1, FPS, SIZE, FRAMES), "[gm]null[out]"],
        inputs,
        staged,
        "gray",
        (SIZE[0] // 2, SIZE[1] // 2),
    )
    ramp = _run(
        tmp, [scene.ramp_chain("rp", FPS, FRAMES), "[rp]null[out]"], [], {}, "gray", (16, 16)
    )
    return {"layer": layer, "glass": glass, "ramp": ramp}


@pytest.mark.parametrize("index", range(len(MARKS)))
def test_the_layer_is_what_the_first_version_drew(drawn: dict[str, np.ndarray], index: int) -> None:
    reference = np.asarray(Image.open(FIXTURES / f"layer-g{MARKS[index]:03d}.png").convert("RGB"))
    diff = np.abs(drawn["layer"][index].astype(int) - reference.astype(int))
    limit = LAYER_MEAN_SLIDING if MARKS[index] in SLIDING else LAYER_MEAN
    assert diff.mean() < limit, (MARKS[index], diff.mean())
    assert (diff.max(axis=2) > LAYER_BAD_LEVEL).mean() < LAYER_BAD_SHARE, MARKS[index]


@pytest.mark.parametrize("index", range(len(MARKS)))
def test_the_glass_is_where_the_first_version_had_it(
    drawn: dict[str, np.ndarray], index: int
) -> None:
    reference = np.asarray(Image.open(FIXTURES / f"glass-g{MARKS[index]:03d}.png").convert("L"))
    import cv2

    ours = cv2.resize(drawn["glass"][index][..., 0], SIZE, interpolation=cv2.INTER_LINEAR)
    diff = np.abs(ours.astype(int) - reference.astype(int))
    assert diff.mean() < GLASS_MEAN, (MARKS[index], diff.mean())


def test_the_wash_comes_in_as_it_did(drawn: dict[str, np.ndarray]) -> None:
    wanted = json.loads((FIXTURES / "ramp.json").read_text())
    for index, mark in enumerate(MARKS):
        got = int(drawn["ramp"][index].mean())
        assert abs(got - wanted[str(mark)]) <= RAMP_TOL, (mark, got, wanted[str(mark)])
