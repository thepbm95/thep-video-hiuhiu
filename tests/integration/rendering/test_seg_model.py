"""The real model (rembg + BiRefNet General Lite) cuts a picture out. Skipped without the optional
extra `seg` (uv sync --inexact --extra seg) and without the model file already on this machine:
the test never downloads the 224 MB file. Point VIAN_TEST_REMBG_HOME at a folder that holds
models/birefnet-general-lite/birefnet-general-lite.onnx to run it (docs/models-birefnet.md)."""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vian_studio.config import Settings
from vian_studio.rendering import segmentation

MODEL_FILE = Path("models") / "birefnet-general-lite" / "birefnet-general-lite.onnx"
HOME = os.environ.get("VIAN_TEST_REMBG_HOME", "")

pytestmark = [
    pytest.mark.skipif(segmentation.extra_missing() is not None, reason="extra seg not installed"),
    pytest.mark.skipif(
        not HOME or not (Path(HOME) / MODEL_FILE).is_file(),
        reason="the BiRefNet model file is not on this machine (VIAN_TEST_REMBG_HOME)",
    ),
]


def test_the_real_model_cuts_a_bright_object_from_a_plain_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REMBG_HOME", str(tmp_path / "not-this-one"))  # the setting wins
    settings = Settings(
        _env_file=None,
        data_root=tmp_path / "data",
        seg_enabled=True,
        seg_min_available_gb=0,
        seg_model_dir=Path(HOME),
    )
    assert segmentation.unavailable(settings) is None
    picture = Image.new("RGB", (360, 640), (30, 30, 34))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((60, 190, 300, 430), fill=(230, 150, 60))
    draw.ellipse((120, 250, 240, 370), fill=(120, 60, 20))
    alpha = segmentation.rembg_segmenter(settings)(picture)
    assert alpha.shape == (640, 360) and alpha.dtype == np.float32
    assert 0.0 <= float(alpha.min()) and float(alpha.max()) <= 1.0
    mask = segmentation.clean_mask(alpha, largest_only=True)
    assert mask[320, 180] > 200  # the middle of the object
    assert mask[20, 20] == 0 and mask[620, 340] == 0  # the corners are background


@pytest.mark.slow
def test_the_real_child_applies_the_low_memory_options_when_rembg_builds_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real rembg builds the real session inside the child (seg_worker): its onnxruntime
    session must carry arena off, mem-pattern off and BASIC graph optimisation, the weights must
    be the pinned SHA-256, and the batch must come back as masks."""
    import json

    monkeypatch.setenv("REMBG_HOME", str(tmp_path / "not-this-one"))  # the setting wins
    report = tmp_path / "report.json"
    monkeypatch.setenv("VIAN_SEG_WORKER_REPORT", str(report))
    settings = Settings(
        _env_file=None,
        data_root=tmp_path / "data",
        seg_enabled=True,
        seg_min_available_gb=0,
        seg_worker_timeout_s=900,
        seg_model_dir=Path(HOME),  # the model already on this machine: nothing downloaded
    )
    picture = Image.new("RGB", (360, 640), (30, 30, 34))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((60, 190, 300, 430), fill=(230, 150, 60))
    (alpha,) = segmentation.isolated_alphas(settings, [picture])
    assert alpha.shape == (640, 360) and alpha.dtype == np.float32
    assert alpha[310, 180] > 0.8 and alpha[10, 10] < 0.2
    seen = json.loads(report.read_text(encoding="utf-8"))
    assert seen["arena"] is False and seen["pattern"] is False
    assert seen["level"] == "ORT_ENABLE_BASIC" or "BASIC" in str(seen["level"]).upper()
    assert seen["sha256"] == segmentation.MODEL_SHA256
    assert Path(seen["model"]).name == "birefnet-general-lite.onnx"
    assert Path(seen["model"]).is_relative_to(Path(HOME))  # the file on this machine, no download
