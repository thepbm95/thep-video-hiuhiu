"""The first use of the model: rembg downloads it (pooch, from the rembg release) into the folder of
the setting seg_model_dir, inside the child process, and the pinned SHA-256 is checked. Needs the
extra seg only: the download itself runs when VIAN_TEST_ALLOW_DOWNLOAD=1 (about 224 MB; the folder
is VIAN_TEST_DOWNLOAD_DIR, else a temporary one). Without a network the render must give a
seg_failed, never a crash: that test needs no network at all (a proxy that refuses)."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vian_studio.config import Settings
from vian_studio.rendering import segmentation
from vian_studio.rendering.segmentation import SegWorkerError

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(segmentation.extra_missing() is not None, reason="extra seg not installed"),
]


def _settings(folder: Path, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_root=tmp_path / "data",
        seg_enabled=True,
        seg_min_available_gb=0,
        seg_worker_timeout_s=900,
        seg_model_dir=folder,
    )


def test_without_a_network_the_first_download_fails_cleanly_and_leaves_no_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv("NO_PROXY", "")
    folder = tmp_path / "rembg"
    with pytest.raises(SegWorkerError, match="seg_worker_died"):
        segmentation.isolated_alphas(_settings(folder, tmp_path), [Image.new("RGB", (64, 96))])
    assert not list(folder.rglob("*.onnx"))


@pytest.mark.skipif(
    os.environ.get("VIAN_TEST_ALLOW_DOWNLOAD") != "1",
    reason="downloads the 224 MB model (VIAN_TEST_ALLOW_DOWNLOAD=1)",
)
def test_the_first_use_downloads_only_the_one_model_and_it_is_the_pinned_file(
    tmp_path: Path,
) -> None:
    folder = Path(os.environ.get("VIAN_TEST_DOWNLOAD_DIR") or tmp_path / "rembg")
    assert not list(folder.rglob("*.onnx")), "the folder must start empty"
    picture = Image.new("RGB", (360, 640), (30, 30, 34))
    ImageDraw.Draw(picture).ellipse((60, 190, 300, 430), fill=(230, 150, 60))
    (alpha,) = segmentation.isolated_alphas(_settings(folder, tmp_path), [picture])
    assert alpha.shape == (640, 360) and alpha[310, 180] > 0.8 and alpha[10, 10] < 0.2
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    assert [p.name for p in files] == ["birefnet-general-lite.onnx"]  # nothing else came down
    weights = files[0]
    assert weights.parent == folder / "models" / "birefnet-general-lite"
    digest = hashlib.sha256()
    with weights.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == segmentation.MODEL_SHA256
    assert np.isfinite(alpha).all()
