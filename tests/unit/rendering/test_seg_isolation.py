"""The model runs in a CHILD process (it needs about 6 GB for a moment, and gives it back when it
exits), with a low-memory session; too little free RAM keeps the look from being planned; a child
that times out or dies is a seg_failed warning, never a crashed job (docs/models-birefnet.md).
No test here needs rembg, onnxruntime or the model file: the child runs against tiny stand-ins
of both put in front of it on PYTHONPATH."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vian_studio.config import Settings
from vian_studio.planning.schemas import SegLook
from vian_studio.rendering import seg_looks, seg_worker, segmentation
from vian_studio.rendering.seg_looks import plan_clip_segs, seg_feasible
from vian_studio.rendering.segmentation import SegRuntime, SegWorkerError

FAKE_ORT = """
class GraphOptimizationLevel:
    ORT_DISABLE_ALL = "off"
    ORT_ENABLE_BASIC = "basic"
    ORT_ENABLE_EXTENDED = "extended"
    ORT_ENABLE_ALL = "all"

class SessionOptions:
    def __init__(self):
        self.enable_cpu_mem_arena = True
        self.enable_mem_pattern = True
        self.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL

class InferenceSession:
    def __init__(self, path, sess_options=None, providers=None):
        self.options = sess_options if sess_options is not None else SessionOptions()

    def get_session_options(self):
        return self.options
"""

MODEL_BYTES = b"fake-model"
FAKE_SESSIONS = """
import os
from pathlib import Path

class Lite:
    @classmethod
    def name(cls):
        return "birefnet-general-lite"

    @classmethod
    def download_models(cls):
        if os.environ.get("FAKE_DOWNLOAD_FAIL"):
            raise OSError("no network: could not reach the release")
        path = Path(os.environ["REMBG_HOME"]) / "models" / cls.name() / (cls.name() + ".onnx")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-model")
        return str(path)

sessions_class = [Lite]
"""

FAKE_REMBG = """
import json, os
import numpy as np
from PIL import Image
import onnxruntime as ort

class Session:
    def __init__(self, name, providers):
        self.inner_session = ort.InferenceSession(name + ".onnx", providers=providers)

def new_session(name, providers=None):
    return Session(name, providers)  # rembg: default options

def remove(image, session=None, only_mask=False):
    options = session.inner_session.get_session_options()
    with open(os.environ["FAKE_REMBG_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps({
            "arena": options.enable_cpu_mem_arena, "pattern": options.enable_mem_pattern,
            "level": options.graph_optimization_level, "pid": os.getpid(),
            "home": os.environ.get("REMBG_HOME"),
        }) + "\\n")
    width, height = image.size
    mask = np.zeros((height, width), np.uint8)
    mask[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 255
    return Image.fromarray(mask, "L")
"""


@pytest.fixture
def fake_model_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    site = tmp_path / "fakesite"
    (site / "onnxruntime").mkdir(parents=True)
    (site / "rembg").mkdir()
    (site / "onnxruntime" / "__init__.py").write_text(FAKE_ORT, encoding="utf-8")
    (site / "rembg" / "__init__.py").write_text(FAKE_REMBG, encoding="utf-8")
    (site / "rembg" / "sessions.py").write_text(FAKE_SESSIONS, encoding="utf-8")
    log = tmp_path / "rembg-log.jsonl"
    monkeypatch.setenv("FAKE_REMBG_LOG", str(log))
    # a machine that has its own rembg variables: the studio's setting wins over them
    monkeypatch.setenv("REMBG_HOME", str(tmp_path / "machine-rembg-home"))
    monkeypatch.setenv("U2NET_HOME", str(tmp_path / "machine-u2net-home"))
    monkeypatch.setenv("VIAN_SEG_WORKER_REPORT", str(tmp_path / "report.json"))
    monkeypatch.setattr(segmentation, "MODEL_SHA256", hashlib.sha256(MODEL_BYTES).hexdigest())
    old = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(site), old) if p))
    return log


def settings(tmp_path: Path, **fields: Any) -> Settings:
    return Settings(_env_file=None, data_root=tmp_path / "data", **fields)


def picture(width: int = 64, height: int = 96) -> Image.Image:
    return Image.new("RGB", (width, height), (200, 120, 40))


# ------------------------------------------------------------ (1) the low-memory session
def test_the_session_is_made_without_the_memory_arena_and_with_basic_graph_optimisation() -> None:
    assert seg_worker.SESSION_OPTIONS == {
        "enable_cpu_mem_arena": False,
        "enable_mem_pattern": False,
        "graph_optimization_level": "basic",
    }


def test_rembg_is_given_those_options_and_onnxruntime_is_put_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ort = type(sys)("onnxruntime")
    exec(FAKE_ORT, ort.__dict__)  # noqa: S102
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)  # before rembg's import of it
    rembg = type(sys)("rembg")
    exec(FAKE_REMBG, rembg.__dict__)  # noqa: S102
    monkeypatch.setitem(sys.modules, "rembg", rembg)
    monkeypatch.setenv("REMBG_HOME", str(tmp_path))  # setdefault in the code: nothing leaks out
    original = ort.InferenceSession
    session = seg_worker.new_low_memory_session(tmp_path / "models", "birefnet-general-lite")
    options = session.inner_session.get_session_options()
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False
    assert options.graph_optimization_level == "basic"
    assert ort.InferenceSession is original  # nothing else in the process is changed


# ------------------------------------------------------------ (2) the child process
def test_a_batch_is_cut_out_by_one_child_and_the_parent_never_loads_the_model(
    tmp_path: Path, fake_model_site: Path
) -> None:
    config = settings(tmp_path)
    alphas = segmentation.isolated_alphas(config, [picture(), picture(40, 60)])
    assert [a.shape for a in alphas] == [(96, 64), (60, 40)]
    assert all(a.dtype == np.float32 and 0.0 <= a.min() and a.max() <= 1.0 for a in alphas)
    assert alphas[0][48, 32] == pytest.approx(1.0) and alphas[0][2, 2] == 0.0
    lines = [json.loads(x) for x in fake_model_site.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and len({line["pid"] for line in lines}) == 1  # ONE child, two pictures
    assert lines[0]["pid"] != os.getpid()
    assert (lines[0]["arena"], lines[0]["pattern"], lines[0]["level"]) == (False, False, "basic")
    assert lines[0]["home"] == str(segmentation.models_dir(config))
    assert segmentation._SESSIONS == {}  # nothing was loaded in this process
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["sha256"] == hashlib.sha256(MODEL_BYTES).hexdigest()
    assert report["model"].endswith("birefnet-general-lite.onnx")
    assert (report["arena"], report["pattern"], report["level"]) == (False, False, "basic")


def test_the_child_gets_rembg_home_from_the_setting_and_no_machine_variable_overrides_it(
    tmp_path: Path, fake_model_site: Path
) -> None:
    mine = tmp_path / "my-models"
    config = settings(tmp_path, seg_model_dir=mine)
    assert segmentation.models_dir(config) == mine
    segmentation.isolated_alphas(config, [picture()])
    seen = json.loads(fake_model_site.read_text(encoding="utf-8").splitlines()[0])
    assert seen["home"] == str(mine)
    assert (mine / "models" / "birefnet-general-lite" / "birefnet-general-lite.onnx").is_file()
    assert not (tmp_path / "machine-rembg-home").exists()  # the machine's folders stay untouched
    assert not (tmp_path / "machine-u2net-home").exists()
    assert os.environ["REMBG_HOME"] == str(tmp_path / "machine-rembg-home")  # nor is this process
    assert "U2NET_HOME" in os.environ  # left alone here: only the child's copy is cleaned


def test_without_the_setting_the_models_live_under_the_data_root(tmp_path: Path) -> None:
    config = settings(tmp_path)
    assert config.seg_model_dir is None
    assert segmentation.models_dir(config) == tmp_path / "data" / "models" / "rembg"
    assert Settings(_env_file=None).seg_model_dir is None


def test_the_child_environment_is_built_from_the_setting_in_one_place(tmp_path: Path) -> None:
    env = segmentation.worker_env(settings(tmp_path, seg_model_dir=tmp_path / "m"))
    assert env["REMBG_HOME"] == str(tmp_path / "m")
    assert "U2NET_HOME" not in env  # it would override REMBG_HOME inside rembg


def test_a_failed_download_is_a_seg_failed_and_the_job_goes_on(
    tmp_path: Path, fake_model_site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DOWNLOAD_FAIL", "1")
    with pytest.raises(SegWorkerError, match=r"(?s)seg_worker_died.*no network"):
        segmentation.isolated_alphas(settings(tmp_path), [picture()])
    assert not fake_model_site.exists()
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 64.0)
    config = settings(tmp_path, seg_enabled=True)

    class Clip:
        layout = "single"
        motion = "none"
        seg_look = SegLook(kind="sticker", text="Cá kho")

    from tests.unit.rendering.test_seg_looks import _request

    plans, warnings = plan_clip_segs(
        [Clip()], {0: _request()}, SegRuntime(config, tmp_path / "w"),
        settings=config, industry="food", skip={},
    )  # fmt: skip
    assert plans == {}
    assert any("seg_skipped: clip 0" in w and "seg_failed" in w for w in warnings)


def test_weights_with_another_sha256_are_refused_before_anything_is_cut_out(
    tmp_path: Path, fake_model_site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "MODEL_SHA256", "0" * 64)
    with pytest.raises(SegWorkerError, match="seg_model_sha256"):
        segmentation.isolated_alphas(settings(tmp_path), [picture()])
    assert not fake_model_site.exists()  # the model never ran


def test_the_checksum_helper_accepts_the_pinned_file_and_refuses_any_other(
    tmp_path: Path,
) -> None:
    weights = tmp_path / "m.onnx"
    weights.write_bytes(MODEL_BYTES)
    right = hashlib.sha256(MODEL_BYTES).hexdigest()
    assert seg_worker.verify_sha256(weights, right) == right
    assert seg_worker.verify_sha256(weights, right.upper()) == right
    with pytest.raises(seg_worker.ModelChecksumError, match="seg_model_sha256"):
        seg_worker.verify_sha256(weights, "1" * 64)


def test_the_pinned_sha256_is_the_one_in_the_docs() -> None:
    docs = (Path(__file__).parents[3] / "docs" / "models-birefnet.md").read_text(encoding="utf-8")
    assert segmentation.MODEL_SHA256 in docs and len(segmentation.MODEL_SHA256) == 64


def test_the_runtime_uses_the_child_when_no_segmenter_is_given_and_keeps_the_clean_up(
    tmp_path: Path, fake_model_site: Path
) -> None:
    runtime = SegRuntime(settings(tmp_path), tmp_path / "work")
    masks = runtime._model_masks([picture(), picture()])
    assert len(masks) == 2 and masks[0].dtype == np.uint8 and masks[0][48, 32] == 255
    assert runtime.clock.masks_computed == 2 and runtime.clock.mask_s > 0
    lines = fake_model_site.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_a_given_segmenter_still_runs_in_process_and_never_starts_a_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_child(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a child was started")

    monkeypatch.setattr(segmentation.subprocess, "Popen", no_child)
    runtime = SegRuntime(
        settings(tmp_path), tmp_path / "work", lambda image: np.ones(image.size[::-1], np.float32)
    )
    assert runtime._model_masks([picture()])[0].shape == (96, 64)


def _worker_script(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "worker.py"
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


def test_a_child_that_is_too_slow_is_killed_and_raises_a_worker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "pid.txt"
    argv = _worker_script(
        tmp_path,
        f"import os, time\nopen({str(marker)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n",
    )
    monkeypatch.setattr(segmentation, "_worker_argv", lambda *a, **k: argv)
    config = settings(tmp_path, seg_worker_timeout_s=1.5)
    started = __import__("time").monotonic()
    with pytest.raises(SegWorkerError, match="seg_worker_timeout"):
        segmentation.isolated_alphas(config, [picture()])
    assert __import__("time").monotonic() - started < 30
    import psutil

    pid = int(marker.read_text(encoding="utf-8"))
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_a_child_that_dies_is_a_worker_error_with_its_exit_code_and_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _worker_script(
        tmp_path, "import sys\nsys.stderr.write('MemoryError: boom')\nsys.exit(3)\n"
    )
    monkeypatch.setattr(segmentation, "_worker_argv", lambda *a, **k: argv)
    with pytest.raises(SegWorkerError, match=r"seg_worker_died.*3.*MemoryError"):
        segmentation.isolated_alphas(settings(tmp_path), [picture()])


def test_a_child_that_exits_cleanly_without_all_its_masks_is_a_worker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "_worker_argv", lambda *a, **k: _worker_script(tmp_path, ""))
    with pytest.raises(SegWorkerError, match="seg_worker_incomplete"):
        segmentation.isolated_alphas(settings(tmp_path), [picture(), picture()])


def test_no_picture_means_no_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "_worker_argv", lambda *a, **k: 1 / 0)
    assert segmentation.isolated_alphas(settings(tmp_path), []) == []


def test_a_worker_error_never_crashes_the_job_it_becomes_a_seg_failed_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 64.0)
    config = settings(tmp_path, seg_enabled=True)

    class Clip:
        layout = "single"
        motion = "none"
        seg_look = SegLook(kind="sticker", text="Cá kho")

    class Dying(SegRuntime):
        def single_mask(self, *args: Any, **kwargs: Any) -> Any:
            raise SegWorkerError("seg_worker_timeout: 600 giây")

    from tests.unit.rendering.test_seg_looks import _request

    plans, warnings = plan_clip_segs(
        [Clip()], {0: _request()}, Dying(config, tmp_path / "w"), settings=config,
        industry="food", skip={},
    )  # fmt: skip
    assert plans == {}
    assert any(w.startswith("seg_skipped: clip 0") and "seg_failed" in w for w in warnings)


def test_the_worker_timeout_is_a_setting_with_a_default(tmp_path: Path) -> None:
    assert Settings(_env_file=None).seg_worker_timeout_s == 600.0
    assert settings(tmp_path, seg_worker_timeout_s=5).seg_worker_timeout_s == 5.0


# ------------------------------------------------------------ (3) too little free RAM
def test_too_little_free_ram_keeps_the_look_from_being_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    config = settings(tmp_path, seg_enabled=True)
    assert config.seg_min_available_gb == 7.0
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 3.2)
    why = segmentation.unavailable(config)
    assert why is not None and why.startswith("seg_low_memory") and "3.2" in why and "7" in why
    ok, reason = seg_feasible(
        "sticker", "Cá kho", clip_ms=6000, settings=config, main_boxes=[(200, 500, 900, 1300)]
    )
    assert ok is False and reason.startswith("seg_low_memory")
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 7.5)
    assert segmentation.unavailable(config) is None
    ok, reason = seg_feasible(
        "sticker", "Cá kho", clip_ms=6000, settings=config, main_boxes=[(200, 500, 900, 1300)]
    )
    assert (ok, reason) == (True, "ok")


def test_the_ram_ceiling_is_a_setting_and_zero_turns_the_check_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 2.0)
    assert (
        segmentation.unavailable(settings(tmp_path, seg_enabled=True, seg_min_available_gb=0))
        is None
    )
    low = settings(tmp_path, seg_enabled=True, seg_min_available_gb=1.5)
    assert segmentation.unavailable(low) is None


def test_the_order_is_disabled_then_extra_missing_then_low_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 0.5)
    monkeypatch.setattr(segmentation, "extra_missing", lambda: "seg_extra_missing: x")
    assert (segmentation.unavailable(settings(tmp_path)) or "").startswith("seg_disabled")
    on = settings(tmp_path, seg_enabled=True)
    assert (segmentation.unavailable(on) or "").startswith("seg_extra_missing")


def test_the_free_ram_is_read_from_psutil_in_gigabytes(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    class Memory:
        available = 5 * 2**30

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Memory())
    assert segmentation.available_ram_gb() == pytest.approx(5.0)


def test_the_planner_module_asks_the_same_question_as_the_renderer() -> None:
    assert seg_looks.unavailable is segmentation.unavailable
