"""The child process of the cut-out looks: loads BiRefNet General Lite, cuts a batch of pictures
out, writes the masks, exits.

Why a child: the model needs about 6 GB of RAM while it runs one picture (10 to 12 GB with
onnxruntime's defaults) and gives it back when the process ends; the studio itself stays small.
`segmentation.isolated_alphas` starts it, with a timeout, and reads the masks back. Run as
`python -m vian_studio.rendering.seg_worker <models_dir> <model> <in_dir> <out_dir>`: every
`*.png` of in_dir becomes the same name in out_dir (an 8-bit grey mask, rembg's `only_mask`).

Only the standard library is imported at the top: rembg, onnxruntime and PIL load inside the
functions, and only here, so the studio itself never imports them to cut a picture out.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

EXIT_CHECKSUM = 5  # the weights are not the pinned file
REPORT_ENV = "VIAN_SEG_WORKER_REPORT"  # a path: the child writes what it really applied (tests)

# The session rembg builds is the one with defaults (memory arena and memory pattern on, every graph
# optimisation) that takes 11 to 12 GB at the peak. Off, and BASIC, the same masks (bit for bit on
# the four test frames) come out at about 6 GB (K3-SO-MAT-NA.md, "Giảm RAM").
SESSION_OPTIONS: dict[str, Any] = {
    "enable_cpu_mem_arena": False,
    "enable_mem_pattern": False,
    "graph_optimization_level": "basic",
}
_LEVELS = {
    "off": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
}


def new_low_memory_session(directory: Path, model_name: str) -> Any:
    """A rembg session for `model_name` (downloaded into `directory` the first time) whose
    onnxruntime InferenceSession is made with SESSION_OPTIONS. rembg offers no way to pass them,
    so onnxruntime's InferenceSession is wrapped for the one call that builds the session, and put
    back after it: rembg's own pre- and post-processing stay exactly as they are."""
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["REMBG_HOME"] = str(directory)
    os.environ.pop("U2NET_HOME", None)
    import onnxruntime as ort  # lazy: seg render only
    from rembg import new_session

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = bool(SESSION_OPTIONS["enable_cpu_mem_arena"])
    options.enable_mem_pattern = bool(SESSION_OPTIONS["enable_mem_pattern"])
    level = _LEVELS[str(SESSION_OPTIONS["graph_optimization_level"])]
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    original = ort.InferenceSession

    def with_options(path_or_bytes: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("sess_options", None)
        return original(path_or_bytes, options, *args[1:], **kwargs)

    ort.InferenceSession = with_options
    try:
        return new_session(model_name, providers=["CPUExecutionProvider"])
    finally:
        ort.InferenceSession = original


class ModelChecksumError(RuntimeError):
    """The weights file is not the pinned one: nothing is loaded from it."""


def verify_sha256(path: Path, expected: str) -> str:
    """The SHA-256 of the file (hex, lower case) when it is `expected`, else ModelChecksumError."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    got = digest.hexdigest()
    if got != expected.lower():
        raise ModelChecksumError(
            f"seg_model_sha256: {path.name} có SHA-256 {got[:12]}..., đã ghim {expected[:12]}..."
        )
    return got


def model_file(model_name: str) -> Path:
    """The weights file of `model_name`: rembg's own lookup (REMBG_HOME), and its download with its
    md5 check when the file is not there yet."""
    from rembg.sessions import sessions_class  # lazy: seg render only

    for session_class in sessions_class:
        if session_class.name() == model_name:
            return Path(session_class.download_models())
    raise ValueError(f"no rembg session for model {model_name!r}")


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        sys.stderr.write("usage: seg_worker <models_dir> <model> <in_dir> <out_dir> <sha256>\n")
        return 2
    models_dir, model_name, in_dir, out_dir, expected_sha = argv
    files = sorted(Path(in_dir).glob("*.png"))
    if not files:
        return 0
    from PIL import Image

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    os.environ["REMBG_HOME"] = models_dir  # the studio's setting, not the machine's variable
    os.environ.pop("U2NET_HOME", None)
    weights = model_file(model_name)
    sha = ""
    if expected_sha:
        try:
            sha = verify_sha256(weights, expected_sha)
        except ModelChecksumError as exc:
            sys.stderr.write(f"{exc}\n")
            return EXIT_CHECKSUM
    session = new_low_memory_session(Path(models_dir), model_name)
    report = os.environ.get(REPORT_ENV)
    if report:
        applied = session.inner_session.get_session_options()
        Path(report).write_text(
            json.dumps(
                {
                    "arena": applied.enable_cpu_mem_arena,
                    "pattern": applied.enable_mem_pattern,
                    "level": str(applied.graph_optimization_level),
                    "model": str(weights),
                    "sha256": sha,
                }
            ),
            encoding="utf-8",
        )
    from rembg import remove

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for path in files:
        with Image.open(path) as opened:
            picture = opened.convert("RGB")
        mask = remove(picture, session=session, only_mask=True)
        mask.convert("L").save(Path(out_dir) / path.name, format="PNG")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
