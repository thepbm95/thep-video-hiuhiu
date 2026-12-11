"""`docs/editorial-rules.json` luôn khớp hằng số thật trong mã."""

import importlib
import json
from pathlib import Path
from typing import Any

from vian_studio.config import Settings

DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"


def _value(module: str, constant: str) -> Any:
    if constant.startswith("Settings."):
        return Settings.model_fields[constant.split(".", 1)[1]].default
    value = getattr(importlib.import_module(module), constant)
    return list(value) if isinstance(value, tuple) else value


def test_every_house_rule_matches_the_constant_in_the_code() -> None:
    data = json.loads((DOCS_DIR / "editorial-rules.json").read_text(encoding="utf-8"))
    assert data["schema"] == 1 and len(data["rules"]) >= 20
    for rule in data["rules"]:
        assert _value(rule["module"], rule["hang_so"]) == rule["gia_tri"], rule["id"]
    ids = [rule["id"] for rule in data["rules"]]
    assert len(ids) == len(set(ids))


def test_the_readable_rule_table_lists_every_rule() -> None:
    data = json.loads((DOCS_DIR / "editorial-rules.json").read_text(encoding="utf-8"))
    text = (DOCS_DIR / "editorial-rules.md").read_text(encoding="utf-8")
    for rule in data["rules"]:
        assert rule["noi_dung"] in text and rule["hang_so"] in text
