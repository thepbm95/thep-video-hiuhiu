import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from tests.helpers.scenes import make_factory, make_settings

from vian_studio.brand.import_menu import main
from vian_studio.models import BrandSnapshot

MENU: dict[str, Any] = {
    "restaurant": "Thương hiệu Mẫu",
    "source": "Ảnh menu",
    "currency_unit": "nghìn đồng",
    "vat_included": False,
    "notes": [],
    "needs_owner_review": False,
    "owner_approved_on": "2026-01-15",
    "aliases_to_confirm": [],
    "extras": [],
    "items": [{"category": "Canh", "name": "Canh bí đỏ hạt sen", "price": 88, "page": 3}],
    "sets": [
        {"name": "Combo Trưa Mẫu", "price": 200, "serves": 1, "dishes": ["Cơm gạo thơm"], "page": 4}
    ],
}


def _args(tmp_path: Path, menu: Path, *extra: str) -> list[str]:
    settings = make_settings(tmp_path)
    return [
        "--file",
        str(menu),
        "--reviewer",
        "chủ nhà hàng",
        "--db-url",
        settings.database_url,
        "--data-root",
        str(settings.data_root),
        *extra,
    ]


def _menu_file(tmp_path: Path, data: dict[str, Any] = MENU) -> Path:
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _snapshots(tmp_path: Path) -> list[BrandSnapshot]:
    factory = make_factory(make_settings(tmp_path))
    with factory() as session:
        return list(session.scalars(select(BrandSnapshot)))


def test_cli_imports_menu_and_prints_vietnamese_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_factory(make_settings(tmp_path))  # the schema comes from migrations in real use

    code = main(_args(tmp_path, _menu_file(tmp_path)))

    out = capsys.readouterr().out
    (snapshot,) = _snapshots(tmp_path)
    assert code == 0
    assert "1 món" in out and "1 set" in out
    assert str(snapshot.id) in out
    assert snapshot.approved_by == "chủ nhà hàng"


def test_cli_reimport_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_factory(make_settings(tmp_path))
    menu = _menu_file(tmp_path)

    assert main(_args(tmp_path, menu)) == 0
    assert main(_args(tmp_path, menu)) == 0

    assert len(_snapshots(tmp_path)) == 1


def test_cli_refuses_unreviewed_menu(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_factory(make_settings(tmp_path))
    menu = _menu_file(tmp_path, dict(MENU, needs_owner_review=True))

    code = main(_args(tmp_path, menu))

    captured = capsys.readouterr()
    assert code == 2
    assert "chưa được chủ quán duyệt" in captured.err
    assert _snapshots(tmp_path) == []


def test_cli_reports_missing_database_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(_args(tmp_path, _menu_file(tmp_path)))

    assert code == 3
    assert "alembic" in capsys.readouterr().err


# ---------------------------------------------------------------------- the detector word list


class _Provider:
    provider = "fake"
    model = "fake-model"

    def __init__(self, answer: Any = None, error: Exception | None = None) -> None:
        self.answer, self.error, self.calls = answer, error, 0

    def complete_json(self, request: Any) -> Any:
        from vian_studio.ai.base import AiResult

        self.calls += 1
        if self.error is not None:
            raise self.error
        return AiResult(data=self.answer, text="", model="fake-model", provider="fake")


WORDS = {
    "terms": [
        {"term": "lipstick", "role": "main"},
        {"term": "bottle", "role": "round"},
        {"term": "face", "role": "person"},
        {"term": "person", "role": "person"},
    ]
}
BUILD = "vian_studio.intelligence.detector_refresh.build_provider"


@pytest.fixture
def general_industry(monkeypatch: pytest.MonkeyPatch) -> None:
    from vian_studio.config import get_settings

    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _terms(tmp_path: Path) -> Any:
    from vian_studio.intelligence import detector_terms as dt

    return dt.load_term_set(make_factory(make_settings(tmp_path)))


@pytest.mark.usefixtures("general_industry")
def test_cli_import_drafts_the_detector_list_for_a_general_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_factory(make_settings(tmp_path))
    fake = _Provider(WORDS)
    monkeypatch.setattr(BUILD, lambda *_a, **_k: fake)

    code = main(_args(tmp_path, _menu_file(tmp_path)))

    out = capsys.readouterr().out
    assert code == 0 and fake.calls == 1
    assert "Đã nhập menu" in out and "Bộ từ máy dò: AI đã soạn" in out
    stored = _terms(tmp_path)
    assert stored is not None and stored.source == "ai"
    assert main(_args(tmp_path, _menu_file(tmp_path))) == 0
    assert fake.calls == 1  # the same catalog: no second question


@pytest.mark.usefixtures("general_industry")
def test_cli_import_survives_an_ai_that_fails_and_says_so_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_factory(make_settings(tmp_path))
    monkeypatch.setattr(BUILD, lambda *_a, **_k: _Provider(error=RuntimeError("boom")))

    code = main(_args(tmp_path, _menu_file(tmp_path)))

    captured = capsys.readouterr()
    assert code == 0 and len(_snapshots(tmp_path)) == 1  # the import is done and stays done
    assert "Đã nhập menu" in captured.out and "bộ từ mặc định" in captured.out
    assert "boom" not in captured.out + captured.err
    stored = _terms(tmp_path)
    assert stored is not None and stored.source == "default" and stored.warnings == ("ai_failed",)


@pytest.mark.usefixtures("general_industry")
def test_cli_import_keeps_a_manual_list_and_raises_the_changed_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vian_studio.intelligence import detector_terms as dt

    factory = make_factory(make_settings(tmp_path))
    manual, _ = dt.manual_term_set([{"term": "sofa", "role": "main"}])
    assert manual is not None
    dt.save_term_set(factory, manual, stamp_catalog=True)
    fake = _Provider(WORDS)
    monkeypatch.setattr(BUILD, lambda *_a, **_k: fake)

    assert main(_args(tmp_path, _menu_file(tmp_path))) == 0

    assert fake.calls == 0 and "giữ bản sửa tay" in capsys.readouterr().out
    assert dt.catalog_changed(factory) is True


def test_cli_import_of_a_food_project_never_asks_the_ai(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_factory(make_settings(tmp_path))

    def forbidden(*_a: Any, **_k: Any) -> None:
        raise AssertionError("food must not draft a detector list")

    monkeypatch.setattr(BUILD, forbidden)
    assert main(_args(tmp_path, _menu_file(tmp_path))) == 0
    assert "Bộ từ máy dò" not in capsys.readouterr().out
