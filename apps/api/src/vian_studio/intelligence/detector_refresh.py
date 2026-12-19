"""Draft the detector word list again after the catalog was imported (general industry).

One step for both ways in: the API upload (a background task after the response) and the command
line (`python -m vian_studio.brand.import_menu`). It never fails the import: a missing or failing
AI leaves the default list and its warning, a manual list is kept (only the flag
`catalog_changed` rises), and what happened comes back as a result the caller may print.
"""

import logging

from sqlalchemy.orm import Session, sessionmaker

from vian_studio.ai.base import AiProvider, ProviderMissing
from vian_studio.ai.factory import build_provider, settings_with_ai_provider
from vian_studio.config import Settings
from vian_studio.intelligence.detector_terms import SOURCE_AI, Refresh, refresh_terms_ex

logger = logging.getLogger(__name__)


def refresh_after_catalog_import(
    settings: Settings, factory: sessionmaker[Session]
) -> Refresh | None:
    """General industry: the AI chosen in the settings drafts the detector's word list for the
    catalog now approved (skipped when the stored AI list came from this very catalog). Food, or
    an unexpected error: None."""
    if settings.industry != "general":
        return None
    provider: AiProvider | None
    try:
        provider = build_provider(settings_with_ai_provider(settings, factory), role="planner")
    except ProviderMissing:
        provider = None
    try:
        return refresh_terms_ex(factory, provider)
    except Exception:  # the catalog is already saved; the list can be asked again by hand
        logger.exception("detector terms: refresh after the catalog import failed")
        return None


def describe(result: Refresh | None) -> str | None:
    """One line for the command line about the word list, None when there is nothing to say."""
    if result is None:
        return "Bộ từ máy dò: chưa soạn lại được (lỗi), bấm Soạn lại trong Cài đặt."
    term_set = result.term_set
    if term_set.source == SOURCE_AI:
        return f"Bộ từ máy dò: AI đã soạn {len(term_set.terms)} từ cho danh mục này."
    if term_set.source == "manual":
        return "Bộ từ máy dò: giữ bản sửa tay (bấm Soạn lại trong Cài đặt nếu muốn AI soạn lại)."
    return (
        "Bộ từ máy dò: AI chưa soạn được nên đang dùng bộ từ mặc định (bấm Soạn lại trong Cài đặt)."
    )
