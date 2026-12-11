"""The clip list behind "Tự chọn clip": ready clips, search by name, new in N days, thumbnail."""

import unicodedata
from datetime import timedelta
from urllib.parse import quote

from tests.helpers.scenes import add_scene, add_source
from tests.integration.api.conftest import ApiEnv

from vian_studio.domain.enums import SourceStatus
from vian_studio.models import SourceVideo
from vian_studio.models.base import utcnow


def make(env: ApiEnv, caption: str, *, status: SourceStatus = SourceStatus.INDEXED,
         scenes: int = 1, age_days: int = 1) -> str:  # fmt: skip
    source = add_source(env.settings, env.factory, status=status)
    for index in range(scenes):
        add_scene(env.settings, env.factory, source, start_ms=index * 2000)
    with env.factory() as session:
        row = session.get(SourceVideo, source)
        assert row is not None
        row.caption = caption
        row.created_at = utcnow() - timedelta(days=age_days)
        session.commit()
    return str(source)


def ids(env: ApiEnv, query: str) -> list[str]:
    response = env.client.get(f"/api/sources{query}")
    assert response.status_code == 200, response.text
    return [item["id"] for item in response.json()["items"]]


def test_ready_lists_only_finished_clips_that_have_scenes(env: ApiEnv) -> None:
    indexed = make(env, "cha tom com 1")
    eligible = make(env, "pho bo", status=SourceStatus.ELIGIBLE)
    make(env, "dang tai", status=SourceStatus.DOWNLOADING, scenes=0)
    make(env, "chua co canh", scenes=0)
    assert set(ids(env, "?ready=true")) == {indexed, eligible}
    assert len(ids(env, "")) == 4  # the default listing is unchanged
    assert env.client.get("/api/sources?ready=true").json()["total"] == 2


def test_search_by_name_and_new_in_the_last_days(env: ApiEnv) -> None:
    lang = make(env, "Chả tôm cốm mới", age_days=2)
    old = make(env, "Chả tôm cốm cũ", age_days=40)
    make(env, "Phở bò", age_days=2)
    assert set(ids(env, "?ready=true&q=t%C3%B4m%20c%E1%BB%91m")) == {lang, old}
    assert ids(env, "?ready=true&q=t%C3%B4m%20c%E1%BB%91m&new_within_days=14") == [lang]
    assert env.client.get("/api/sources?q=%25").json()["items"] == []  # '%' is a literal
    assert env.client.get("/api/sources?new_within_days=0").status_code == 422


def test_search_ignores_vietnamese_letter_case(env: ApiEnv) -> None:
    title = make(env, "Chả Tôm Cốm nướng")
    upper = make(env, "TÔM CỐM HẤP")
    decomposed = make(env, unicodedata.normalize("NFD", "tôm cốm chiên"))
    make(env, "Phở bò")
    both = {title, upper, decomposed}
    for typed in ("tôm cốm", "TÔM CỐM", "Tôm Cốm", unicodedata.normalize("NFD", "tôm cốm")):
        assert set(ids(env, f"?ready=true&q={quote(typed)}")) == both, typed
    # paging and the total follow the same match
    page = env.client.get(f"/api/sources?ready=true&q={quote('TÔM CỐM')}&limit=2").json()
    assert (len(page["items"]), page["total"]) == (2, 3)
    assert ids(env, f"?q={quote('PHỞ')}") == ids(env, f"?q={quote('phở')}") != []


def test_search_ignores_missing_vietnamese_marks(env: ApiEnv) -> None:
    title = make(env, "Chả Tôm Cốm nướng")
    plain = make(env, "cha tom com hap")
    dong = make(env, "Đồ uống ĐÁ")
    make(env, "Phở bò")
    for typed in ("cha tom", "CHA TOM COM", "chả tôm", "chả tom cốm"):
        assert set(ids(env, f"?ready=true&q={quote(typed)}")) == {title, plain}, typed
    assert ids(env, f"?q={quote('do uong da')}") == [dong]  # đ is d


def test_search_treats_dashes_and_underscores_in_names_as_spaces(env: ApiEnv) -> None:
    dashed = make(env, "cha-tom-com_1080p")
    snake = make(env, "Cha_Tom_Hap")
    make(env, "chatomcom")
    assert set(ids(env, f"?q={quote('chả tôm')}")) == {dashed, snake}
    assert ids(env, f"?q={quote('tôm cốm 1080p')}") == [dashed]
    assert ids(env, f"?q={quote('cha-tom-com')}") == [dashed]  # typed as it is written


def test_search_keeps_percent_and_underscore_literal(env: ApiEnv) -> None:
    sale = make(env, "Giảm 50% MÓN_MỚI")
    make(env, "Giảm 50 món mới")
    assert ids(env, f"?q={quote('50%')}") == [sale]
    assert ids(env, f"?q={quote('món_mới')}") == [sale]
    assert ids(env, f"?q={quote('_')}") == [sale]
    assert ids(env, f"?q={quote('%')}") == [sale]


def test_each_clip_has_a_thumbnail_of_its_first_scene(env: ApiEnv) -> None:
    source = make(env, "co anh", scenes=2)
    [item] = env.client.get("/api/sources?ready=true").json()["items"]
    assert item["id"] == source
    assert item["thumbnail_url"].startswith("/api/media/keyframe-")
    assert item["scene_count"] == 2
    detail = env.client.get(f"/api/sources/{source}").json()
    assert detail["thumbnail_url"] == item["thumbnail_url"]
