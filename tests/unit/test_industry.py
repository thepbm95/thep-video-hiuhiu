"""Industry profile (VIAN_INDUSTRY): food keeps every word, general has none of the food trade."""

import ast
import json
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.helpers.industry_prompts import (
    default_settings_texts,
    digest,
    outside_data,
    prompt_corpus,
)
from tests.unit.planning.test_prompt_budget import (
    CONCEPT_PROMPT_BUDGET,
    IDEA_COMPLETE_PROMPT_BUDGET,
    STORYBOARD_PROMPT_BUDGET,
    TIMELINE_PROMPT_BUDGET,
    fixed_concept_request,
    fixed_idea_request,
    fixed_request,
    fixed_storyboard_request,
    whole_prompt_length,
    whole_storyboard_length,
)
from tests.unit.planning.test_suggest_3d import BOWL, FIVE, START, facts, video

from vian_studio import industry as industry_module
from vian_studio.config import Settings, get_settings
from vian_studio.industry import (
    GENERAL_BRAND_BRIEF,
    GENERAL_REWRITES,
    adapt_prompt,
    region_label,
    rewrite_text,
    versioned,
)
from vian_studio.intelligence.regions import RegionBox
from vian_studio.planning import prompts as P
from vian_studio.planning.formats import (
    FORMATS,
    all_formats,
    format_for,
    get_format,
    resolve_format,
)
from vian_studio.planning.prompts import (
    ConceptRequest,
    MenuEntry,
    read_data_block,
    render_concept_prompt,
    system_prompt,
)
from vian_studio.planning.suggest_3d import SYSTEM_3D, SceneFacts, build_request

SNAPSHOT = Path(__file__).parent / "planning" / "industry_food_prompts.json"
ENV_EXAMPLE = Path(__file__).parents[2] / ".env.example"

# The words of the food trade that must not be left in a general prompt or label (outside data).
FOOD_WORDS = (
    "flow|steam|khói|hơi nước|vung|món|thực đơn|nhà hàng|quán|đặt bàn|đầu bếp|ăn uống|nồi|chảo|bếp"
    "|mâm|cơm|bún|nấu|xào|sôi|canh|thèm|ngon|ẩm thực|bát|đĩa|rau|chả|mắm|nước chấm|ăn|nóng"
    "|chín|nguội|xèo|giòn|thơm"
)
FOOD_WORD = re.compile(rf"(?<!\w)(?:{FOOD_WORDS})(?!\w)", re.IGNORECASE)


# The label of an old draft's steam3 (the user dropped steam on 2026-12-19; no prompt offers it).
STEAM_BUILDING_BLOCKS = {"suggest_3d.EFFECT_LABELS[steam3]"}


def food_words_in(text: str) -> list[str]:
    return sorted({match.group(0).lower() for match in FOOD_WORD.finditer(text)})


@pytest.fixture(autouse=True)
def _no_industry_in_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("VIAN_INDUSTRY", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def general(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# ------------------------------------------------------------------------------ settings


def test_the_industry_is_food_unless_set() -> None:
    assert Settings(_env_file=None).industry == "food"  # type: ignore[call-arg]


@pytest.mark.parametrize("raw", ["general", " General ", "GENERAL"])
def test_general_is_accepted(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", raw)
    assert Settings(_env_file=None).industry == "general"  # type: ignore[call-arg]


def test_a_blank_industry_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "")
    assert Settings(_env_file=None).industry == "food"  # type: ignore[call-arg]


def test_an_unknown_industry_is_refused_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "restaurant")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)  # type: ignore[call-arg]
    message = str(caught.value)
    assert "VIAN_INDUSTRY" in message and "food" in message and "general" in message


def test_a_general_install_starts_without_restaurant_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.brand_brief == GENERAL_BRAND_BRIEF
    assert food_words_in(settings.brand_brief) == []
    assert settings.tiktok_channel_url == ""


def test_a_brief_or_channel_that_was_set_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    monkeypatch.setenv("VIAN_BRAND_BRIEF", "Thương hiệu đồng hồ.")
    monkeypatch.setenv("VIAN_TIKTOK_CHANNEL_URL", "https://www.tiktok.com/@dongho")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.brand_brief == "Thương hiệu đồng hồ."
    assert settings.tiktok_channel_url == "https://www.tiktok.com/@dongho"


def test_env_example_names_the_industry_with_the_default() -> None:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    values = [ln.split("=", 1)[1] for ln in lines if ln.startswith("VIAN_INDUSTRY=")]
    assert values in (["food"], ["general"])  # this package ships "general"


# ------------------------------------------------------------------------------ food


def test_food_prompts_are_the_ones_taken_before_the_industry_profile() -> None:
    """Every text of the corpus has the sha256 it had before B0: byte for byte."""
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    corpus = prompt_corpus()
    changed = [
        name
        for name, entry in saved["prompts"].items()
        if name not in corpus or digest(corpus[name]) != entry["sha256"]
    ]
    assert changed == []
    assert len(saved["prompts"]) >= 200  # the snapshot really covers the prompts


def test_food_settings_texts_are_unchanged() -> None:
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["settings"]
    now = default_settings_texts()
    assert {name: digest(text) for name, text in now.items()} == {
        name: entry["sha256"] for name, entry in saved.items()
    }


def test_food_formats_are_the_stored_objects() -> None:
    assert FORMATS["story"].name == "Kể chuyện sản phẩm"
    assert format_for("story") is FORMATS["story"]
    assert get_format("story") is FORMATS["story"]
    assert all_formats()["story"] is FORMATS["story"]
    assert [fmt.name for fmt in all_formats().values()][0] == "Kể chuyện sản phẩm"
    assert format_for("nope") is None and format_for(None) is None


def test_food_versions_have_no_suffix() -> None:
    assert versioned("timeline-v19") == "timeline-v19"
    assert system_prompt() == P.SYSTEM_PROMPT


# ------------------------------------------------------------------------------ general


def test_general_prompts_have_no_word_of_the_food_trade(general: None) -> None:
    """Every prompt text, with the fenced data blocks (the user's, the menu's, the scenes')
    taken out, is free of the listed words."""
    left = {
        name: words
        for name, text in prompt_corpus().items()
        if name not in STEAM_BUILDING_BLOCKS and (words := food_words_in(outside_data(text)))
    }
    assert left == {}


def test_general_labels_of_the_formats_and_regions_have_none_either(general: None) -> None:
    formats = all_formats().values()
    texts = [fmt.name for fmt in formats] + [fmt.description for fmt in formats]
    texts += [region_label(key, "nồi") for key in ("pot", "wok", "bowl", "plate")]
    assert [food_words_in(text) for text in texts if food_words_in(text)] == []


def test_the_system_prompts_are_general(general: None) -> None:
    for text in (system_prompt(), rewrite_text(SYSTEM_3D)):
        assert food_words_in(text) == []
    assert system_prompt().startswith("Bạn là đạo diễn kiêm biên tập trưởng video ngắn dọc")


def test_general_keeps_the_rules_that_are_not_about_food(general: None) -> None:
    """The rewrite only changes words: the checks of the schema are all still in the prompt."""
    prompt = P.render_timeline_prompt(fixed_request())
    for must in ("dish_name", "verified_dishes", "target_duration_ms", "human_review", "scene_id"):
        assert must in prompt
    assert "sản phẩm" in prompt and "danh mục" not in food_words_in(prompt)


def test_data_blocks_are_passed_on_untouched(general: None) -> None:
    """A word of the user or the menu stays in its data block, in general too."""
    request = ConceptRequest(
        pillar="food_craving",
        pillar_mix={"food_craving": 1.0},
        brand_brief="Quán phở nhà làm, món nóng hổi.",
        menu=(MenuEntry(id="m1", name="Phở bò", aliases=("Món phở",)),),
        campaign_note="món mới ra mắt tại nhà hàng",
        format_options=("story",),
    )
    prompt = render_concept_prompt(request)
    assert read_data_block(prompt, "brand_brief") == "Quán phở nhà làm, món nóng hổi."
    assert read_data_block(prompt, "campaign_note") == "món mới ra mắt tại nhà hàng"
    assert read_data_block(prompt, "menu")[0]["aliases"] == ["Món phở"]


def test_the_formats_offered_to_the_ai_have_the_general_words(general: None) -> None:
    prompt = render_concept_prompt(fixed_concept_request())
    options = read_data_block(prompt, "format_options")
    assert [item["name"] for item in options] == [
        "Kể chuyện sản phẩm",
        "Cận cảnh chậm",
        "Hậu trường sản xuất",
    ]
    for item in options:
        assert food_words_in(item["description"] + item["beats"]) == []


def test_the_catalogue_stays_the_food_one_and_the_readers_give_general(general: None) -> None:
    """FORMATS is a plain dict in the food words; `format_for` / `all_formats` give the words of
    the industry (and the industry can be named: no setting needed)."""
    assert type(FORMATS) is dict and FORMATS["top3"].name == "Top 3 nổi bật"
    top3 = format_for("top3")
    assert top3 is not None and top3.name == "Top 3 nổi bật"
    space = format_for("space")
    assert space is not None and space.name == "Không gian & Thương hiệu"
    assert format_for("nope") is None
    catalogue = all_formats()
    assert list(catalogue) == list(FORMATS) and all(f.key == k for k, f in catalogue.items())
    assert all(food_words_in(fmt.beat_text) == [] for fmt in catalogue.values())
    assert all_formats("food")["top3"] is FORMATS["top3"]
    other = all_formats("general")
    assert other["story"].name == "Kể chuyện sản phẩm"
    assert all_formats() is not all_formats()  # a new dict each call: nobody changes the catalogue


def test_a_format_keeps_its_rules_in_general(general: None) -> None:
    """Only the words change: every other field is the one of the food format."""
    for key, food in FORMATS.items():
        words = all_formats()[key]
        assert (
            replace(words, name=food.name, description=food.description, beat_text=food.beat_text)
            == food
        )
    assert all_formats()["top3"].min_dishes == 3


def test_general_versions_get_a_suffix(general: None) -> None:
    assert versioned("timeline-v19") == "timeline-v19+general"
    assert versioned("timeline-v19+compact") == "timeline-v19+compact+general"


def test_general_prompts_stay_within_the_food_budgets(general: None) -> None:
    assert whole_prompt_length(fixed_request()) <= TIMELINE_PROMPT_BUDGET
    assert whole_prompt_length(fixed_request(), compact=True) <= TIMELINE_PROMPT_BUDGET
    assert whole_storyboard_length(fixed_storyboard_request()) <= STORYBOARD_PROMPT_BUDGET
    assert len(render_concept_prompt(fixed_concept_request())) <= CONCEPT_PROMPT_BUDGET
    assert len(P.render_idea_complete_prompt(fixed_idea_request())) <= IDEA_COMPLETE_PROMPT_BUDGET


def test_the_brand_brief_default_of_a_general_install_is_general(general: None) -> None:
    assert get_settings().brand_brief == GENERAL_BRAND_BRIEF


# ------------------------------------------------------------------------------ the tables


def test_every_rewrite_is_used_by_some_food_prompt() -> None:
    """A rewrite that matches nothing is a stale one: the wording it was for has changed."""
    corpus = "\n".join(prompt_corpus().values())
    unused = [food[:60] for food, _ in GENERAL_REWRITES if food not in corpus]
    assert unused == []


def test_no_rewrite_brings_a_food_word_back() -> None:
    """Only the label of an old draft's steam3 may say steam (no prompt offers it any more)."""
    steam_only = ("Hơi nóng bốc lên",)
    back = [
        general[:60]
        for food, general in GENERAL_REWRITES
        if food_words_in(general) and not any(mark in food for mark in steam_only)
    ]
    assert back == []


def test_the_rewrite_is_idempotent(general: None) -> None:
    corpus = prompt_corpus("general")
    for name, text in corpus.items():
        assert adapt_prompt(text, "general") == text, name


def test_adapt_prompt_leaves_food_alone_and_fences_alone() -> None:
    text = 'tên món\n<<<DATA name=menu>>>\n["tên món"]\n<<<END DATA menu>>>\nthực đơn'
    assert adapt_prompt(text, "food") == text
    assert adapt_prompt(text, "general") == (
        'tên sản phẩm\n<<<DATA name=menu>>>\n["tên món"]\n<<<END DATA menu>>>\ndanh mục'
    )


def test_the_industry_profile_carries_no_effect_words() -> None:
    """decision 81: no fixed words for any effect, food or general (the planner writes them)."""
    assert not hasattr(industry_module, "EXCLAIM_WORDS")
    assert not hasattr(industry_module, "exclaim_words")


def test_region_labels_of_the_vessels_are_the_main_object_in_general() -> None:
    assert region_label("wok", "chảo", "food") == "chảo"
    assert region_label("pot", "nồi", "general") == "vật chính"
    assert region_label("bowl", "bát", "general") == "vật chính"
    assert region_label("face", "mặt người", "general") == "mặt người"
    assert RegionBox("pot", (0, 0, 1, 1), 0.5).label_vi == "nồi"


def test_region_box_label_follows_the_industry(general: None) -> None:
    assert RegionBox("wok", (0, 0, 1, 1), 0.5).label_vi == "vật chính"
    assert RegionBox("person", (0, 0, 1, 1), 0.5).label_vi == "người"
    assert RegionBox("wok", (0, 0, 1, 1), 0.5).to_json()["label_vi"] == "vật chính"


def test_the_module_does_not_import_the_studio_at_load() -> None:
    """config imports industry: it must stay a leaf (a function imports config when needed)."""
    source = Path(industry_module.__file__).read_text(encoding="utf-8")
    top = source.split("def current_industry")[0]
    assert "vian_studio." not in re.sub(r'"""[\s\S]*?"""', "", top).replace(
        "import vian_studio", ""
    )


# ------------------------------------------------------------------------------ steam (khói)
# The user dropped steam (2026-12-19): no switch for it, no prompt line (tests/unit/planning/
# test_no_steam_anywhere.py). What the industry profile must still do is not bring it back.


def test_food_does_not_offer_steam_in_the_effect_lines() -> None:
    fmt = FORMATS["story"]
    assert "steam" not in P.effects_text(fmt) and "steam" not in P.EFFECT_RULES


def test_a_general_prompt_never_suggests_steam(general: None) -> None:
    """No steam, hơi nóng or lid in the effect lines, the rules or the 3D rule."""
    for key, fmt in all_formats().items():
        text = adapt_prompt(P.effects_text(fmt))
        assert "steam" not in text.lower(), key
    prompt = P.render_timeline_prompt(fixed_request())
    words = outside_data(prompt).lower()
    for word in ("steam", "hơi nóng", "khói", "vung", "hơi nước"):
        assert word not in words, word
    assert "steam3" not in rewrite_text(SYSTEM_3D)


def test_the_3d_request_of_general_does_not_offer_steam3(general: None) -> None:
    clips = video(*FIVE)
    known = facts(c2=SceneFacts(start_ms=START, regions=BOWL))
    request = build_request(clips, known)
    assert request is not None
    assert "steam3" not in request.prompt and "steam3" not in request.system


def test_the_3d_request_of_food_does_not_offer_steam3_either() -> None:
    clips = video(*FIVE)
    known = facts(c2=SceneFacts(start_ms=START, regions=BOWL))
    request = build_request(clips, known)
    assert request is not None and "steam3" not in request.prompt


# ------------------------------------------------------------------------------ every reader


def test_general_goes_through_every_reader_without_a_food_word(general: None) -> None:
    """The functions of formats.py and the routes that give a format to the web."""
    seen: list[str] = []
    for key in FORMATS:
        for fmt in (format_for(key), get_format(key), all_formats()[key]):
            assert fmt is not None
            seen += [fmt.name, fmt.description, fmt.beat_text]
    for pillar in ("food_craving", "brand_story"):
        legacy = resolve_format(None, pillar)
        assert legacy is not None
        seen += [legacy.name, legacy.description, legacy.beat_text]
    assert seen and [text for text in seen if food_words_in(text)] == []


# the catalogue dict is read in formats.py and industry.py only
_CATALOGUE_READS = (
    "dict(FORMATS)",
    "{**FORMATS",
    "FORMATS.copy(",
    "FORMATS.items(",
    "FORMATS.values(",
)
_SRC = Path(__file__).parents[2] / "apps" / "api" / "src" / "vian_studio"


def _source_files() -> list[Path]:
    keep = {"formats.py", "industry.py"}
    return [
        p
        for p in _SRC.rglob("*.py")
        if not (p.parent.name == "planning" and p.name in keep) and p.name != "industry.py"
    ]


def test_nothing_in_src_copies_or_loops_the_catalogue_outside_its_two_modules() -> None:
    found = [
        f"{path.relative_to(_SRC)}: {text}"
        for path in _source_files()
        for text in _CATALOGUE_READS
        if text in path.read_text(encoding="utf-8")
    ]
    assert found == []


def test_nothing_in_src_reads_the_catalogue_name_outside_its_two_modules() -> None:
    """AST: no module but formats.py and industry.py has the name FORMATS (an import or a use):
    the words of a format come from format_for / all_formats."""
    found: list[str] = []
    for path in _source_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name) and node.id == "FORMATS":
                found.append(f"{path.relative_to(_SRC)}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and any(a.name == "FORMATS" for a in node.names):
                found.append(f"{path.relative_to(_SRC)}:{node.lineno}")
    assert found == []


def test_the_scan_sees_the_files_it_should() -> None:
    names = {p.name for p in _source_files()}
    assert {"service.py", "prompts.py", "storyboard.py"} <= names
    assert "formats.py" not in {p.name for p in _source_files() if p.parent.name == "planning"}


def test_region_key_profiles_and_labels_per_industry() -> None:
    from vian_studio.industry import REGION_PROFILES, region_label, round_keys_for

    food = REGION_PROFILES["food"]
    assert food.served_labels == ("bowl", "plate")
    assert food.cooking_labels == ("wok", "pot")
    assert food.avoid_labels == ("bowl", "pot", "plate")
    assert food.dish_labels == ("bowl", "plate", "pot", "wok")
    assert food.round_keys == ("pot", "wok", "bowl", "plate")
    assert round_keys_for("food") == ("pot", "wok", "bowl", "plate")

    assert region_label("pot", "nồi", "food") == "nồi"
    assert region_label("face", "mặt người", "food") == "mặt người"
    assert region_label("pot", "nồi", "general") == "vật chính"
    assert region_label("bottle", "bottle", "general") == "vật chính"
    assert region_label("face", "mặt người", "general") == "mặt người"
    assert region_label("person", "người", "general") == "người"
