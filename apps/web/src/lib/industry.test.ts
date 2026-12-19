import { afterEach, describe, expect, it } from "vitest";
import { PILLAR_LABELS, VIDEO_FORMAT_DESCRIPTIONS, VIDEO_FORMAT_NAMES, formatLabel, pillarLabel } from "@/lib/labels";
import { INDUSTRY_TEXT, getIndustry, industryText, setIndustry, type IndustryTextKey } from "./industry";

const FOOD_WORDS = new RegExp(String.raw`(?<![\p{L}\p{N}_])(?:món|thực đơn|nhà hàng|quán|đặt bàn|đầu bếp|ăn uống|nồi|chảo|bếp|mâm|cơm|bún|nấu|thèm|ngon|ẩm thực|bát|đĩa|rau|chả|mắm|ăn|menu)(?![\p{L}\p{N}_])`, "iu");

afterEach(() => setIndustry("food"));

describe("industry profile", () => {
  it("is food until the server says otherwise", () => {
    expect(getIndustry()).toBe("food");
    // this package keeps its own neutral wording in labels.ts: the food record equals it
    expect(formatLabel("story")).toBe("Kể chuyện sản phẩm");
    expect(pillarLabel("food_craving")).toBe("Sản phẩm nổi bật");
    expect(industryText("menuName")).toBe("Menu món");
  });

  it("treats a missing or unknown industry as food", () => {
    setIndustry(undefined);
    expect(getIndustry()).toBe("food");
    setIndustry("restaurant");
    expect(getIndustry()).toBe("food");
  });

  it("general words the pillars, the video formats and the single labels", () => {
    setIndustry("general");
    expect(getIndustry()).toBe("general");
    expect(formatLabel("story")).toBe("Kể chuyện sản phẩm");
    expect(formatLabel("top3")).toBe("Top 3 nổi bật");
    expect(pillarLabel("food_craving")).toBe("Sản phẩm nổi bật");
    expect(industryText("menuName")).toBe("Danh mục sản phẩm");
    expect(industryText("brandInfo")).toBe("Thông tin thương hiệu");
  });

  it("general has none of the words of the food trade", () => {
    setIndustry("general");
    const texts = [
      ...Object.values(PILLAR_LABELS).filter((text) => text !== "Xu hướng"),
      ...Object.values(VIDEO_FORMAT_NAMES),
      ...Object.values(VIDEO_FORMAT_DESCRIPTIONS),
      ...(Object.keys(INDUSTRY_TEXT) as IndustryTextKey[]).map((key) => industryText(key)),
    ];
    expect(texts.filter((text) => FOOD_WORDS.test(text))).toEqual([]);
  });

  it("goes back to the food words, every one of them", () => {
    setIndustry("general");
    setIndustry("food");
    expect(VIDEO_FORMAT_NAMES.guest_pov).toBe("Góc nhìn khách hàng");
    expect(VIDEO_FORMAT_DESCRIPTIONS.space).toBe("Không gian, bầu không khí và câu chuyện bản sắc thương hiệu.");
    expect(PILLAR_LABELS.brand_story).toBe("Câu chuyện thương hiệu");
    expect(industryText("menuLink")).toBe("Mở Cài đặt · Menu món");
  });
});
