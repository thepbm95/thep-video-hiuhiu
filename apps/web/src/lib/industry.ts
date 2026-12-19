import type { VideoFormat } from "@/lib/api";
import { PILLAR_LABELS, VIDEO_FORMAT_DESCRIPTIONS, VIDEO_FORMAT_NAMES } from "@/lib/labels";

/* Industry profile (VIAN_INDUSTRY, apps/api/src/vian_studio/industry.py): the server says it in
 * `GET /api/session` (`industry`). "food" is the food wording the labels have always had; "general"
 * swaps the words of the food trade for those of any product or brand. The records of labels.ts are
 * changed in place (the pages read them while they render), and the few single labels below are read
 * through `industryText` at render time. */

export type Industry = "food" | "general";

const GENERAL_PILLAR_LABELS: Record<string, string> = {
  food_craving: "Sản phẩm nổi bật",
  brand_story: "Câu chuyện thương hiệu",
};

// Same wording as the general video formats of the server (planning formats, industry.py).
const GENERAL_FORMAT_NAMES: Record<VideoFormat, string> = {
  story: "Kể chuyện sản phẩm",
  top3: "Top 3 nổi bật",
  slow_closeup: "Cận cảnh chậm",
  kitchen: "Hậu trường sản xuất",
  guest_pov: "Góc nhìn khách hàng",
  space: "Không gian & Thương hiệu",
  fast_montage: "Nhanh dồn dập",
};

const GENERAL_FORMAT_DESCRIPTIONS: Record<VideoFormat, string> = {
  story: "Kể chuyện một sản phẩm từ lúc chuẩn bị tới lúc hoàn thiện và được trải nghiệm.",
  top3: "Giới thiệu 3 mục khác nhau, mỗi mục một đoạn có tên gọi rõ ràng.",
  slow_closeup: "Cận cảnh chậm từng chi tiết nổi bật, ít chữ.",
  kitchen: "Hậu trường thực hiện: các bước chuẩn bị và hoàn thiện, kiểu “bạn có biết”.",
  guest_pov: "Đi theo góc nhìn của khách hàng: tiếp cận, khám phá, sử dụng và cảm nhận.",
  space: "Không gian, bầu không khí và câu chuyện bản sắc thương hiệu.",
  fast_montage: "Nhiều cảnh cắt nhanh liên tục, video ngắn 15–20 giây.",
};

const FOOD_PILLAR_LABELS = { ...PILLAR_LABELS };
const FOOD_FORMAT_NAMES = { ...VIDEO_FORMAT_NAMES };
const FOOD_FORMAT_DESCRIPTIONS = { ...VIDEO_FORMAT_DESCRIPTIONS };

/* Single labels that name the menu or the restaurant: [food, general]. */
export const INDUSTRY_TEXT = {
  menuName: ["Menu món", "Danh mục sản phẩm"],
  menuLink: ["Mở Cài đặt · Menu món", "Mở Cài đặt · Danh mục sản phẩm"],
  settingsSubtitle: [
    "Menu món, giọng đọc và nhạc dùng khi dựng video.",
    "Danh mục sản phẩm, giọng đọc và nhạc dùng khi dựng video.",
  ],
  importMenu: ["Nhập thực đơn từ tệp của chủ quán", "Nhập danh mục sản phẩm từ tệp"],
  brandInfo: ["Thông tin nhà hàng", "Thông tin thương hiệu"],
} as const satisfies Record<string, readonly [string, string]>;

export type IndustryTextKey = keyof typeof INDUSTRY_TEXT;

let current: Industry = "food";

export function getIndustry(): Industry {
  return current;
}

/** Anything but "general" (a missing field of an older server too) is the food wording. */
export function setIndustry(value: unknown): void {
  current = value === "general" ? "general" : "food";
  const general = current === "general";
  Object.assign(PILLAR_LABELS, general ? GENERAL_PILLAR_LABELS : FOOD_PILLAR_LABELS);
  Object.assign(VIDEO_FORMAT_NAMES, general ? GENERAL_FORMAT_NAMES : FOOD_FORMAT_NAMES);
  Object.assign(
    VIDEO_FORMAT_DESCRIPTIONS,
    general ? GENERAL_FORMAT_DESCRIPTIONS : FOOD_FORMAT_DESCRIPTIONS,
  );
}

/** The label `key` in the wording of the industry in force. */
export function industryText(key: IndustryTextKey): string {
  const [food, general] = INDUSTRY_TEXT[key];
  return current === "general" ? general : food;
}
