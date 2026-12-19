/**
 * Bản giả của `GET /formats/{id}/transitions` cho test và ảnh chụp. Có HAI loại, đừng lẫn:
 * - `catalogFixture()` (cũng đặt tên `optionsFixture`): TOÀN DANH MỤC 26 chuyển cảnh, không thuộc kiểu video nào;
 * - `formatFixture(kiểu)`: đúng những chuyển cảnh server cho kiểu đó (`planning/formats.py`): "story" 13 mã
 *   (không có zoom), "top3" và "fast_montage" 15 mã (có cả `zoom` và `zoom_strong`).
 */
import { TRANSITION_LABELS } from "@/lib/labels";
import type { FormatTransitions, TransitionOption } from "./transitionApi";

/** Chuyển cảnh nhẹ theo luật nhà (planning/effects.py SOFT_TRANSITIONS); chỉ để dựng bản giả. */
export const SOFT_IDS = ["cut", "match_cut", "dissolve", "fade_black", "blur"] as const;

/**
 * Mã chuyển cảnh từng kiểu video được dùng, theo thứ tự danh mục. Chép từ `FORMATS[kiểu].transitions` (formats.py);
 * test Python `test_transition_fixture_matches_formats.py` giữ khớp. Chỉ ghi các kiểu có test dùng.
 */
export const FORMAT_TRANSITION_IDS = {
  story: [
    "cut",
    "match_cut",
    "dissolve",
    "slide",
    "slide_right",
    "wipe_left",
    "circle_open",
    "fade_white",
    "whip",
    "cube_flip",
    "light_leak",
    "lens_warp",
    "split_curtain",
  ],
  top3: [
    "cut",
    "match_cut",
    "slide",
    "zoom",
    "zoom_strong",
    "slide_right",
    "slide_up",
    "wipe_left",
    "wipe_right",
    "radial",
    "pixelize",
    "whip",
    "zoom_through",
    "flash_hit",
    "spin",
  ],
  fast_montage: [
    "cut",
    "match_cut",
    "zoom",
    "zoom_strong",
    "slide_right",
    "slide_up",
    "slide_down",
    "wipe_left",
    "wipe_right",
    "radial",
    "pixelize",
    "whip",
    "zoom_through",
    "flash_hit",
    "spin",
  ],
} as const;

export type FixtureFormat = keyof typeof FORMAT_TRANSITION_IDS;

const FORMAT_NAMES: Record<FixtureFormat, string> = {
  story: "Kể chuyện món",
  top3: "Top 3 món",
  fast_montage: "Nhanh dồn dập",
};

function option(id: string): TransitionOption {
  return { id, label: TRANSITION_LABELS[id], strong: !(SOFT_IDS as readonly string[]).includes(id) };
}

/** Toàn danh mục (mọi mã có tên trong labels.ts), KHÔNG phải của một kiểu video. */
export function catalogFixture(overrides: Partial<FormatTransitions> = {}): FormatTransitions {
  const transitions = Object.keys(TRANSITION_LABELS).map(option);
  return { format: "catalog", name: "Toàn danh mục", max_strong: 2, transitions, ...overrides };
}

/** Giữ tên cũ cho các test chỉ cần "có đủ mục để chọn". */
export const optionsFixture = catalogFixture;

/** Đúng danh sách một kiểu video được dùng (theo thứ tự danh mục, như server). */
export function formatFixture(format: FixtureFormat, overrides: Partial<FormatTransitions> = {}): FormatTransitions {
  const wanted: readonly string[] = FORMAT_TRANSITION_IDS[format];
  const transitions = Object.keys(TRANSITION_LABELS).filter((id) => wanted.includes(id)).map(option);
  return { format, name: FORMAT_NAMES[format], max_strong: 2, transitions, ...overrides };
}
