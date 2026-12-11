import { describe, expect, it } from "vitest";
import type { DishLabelOut, DishSuggestionOut } from "@/lib/api";
import { prefillDishes, reasonForLabel, sourceText, topSource } from "./dishLabelModel";

const sug = (dish: string, sources: string[], scenes = 1, of = 1): DishSuggestionOut => ({
  dish,
  sources,
  scenes,
  of,
  snippet: null,
  confidence: 0.9,
});

describe("prefillDishes: chỉ chọn sẵn khi chắc chắn", () => {
  it("một gợi ý duy nhất từ nguồn mạnh nhất (chữ trên clip) thì chọn sẵn", () => {
    expect(prefillDishes([sug("Miến trộn", ["text"])])).toEqual(["Miến trộn"]);
    expect(prefillDishes([sug("Miến trộn", ["staff"])])).toEqual(["Miến trộn"]);
    expect(prefillDishes([sug("Miến trộn", ["catalog_strong"])])).toEqual(["Miến trộn"]);
  });

  it("một gợi ý mạnh cùng nhiều gợi ý yếu hơn vẫn chọn sẵn gợi ý mạnh", () => {
    expect(prefillDishes([sug("Miến trộn", ["text", "catalog"]), sug("Bánh gối", ["filename"])])).toEqual(["Miến trộn"]);
  });

  it("hai gợi ý cùng nguồn mạnh nhất thì để trống", () => {
    expect(prefillDishes([sug("Miến trộn", ["text"]), sug("Bánh gối", ["text"])])).toEqual([]);
  });

  it("chỉ có gợi ý yếu thì để trống", () => {
    expect(prefillDishes([sug("Miến trộn", ["text_loose"])])).toEqual([]);
    expect(prefillDishes([sug("Miến trộn", ["catalog"])])).toEqual([]);
    expect(prefillDishes([sug("Miến trộn", ["filename"])])).toEqual([]);
  });

  it("không có gợi ý thì để trống", () => {
    expect(prefillDishes([])).toEqual([]);
  });
});

describe("nguồn gợi ý", () => {
  it("topSource lấy nguồn tốt nhất; nguồn lạ xếp cuối", () => {
    expect(topSource(sug("A", ["filename", "text"]))).toBe("text");
    expect(topSource(sug("A", ["lạ"]))).toBe("lạ");
  });
  it("sourceText nói bằng lời thường", () => {
    expect(sourceText("text")).toBe("chữ trên clip");
    expect(sourceText("staff")).toBe("nhân viên báo");
    expect(sourceText("catalog_strong")).toBe("danh mục");
    expect(sourceText("filename")).toBe("tên tệp");
  });
});

describe("reasonForLabel", () => {
  const label = (over: Partial<DishLabelOut>): DishLabelOut => ({
    level: "clip",
    dishes: [],
    no_dish: false,
    confirmed_by: "Chị Lan",
    confirmed_at: "2026-11-11T03:00:00Z",
    overrode_text: false,
    state: "fresh",
    ...over,
  });
  it("nhãn bị nhân viên báo sai thì nói rõ món nào", () => {
    expect(reasonForLabel(label({ state: "suspended", suspended_dishes: ["Miến trộn"] }))).toBe(
      "Nhân viên báo không phải Miến trộn. Hãy xác nhận lại."
    );
  });
  it("món không còn trong menu", () => {
    expect(reasonForLabel(label({ state: "orphaned", orphaned_dishes: ["Phở cũ"] }))).toBe(
      "Món không còn trong menu. Hãy xác nhận lại."
    );
  });
  it("nhãn bình thường thì không có lý do", () => {
    expect(reasonForLabel(label({}))).toBeNull();
    expect(reasonForLabel(null)).toBeNull();
  });
});
