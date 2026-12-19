import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import TransitionPopover from "./TransitionPopover";
import { catalogFixture, formatFixture, FORMAT_TRANSITION_IDS, optionsFixture, SOFT_IDS } from "./transitionFixtures";
import { strongOf } from "./transitionRules";

const ids = (data: { transitions: { id: string }[] }) => data.transitions.map((item) => item.id);

function list(data: ReturnType<typeof formatFixture>) {
  render(
    <TransitionPopover
      index={0}
      transitions={["cut", "cut"]}
      status="ready"
      data={data}
      pictureA={null}
      pictureB={null}
      busy={false}
      error={null}
      left={8}
      caret={40}
      onApply={vi.fn()}
      onCancel={vi.fn()}
      onRetry={vi.fn()}
    />
  );
  return screen.getByRole("group", { name: "Các kiểu chuyển cảnh" });
}

describe("bản giả toàn danh mục khác bản giả theo kiểu video", () => {
  it("toàn danh mục có đủ 26 mã (cả hai zoom) và không tự nhận là kiểu nào", () => {
    const catalog = catalogFixture();
    expect(catalog.transitions).toHaveLength(26);
    expect(ids(catalog)).toEqual(expect.arrayContaining(["zoom", "zoom_strong", "split_curtain"]));
    expect(catalog.format).not.toBe("story");
    expect(optionsFixture().format).toBe(catalog.format);
  });

  it("story: 13 mã, không có zoom nhẹ lẫn zoom mạnh", () => {
    const story = formatFixture("story");
    expect(story.format).toBe("story");
    expect(story.transitions).toHaveLength(13);
    expect(ids(story)).not.toContain("zoom");
    expect(ids(story)).not.toContain("zoom_strong");
    expect(ids(story)).toEqual(FORMAT_TRANSITION_IDS.story);
  });

  it.each(["top3", "fast_montage"] as const)("%s: có cả zoom nhẹ và zoom mạnh, 15 mã", (format) => {
    const data = formatFixture(format);
    expect(data.format).toBe(format);
    expect(data.transitions).toHaveLength(15);
    expect(ids(data)).toEqual(expect.arrayContaining(["zoom", "zoom_strong"]));
  });

  it("cờ mạnh/nhẹ của bản theo kiểu giống bản toàn danh mục (mục nhẹ trong kiểu vẫn nhẹ, hai zoom đều mạnh)", () => {
    const top3 = formatFixture("top3");
    const strong = strongOf(top3.transitions);
    const soft = ids(top3).filter((id) => (SOFT_IDS as readonly string[]).includes(id));
    expect(soft).toEqual(["cut", "match_cut"]);
    for (const id of soft) expect(strong(id)).toBe(false);
    expect(strong("zoom")).toBe(true);
    expect(strong("zoom_strong")).toBe(true);
  });
});

describe("popover chọn chuyển cảnh theo kiểu video", () => {
  it.each(["top3", "fast_montage"] as const)("%s: hiện cả 'Zoom nhẹ' và 'Zoom mạnh'", (format) => {
    const group = list(formatFixture(format));
    expect(within(group).getByText("Zoom nhẹ")).toBeInTheDocument();
    expect(within(group).getByText("Zoom mạnh")).toBeInTheDocument();
    expect(within(group).getAllByRole("button")).toHaveLength(15);
  });

  it("story: không hiện zoom nào", () => {
    const group = list(formatFixture("story"));
    expect(within(group).queryByText("Zoom nhẹ")).not.toBeInTheDocument();
    expect(within(group).queryByText("Zoom mạnh")).not.toBeInTheDocument();
    expect(within(group).getAllByRole("button")).toHaveLength(13);
  });
});
