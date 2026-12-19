import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import EditWorkspace from "./EditWorkspace";
import { asTimelineDetail, makeEditorTimeline, transitionRulesFixture } from "./editorFixtures";
import * as steamApi from "./steam/steamApi";

vi.mock("./steam/steamApi", () => ({ getSteamClips: vi.fn(), setSteamOpen: vi.fn(), setSteamOn: vi.fn() }));

const detail = () => asTimelineDetail({ ...makeEditorTimeline(), updated_at: "2026-12-10T10:00:00Z" });
const cards = () => screen.getAllByRole("button", { name: /^Cảnh \d+, / });

beforeEach(() => vi.resetAllMocks());

describe("EditWorkspace: khói nóng đã bỏ (chủ, 19/12)", () => {
  it("không hỏi máy chủ về khói và không có phần Khói nóng, kể cả khi đặt biến NEXT_PUBLIC_STEAM_LID", async () => {
    vi.stubEnv("NEXT_PUBLIC_STEAM_LID", "1");
    try {
      render(<EditWorkspace detail={detail()} title="Video thử" statusLabel="Chưa dựng" rules={transitionRulesFixture} />);
      fireEvent.click(cards()[1]);
      await Promise.resolve();
      expect(steamApi.getSteamClips).not.toHaveBeenCalled();
      expect(screen.queryByRole("region", { name: "Khói nóng của cảnh này" })).not.toBeInTheDocument();
      expect(screen.queryByText("Vung mở ở giây nào?")).not.toBeInTheDocument();
    } finally {
      vi.unstubAllEnvs();
    }
  });
});
