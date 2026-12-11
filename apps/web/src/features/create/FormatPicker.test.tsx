import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import FormatPicker from "./FormatPicker";
import { expectNoBannedWords } from "@/test/visibleText";

describe("FormatPicker (Kiểu video)", () => {
  it("có Để AI chọn và 7 kiểu, mỗi thẻ một câu mô tả; mặc định Để AI chọn", () => {
    const { container } = render(<FormatPicker value="auto" onChange={vi.fn()} />);
    const group = screen.getByRole("group", { name: "Kiểu video" });
    const radios = within(group).getAllByRole("radio");
    expect(radios).toHaveLength(8);
    expect(within(group).getByLabelText("Để AI chọn")).toBeChecked();
    for (const name of ["Kể chuyện sản phẩm", "Top 3 nổi bật", "Cận cảnh chậm", "Hậu trường sản xuất", "Góc nhìn khách hàng", "Không gian & Thương hiệu", "Nhanh dồn dập"]) {
      expect(within(group).getByLabelText(name)).not.toBeChecked();
    }
    expect(within(group).getByLabelText("Top 3 nổi bật")).toHaveAccessibleDescription(
      "Giới thiệu 3 mục khác nhau, mỗi mục một đoạn có tên gọi rõ ràng."
    );
    expectNoBannedWords(container);
  });

  it("bấm một kiểu thì báo đúng khoá kiểu", () => {
    const onChange = vi.fn();
    render(<FormatPicker value="auto" onChange={onChange} />);
    fireEvent.click(screen.getByLabelText("Nhanh dồn dập"));
    expect(onChange).toHaveBeenCalledWith("fast_montage");
  });
});
