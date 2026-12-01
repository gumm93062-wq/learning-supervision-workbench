import { describe, expect, it } from "vitest";
import { clampLabelPosition, displaySizeForImage } from "./modelTestHelpers";

describe("model quick-test presentation helpers", () => {
  it("fits portrait and landscape images without changing their aspect ratio", () => {
    expect(displaySizeForImage(430, 575, 950)).toEqual({ width: 344, height: 460 });
    expect(displaySizeForImage(1200, 600, 800)).toEqual({ width: 800, height: 400 });
  });

  it("keeps long labels within the image edges", () => {
    expect(clampLabelPosition(95, -20, "paper_notebook 84%", 100, 80)).toEqual({ x: 0, y: 0 });
    expect(clampLabelPosition(20, 75, "pen 61%", 100, 80)).toEqual({ x: 20, y: 60 });
  });
});
