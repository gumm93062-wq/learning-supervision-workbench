// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LocalDirectoryImportModal } from "./LocalDirectoryImportModal";
import type { Dataset } from "../types";

const dataset: Dataset = {
  id: "ds_local", name: "Local set", description: null, task_type: "detect",
  image_count: 0, annotated_image_count: 0, class_count: 0, created_at: "", updated_at: "",
};

let root: Root | undefined;
let container: HTMLDivElement | undefined;

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
});

describe("LocalDirectoryImportModal", () => {
  it("submits a bounded directory, persisted split and recursion choice, then refreshes", async () => {
    const onScan = vi.fn().mockResolvedValue({ total_found: 3, imported: 2, skipped: 1, invalid: 0 });
    const onCompleted = vi.fn().mockResolvedValue(undefined);
    await act(async () => {
      root?.render(<LocalDirectoryImportModal dataset={dataset} importRoot="allowed-import-root" onClose={vi.fn()} onScan={onScan} onCompleted={onCompleted} />);
    });

    const path = container?.querySelector<HTMLInputElement>('input:not([type="checkbox"])');
    const split = container?.querySelector<HTMLSelectElement>("select");
    const recursive = container?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(path, "road-images");
      path?.dispatchEvent(new Event("input", { bubbles: true }));
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")?.set?.call(split, "val");
      split?.dispatchEvent(new Event("change", { bubbles: true }));
      recursive?.click();
    });

    const scan = Array.from(container?.querySelectorAll<HTMLButtonElement>("button") ?? []).find((item) => item.textContent === "扫描并导入图片");
    await act(async () => scan?.click());

    expect(onScan).toHaveBeenCalledWith(dataset.id, "road-images", "val", false);
    expect(onCompleted).toHaveBeenCalledOnce();
    expect(container?.textContent).toContain("已导入");
    expect(container?.textContent).toContain("扫描完成");
  });
});
