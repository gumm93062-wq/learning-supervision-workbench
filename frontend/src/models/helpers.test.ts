import { describe, expect, it } from "vitest";
import { pickBestModel } from "./helpers";
import type { ModelVersion } from "../types";

describe("best model selection", () => {
  it("shows the testable best PT when its ONNX export has the same metric", () => {
    const base = { status: "active", map50: 0.83, created_at: "2026-11-11T00:00:00Z" } as ModelVersion;
    const pt = { ...base, id: "pt", format: "pt", artifact_type: "best" } as ModelVersion;
    const onnx = { ...base, id: "onnx", format: "onnx", artifact_type: "onnx", created_at: "2026-11-12T00:00:00Z" } as ModelVersion;
    expect(pickBestModel([onnx, pt])?.id).toBe("pt");
  });
});
