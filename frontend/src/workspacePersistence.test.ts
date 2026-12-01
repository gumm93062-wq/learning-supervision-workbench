import { describe, expect, it } from "vitest";
import { parseWorkspaceState, serializeWorkspaceState } from "./workspacePersistence";

describe("workspace state persistence", () => {
  it("round-trips the selected dataset, image, and view", () => {
    const state = { datasetId: "ds_1", imageId: "img_1", view: "annotation" as const };
    expect(parseWorkspaceState(serializeWorkspaceState(state))).toEqual(state);
  });

  it("uses a safe workspace default for corrupt or unsupported state", () => {
    expect(parseWorkspaceState("not-json")).toEqual({ view: "workspace" });
    expect(parseWorkspaceState('{"datasetId":"ds_1","view":"enterprise"}')).toEqual({ datasetId: "ds_1", view: "workspace" });
  });
});
