import { describe, expect, it } from "vitest";
import type { InferenceResult } from "../types";
import { confirmedStudyMaterialDetections, studyAreaAssessment } from "./studyAreaAssessment";

function result(items: Array<[string, number]>): InferenceResult {
  return {
    model_id: "managed", task_type: "segment", inference_time_ms: 1,
    detections: items.map(([class_name, confidence], class_index) => ({
      class_index, class_name, confidence, x: 0, y: 0, width: 10, height: 10, polygon: null, obb_points: null,
    })),
  };
}

describe("study area assessment from segmented objects", () => {
  it("does not call the reviewed tableware predictions a study area", () => {
    const bowl = result([["stationery", 0.661], ["stationery", 0.393]]);
    expect(studyAreaAssessment(bowl, 0.25)?.verdict).toBe("uncertain");
    expect(confirmedStudyMaterialDetections(bowl, 0.25, true)).toMatchObject({ confirmed: [], withheldCount: 2 });
  });

  it("withholds the dining photo's weak notebook candidate too", () => {
    const dining = result([["stationery", 0.372], ["stationery", 0.272], ["paper_notebook", 0.257]]);
    expect(studyAreaAssessment(dining, 0.25)?.verdict).toBe("uncertain");
    expect(confirmedStudyMaterialDetections(dining, 0.25, true)).toMatchObject({ confirmed: [], withheldCount: 3 });
  });

  it("accepts a clear notebook or sufficiently strong stationery prediction", () => {
    expect(studyAreaAssessment(result([["paper_notebook", 0.8]]), 0.25)?.verdict).toBe("study_area");
    expect(studyAreaAssessment(result([["stationery", 0.81]]), 0.25)?.verdict).toBe("study_area");
    expect(confirmedStudyMaterialDetections(result([["stationery", 0.81]]), 0.25, true).confirmed).toHaveLength(1);
  });

  it("recomputes after the confidence slider changes", () => {
    const inference = result([["paper_notebook", 0.8]]);
    expect(studyAreaAssessment(inference, 0.25)?.verdict).toBe("study_area");
    expect(studyAreaAssessment(inference, 0.9)?.verdict).toBe("not_study_area");
  });

  it("can report no visible material for the named study area model on older backend responses", () => {
    expect(studyAreaAssessment(result([]), 0.25, true)?.verdict).toBe("not_study_area");
    expect(studyAreaAssessment(result([]), 0.25)).toBeNull();
  });
});
