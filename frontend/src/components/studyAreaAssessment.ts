import type { InferenceDetection, InferenceResult, StudyAreaAssessment } from "../types";

const specific = new Set(["textbook_open", "textbook_closed", "paper_notebook"]);
const materials = new Set([...specific, "stationery"]);
const specificThreshold = 0.5;
const stationeryThreshold = 0.75;

export function confirmedStudyMaterialDetections(result: InferenceResult, threshold: number, studyAreaModel: boolean): {
  confirmed: Array<{ item: InferenceDetection; index: number }>;
  withheldCount: number;
} {
  const aboveThreshold = result.detections
    .map((item, index) => ({ item, index }))
    .filter(({ item }) => item.confidence >= threshold);
  if (!studyAreaModel) return { confirmed: aboveThreshold, withheldCount: 0 };
  const confirmed = aboveThreshold.filter(({ item }) =>
    materials.has(item.class_name.trim().toLowerCase()) &&
    (item.class_name.trim().toLowerCase() === "stationery"
      ? item.confidence >= Math.max(threshold, stationeryThreshold)
      : item.confidence >= Math.max(threshold, specificThreshold)));
  return { confirmed, withheldCount: aboveThreshold.length - confirmed.length };
}

/** Also renders older saved tests while the local backend is still running. */
export function studyAreaAssessment(result: InferenceResult, threshold: number, knownStudyAreaModel = false): StudyAreaAssessment | null {
  if (result.study_area?.verdict && result.study_area.confidence_threshold === threshold) return result.study_area;
  if (result.task_type !== "segment" && result.task_type !== "detect") return null;
  const known = result.detections.some((item) => materials.has(item.class_name.trim().toLowerCase()));
  if (!known && !knownStudyAreaModel) return null;
  const evidence = result.detections.filter((item) => materials.has(item.class_name.trim().toLowerCase()) && item.confidence >= threshold);
  const matched = [...new Set(evidence.map((item) => item.class_name))].sort();
  const strong = evidence.some((item) => (specific.has(item.class_name.trim().toLowerCase()) && item.confidence >= Math.max(threshold, specificThreshold)) ||
    (item.class_name.trim().toLowerCase() === "stationery" && item.confidence >= Math.max(threshold, stationeryThreshold)));
  const verdict = strong ? "study_area" : evidence.length ? "uncertain" : "not_study_area";
  return {
    verdict,
    is_study_area: verdict === "study_area" ? true : verdict === "not_study_area" ? false : null,
    matched_items: matched,
    confidence_threshold: threshold,
    specific_threshold: specificThreshold,
    stationery_threshold: stationeryThreshold,
  };
}
