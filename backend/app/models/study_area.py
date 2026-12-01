from __future__ import annotations

from typing import Any


# The existing materials model recognizes these four objects. This is a
# transparent rule over its predictions, not a separately trained scene model.
STUDY_MATERIAL_CLASSES = frozenset({"textbook_open", "textbook_closed", "paper_notebook", "stationery"})
SPECIFIC_MATERIAL_CLASSES = STUDY_MATERIAL_CLASSES - {"stationery"}
SPECIFIC_CONFIDENCE_FLOOR = 0.5
# The broad stationery class also fires on tableware in user-reviewed tests.
# Require stronger evidence before letting it decide a scene on its own.
STATIONERY_CONFIDENCE_FLOOR = 0.75


def assess_study_area(
    task_type: str,
    class_names: dict[int, str],
    detections: list[dict[str, Any]],
    confidence: float,
) -> dict[str, Any] | None:
    """Classify an image of a desk using a managed materials model's detections.

    None means that this model has no known study-material classes, so its
    quick-test result must not be presented as a study-area decision.
    """
    if task_type not in {"detect", "segment"}:
        return None
    material_indexes = {
        index for index, name in class_names.items()
        if name.strip().lower() in STUDY_MATERIAL_CLASSES
    }
    if not material_indexes:
        return None
    evidence = [
        (class_names[item["class_index"]], item["confidence"])
        for item in detections
        if item.get("class_index") in material_indexes
        and isinstance(item.get("confidence"), (int, float))
        and item["confidence"] >= confidence
    ]
    matched = sorted({name for name, _ in evidence})
    specific = any(
        name.strip().lower() in SPECIFIC_MATERIAL_CLASSES and score >= max(confidence, SPECIFIC_CONFIDENCE_FLOOR)
        for name, score in evidence
    )
    strong_stationery = any(
        name.strip().lower() == "stationery" and score >= max(confidence, STATIONERY_CONFIDENCE_FLOOR)
        for name, score in evidence
    )
    verdict = "study_area" if specific or strong_stationery else "uncertain" if evidence else "not_study_area"
    return {
        "verdict": verdict,
        "is_study_area": True if verdict == "study_area" else False if verdict == "not_study_area" else None,
        "matched_items": matched,
        "confidence_threshold": confidence,
        "specific_threshold": SPECIFIC_CONFIDENCE_FLOOR,
        "stationery_threshold": STATIONERY_CONFIDENCE_FLOOR,
    }
