from app.models.schemas import InferenceResult
from app.models.study_area import assess_study_area


CLASSES = {0: "textbook_open", 1: "textbook_closed", 2: "paper_notebook", 3: "stationery", 4: "bowl"}


def test_only_study_materials_make_a_desk_a_study_area():
    bowls = [{"class_index": 4, "confidence": 0.98}]
    assert assess_study_area("segment", CLASSES, bowls, 0.5) == {
        "verdict": "not_study_area",
        "is_study_area": False,
        "matched_items": [],
        "confidence_threshold": 0.5,
        "specific_threshold": 0.5,
        "stationery_threshold": 0.75,
    }
    detections = bowls + [
        {"class_index": 3, "confidence": 0.49},
        {"class_index": 2, "confidence": 0.8},
        {"class_index": 2, "confidence": 0.9},
    ]
    assessment = assess_study_area("segment", CLASSES, detections, 0.5)
    assert assessment["matched_items"] == ["paper_notebook"]
    assert assessment["verdict"] == "study_area"


def test_broad_stationery_predictions_from_reviewed_tableware_do_not_claim_study_area():
    predictions = [
        {"class_index": 3, "confidence": 0.661},
        {"class_index": 3, "confidence": 0.393},
        {"class_index": 3, "confidence": 0.334},
    ]
    assessment = assess_study_area("segment", CLASSES, predictions, 0.25)
    assert assessment["verdict"] == "uncertain"
    assert assessment["is_study_area"] is None
    assert assessment["matched_items"] == ["stationery"]
    assert assess_study_area("segment", CLASSES, [{"class_index": 3, "confidence": 0.81}], 0.25)["verdict"] == "study_area"


def test_low_confidence_notebook_prediction_from_dining_photo_does_not_claim_study_area():
    predictions = [
        {"class_index": 3, "confidence": 0.372},
        {"class_index": 3, "confidence": 0.272},
        {"class_index": 2, "confidence": 0.257},
    ]
    assessment = assess_study_area("segment", CLASSES, predictions, 0.25)
    assert assessment["verdict"] == "uncertain"
    assert assessment["is_study_area"] is None


def test_unrelated_models_do_not_claim_to_classify_study_areas():
    assert assess_study_area("classify", CLASSES, [], 0.5) is None
    assert assess_study_area("segment", {0: "bowl"}, [], 0.5) is None
    assert InferenceResult.model_validate({
        "model_id": "managed", "task_type": "segment", "detections": [],
        "inference_time_ms": 1, "study_area": assess_study_area("segment", CLASSES, [], 0.5),
    }).study_area.is_study_area is False
