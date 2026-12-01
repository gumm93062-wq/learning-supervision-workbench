from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationError
from app.core.ids import new_id
from app.core.models import ClassLabel, ModelVersion
from app.core.storage import Storage
from app.models.inference import run_managed_inference
from app.models.study_area import SPECIFIC_CONFIDENCE_FLOOR, STATIONERY_CONFIDENCE_FLOOR, STUDY_MATERIAL_CLASSES
from app.models.study_area import assess_study_area


class StudyAreaBundleService:
    """Package a trained materials model with a transparent study-area rule."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def build(self, session: Session, source_model_id: str, confidence: float = 0.5) -> Path:
        if not 0 < confidence <= 1:
            raise ValidationError("invalid_confidence", "Confidence must be greater than zero and at most one.")
        model = session.get(ModelVersion, source_model_id)
        if model is None or model.status != "active" or model.format != "pt" or model.artifact_type != "best" or model.task_type != "segment":
            raise ValidationError("invalid_study_area_source", "Choose an active managed best.pt segmentation model.")
        source = self.storage.managed_model_path(model.model_path)
        classes = list(session.scalars(select(ClassLabel).where(ClassLabel.dataset_id == model.dataset_id)))
        class_names = {item.class_index: item.name for item in classes}
        positive = sorted(name for name in class_names.values() if name.strip().lower() in STUDY_MATERIAL_CLASSES)
        if not positive:
            raise ValidationError("study_material_classes_missing", "The source model has no supported study-material classes.")
        manifest = {
            "schema_version": 1,
            "name": "学习区域识别",
            "kind": "derived_study_area_model",
            "source_model_id": model.id,
            "source_training_task_id": model.training_task_id,
            "task_type": model.task_type,
            "class_names": {str(index): name for index, name in sorted(class_names.items())},
            "positive_classes": positive,
            "confidence_threshold": confidence,
            "decision": "specific_material_or_strong_stationery",
            "specific_confidence_floor": SPECIFIC_CONFIDENCE_FLOOR,
            "stationery_confidence_floor": STATIONERY_CONFIDENCE_FLOOR,
            "input": "desk_image",
        }
        return self.storage.write_study_area_bundle(new_id("study_area"), source, manifest)

    def predict(self, bundle_id: str, image_path: Path) -> dict:
        model_path, manifest = self.storage.study_area_bundle(bundle_id)
        if manifest.get("schema_version") != 1 or manifest.get("kind") != "derived_study_area_model":
            raise ValidationError("invalid_study_area_bundle", "Unsupported study-area model manifest.")
        class_names = {int(index): name for index, name in manifest["class_names"].items()}
        threshold = float(manifest["confidence_threshold"])
        detections = run_managed_inference(
            model_id=bundle_id, model_path=model_path, task_type="segment", image_path=image_path,
            confidence=threshold, iou=0.45, class_names=class_names,
        )
        items = [{"class_index": item.class_index, "confidence": item.confidence} for item in detections]
        assessment = assess_study_area("segment", class_names, items, threshold)
        if assessment is None:
            raise ValidationError("study_material_classes_missing", "The model bundle has no study-material classes.")
        return assessment
