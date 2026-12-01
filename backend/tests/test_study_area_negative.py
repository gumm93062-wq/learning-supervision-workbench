from __future__ import annotations

import io

from PIL import Image

from app.core.database import Base, Database
from app.core.models import Dataset, ModelTestRecord, ModelVersion
from app.core.storage import Storage
from app.dataset.exchange.yolo import export_dataset_directory
from app.dataset.images import add_reviewed_background_image, add_uploaded_images
from app.dataset.validation import validate_dataset
from app.models.service import ModelService


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(output, format="PNG")
    return output.getvalue()


def test_reviewed_negative_is_exported_with_empty_label_and_is_idempotent(tmp_path):
    dataset_id = "ds_materials"
    storage = Storage(tmp_path / "data", tmp_path / "imports")
    database = Database(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(database.engine)
    with database.session_factory() as session:
        session.add(Dataset(id=dataset_id, name="materials", task_type="segment"))
        session.commit()
        first = add_reviewed_background_image(session, storage, dataset_id, "table.png", _png(), "test_bowl")
        second = add_reviewed_background_image(session, storage, dataset_id, "table.png", _png(), "test_bowl")
        unreviewed = add_uploaded_images(session, storage, dataset_id, [("unknown.png", _png())], "train")[0]
        assert first.id == second.id
        assert first.status == "background" and first.split == "train"
        exported = export_dataset_directory(session, storage, dataset_id, tmp_path / "export")
        assert exported["background_image_counts"]["train"] == 1
        assert exported["counts"]["train"] == 1
        assert exported["skipped_image_counts"]["train"] == 1
        assert exported["annotated_image_counts"]["train"] == 0
        assert (tmp_path / "export" / "labels" / "train" / f"{first.id}.txt").read_text() == ""
        report = validate_dataset(session, storage, dataset_id)
        unannotated = [issue.image_id for issue in report.issues if issue.code == "image_unannotated"]
        assert unannotated == [unreviewed.id]
    database.dispose()


def test_reviewed_quick_test_records_the_human_non_study_decision(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "imports")
    database = Database(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(database.engine)
    with database.session_factory() as session:
        session.add(Dataset(id="ds_materials", name="materials", task_type="segment"))
        session.add(ModelVersion(
            id="model_best", name="study area", dataset_id="ds_materials", model_path="managed.pt", task_type="segment",
        ))
        image_path = storage.write_model_test_image("model_best", "test_dining", "dining.png", _png())
        session.add(ModelTestRecord(
            id="test_dining", model_id="model_best", file_name="dining.png", image_path=str(image_path),
            result_json={"detections": [{"class_name": "paper_notebook", "confidence": 0.257}]},
        ))
        session.commit()
        service = ModelService(storage)
        first = service.add_test_as_background(session, "model_best", "test_dining")
        second = service.add_test_as_background(session, "model_best", "test_dining")
        assert first.id == second.id
        assert session.get(ModelTestRecord, "test_dining").result_json["human_review"] == "not_study_area"
    database.dispose()
