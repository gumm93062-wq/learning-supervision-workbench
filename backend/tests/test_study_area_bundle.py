import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.errors import ValidationError
from app.core.storage import Storage
from app.models.study_area_bundle import StudyAreaBundleService


class FakeSession:
    def __init__(self, model):
        self.model = model

    def get(self, _model_type, _model_id):
        return self.model

    def scalars(self, _query):
        return [
            SimpleNamespace(class_index=0, name="textbook_open"),
            SimpleNamespace(class_index=1, name="stationery"),
        ]


def test_bundle_uses_only_a_managed_best_checkpoint_and_predicts(monkeypatch, tmp_path: Path):
    storage = Storage(tmp_path / "data", tmp_path / "imports")
    source = storage.model_version_dir("model_best") / "best.pt"
    source.write_bytes(b"test weights")
    model = SimpleNamespace(
        id="model_best", status="active", format="pt", artifact_type="best", task_type="segment",
        model_path=str(source), dataset_id="dataset", training_task_id="train_1",
    )
    service = StudyAreaBundleService(storage)
    directory = service.build(FakeSession(model), "model_best")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert (directory / "model.pt").read_bytes() == b"test weights"
    assert manifest["source_model_id"] == "model_best"
    assert manifest["positive_classes"] == ["stationery", "textbook_open"]
    assert str(tmp_path) not in json.dumps(manifest)

    monkeypatch.setattr(
        "app.models.study_area_bundle.run_managed_inference",
        lambda **_kwargs: [SimpleNamespace(class_index=1, confidence=0.8)],
    )
    assert service.predict(directory.name, tmp_path / "desk.jpg")["is_study_area"] is True
    monkeypatch.setattr("app.models.study_area_bundle.run_managed_inference", lambda **_kwargs: [])
    assert service.predict(directory.name, tmp_path / "table.jpg")["is_study_area"] is False


def test_bundle_rejects_unmanaged_source(tmp_path: Path):
    storage = Storage(tmp_path / "data", tmp_path / "imports")
    external = tmp_path / "external.pt"
    external.write_bytes(b"weights")
    model = SimpleNamespace(
        id="external", status="active", format="pt", artifact_type="best", task_type="segment",
        model_path=str(external), dataset_id="dataset", training_task_id="train_1",
    )
    with pytest.raises(ValidationError) as error:
        StudyAreaBundleService(storage).build(FakeSession(model), "external")
    assert error.value.error_code == "unsafe_path"
