from pathlib import Path

import torch

from app.training.artifacts.checkpoints import rebind_checkpoint_data


def test_rebind_checkpoint_data_preserves_resume_state(tmp_path: Path) -> None:
    checkpoint = tmp_path / "last.pt"
    data = tmp_path / "dataset" / "data.yaml"
    data.parent.mkdir()
    data.write_text("train: images/train\nval: images/val\n", encoding="utf-8")
    torch.save({"epoch": 6, "optimizer": {"step": 7}, "train_args": {"data": "missing/data.yaml"}}, checkpoint)

    rebind_checkpoint_data(checkpoint, data)

    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert restored["train_args"]["data"] == str(data)
    assert restored["epoch"] == 6
    assert restored["optimizer"] == {"step": 7}
