from __future__ import annotations

import os
import tempfile
from pathlib import Path


def checkpoint_paths(run_dir: str | Path) -> dict[str, str | None]:
    root = Path(run_dir).expanduser().resolve()
    values: dict[str, str | None] = {}
    for name in ("best", "last"):
        path = root / "weights" / f"{name}.pt"
        values[name] = str(path) if path.is_file() else None
    return values


def rebind_checkpoint_data(checkpoint_path: Path, data_path: Path) -> None:
    """Point Ultralytics epoch resume at the rebuilt managed training export."""
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("train_args"), dict):
        raise ValueError("Training checkpoint has no resumable train_args.")
    if checkpoint["train_args"].get("data") == str(data_path):
        return
    checkpoint["train_args"]["data"] = str(data_path)
    with tempfile.NamedTemporaryFile(prefix="last-data-", suffix=".pt", dir=checkpoint_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, checkpoint_path)
    finally:
        temporary.unlink(missing_ok=True)
