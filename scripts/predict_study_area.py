"""Run a generated study-area model on one local desk image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import Settings
from app.core.storage import Storage
from app.models.study_area_bundle import StudyAreaBundleService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_id")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    settings = Settings.from_env()
    result = StudyAreaBundleService(Storage(settings.data_dir, settings.import_root)).predict(
        args.bundle_id, args.image.expanduser().resolve()
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
