"""Build a local study-area inference bundle from a managed best.pt model."""

from __future__ import annotations

import argparse

from app.core.config import Settings
from app.core.database import Database
from app.core.storage import Storage
from app.models.study_area_bundle import StudyAreaBundleService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", help="Starter managed best.pt model ID")
    parser.add_argument("--confidence", type=float, default=0.5)
    args = parser.parse_args()
    settings = Settings.from_env()
    database = Database(settings.database_url)
    try:
        with database.session_factory() as session:
            directory = StudyAreaBundleService(Storage(settings.data_dir, settings.import_root)).build(
                session, args.model_id, args.confidence
            )
        print(directory)
    finally:
        database.dispose()


if __name__ == "__main__":
    main()
