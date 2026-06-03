"""Download the Criteo Uplift v2.1 dataset and convert to Parquet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import download_dataset, csv_to_parquet
from src.logging_setup import setup_logging, get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)
    cfg = load_config(args.config)

    raw_dir = cfg.paths.raw_data.parent
    csv_path = download_dataset(raw_dir)

    parquet_path = cfg.paths.processed_data
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    csv_to_parquet(csv_path, parquet_path)
    logger.info("Data pipeline complete.")


if __name__ == "__main__":
    main()
