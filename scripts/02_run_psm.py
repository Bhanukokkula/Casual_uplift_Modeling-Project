"""Fit propensity score model, run 1:1 matching, validate balance, save figures."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import load_data, split_features_labels
from src.logging_setup import setup_logging, get_logger
from src.plots import plot_love_plot, plot_propensity_overlap
from src.psm import run_psm_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)
    cfg = load_config(args.config)

    df = load_data(cfg)
    _, treatment, _ = split_features_labels(df, cfg)

    psm_result = run_psm_pipeline(df, cfg)

    # Save matched cohort
    matched_path = cfg.paths.matched_data
    matched_path.parent.mkdir(parents=True, exist_ok=True)
    psm_result.matched_df.to_parquet(matched_path, index=False)
    logger.info("Matched cohort saved to %s", matched_path)

    # Persist PSM result for downstream scripts
    psm_cache = Path("data/processed/psm_result.pkl")
    with open(psm_cache, "wb") as f:
        pickle.dump(psm_result, f)
    logger.info("PSM result cached to %s", psm_cache)

    plot_love_plot(psm_result.smd_pre, psm_result.smd_post, cfg)
    plot_propensity_overlap(psm_result, treatment, cfg)
    logger.info("PSM figures saved.")


if __name__ == "__main__":
    main()
