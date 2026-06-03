"""Compute Naive, IPW, and AIPW ATE estimates with bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import load_data, split_features_labels
from src.estimators import bootstrap_ate, naive_ate, ipw_ate, aipw_ate, fit_outcome_model
from src.logging_setup import setup_logging, get_logger
from src.plots import plot_ate_forest
from src.psm import estimate_propensity_scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)
    cfg = load_config(args.config)

    df = load_data(cfg)
    X, treatment, y = split_features_labels(df, cfg)

    # Load cached PSM model for propensity scores
    psm_cache = Path("data/processed/psm_result.pkl")
    with open(psm_cache, "rb") as f:
        psm_result = pickle.load(f)

    ps = estimate_propensity_scores(psm_result.ps_model, X)
    outcome_model = fit_outcome_model(X, treatment, y, seed=cfg.seed)

    logger.info("Computing Naive ATE...")
    naive_result = bootstrap_ate(naive_ate, y, treatment, cfg)

    logger.info("Computing IPW ATE...")
    ipw_result = bootstrap_ate(
        ipw_ate, y, treatment, cfg,
        propensity_scores=ps,
        trim_lower_pct=cfg.ipw.trim_lower_pct,
        trim_upper_pct=cfg.ipw.trim_upper_pct,
    )

    logger.info("Computing AIPW ATE...")
    aipw_result = bootstrap_ate(
        aipw_ate, y, treatment, cfg,
        propensity_scores=ps,
        outcome_model=outcome_model,
        X=X,
        trim_lower_pct=cfg.ipw.trim_lower_pct,
        trim_upper_pct=cfg.ipw.trim_upper_pct,
    )

    results = [naive_result, ipw_result, aipw_result]
    plot_ate_forest(results, cfg)

    # Append to results.json
    results_path = cfg.paths.results
    results_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(results_path) as f:
            report = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        report = {}

    report["ate"] = {
        r.estimator: {
            "ate": r.ate,
            "ci_lower": r.ci_lower,
            "ci_upper": r.ci_upper,
            "ci_level": r.ci_level,
        }
        for r in results
    }
    with open(results_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("ATE results written to %s", results_path)


if __name__ == "__main__":
    main()
