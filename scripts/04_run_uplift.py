"""Train T-Learner and X-Learner, evaluate on held-out set, save results."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import load_data, split_features_labels
from src.evaluation import (
    compute_qini_curve,
    compute_decile_analysis,
    persuadable_segment_analysis,
)
from src.logging_setup import setup_logging, get_logger
from src.plots import (
    plot_qini_curves,
    plot_uplift_curves,
    plot_decile_barchart,
    plot_feature_importance,
)
from src.psm import estimate_propensity_scores
from src.uplift import (
    fit_t_learner,
    fit_x_learner,
    predict_cate,
    train_test_split_stratified,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)
    cfg = load_config(args.config)

    df = load_data(cfg)

    # Load PSM model for propensity scores
    psm_cache = Path("data/processed/psm_result.pkl")
    with open(psm_cache, "rb") as f:
        psm_result = pickle.load(f)

    train_df, test_df = train_test_split_stratified(df, cfg)

    X_train, t_train, y_train = split_features_labels(train_df, cfg)
    X_test, t_test, y_test = split_features_labels(test_df, cfg)

    ps_train = estimate_propensity_scores(psm_result.ps_model, X_train)
    ps_test = estimate_propensity_scores(psm_result.ps_model, X_test)

    # T-Learner
    logger.info("Fitting T-Learner...")
    t_result = fit_t_learner(X_train, t_train, y_train, cfg)
    t_result = predict_cate(t_result, X_test, t_test, y_test)

    # X-Learner
    logger.info("Fitting X-Learner...")
    x_result = fit_x_learner(X_train, t_train, y_train, ps_train, cfg)
    x_result = predict_cate(x_result, X_test, t_test, y_test, propensity_scores_test=ps_test)

    # Evaluation
    qini_t = compute_qini_curve(t_result)
    qini_x = compute_qini_curve(x_result)
    decile_t = compute_decile_analysis(t_result)
    decile_x = compute_decile_analysis(x_result)
    persuadable_t = persuadable_segment_analysis(t_result)
    persuadable_x = persuadable_segment_analysis(x_result)

    # Figures
    plot_qini_curves([qini_t, qini_x], cfg)
    plot_uplift_curves([qini_t, qini_x], cfg)
    plot_decile_barchart([decile_t, decile_x], cfg)
    if t_result.feature_importances is not None:
        plot_feature_importance(t_result.feature_importances, "T-Learner", cfg)

    # Persist model results
    models_cache = Path("data/processed/uplift_results.pkl")
    with open(models_cache, "wb") as f:
        pickle.dump({"t_learner": t_result, "x_learner": x_result}, f)

    # Append to results.json
    results_path = cfg.paths.results
    try:
        with open(results_path) as f:
            report = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        report = {}

    report["uplift"] = {
        "T-Learner": {
            "qini_coefficient": qini_t.qini_coefficient,
            "auuc": qini_t.auuc,
            "best_params": t_result.best_params,
            "persuadable_top20pct": persuadable_t,
        },
        "X-Learner": {
            "qini_coefficient": qini_x.qini_coefficient,
            "auuc": qini_x.auuc,
            "best_params": x_result.best_params,
            "persuadable_top20pct": persuadable_x,
        },
    }
    with open(results_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("Uplift results written to %s", results_path)


if __name__ == "__main__":
    main()
