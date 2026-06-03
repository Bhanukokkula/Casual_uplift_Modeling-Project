"""Tests for src/uplift.py — model fitting, prediction, and data splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.uplift import (
    fit_t_learner,
    fit_x_learner,
    predict_cate,
    train_test_split_stratified,
    grid_search_xgboost,
    UpliftModelResult,
)


def make_uplift_df(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Minimal dataframe with all columns needed for uplift training."""
    rng = np.random.default_rng(seed)
    data = {f"f{i}": rng.normal(0, 1, n) for i in range(12)}
    ps = 0.5
    data["treatment"] = (rng.random(n) < ps).astype("int8")
    # Outcome: treatment effect of +0.1 for treated units
    data["conversion"] = (rng.random(n) < (0.1 + 0.1 * data["treatment"])).astype("int8")
    data["exposure"] = data["treatment"]
    data["visit"] = data["conversion"]
    return pd.DataFrame(data)


def make_fast_cfg():
    """Load config and override to a 1-element grid for speed."""
    from src.config import load_config, XGBoostGridConfig, UpliftConfig
    import dataclasses
    cfg = load_config("config/default.yaml")
    fast_xgb = dataclasses.replace(
        cfg.uplift.xgboost,
        n_estimators=[50],
        max_depth=[3],
        learning_rate=[0.1],
        n_jobs=1,
    )
    fast_uplift = dataclasses.replace(cfg.uplift, xgboost=fast_xgb)
    return dataclasses.replace(cfg, uplift=fast_uplift)


# --- train_test_split_stratified ---

def test_split_sizes():
    """train + test should sum to the original dataset size."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=200)
    train, test = train_test_split_stratified(df, cfg)
    assert len(train) + len(test) == len(df)


def test_split_test_fraction():
    """Test set fraction should be close to cfg.uplift.test_size."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=500)
    _, test = train_test_split_stratified(df, cfg)
    actual_frac = len(test) / 500
    assert abs(actual_frac - cfg.uplift.test_size) < 0.05


def test_split_no_overlap():
    """Train + test rows must reconstruct the original dataset (no duplicates)."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=300)
    train, test = train_test_split_stratified(df, cfg)
    combined = pd.concat([train, test]).sort_values(list(df.columns)).reset_index(drop=True)
    original = df.sort_values(list(df.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, original, check_dtype=False)


# --- grid_search_xgboost ---

def test_grid_search_returns_fitted_model():
    """grid_search_xgboost should return a fitted model and param dict."""
    from xgboost import XGBClassifier
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = pd.Series((rng.random(n) < 0.3).astype(int))
    param_grid = {"n_estimators": [30], "max_depth": [3], "learning_rate": [0.1]}
    model, params = grid_search_xgboost(X, y, param_grid, seed=0)
    assert isinstance(model, XGBClassifier)
    assert "n_estimators" in params
    preds = model.predict_proba(X)
    assert preds.shape == (n, 2)


def test_grid_search_regressor():
    """grid_search_xgboost in regressor mode should return XGBRegressor."""
    from xgboost import XGBRegressor
    rng = np.random.default_rng(1)
    n = 200
    X = pd.DataFrame({"a": rng.normal(0, 1, n)})
    y = pd.Series(rng.normal(0, 1, n))
    param_grid = {"n_estimators": [30], "max_depth": [3], "learning_rate": [0.1]}
    model, _ = grid_search_xgboost(X, y, param_grid, seed=0, is_regressor=True)
    assert isinstance(model, XGBRegressor)


# --- fit_t_learner + predict_cate ---

def test_t_learner_cate_shape():
    """T-Learner CATE predictions should have length = test set size."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=300)
    train, test = train_test_split_stratified(df, cfg)
    X_tr = train[[f"f{i}" for i in range(12)]]
    t_tr = train["treatment"]
    y_tr = train["conversion"]
    X_te = test[[f"f{i}" for i in range(12)]]
    t_te = test["treatment"]
    y_te = test["conversion"]

    result = fit_t_learner(X_tr, t_tr, y_tr, cfg)
    result = predict_cate(result, X_te, t_te, y_te)
    assert len(result.cate_test) == len(test)


def test_t_learner_feature_importances():
    """T-Learner result should carry feature importances indexed by feature name."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=300)
    train, _ = train_test_split_stratified(df, cfg)
    X_tr = train[[f"f{i}" for i in range(12)]]
    t_tr = train["treatment"]
    y_tr = train["conversion"]
    result = fit_t_learner(X_tr, t_tr, y_tr, cfg)
    assert result.feature_importances is not None
    assert len(result.feature_importances) == 12


# --- fit_x_learner + predict_cate ---

def test_x_learner_cate_shape():
    """X-Learner CATE predictions should have length = test set size."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=300)
    train, test = train_test_split_stratified(df, cfg)
    X_tr = train[[f"f{i}" for i in range(12)]]
    t_tr = train["treatment"]
    y_tr = train["conversion"]
    X_te = test[[f"f{i}" for i in range(12)]]
    t_te = test["treatment"]
    y_te = test["conversion"]
    ps_tr = np.full(len(train), 0.5)
    ps_te = np.full(len(test), 0.5)

    result = fit_x_learner(X_tr, t_tr, y_tr, ps_tr, cfg)
    result = predict_cate(result, X_te, t_te, y_te, propensity_scores_test=ps_te)
    assert len(result.cate_test) == len(test)


def test_x_learner_requires_ps_for_prediction():
    """predict_cate should raise ValueError for X-Learner without propensity scores."""
    cfg = make_fast_cfg()
    df = make_uplift_df(n=200)
    train, test = train_test_split_stratified(df, cfg)
    X_tr = train[[f"f{i}" for i in range(12)]]
    t_tr = train["treatment"]
    y_tr = train["conversion"]
    X_te = test[[f"f{i}" for i in range(12)]]
    t_te = test["treatment"]
    y_te = test["conversion"]
    ps_tr = np.full(len(train), 0.5)

    result = fit_x_learner(X_tr, t_tr, y_tr, ps_tr, cfg)
    with pytest.raises(ValueError, match="propensity_scores_test required"):
        predict_cate(result, X_te, t_te, y_te)  # missing ps
