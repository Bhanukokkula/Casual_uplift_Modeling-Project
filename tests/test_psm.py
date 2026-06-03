"""Tests for src/psm.py — SMD computation and matching correctness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.psm import (
    compute_smd,
    fit_propensity_model,
    estimate_propensity_scores,
    match_nearest_neighbour,
    run_psm_pipeline,
)


def make_imbalanced_df(n_per_arm: int = 500, seed: int = 0) -> pd.DataFrame:
    """Synthetic dataset: f0 imbalanced between arms, f1 balanced."""
    rng = np.random.default_rng(seed)
    treated = pd.DataFrame({
        "f0": rng.normal(1.0, 1.0, n_per_arm),
        "f1": rng.normal(0.0, 1.0, n_per_arm),
        "treatment": np.ones(n_per_arm, dtype=int),
        "conversion": rng.integers(0, 2, n_per_arm),
    })
    control = pd.DataFrame({
        "f0": rng.normal(0.0, 1.0, n_per_arm),
        "f1": rng.normal(0.0, 1.0, n_per_arm),
        "treatment": np.zeros(n_per_arm, dtype=int),
        "conversion": rng.integers(0, 2, n_per_arm),
    })
    return pd.concat([treated, control], ignore_index=True)


# --- compute_smd ---

def test_smd_imbalanced_feature():
    """SMD for f0 (Δμ=1, σ≈1) should be near 1.0."""
    df = make_imbalanced_df(n_per_arm=1000)
    smd = compute_smd(df, ["f0", "f1"], "treatment")
    assert smd["f0"] > 0.8, f"Expected f0 SMD > 0.8, got {smd['f0']:.4f}"
    assert smd["f1"] < 0.15, f"Expected f1 SMD < 0.15, got {smd['f1']:.4f}"


def test_smd_returns_absolute_values():
    """compute_smd must return non-negative values."""
    df = make_imbalanced_df()
    smd = compute_smd(df, ["f0", "f1"], "treatment")
    assert (smd >= 0).all(), "SMD values must be non-negative"


def test_smd_identical_groups_is_zero():
    """SMD should be 0 when both groups have identical distributions."""
    rng = np.random.default_rng(42)
    n = 200
    values = rng.normal(0, 1, n)
    df = pd.DataFrame({"x": values, "treatment": [0] * (n // 2) + [1] * (n // 2)})
    # Force identical means by using the same data
    df.loc[df["treatment"] == 0, "x"] = 0.5
    df.loc[df["treatment"] == 1, "x"] = 0.5
    smd = compute_smd(df, ["x"], "treatment")
    assert smd["x"] == pytest.approx(0.0, abs=1e-6)


# --- fit / estimate propensity ---

def test_propensity_scores_in_unit_interval():
    """Estimated propensity scores must lie in [0, 1]."""
    df = make_imbalanced_df()
    X = df[["f0", "f1"]]
    model = fit_propensity_model(X, df["treatment"], seed=0)
    ps = estimate_propensity_scores(model, X)
    assert ps.min() >= 0.0
    assert ps.max() <= 1.0


def test_propensity_scores_length():
    """Propensity scores array length must match the dataset."""
    df = make_imbalanced_df(n_per_arm=100)
    X = df[["f0", "f1"]]
    model = fit_propensity_model(X, df["treatment"], seed=0)
    ps = estimate_propensity_scores(model, X)
    assert len(ps) == len(df)


# --- match_nearest_neighbour ---

def test_matching_produces_equal_arm_sizes():
    """1:1 matching must produce equal numbers of treated and control rows."""
    df = make_imbalanced_df()
    X = df[["f0", "f1"]]
    model = fit_propensity_model(X, df["treatment"], seed=0)
    ps = estimate_propensity_scores(model, X)
    result = match_nearest_neighbour(df, ps, "treatment", seed=0)
    n_t = (result.matched_df["treatment"] == 1).sum()
    n_c = (result.matched_df["treatment"] == 0).sum()
    assert n_t == n_c, f"Expected equal arms, got {n_t} treated vs {n_c} control"


def test_matching_respects_caliper():
    """No matched pair should have logit-PS distance > caliper."""
    df = make_imbalanced_df()
    X = df[["f0", "f1"]]
    model = fit_propensity_model(X, df["treatment"], seed=0)
    ps = estimate_propensity_scores(model, X)
    result = match_nearest_neighbour(df, ps, "treatment", caliper_sd_multiplier=0.2, seed=0)
    logit_ps = result.logit_ps
    for t_idx, c_idx in zip(result.matched_indices_treated, result.matched_indices_control):
        dist = abs(logit_ps[t_idx] - logit_ps[c_idx])
        assert dist <= result.caliper + 1e-9, (
            f"Pair ({t_idx},{c_idx}) distance {dist:.6f} exceeds caliper {result.caliper:.6f}"
        )


def test_matching_reduces_smd():
    """Post-matching SMD for f0 should be lower than pre-matching."""
    df = make_imbalanced_df(n_per_arm=500)
    smd_pre = compute_smd(df, ["f0"], "treatment")
    X = df[["f0", "f1"]]
    model = fit_propensity_model(X, df["treatment"], seed=0)
    ps = estimate_propensity_scores(model, X)
    result = match_nearest_neighbour(df, ps, "treatment", seed=0)
    smd_post = compute_smd(result.matched_df, ["f0"], "treatment")
    assert smd_post["f0"] < smd_pre["f0"], "Matching should reduce SMD for imbalanced feature"


# --- run_psm_pipeline ---

def test_run_psm_pipeline_populates_smd():
    """run_psm_pipeline should populate smd_pre and smd_post on the result."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    df = make_imbalanced_df(n_per_arm=300)
    # Rename to match config feature_cols expectation
    feature_map = {"f0": "f0", "f1": "f1"}
    # Add dummy feature cols to satisfy config
    for i in range(12):
        if f"f{i}" not in df.columns:
            df[f"f{i}"] = 0.0
    result = run_psm_pipeline(df, cfg)
    assert len(result.smd_pre) > 0
    assert len(result.smd_post) > 0


def test_run_psm_pipeline_has_ps_model():
    """run_psm_pipeline result must have a fitted ps_model."""
    from sklearn.linear_model import LogisticRegression
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    df = make_imbalanced_df(n_per_arm=300)
    for i in range(12):
        if f"f{i}" not in df.columns:
            df[f"f{i}"] = 0.0
    result = run_psm_pipeline(df, cfg)
    assert isinstance(result.ps_model, LogisticRegression)
