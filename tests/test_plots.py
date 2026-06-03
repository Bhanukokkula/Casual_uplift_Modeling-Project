"""Tests for src/plots.py — smoke-tests that figures render without error."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, must be set before pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.evaluation import QiniResult, DecileResult
from src.estimators import ATEResult
from src.uplift import UpliftModelResult


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test to avoid resource leaks."""
    yield
    plt.close("all")


@pytest.fixture()
def cfg(tmp_path):
    """Config with figures dir set to a temp directory."""
    from src.config import load_config, Paths
    base = load_config("config/default.yaml")
    new_paths = dataclasses.replace(base.paths, figures=tmp_path)
    return dataclasses.replace(base, paths=new_paths)


def make_qini(name: str = "Model", n: int = 100) -> QiniResult:
    fractions = np.linspace(0, 1, n + 1)
    qini_values = np.linspace(0, 5.0, n + 1) + np.random.default_rng(0).normal(0, 0.1, n + 1)
    return QiniResult(
        model_name=name,
        fractions=fractions,
        qini_values=qini_values,
        qini_coefficient=0.3,
        auuc=0.05,
    )


def make_decile(name: str = "Model") -> DecileResult:
    rng = np.random.default_rng(0)
    return DecileResult(
        model_name=name,
        deciles=np.arange(1, 11),
        conversion_rate_treated=rng.uniform(0.1, 0.4, 10),
        conversion_rate_control=rng.uniform(0.05, 0.2, 10),
        lift=rng.uniform(0, 0.2, 10),
        lift_vs_random=rng.uniform(-0.05, 0.15, 10),
    )


def make_ate_result(name: str, ate: float) -> ATEResult:
    return ATEResult(
        estimator=name,
        ate=ate,
        ci_lower=ate - 0.01,
        ci_upper=ate + 0.01,
        ci_level=0.95,
        bootstrap_samples=np.full(100, ate),
    )


# --- smoke tests ---

def test_plot_love_plot(cfg, tmp_path):
    from src.plots import plot_love_plot
    smd_pre = pd.Series([0.8, 0.3, 0.5], index=["f0", "f1", "f2"])
    smd_post = pd.Series([0.05, 0.02, 0.08], index=["f0", "f1", "f2"])
    fig = plot_love_plot(smd_pre, smd_post, cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "smd_love_plot.png").exists()
    assert (tmp_path / "smd_love_plot.svg").exists()


def test_plot_propensity_overlap(cfg, tmp_path):
    from src.plots import plot_propensity_overlap
    from src.psm import PSMResult
    rng = np.random.default_rng(0)
    n = 200
    ps = rng.beta(5, 1, n)  # skewed towards 1
    treatment = pd.Series((rng.random(n) < 0.5).astype(int))
    # Build a minimal PSMResult with just ps
    from sklearn.linear_model import LogisticRegression
    dummy_model = LogisticRegression()
    result = PSMResult(
        ps_model=dummy_model,
        propensity_scores=ps,
        logit_ps=np.log(ps / (1 - ps + 1e-10) + 1e-10),
        caliper=0.1,
        matched_df=pd.DataFrame(),
        matched_indices_treated=np.array([]),
        matched_indices_control=np.array([]),
    )
    fig = plot_propensity_overlap(result, treatment, cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "propensity_score_overlap.png").exists()


def test_plot_ate_forest(cfg, tmp_path):
    from src.plots import plot_ate_forest
    results = [make_ate_result("NAIVE", 0.005), make_ate_result("IPW", 0.006), make_ate_result("AIPW", 0.0055)]
    fig = plot_ate_forest(results, cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "ate_forest_plot.png").exists()


def test_plot_qini_curves(cfg, tmp_path):
    from src.plots import plot_qini_curves
    fig = plot_qini_curves([make_qini("T-Learner"), make_qini("X-Learner")], cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "qini_curve.png").exists()


def test_plot_uplift_curves(cfg, tmp_path):
    from src.plots import plot_uplift_curves
    fig = plot_uplift_curves([make_qini("T-Learner"), make_qini("X-Learner")], cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "uplift_curve.png").exists()


def test_plot_decile_barchart(cfg, tmp_path):
    from src.plots import plot_decile_barchart
    fig = plot_decile_barchart([make_decile("T-Learner"), make_decile("X-Learner")], cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "decile_lift_barchart.png").exists()


def test_plot_feature_importance(cfg, tmp_path):
    from src.plots import plot_feature_importance
    importances = pd.Series(
        np.random.default_rng(0).random(12),
        index=[f"f{i}" for i in range(12)],
        name="importance",
    )
    fig = plot_feature_importance(importances, "T-Learner", cfg)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / "feature_importance.png").exists()
