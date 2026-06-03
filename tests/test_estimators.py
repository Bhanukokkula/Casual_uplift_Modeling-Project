"""Tests for src/estimators.py — IPW weights and ATE math."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.estimators import naive_ate, ipw_ate, aipw_ate, fit_outcome_model, bootstrap_ate


def make_rct_data(
    n: int = 4000,
    p_treat: float = 0.5,
    mu0: float = 0.10,
    mu1: float = 0.15,
    seed: int = 42,
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Synthetic balanced RCT; true ATE = mu1 - mu0."""
    rng = np.random.default_rng(seed)
    treatment = (rng.random(n) < p_treat).astype(int)
    y0 = (rng.random(n) < mu0).astype(int)
    y1 = (rng.random(n) < mu1).astype(int)
    y = np.where(treatment, y1, y0)
    ps = np.full(n, p_treat)
    return pd.Series(y, name="conversion"), pd.Series(treatment, name="treatment"), ps


def make_confounded_data(n: int = 3000, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Observational dataset with known propensities."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x0": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n)})
    ps = 1 / (1 + np.exp(-X["x0"].values))
    treatment = (rng.random(n) < ps).astype(int)
    y = (rng.random(n) < (0.1 + 0.05 * treatment)).astype(int)
    return X, pd.Series(y), pd.Series(treatment), ps


# --- naive_ate ---

def test_naive_ate_on_balanced_rct():
    """Naive ATE on large balanced RCT should be near 0.05."""
    y, treatment, _ = make_rct_data(n=10_000)
    ate = naive_ate(y, treatment)
    assert abs(ate - 0.05) < 0.02, f"Expected ~0.05, got {ate:.4f}"


def test_naive_ate_sign():
    """Naive ATE sign flips when treated group has lower outcome."""
    rng = np.random.default_rng(0)
    n = 2000
    treatment = pd.Series((rng.random(n) < 0.5).astype(int))
    y = pd.Series(np.where(treatment, rng.random(n) < 0.05, rng.random(n) < 0.20).astype(int))
    ate = naive_ate(y, treatment)
    assert ate < 0, f"Expected negative ATE, got {ate:.4f}"


def test_naive_ate_pure_control():
    """Naive ATE should be near 0 when both arms have the same outcome rate."""
    rng = np.random.default_rng(1)
    n = 2000
    treatment = pd.Series((rng.random(n) < 0.5).astype(int))
    y = pd.Series((rng.random(n) < 0.10).astype(int))
    ate = naive_ate(y, treatment)
    assert abs(ate) < 0.05, f"Expected near-zero ATE, got {ate:.4f}"


# --- ipw_ate ---

def test_ipw_ate_recovers_rct_ate():
    """IPW with known propensities should be close to naive ATE on RCT."""
    y, treatment, ps = make_rct_data(n=10_000)
    ipw = ipw_ate(y, treatment, ps)
    naive = naive_ate(y, treatment)
    assert abs(ipw - naive) < 0.01, f"IPW {ipw:.4f} and naive {naive:.4f} diverge"


def test_ipw_ate_close_to_true_ate():
    """IPW should be within 0.02 of true ATE = 0.05."""
    y, treatment, ps = make_rct_data(n=10_000)
    ate = ipw_ate(y, treatment, ps)
    assert abs(ate - 0.05) < 0.02, f"Expected ~0.05, got {ate:.4f}"


def test_ipw_ate_imbalanced_ps():
    """IPW should correct for confounding better than naive."""
    rng = np.random.default_rng(7)
    n = 5000
    x = rng.normal(0, 1, n)
    ps = 1 / (1 + np.exp(-x))
    treatment = (rng.random(n) < ps).astype(int)
    # True PO: outcome depends on x, not treatment
    y = (rng.random(n) < (0.1 + 0.1 * (x > 0))).astype(int)
    naive = naive_ate(pd.Series(y), pd.Series(treatment))
    ipw = ipw_ate(pd.Series(y), pd.Series(treatment), ps)
    assert abs(ipw) < abs(naive), "IPW should be closer to 0 than naive under confounding"


# --- fit_outcome_model + aipw_ate ---

def test_fit_outcome_model_returns_fitted_model():
    """fit_outcome_model should return a fitted LogisticRegression."""
    from sklearn.linear_model import LogisticRegression
    X, y, treatment, _ = make_confounded_data()
    model = fit_outcome_model(X, treatment, y, seed=0)
    assert isinstance(model, LogisticRegression)
    proba = model.predict_proba(pd.concat([X, treatment.rename("treatment")], axis=1))
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_aipw_ate_close_to_rct_ate():
    """AIPW on an RCT should recover the true ATE ≈ 0.05."""
    y, treatment, ps = make_rct_data(n=10_000)
    X = pd.DataFrame({"x": np.zeros(len(y))})
    outcome_model = fit_outcome_model(X, treatment, y, seed=0)
    ate = aipw_ate(y, treatment, ps, outcome_model, X)
    assert abs(ate - 0.05) < 0.03, f"Expected ~0.05, got {ate:.4f}"


def test_aipw_returns_float():
    """aipw_ate must return a plain float."""
    y, treatment, ps = make_rct_data(n=500)
    X = pd.DataFrame({"x": np.zeros(500)})
    outcome_model = fit_outcome_model(X, treatment, y, seed=0)
    result = aipw_ate(y, treatment, ps, outcome_model, X)
    assert isinstance(result, float)


# --- bootstrap_ate ---

def test_bootstrap_ate_ci_contains_point_estimate():
    """Bootstrap CI lower < point estimate < upper."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    # Override for fast test
    from dataclasses import replace
    from src.config import BootstrapConfig
    fast_cfg = replace(cfg, bootstrap=BootstrapConfig(n_resamples=50, ci_level=0.95, seed=0))

    y, treatment, _ = make_rct_data(n=500)
    result = bootstrap_ate(naive_ate, y, treatment, fast_cfg)
    assert result.ci_lower < result.ate < result.ci_upper


def test_bootstrap_ate_samples_shape():
    """bootstrap_ate should return n_resamples samples."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    from dataclasses import replace
    from src.config import BootstrapConfig
    fast_cfg = replace(cfg, bootstrap=BootstrapConfig(n_resamples=30, ci_level=0.95, seed=0))

    y, treatment, _ = make_rct_data(n=300)
    result = bootstrap_ate(naive_ate, y, treatment, fast_cfg)
    assert len(result.bootstrap_samples) == 30


def test_bootstrap_ate_estimator_name():
    """ATEResult.estimator should reflect the function name."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    from dataclasses import replace
    from src.config import BootstrapConfig
    fast_cfg = replace(cfg, bootstrap=BootstrapConfig(n_resamples=20, ci_level=0.95, seed=0))
    y, treatment, _ = make_rct_data(n=200)
    result = bootstrap_ate(naive_ate, y, treatment, fast_cfg)
    assert result.estimator == "NAIVE"
