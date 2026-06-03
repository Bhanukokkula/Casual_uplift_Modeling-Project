"""ATE estimators: Naive difference-in-means, IPW, and Doubly-Robust (AIPW)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import Config
from src.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class ATEResult:
    """Point estimate and bootstrap confidence interval for an ATE estimator.

    Attributes
    ----------
    estimator : str
        Human-readable estimator name (e.g. ``"AIPW"``).
    ate : float
        Point estimate of the Average Treatment Effect.
    ci_lower : float
        Lower bound of the bootstrap confidence interval.
    ci_upper : float
        Upper bound of the bootstrap confidence interval.
    ci_level : float
        Nominal coverage level (e.g. 0.95).
    bootstrap_samples : np.ndarray
        Array of bootstrap ATE estimates, shape ``(n_resamples,)``.
    """

    estimator: str
    ate: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    bootstrap_samples: np.ndarray


def naive_ate(
    y: pd.Series,
    treatment: pd.Series,
) -> float:
    """Compute the naive difference-in-means ATE (valid only for RCTs).

    Parameters
    ----------
    y : pd.Series
        Binary outcome.
    treatment : pd.Series
        Binary treatment indicator.

    Returns
    -------
    float
        E[Y | T=1] − E[Y | T=0].
    """
    t = treatment.values.astype(bool)
    return float(y.values[t].mean() - y.values[~t].mean())


def _trim_weights(weights: np.ndarray, lower_pct: float, upper_pct: float) -> np.ndarray:
    """Clip weights at the given percentiles (in-place safe copy)."""
    lo = np.percentile(weights, lower_pct)
    hi = np.percentile(weights, upper_pct)
    return np.clip(weights, lo, hi)


def ipw_ate(
    y: pd.Series,
    treatment: pd.Series,
    propensity_scores: np.ndarray,
    trim_lower_pct: float = 1.0,
    trim_upper_pct: float = 99.0,
) -> float:
    """Compute the stabilised IPW ATE estimate with weight trimming.

    Uses Horvitz–Thompson stabilised weights normalised within each arm so
    the weighted sums equal arm sizes (variance-reducing stabilisation).

    Parameters
    ----------
    y : pd.Series
        Binary outcome.
    treatment : pd.Series
        Binary treatment indicator.
    propensity_scores : np.ndarray
        P(T=1 | X) for each unit.
    trim_lower_pct : float
        Lower weight percentile for trimming (default 1st).
    trim_upper_pct : float
        Upper weight percentile for trimming (default 99th).

    Returns
    -------
    float
        IPW ATE estimate.
    """
    y_arr = y.values.astype(float)
    t_arr = treatment.values.astype(float)
    ps = propensity_scores.astype(float)

    eps = 1e-8
    w_treated = t_arr / np.clip(ps, eps, 1 - eps)
    w_control = (1 - t_arr) / np.clip(1 - ps, eps, 1 - eps)

    w_treated = _trim_weights(w_treated, trim_lower_pct, trim_upper_pct)
    w_control = _trim_weights(w_control, trim_lower_pct, trim_upper_pct)

    # Stabilised (Hajek) estimator
    mu1 = np.sum(w_treated * y_arr) / np.sum(w_treated)
    mu0 = np.sum(w_control * y_arr) / np.sum(w_control)
    return float(mu1 - mu0)


def fit_outcome_model(
    X: pd.DataFrame,
    treatment: pd.Series,
    y: pd.Series,
    seed: int = 42,
) -> LogisticRegression:
    """Fit a logistic regression outcome model E[Y | X, T].

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    treatment : pd.Series
        Binary treatment indicator (appended as a feature).
    y : pd.Series
        Binary outcome.
    seed : int

    Returns
    -------
    LogisticRegression
        Fitted outcome model.
    """
    X_aug = X.copy()
    X_aug["treatment"] = treatment.values
    model = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)
    model.fit(X_aug, y)
    logger.info("Outcome model fitted on %d samples", len(y))
    return model


def aipw_ate(
    y: pd.Series,
    treatment: pd.Series,
    propensity_scores: np.ndarray,
    outcome_model: LogisticRegression,
    X: pd.DataFrame,
    trim_lower_pct: float = 1.0,
    trim_upper_pct: float = 99.0,
) -> float:
    """Compute the Augmented IPW (doubly-robust) ATE estimate.

    The AIPW estimator is consistent if *either* the propensity model or
    the outcome model is correctly specified.

    Parameters
    ----------
    y : pd.Series
        Binary outcome.
    treatment : pd.Series
        Binary treatment indicator.
    propensity_scores : np.ndarray
        P(T=1 | X) for each unit.
    outcome_model : LogisticRegression
        Fitted outcome model E[Y | X, T] (with treatment as a feature).
    X : pd.DataFrame
        Feature matrix (without treatment column).
    trim_lower_pct : float
    trim_upper_pct : float

    Returns
    -------
    float
        AIPW ATE estimate.
    """
    y_arr = y.values.astype(float)
    t_arr = treatment.values.astype(float)
    ps = propensity_scores.astype(float)
    eps = 1e-8

    X1 = X.copy()
    X1["treatment"] = 1
    X0 = X.copy()
    X0["treatment"] = 0

    mu1_hat = outcome_model.predict_proba(X1)[:, 1]
    mu0_hat = outcome_model.predict_proba(X0)[:, 1]

    ps_clipped = np.clip(ps, eps, 1 - eps)

    # DR correction terms
    dr1 = t_arr * (y_arr - mu1_hat) / ps_clipped
    dr0 = (1 - t_arr) * (y_arr - mu0_hat) / (1 - ps_clipped)

    # Trim the IPW correction terms
    dr1 = _trim_weights(dr1, trim_lower_pct, trim_upper_pct)
    dr0 = _trim_weights(dr0, trim_lower_pct, trim_upper_pct)

    aipw_scores = (mu1_hat - mu0_hat) + dr1 - dr0
    return float(aipw_scores.mean())


def bootstrap_ate(
    estimator_fn,
    y: pd.Series,
    treatment: pd.Series,
    cfg: Config,
    **estimator_kwargs,
) -> ATEResult:
    """Wrap any ATE estimator with a percentile bootstrap CI.

    Parameters
    ----------
    estimator_fn : callable
        One of ``naive_ate``, ``ipw_ate``, or ``aipw_ate``.
    y : pd.Series
        Binary outcome.
    treatment : pd.Series
        Binary treatment indicator.
    cfg : Config
        Project configuration (provides n_resamples, ci_level, seed).
    **estimator_kwargs
        Additional keyword arguments forwarded to *estimator_fn*. For IPW/AIPW
        pass ``propensity_scores=...``; for AIPW also pass
        ``outcome_model=...``, ``X=...``.

    Returns
    -------
    ATEResult
    """
    point_estimate = estimator_fn(y=y, treatment=treatment, **estimator_kwargs)
    name = estimator_fn.__name__.replace("_ate", "").upper()
    logger.info("%s point estimate: %.6f", name, point_estimate)

    rng = np.random.default_rng(cfg.bootstrap.seed)
    n = len(y)
    boot_samples = np.empty(cfg.bootstrap.n_resamples)

    y_arr = y.reset_index(drop=True)
    t_arr = treatment.reset_index(drop=True)

    for i in range(cfg.bootstrap.n_resamples):
        idx = rng.integers(0, n, size=n)
        y_b = y_arr.iloc[idx]
        t_b = t_arr.iloc[idx]

        # Re-index numpy arrays if passed
        kwargs_b = {}
        for k, v in estimator_kwargs.items():
            if isinstance(v, np.ndarray):
                kwargs_b[k] = v[idx]
            elif isinstance(v, pd.DataFrame):
                kwargs_b[k] = v.reset_index(drop=True).iloc[idx]
            elif isinstance(v, pd.Series):
                kwargs_b[k] = v.reset_index(drop=True).iloc[idx]
            else:
                kwargs_b[k] = v  # scalars, models — pass through unchanged

        boot_samples[i] = estimator_fn(y=y_b, treatment=t_b, **kwargs_b)

    alpha = 1 - cfg.bootstrap.ci_level
    ci_lower = float(np.percentile(boot_samples, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_samples, 100 * (1 - alpha / 2)))

    logger.info(
        "%s bootstrap CI [%.6f, %.6f] (%d resamples)",
        name, ci_lower, ci_upper, cfg.bootstrap.n_resamples,
    )

    return ATEResult(
        estimator=name,
        ate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        ci_level=cfg.bootstrap.ci_level,
        bootstrap_samples=boot_samples,
    )
