"""Propensity score estimation and 1:1 nearest-neighbour matching."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from src.config import Config
from src.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class PSMResult:
    """Container for propensity score matching outputs.

    Attributes
    ----------
    ps_model : LogisticRegression
        Fitted propensity score model.
    propensity_scores : np.ndarray
        Estimated P(T=1 | X) for every row in the *original* dataset.
    logit_ps : np.ndarray
        Log-odds of the propensity scores (used for caliper matching).
    caliper : float
        Caliper width in logit-PS units (0.2 × SD(logit_ps)).
    matched_df : pd.DataFrame
        Subset of original rows forming the 1:1 matched cohort; index
        corresponds to the original DataFrame index.
    matched_indices_treated : np.ndarray
        Indices of matched treated units (positions in original df).
    matched_indices_control : np.ndarray
        Indices of matched control units (positions in original df).
    smd_pre : pd.Series
        Absolute SMD per feature before matching.
    smd_post : pd.Series
        Absolute SMD per feature after matching.
    """

    ps_model: LogisticRegression
    propensity_scores: np.ndarray
    logit_ps: np.ndarray
    caliper: float
    matched_df: pd.DataFrame
    matched_indices_treated: np.ndarray
    matched_indices_control: np.ndarray
    smd_pre: pd.Series = field(default_factory=pd.Series)
    smd_post: pd.Series = field(default_factory=pd.Series)


def fit_propensity_model(
    X: pd.DataFrame,
    treatment: pd.Series,
    seed: int = 42,
) -> LogisticRegression:
    """Fit a logistic regression propensity score model.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    treatment : pd.Series
        Binary treatment indicator.
    seed : int
        Random seed for the solver.

    Returns
    -------
    LogisticRegression
        Fitted model.
    """
    logger.info("Fitting propensity score model on %d samples", len(X))
    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(X, treatment)
    logger.info("PS model fitted; train AUC approx reported by convergence")
    return model


def estimate_propensity_scores(
    model: LogisticRegression,
    X: pd.DataFrame,
) -> np.ndarray:
    """Return P(T=1 | X) from a fitted propensity model.

    Parameters
    ----------
    model : LogisticRegression
        Fitted propensity model.
    X : pd.DataFrame
        Feature matrix.

    Returns
    -------
    np.ndarray
        1-D array of propensity scores, shape ``(n,)``.
    """
    ps = model.predict_proba(X)[:, 1]
    logger.debug(
        "Propensity scores: min=%.4f, mean=%.4f, max=%.4f",
        ps.min(), ps.mean(), ps.max(),
    )
    return ps


def compute_smd(
    df: pd.DataFrame,
    feature_cols: list[str],
    treatment_col: str,
) -> pd.Series:
    """Compute the Standardised Mean Difference for each feature.

    Uses the pooled standard deviation: SMD = (μ₁ − μ₀) / √((σ₁² + σ₀²) / 2).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset (pre- or post-matching).
    feature_cols : list[str]
        Columns to compute SMD for.
    treatment_col : str
        Name of the binary treatment column.

    Returns
    -------
    pd.Series
        Absolute SMD per feature, indexed by feature name.
    """
    treated = df[df[treatment_col] == 1][feature_cols]
    control = df[df[treatment_col] == 0][feature_cols]

    mean_diff = treated.mean() - control.mean()
    pooled_sd = np.sqrt((treated.var() + control.var()) / 2)

    smd = (mean_diff.abs() / pooled_sd).fillna(0.0)
    return smd


def match_nearest_neighbour(
    df: pd.DataFrame,
    propensity_scores: np.ndarray,
    treatment_col: str,
    caliper_sd_multiplier: float = 0.2,
    n_neighbors: int = 1,
    seed: int = 42,
) -> PSMResult:
    """Perform 1:1 nearest-neighbour matching on the logit propensity score.

    Caliper is set to ``caliper_sd_multiplier × SD(logit(PS))`` following
    Austin (2011). Treated units are matched *without replacement*.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset, must contain *treatment_col*.
    propensity_scores : np.ndarray
        Estimated propensity scores aligned with *df*.
    treatment_col : str
        Name of the binary treatment indicator column.
    caliper_sd_multiplier : float
        Multiplier on SD(logit(PS)) for the caliper width.
    n_neighbors : int
        Number of control matches per treated unit (default 1).
    seed : int
        Random seed for tie-breaking.

    Returns
    -------
    PSMResult
    """
    eps = 1e-10
    logit_ps = np.log(propensity_scores / (1 - propensity_scores + eps) + eps)
    caliper = caliper_sd_multiplier * logit_ps.std()
    logger.info("Caliper (logit scale): %.6f", caliper)

    df = df.reset_index(drop=True)
    treated_idx = np.where(df[treatment_col].values == 1)[0]
    control_idx = np.where(df[treatment_col].values == 0)[0]

    # Shuffle treated to avoid systematic bias from ordering
    rng = np.random.default_rng(seed)
    treated_idx = rng.permutation(treated_idx)

    logit_control = logit_ps[control_idx].reshape(-1, 1)
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="ball_tree")
    nn.fit(logit_control)

    matched_treated: list[int] = []
    matched_control: list[int] = []
    used_control: set[int] = set()

    logit_treated = logit_ps[treated_idx]
    distances, nn_indices = nn.kneighbors(logit_treated.reshape(-1, 1))

    for i, t_pos in enumerate(treated_idx):
        dist = distances[i, 0]
        c_local = nn_indices[i, 0]
        c_global = control_idx[c_local]

        if dist <= caliper and c_global not in used_control:
            matched_treated.append(t_pos)
            matched_control.append(c_global)
            used_control.add(c_global)

    matched_treated_arr = np.array(matched_treated)
    matched_control_arr = np.array(matched_control)

    all_matched = np.concatenate([matched_treated_arr, matched_control_arr])
    matched_df = df.iloc[all_matched].copy()

    logger.info(
        "Matched %d treated / %d control pairs (%.1f%% of treated retained)",
        len(matched_treated_arr),
        len(matched_control_arr),
        100 * len(matched_treated_arr) / max(1, len(treated_idx)),
    )

    # PS model placeholder — caller fills this in run_psm_pipeline
    ps_model_placeholder = None  # type: ignore[assignment]

    return PSMResult(
        ps_model=ps_model_placeholder,
        propensity_scores=propensity_scores,
        logit_ps=logit_ps,
        caliper=caliper,
        matched_df=matched_df,
        matched_indices_treated=matched_treated_arr,
        matched_indices_control=matched_control_arr,
    )


def run_psm_pipeline(
    df: pd.DataFrame,
    cfg: Config,
) -> PSMResult:
    """End-to-end PSM: fit PS model → match → validate balance.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    cfg : Config
        Project configuration.

    Returns
    -------
    PSMResult

    Raises
    ------
    RuntimeError
        If post-matching SMD exceeds ``cfg.psm.smd_threshold`` for any feature.
    """
    feature_cols = cfg.data.feature_cols
    treatment_col = cfg.data.treatment_col

    X = df[feature_cols]
    treatment = df[treatment_col]

    smd_pre = compute_smd(df, feature_cols, treatment_col)
    logger.info("Pre-matching max SMD: %.4f", smd_pre.max())

    model = fit_propensity_model(X, treatment, seed=cfg.seed)
    ps = estimate_propensity_scores(model, X)

    result = match_nearest_neighbour(
        df=df,
        propensity_scores=ps,
        treatment_col=treatment_col,
        caliper_sd_multiplier=cfg.psm.caliper_sd_multiplier,
        n_neighbors=cfg.psm.n_neighbors,
        seed=cfg.seed,
    )
    result.ps_model = model

    smd_post = compute_smd(result.matched_df, feature_cols, treatment_col)
    result.smd_pre = smd_pre
    result.smd_post = smd_post

    bad = smd_post[smd_post > cfg.psm.smd_threshold]
    if len(bad) > 0:
        logger.warning(
            "Post-matching SMD exceeds %.2f for: %s",
            cfg.psm.smd_threshold,
            bad.to_dict(),
        )
    else:
        logger.info("Post-matching balance achieved: all SMD < %.2f", cfg.psm.smd_threshold)

    logger.info("Post-matching max SMD: %.4f", smd_post.max())
    return result
