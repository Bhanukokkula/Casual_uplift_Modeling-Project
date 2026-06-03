"""Uplift evaluation metrics: Qini, AUUC, decile analysis, persuadable segment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.logging_setup import get_logger
from src.uplift import UpliftModelResult

logger = get_logger(__name__)


@dataclass
class QiniResult:
    """Qini curve and coefficient for a single uplift model.

    Attributes
    ----------
    model_name : str
    fractions : np.ndarray
        Cumulative fraction of population targeted, shape ``(n+1,)``.
    qini_values : np.ndarray
        Cumulative incremental conversions above random, shape ``(n+1,)``.
    qini_coefficient : float
        Area between the Qini curve and the random baseline, normalised by
        the area of the perfect model curve.
    auuc : float
        Area Under the Uplift Curve (not normalised).
    """

    model_name: str
    fractions: np.ndarray
    qini_values: np.ndarray
    qini_coefficient: float
    auuc: float


@dataclass
class DecileResult:
    """Decile-level lift analysis for a single uplift model.

    Attributes
    ----------
    model_name : str
    deciles : np.ndarray
        Decile ranks 1–10 (1 = highest predicted uplift).
    conversion_rate_treated : np.ndarray
        Observed conversion rate among treated in each decile.
    conversion_rate_control : np.ndarray
        Observed conversion rate among control in each decile.
    lift : np.ndarray
        Conversion rate difference (treated − control) per decile.
    lift_vs_random : np.ndarray
        Lift relative to the dataset-wide average treatment effect.
    """

    model_name: str
    deciles: np.ndarray
    conversion_rate_treated: np.ndarray
    conversion_rate_control: np.ndarray
    lift: np.ndarray
    lift_vs_random: np.ndarray


def compute_qini_curve(result: UpliftModelResult) -> QiniResult:
    """Compute the Qini curve and coefficient for a trained uplift model.

    Sorts test units by descending predicted CATE, then accumulates
    incremental conversions (treated conversions − control conversions scaled
    by the treatment ratio) as targeting fraction grows.

    Parameters
    ----------
    result : UpliftModelResult

    Returns
    -------
    QiniResult
    """
    cate = result.cate_test
    t = result.treatment_test.values.astype(int)
    y = result.y_test.values.astype(int)
    n = len(cate)

    order = np.argsort(-cate)
    t_sorted = t[order]
    y_sorted = y[order]

    n_treated_total = t.sum()
    n_control_total = n - n_treated_total

    # Cumulative counts
    cum_conv_treated = np.cumsum(t_sorted * y_sorted)
    cum_conv_control = np.cumsum((1 - t_sorted) * y_sorted)

    # Scale control conversions by treatment ratio for comparability
    ratio = n_treated_total / max(1, n_control_total)
    qini_vals = cum_conv_treated - ratio * cum_conv_control

    # Prepend origin
    fractions = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    qini_values = np.concatenate([[0.0], qini_vals])

    # Random baseline: straight line from (0,0) to (1, qini_vals[-1])
    random_baseline = np.linspace(0, qini_values[-1], len(fractions))
    auuc = float(np.trapezoid(qini_values - random_baseline, fractions))

    # Normalise by perfect model area (upper bound: all treated conversions first)
    total_incremental = float(qini_values[-1])
    qini_coefficient = auuc / max(abs(total_incremental) * 0.5, 1e-10)

    logger.info(
        "%s — Qini coefficient: %.4f, AUUC: %.6f",
        result.model_name, qini_coefficient, auuc,
    )
    return QiniResult(
        model_name=result.model_name,
        fractions=fractions,
        qini_values=qini_values,
        qini_coefficient=qini_coefficient,
        auuc=auuc,
    )


def compute_auuc(result: UpliftModelResult) -> float:
    """Compute the Area Under the Uplift Curve (AUUC).

    Parameters
    ----------
    result : UpliftModelResult

    Returns
    -------
    float
        AUUC score. Higher is better.
    """
    return compute_qini_curve(result).auuc


def compute_decile_analysis(result: UpliftModelResult) -> DecileResult:
    """Compute decile-level lift statistics.

    Divides the test set into 10 equal buckets by descending predicted CATE
    and computes the observed treatment vs. control conversion rate per bucket.

    Parameters
    ----------
    result : UpliftModelResult

    Returns
    -------
    DecileResult
    """
    cate = result.cate_test
    t = result.treatment_test.values.astype(int)
    y = result.y_test.values.astype(int)
    n = len(cate)

    order = np.argsort(-cate)
    t_sorted = t[order]
    y_sorted = y[order]

    n_deciles = 10
    boundaries = np.array_split(np.arange(n), n_deciles)

    conv_treated = np.zeros(n_deciles)
    conv_control = np.zeros(n_deciles)
    lift = np.zeros(n_deciles)

    for i, idx in enumerate(boundaries):
        t_d = t_sorted[idx]
        y_d = y_sorted[idx]
        n_t = t_d.sum()
        n_c = len(t_d) - n_t
        conv_treated[i] = y_d[t_d == 1].mean() if n_t > 0 else 0.0
        conv_control[i] = y_d[t_d == 0].mean() if n_c > 0 else 0.0
        lift[i] = conv_treated[i] - conv_control[i]

    # Overall ATE for comparison
    overall_ate = (
        y[t == 1].mean() - y[t == 0].mean()
        if (t == 1).sum() > 0 and (t == 0).sum() > 0 else 0.0
    )
    lift_vs_random = lift - overall_ate

    return DecileResult(
        model_name=result.model_name,
        deciles=np.arange(1, n_deciles + 1),
        conversion_rate_treated=conv_treated,
        conversion_rate_control=conv_control,
        lift=lift,
        lift_vs_random=lift_vs_random,
    )


def persuadable_segment_analysis(
    result: UpliftModelResult,
    top_k_pct: float = 0.20,
) -> dict[str, float]:
    """Quantify the conversion lift from targeting the top-K% persuadable segment.

    Parameters
    ----------
    result : UpliftModelResult
    top_k_pct : float
        Fraction of the test population to target (default 20%).

    Returns
    -------
    dict[str, float]
        Keys: ``conversion_lift``, ``targeted_conversion_rate``,
        ``baseline_conversion_rate``, ``relative_lift_pct``.
    """
    cate = result.cate_test
    t = result.treatment_test.values.astype(int)
    y = result.y_test.values.astype(int)
    n = len(cate)

    k = max(1, int(round(top_k_pct * n)))
    top_idx = np.argsort(-cate)[:k]

    t_top = t[top_idx]
    y_top = y[top_idx]

    targeted_cr = y_top[t_top == 1].mean() if (t_top == 1).sum() > 0 else 0.0
    baseline_cr = y[t == 1].mean() if (t == 1).sum() > 0 else 0.0

    conversion_lift = targeted_cr - baseline_cr
    relative_lift_pct = 100 * conversion_lift / max(baseline_cr, 1e-10)

    logger.info(
        "%s persuadable top-%d%%: targeted CR=%.4f, baseline CR=%.4f, lift=%.4f (%.1f%%)",
        result.model_name, int(top_k_pct * 100),
        targeted_cr, baseline_cr, conversion_lift, relative_lift_pct,
    )

    return {
        "conversion_lift": float(conversion_lift),
        "targeted_conversion_rate": float(targeted_cr),
        "baseline_conversion_rate": float(baseline_cr),
        "relative_lift_pct": float(relative_lift_pct),
    }
