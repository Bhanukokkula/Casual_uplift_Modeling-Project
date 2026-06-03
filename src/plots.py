"""All figure generation for the project. Saves PNG (300 DPI) and SVG."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import Config
from src.estimators import ATEResult
from src.evaluation import DecileResult, QiniResult
from src.logging_setup import get_logger
from src.psm import PSMResult

logger = get_logger(__name__)

# Apply a clean seaborn style project-wide
sns.set_theme(style="whitegrid", font_scale=1.1)


def _save_figure(fig: plt.Figure, name: str, cfg: Config) -> None:
    """Save *fig* as both PNG (300 DPI) and SVG under ``cfg.paths.figures``.

    Parameters
    ----------
    fig : plt.Figure
    name : str
        Base filename without extension (e.g. ``"smd_love_plot"``).
    cfg : Config
    """
    out_dir = Path(cfg.paths.figures)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=cfg.visualization.dpi, bbox_inches="tight")
        logger.info("Saved %s", path)


def plot_love_plot(
    smd_pre: pd.Series,
    smd_post: pd.Series,
    cfg: Config,
    threshold: float = 0.1,
) -> plt.Figure:
    """Dot plot of standardised mean differences before and after matching.

    Parameters
    ----------
    smd_pre : pd.Series
        Absolute SMD per feature before matching.
    smd_post : pd.Series
        Absolute SMD per feature after matching.
    cfg : Config
    threshold : float
        Reference line at this SMD value (default 0.1).

    Returns
    -------
    plt.Figure
        Saved to ``smd_love_plot.{png,svg}``.
    """
    features = smd_pre.index.tolist()
    y_pos = np.arange(len(features))

    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    ax.scatter(smd_pre[features], y_pos, label="Before matching",
               color=cfg.visualization.color_treatment, s=80, zorder=3)
    ax.scatter(smd_post[features], y_pos, label="After matching",
               color=cfg.visualization.color_control, marker="D", s=80, zorder=3)

    ax.axvline(threshold, color=cfg.visualization.color_neutral, linestyle="--",
               linewidth=1.2, label=f"SMD = {threshold}")
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.set_xlabel("Absolute Standardised Mean Difference")
    ax.set_title("Covariate Balance: Love Plot (Pre vs Post Matching)")
    ax.legend(loc="lower right")
    fig.tight_layout()

    _save_figure(fig, "smd_love_plot", cfg)
    return fig


def plot_propensity_overlap(
    psm_result: PSMResult,
    treatment: pd.Series,
    cfg: Config,
) -> plt.Figure:
    """Density plot of propensity scores by treatment group (overlap check).

    Parameters
    ----------
    psm_result : PSMResult
    treatment : pd.Series
    cfg : Config

    Returns
    -------
    plt.Figure
        Saved to ``propensity_score_overlap.{png,svg}``.
    """
    ps = psm_result.propensity_scores
    t = treatment.values

    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    sns.kdeplot(
        ps[t == 1], ax=ax, label="Treated",
        color=cfg.visualization.color_treatment, fill=True, alpha=0.35,
    )
    sns.kdeplot(
        ps[t == 0], ax=ax, label="Control",
        color=cfg.visualization.color_control, fill=True, alpha=0.35,
    )
    ax.set_xlabel("Propensity Score P(T=1 | X)")
    ax.set_ylabel("Density")
    ax.set_title("Propensity Score Overlap by Treatment Group")
    ax.legend()
    fig.tight_layout()

    _save_figure(fig, "propensity_score_overlap", cfg)
    return fig


def plot_ate_forest(
    results: list[ATEResult],
    cfg: Config,
) -> plt.Figure:
    """Forest plot comparing ATE estimates (point + CI) across estimators.

    Parameters
    ----------
    results : list[ATEResult]
        Ordered list of ATEResult objects.
    cfg : Config

    Returns
    -------
    plt.Figure
        Saved to ``ate_forest_plot.{png,svg}``.
    """
    n = len(results)
    y_pos = np.arange(n)
    names = [r.estimator for r in results]
    ates = [r.ate for r in results]
    lowers = [r.ci_lower for r in results]
    uppers = [r.ci_upper for r in results]
    xerr_lo = [a - l for a, l in zip(ates, lowers)]
    xerr_hi = [u - a for a, u in zip(ates, uppers)]

    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    ax.errorbar(
        ates, y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="o", color=cfg.visualization.color_neutral,
        ecolor=cfg.visualization.color_neutral,
        capsize=6, capthick=1.5, markersize=8,
    )

    for i, (ate, lo, hi) in enumerate(zip(ates, lowers, uppers)):
        ax.text(ate, i + 0.15, f"{ate:.4f} [{lo:.4f}, {hi:.4f}]",
                ha="center", va="bottom", fontsize=9)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Average Treatment Effect (ATE)")
    ax.set_title("ATE Estimates with 95% Bootstrap CIs")
    fig.tight_layout()

    _save_figure(fig, "ate_forest_plot", cfg)
    return fig


def plot_qini_curves(
    qini_results: list[QiniResult],
    cfg: Config,
) -> plt.Figure:
    """Qini curves for multiple uplift models on a single axes.

    Parameters
    ----------
    qini_results : list[QiniResult]
    cfg : Config

    Returns
    -------
    plt.Figure
        Saved to ``qini_curve.{png,svg}``.
    """
    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    colors = [cfg.visualization.color_treatment, cfg.visualization.color_control]

    for i, qr in enumerate(qini_results):
        color = colors[i % len(colors)]
        ax.plot(qr.fractions, qr.qini_values, label=f"{qr.model_name} (Qini={qr.qini_coefficient:.3f})",
                color=color, linewidth=2)

    # Random baseline
    if qini_results:
        last = qini_results[0]
        ax.plot([0, 1], [0, last.qini_values[-1]], linestyle="--",
                color=cfg.visualization.color_neutral, linewidth=1.2, label="Random")

    ax.set_xlabel("Fraction of Population Targeted")
    ax.set_ylabel("Cumulative Incremental Conversions")
    ax.set_title("Qini Curves")
    ax.legend()
    fig.tight_layout()

    _save_figure(fig, "qini_curve", cfg)
    return fig


def plot_uplift_curves(
    qini_results: list[QiniResult],
    cfg: Config,
) -> plt.Figure:
    """Cumulative uplift curves (gain over random) for multiple models.

    Parameters
    ----------
    qini_results : list[QiniResult]
    cfg : Config

    Returns
    -------
    plt.Figure
        Saved to ``uplift_curve.{png,svg}``.
    """
    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    colors = [cfg.visualization.color_treatment, cfg.visualization.color_control]

    for i, qr in enumerate(qini_results):
        color = colors[i % len(colors)]
        random_baseline = np.linspace(0, qr.qini_values[-1], len(qr.fractions))
        gain = qr.qini_values - random_baseline
        ax.plot(qr.fractions, gain, label=f"{qr.model_name} (AUUC={qr.auuc:.4f})",
                color=color, linewidth=2)

    ax.axhline(0, color=cfg.visualization.color_neutral, linestyle="--",
               linewidth=1.2, label="Random (AUUC=0)")
    ax.set_xlabel("Fraction of Population Targeted")
    ax.set_ylabel("Gain over Random Targeting")
    ax.set_title("Uplift Curves (Gain over Random)")
    ax.legend()
    fig.tight_layout()

    _save_figure(fig, "uplift_curve", cfg)
    return fig


def plot_decile_barchart(
    decile_results: list[DecileResult],
    cfg: Config,
) -> plt.Figure:
    """Grouped bar chart of per-decile lift vs. random for each model.

    Parameters
    ----------
    decile_results : list[DecileResult]
    cfg : Config

    Returns
    -------
    plt.Figure
        Saved to ``decile_lift_barchart.{png,svg}``.
    """
    n_models = len(decile_results)
    n_deciles = 10
    x = np.arange(n_deciles)
    width = 0.8 / max(n_models, 1)
    offsets = np.linspace(-(n_models - 1) * width / 2, (n_models - 1) * width / 2, n_models)
    colors = [cfg.visualization.color_treatment, cfg.visualization.color_control]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, dr in enumerate(decile_results):
        ax.bar(x + offsets[i], dr.lift_vs_random, width=width * 0.95,
               label=dr.model_name, color=colors[i % len(colors)], alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{d}" for d in range(1, n_deciles + 1)])
    ax.set_xlabel("Decile (D1 = Highest Predicted Uplift)")
    ax.set_ylabel("Lift vs. Random Targeting")
    ax.set_title("Decile Lift Analysis")
    ax.legend()
    fig.tight_layout()

    _save_figure(fig, "decile_lift_barchart", cfg)
    return fig


def plot_feature_importance(
    importances: pd.Series,
    model_name: str,
    cfg: Config,
    top_n: int = 12,
) -> plt.Figure:
    """Horizontal bar chart of top-*n* feature importances.

    Parameters
    ----------
    importances : pd.Series
        Feature importance values indexed by feature name.
    model_name : str
        Used in the plot title.
    cfg : Config
    top_n : int

    Returns
    -------
    plt.Figure
        Saved to ``feature_importance.{png,svg}``.
    """
    top = importances.nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=cfg.visualization.figsize_default)
    ax.barh(top.index, top.values, color=cfg.visualization.color_neutral)
    ax.set_xlabel("Feature Importance (XGBoost gain)")
    ax.set_title(f"Top-{top_n} Feature Importances — {model_name}")
    fig.tight_layout()

    _save_figure(fig, "feature_importance", cfg)
    return fig
