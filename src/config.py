"""Configuration loader — reads config/default.yaml and exposes a typed Config object."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DataConfig:
    subsample_n: Optional[int]
    subsample_seed: int
    feature_cols: list[str]
    treatment_col: str
    outcome_col: str
    exposure_col: str


@dataclass
class PSMConfig:
    model: str
    caliper_sd_multiplier: float
    n_neighbors: int
    smd_threshold: float


@dataclass
class IPWConfig:
    trim_lower_pct: float
    trim_upper_pct: float


@dataclass
class BootstrapConfig:
    n_resamples: int
    ci_level: float
    seed: int


@dataclass
class XGBoostGridConfig:
    n_estimators: list[int]
    max_depth: list[int]
    learning_rate: list[float]
    subsample: float
    colsample_bytree: float
    eval_metric: str
    n_jobs: int
    random_state: int


@dataclass
class UpliftConfig:
    test_size: float
    val_size: float
    stratify_cols: list[str]
    xgboost: XGBoostGridConfig


@dataclass
class VizConfig:
    color_treatment: str
    color_control: str
    color_neutral: str
    dpi: int
    figsize_default: list[int]


@dataclass
class Paths:
    raw_data: Path
    processed_data: Path
    matched_data: Path
    figures: Path
    results: Path


@dataclass
class Config:
    seed: int
    paths: Paths
    data: DataConfig
    psm: PSMConfig
    ipw: IPWConfig
    bootstrap: BootstrapConfig
    uplift: UpliftConfig
    visualization: VizConfig


def load_config(path: str | Path = "config/default.yaml") -> Config:
    """Load and validate the YAML configuration file.

    Parameters
    ----------
    path : str | Path
        Path to the YAML config file. Defaults to ``config/default.yaml``
        relative to the working directory.

    Returns
    -------
    Config
        Fully populated Config dataclass.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist at *path*.
    KeyError
        If a required config key is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open() as f:
        raw = yaml.safe_load(f)

    p = raw["paths"]
    paths = Paths(
        raw_data=Path(p["raw_data"]),
        processed_data=Path(p["processed_data"]),
        matched_data=Path(p["matched_data"]),
        figures=Path(p["figures"]),
        results=Path(p["results"]),
    )

    d = raw["data"]
    data = DataConfig(
        subsample_n=d.get("subsample_n"),
        subsample_seed=d["subsample_seed"],
        feature_cols=d["feature_cols"],
        treatment_col=d["treatment_col"],
        outcome_col=d["outcome_col"],
        exposure_col=d["exposure_col"],
    )

    psm_raw = raw["psm"]
    psm = PSMConfig(
        model=psm_raw["model"],
        caliper_sd_multiplier=psm_raw["caliper_sd_multiplier"],
        n_neighbors=psm_raw["n_neighbors"],
        smd_threshold=psm_raw["smd_threshold"],
    )

    ipw_raw = raw["ipw"]
    ipw = IPWConfig(
        trim_lower_pct=ipw_raw["trim_lower_pct"],
        trim_upper_pct=ipw_raw["trim_upper_pct"],
    )

    bs_raw = raw["bootstrap"]
    bootstrap = BootstrapConfig(
        n_resamples=bs_raw["n_resamples"],
        ci_level=bs_raw["ci_level"],
        seed=bs_raw["seed"],
    )

    ul_raw = raw["uplift"]
    xgb_raw = ul_raw["xgboost"]
    xgboost = XGBoostGridConfig(
        n_estimators=xgb_raw["n_estimators"],
        max_depth=xgb_raw["max_depth"],
        learning_rate=xgb_raw["learning_rate"],
        subsample=xgb_raw["subsample"],
        colsample_bytree=xgb_raw["colsample_bytree"],
        eval_metric=xgb_raw["eval_metric"],
        n_jobs=xgb_raw["n_jobs"],
        random_state=xgb_raw["random_state"],
    )
    uplift = UpliftConfig(
        test_size=ul_raw["test_size"],
        val_size=ul_raw["val_size"],
        stratify_cols=ul_raw["stratify_cols"],
        xgboost=xgboost,
    )

    viz_raw = raw["visualization"]
    visualization = VizConfig(
        color_treatment=viz_raw["color_treatment"],
        color_control=viz_raw["color_control"],
        color_neutral=viz_raw["color_neutral"],
        dpi=viz_raw["dpi"],
        figsize_default=viz_raw["figsize_default"],
    )

    return Config(
        seed=raw["seed"],
        paths=paths,
        data=data,
        psm=psm,
        ipw=ipw,
        bootstrap=bootstrap,
        uplift=uplift,
        visualization=visualization,
    )
