"""Data acquisition, validation, and loading for the Criteo Uplift dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import Config
from src.logging_setup import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS = [
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
    "treatment", "exposure", "visit", "conversion",
]


def download_dataset(raw_dir: str | Path) -> Path:
    """Download the Criteo Uplift v2.1 dataset from Hugging Face Hub.

    Parameters
    ----------
    raw_dir : str | Path
        Directory where the raw CSV.gz will be saved.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    from huggingface_hub import hf_hub_download

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dest = raw_dir / "criteo-research-uplift-v2.1.csv.gz"
    if dest.exists():
        logger.info("Raw file already exists, skipping download: %s", dest)
        return dest

    logger.info("Downloading Criteo Uplift v2.1 from Hugging Face Hub...")
    cached = hf_hub_download(
        repo_id="criteo/criteo-uplift",
        filename="criteo-research-uplift-v2.1.csv.gz",
        repo_type="dataset",
    )
    import shutil
    shutil.copy(cached, dest)
    logger.info("Saved to %s", dest)
    return dest


def validate_schema(df: pd.DataFrame) -> None:
    """Assert that *df* contains all expected columns with correct dtypes.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.

    Raises
    ------
    ValueError
        If any expected column is missing or has an incompatible dtype.
    """
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    feature_cols = [f"f{i}" for i in range(12)]
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric, got {df[col].dtype}")

    for col in ["treatment", "exposure", "visit", "conversion"]:
        unique = set(df[col].dropna().unique())
        if not unique.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Column '{col}' must be binary (0/1), got values: {unique}")

    logger.info("Schema validation passed (%d rows, %d cols)", len(df), len(df.columns))


def csv_to_parquet(csv_path: str | Path, parquet_path: str | Path) -> Path:
    """Convert raw CSV.gz to Parquet for fast subsequent loads.

    Parameters
    ----------
    csv_path : str | Path
        Path to the raw CSV.gz file.
    parquet_path : str | Path
        Destination path for the Parquet file.

    Returns
    -------
    Path
        Path to the written Parquet file.
    """
    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    if parquet_path.exists():
        logger.info("Parquet file already exists, skipping conversion: %s", parquet_path)
        return parquet_path

    logger.info("Reading CSV.gz: %s", csv_path)
    df = pd.read_csv(csv_path, compression="gzip")
    validate_schema(df)

    # Cast binary columns to int8 to save memory
    for col in ["treatment", "exposure", "visit", "conversion"]:
        df[col] = df[col].astype("int8")

    df.to_parquet(parquet_path, index=False, engine="pyarrow")
    logger.info("Wrote Parquet: %s (%d rows)", parquet_path, len(df))
    return parquet_path


def load_data(cfg: Config, subsample: bool = True) -> pd.DataFrame:
    """Load the processed Parquet file, optionally subsampling for development.

    Subsampling is stratified by ``treatment × conversion`` to preserve class
    ratios. When ``cfg.data.subsample_n`` is ``None``, the full dataset is
    returned regardless of the *subsample* flag.

    Parameters
    ----------
    cfg : Config
        Project configuration.
    subsample : bool
        If ``True`` and ``cfg.data.subsample_n`` is set, draw a stratified
        random sample of that size.

    Returns
    -------
    pd.DataFrame
        DataFrame with all feature and label columns.
    """
    path = cfg.paths.processed_data
    logger.info("Loading data from %s", path)
    df = pd.read_parquet(path, engine="pyarrow")

    if subsample and cfg.data.subsample_n is not None and len(df) > cfg.data.subsample_n:
        n = cfg.data.subsample_n
        logger.info("Subsampling %d rows (stratified on treatment×conversion)", n)

        # Stratification key
        strat_key = df["treatment"].astype(str) + "_" + df["conversion"].astype(str)
        strata = strat_key.unique()
        fracs = df.groupby(strat_key).size() / len(df)

        rng = np.random.default_rng(cfg.data.subsample_seed)
        parts = []
        for s in strata:
            mask = strat_key == s
            stratum_n = max(1, int(round(fracs[s] * n)))
            stratum_df = df[mask]
            take = min(stratum_n, len(stratum_df))
            idx = rng.choice(stratum_df.index, size=take, replace=False)
            parts.append(df.loc[idx])

        df = pd.concat(parts).sample(frac=1, random_state=cfg.data.subsample_seed).reset_index(drop=True)
        logger.info("Subsampled to %d rows", len(df))

    logger.info("Loaded %d rows", len(df))
    return df


def split_features_labels(
    df: pd.DataFrame,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split *df* into feature matrix, treatment vector, and outcome vector.

    Parameters
    ----------
    df : pd.DataFrame
    cfg : Config

    Returns
    -------
    X : pd.DataFrame
        Feature columns ``f0``–``f11``.
    treatment : pd.Series
        Binary treatment indicator.
    y : pd.Series
        Binary outcome (conversion).
    """
    X = df[cfg.data.feature_cols].copy()
    treatment = df[cfg.data.treatment_col].copy()
    y = df[cfg.data.outcome_col].copy()
    return X, treatment, y
