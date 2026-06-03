"""Tests for src/data.py — schema validation and loading utilities."""

import numpy as np
import pandas as pd
import pytest

from src.data import validate_schema, split_features_labels, EXPECTED_COLUMNS


def make_valid_df(n: int = 100) -> pd.DataFrame:
    """Minimal valid DataFrame for testing."""
    rng = np.random.default_rng(0)
    data = {f"f{i}": rng.random(n).astype("float32") for i in range(12)}
    data["treatment"] = rng.integers(0, 2, n).astype("int8")
    data["exposure"] = rng.integers(0, 2, n).astype("int8")
    data["visit"] = rng.integers(0, 2, n).astype("int8")
    data["conversion"] = rng.integers(0, 2, n).astype("int8")
    return pd.DataFrame(data)


def test_validate_schema_passes_on_valid_df():
    """validate_schema should not raise on a correctly structured DataFrame."""
    df = make_valid_df()
    validate_schema(df)  # must not raise


def test_validate_schema_raises_on_missing_column():
    """validate_schema should raise ValueError when a column is missing."""
    df = make_valid_df().drop(columns=["f3"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(df)


def test_validate_schema_raises_on_non_binary_treatment():
    """validate_schema should raise ValueError for non-binary treatment values."""
    df = make_valid_df()
    df["treatment"] = 2  # invalid
    with pytest.raises(ValueError, match="binary"):
        validate_schema(df)


def test_expected_columns_count():
    """EXPECTED_COLUMNS should list exactly 16 columns."""
    assert len(EXPECTED_COLUMNS) == 16


def test_split_features_labels_shapes():
    """split_features_labels should return correct shapes."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    df = make_valid_df(50)
    X, treatment, y = split_features_labels(df, cfg)
    assert X.shape == (50, 12)
    assert len(treatment) == 50
    assert len(y) == 50


def test_split_features_labels_column_names():
    """X must contain exactly f0..f11, no label columns."""
    from src.config import load_config
    cfg = load_config("config/default.yaml")
    df = make_valid_df(20)
    X, _, _ = split_features_labels(df, cfg)
    assert list(X.columns) == [f"f{i}" for i in range(12)]
