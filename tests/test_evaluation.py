"""Tests for src/evaluation.py — Qini computation and decile analysis."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import compute_qini_curve, compute_decile_analysis
from src.uplift import UpliftModelResult


def _make_result(cate: np.ndarray, treatment: np.ndarray, y: np.ndarray, name: str) -> UpliftModelResult:
    return UpliftModelResult(
        model_name=name,
        cate_test=cate,
        treatment_test=pd.Series(treatment, name="treatment"),
        y_test=pd.Series(y, name="conversion"),
        best_params={},
    )


def make_perfect_uplift_result(n: int = 1000, seed: int = 0) -> UpliftModelResult:
    """Predicted CATE perfectly separates high-uplift from low-uplift units."""
    rng = np.random.default_rng(seed)
    treatment = rng.integers(0, 2, n)
    true_cate = np.concatenate([np.full(n // 2, 0.3), np.zeros(n // 2)])
    y = (rng.random(n) < (0.1 + true_cate * treatment)).astype(int)
    return _make_result(true_cate, treatment, y, "perfect")


def make_random_uplift_result(n: int = 10_000, seed: int = 1) -> UpliftModelResult:
    """CATE is random — Qini should be near zero."""
    rng = np.random.default_rng(seed)
    treatment = rng.integers(0, 2, n)
    y = rng.integers(0, 2, n)
    random_cate = rng.random(n)
    return _make_result(random_cate, treatment, y, "random")


# --- Qini tests ---

def test_qini_curve_length():
    """Qini arrays should have length n_test + 1 (origin prepended)."""
    result = make_perfect_uplift_result(n=500)
    qr = compute_qini_curve(result)
    assert len(qr.fractions) == 501
    assert len(qr.qini_values) == 501


def test_qini_fractions_start_end():
    """Fractions must start at 0.0 and end at 1.0."""
    result = make_perfect_uplift_result(n=200)
    qr = compute_qini_curve(result)
    assert qr.fractions[0] == pytest.approx(0.0)
    assert qr.fractions[-1] == pytest.approx(1.0)


def test_qini_values_start_at_zero():
    """Qini curve must start at 0 (origin)."""
    result = make_perfect_uplift_result()
    qr = compute_qini_curve(result)
    assert qr.qini_values[0] == pytest.approx(0.0)


def test_perfect_model_auuc_positive():
    """A model with informative CATE ranking should have positive AUUC."""
    result = make_perfect_uplift_result(n=2000)
    qr = compute_qini_curve(result)
    assert qr.auuc > 0, f"Expected positive AUUC, got {qr.auuc:.6f}"


def test_random_model_auuc_near_zero():
    """A random CATE model's AUUC should be much smaller than an informative model's."""
    random_result = make_random_uplift_result(n=10_000)
    perfect_result = make_perfect_uplift_result(n=10_000, seed=5)
    qr_rand = compute_qini_curve(random_result)
    qr_perf = compute_qini_curve(perfect_result)
    # Random AUUC should be at least 5× smaller than a clearly informative model
    assert abs(qr_rand.auuc) < abs(qr_perf.auuc) / 5, (
        f"Random AUUC {qr_rand.auuc:.4f} too close to perfect AUUC {qr_perf.auuc:.4f}"
    )


def test_fractions_monotone():
    """Qini fractions should be strictly monotone increasing."""
    result = make_perfect_uplift_result(n=100)
    qr = compute_qini_curve(result)
    assert np.all(np.diff(qr.fractions) > 0)


# --- Decile tests ---

def test_decile_count():
    """Decile analysis should return exactly 10 decile entries."""
    result = make_perfect_uplift_result()
    dr = compute_decile_analysis(result)
    assert len(dr.deciles) == 10
    assert len(dr.lift) == 10


def test_decile_indices_1_to_10():
    """Decile labels should be 1 through 10."""
    result = make_perfect_uplift_result()
    dr = compute_decile_analysis(result)
    assert list(dr.deciles) == list(range(1, 11))


def test_decile_rates_in_unit_interval():
    """Conversion rates per decile must lie in [0, 1]."""
    result = make_perfect_uplift_result(n=2000)
    dr = compute_decile_analysis(result)
    assert np.all(dr.conversion_rate_treated >= 0)
    assert np.all(dr.conversion_rate_treated <= 1)
    assert np.all(dr.conversion_rate_control >= 0)
    assert np.all(dr.conversion_rate_control <= 1)
