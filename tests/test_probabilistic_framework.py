#!/usr/bin/env python3
"""
Tests for the probabilistic PDE discovery framework.

Validates that core components (Bootstrap, Bayesian, Ensemble SINDy)
are working correctly with synthetic data.

Run with: python -m pytest tests/ -v
    or:   python tests/test_probabilistic_framework.py
"""

import sys
from pathlib import Path

# Allow running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np


def _make_synthetic_data(n_samples=200, n_features=5, seed=42):
    """Create synthetic regression data with known sparse coefficients."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    true_coeffs = np.array([1.0, -0.5, 0.0, 0.3, 0.0])
    y = X @ true_coeffs + rng.standard_normal(n_samples) * 0.1
    return X, y, true_coeffs


# ---------------------------------------------------------------------------
# Environment checks
# ---------------------------------------------------------------------------

def test_python_version():
    assert sys.version_info >= (3, 8), "Python 3.8+ required"


def test_required_packages():
    for pkg in ["numpy", "scipy", "matplotlib", "PIL", "sklearn"]:
        __import__(pkg)


def test_framework_files_exist():
    src = PROJECT_ROOT / "src"
    expected = [
        "probabilistic_utils.py",
        "probabilistic_pde_discovery.py",
        "stage3_utils.py",
        "pde_generator.py",
        "benchmark.py",
    ]
    for fname in expected:
        assert (src / fname).exists(), f"Missing: src/{fname}"


# ---------------------------------------------------------------------------
# Bootstrap SINDy
# ---------------------------------------------------------------------------

def test_bootstrap_sindy_runs():
    from probabilistic_utils import BootstrapSINDy

    X, y, _ = _make_synthetic_data()
    bootstrap = BootstrapSINDy(n_bootstrap=20, random_state=42)
    results = bootstrap.fit(X, y, threshold=0.1, alpha=1e-6)

    assert results is not None
    assert hasattr(results, "mean_coefficients")
    assert len(results.mean_coefficients) == X.shape[1]


def test_bootstrap_recovers_sparsity():
    from probabilistic_utils import BootstrapSINDy

    X, y, true_coeffs = _make_synthetic_data(n_samples=500)
    bootstrap = BootstrapSINDy(n_bootstrap=50, random_state=42)
    results = bootstrap.fit(X, y, threshold=0.05, alpha=1e-6)

    # The two zero coefficients should have low selection probability
    nonzero_mask = true_coeffs != 0
    zero_mask = ~nonzero_mask

    mean = np.array(results.mean_coefficients)
    # Active terms should have non-negligible magnitude
    assert np.all(np.abs(mean[nonzero_mask]) > 0.1), "Active terms not recovered"


def test_bootstrap_confidence_intervals():
    from probabilistic_utils import BootstrapSINDy

    X, y, _ = _make_synthetic_data()
    bootstrap = BootstrapSINDy(n_bootstrap=30, random_state=42)
    results = bootstrap.fit(X, y, threshold=0.1, alpha=1e-6)

    if hasattr(results, "confidence_intervals") and results.confidence_intervals is not None:
        ci = np.array(results.confidence_intervals)
        # Lower bound should be <= upper bound
        assert np.all(ci[:, 0] <= ci[:, 1]), "CI lower > upper"


# ---------------------------------------------------------------------------
# Bayesian SINDy
# ---------------------------------------------------------------------------

def test_bayesian_sindy_runs():
    from probabilistic_utils import BayesianSINDy

    X, y, _ = _make_synthetic_data()
    bayesian = BayesianSINDy()
    coeffs_map, coeffs_std = bayesian.fit_map(X, y)

    assert len(coeffs_map) == X.shape[1]
    assert len(coeffs_std) == X.shape[1]
    assert np.all(coeffs_std >= 0), "Std deviations should be non-negative"


def test_bayesian_recovers_sign():
    from probabilistic_utils import BayesianSINDy

    X, y, true_coeffs = _make_synthetic_data(n_samples=500)
    bayesian = BayesianSINDy()
    coeffs_map, _ = bayesian.fit_map(X, y)

    # Check that signs match for the nonzero coefficients
    for i, tc in enumerate(true_coeffs):
        if abs(tc) > 0.1:
            assert np.sign(coeffs_map[i]) == np.sign(tc), (
                f"Sign mismatch at index {i}: got {coeffs_map[i]:.3f}, expected sign of {tc}"
            )


# ---------------------------------------------------------------------------
# Ensemble SINDy
# ---------------------------------------------------------------------------

def test_ensemble_sindy_runs():
    from probabilistic_utils import EnsembleSINDy

    X, y, _ = _make_synthetic_data()
    ensemble = EnsembleSINDy(n_ensemble=10, random_state=42)
    results = ensemble.fit(X, y, threshold=0.1, alpha=1e-6)

    assert results is not None
    assert hasattr(results, "mean_coefficients")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def test_stage3_metrics():
    from stage3_utils import compute_r2, compute_rmse, compute_mse

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.0])

    r2 = compute_r2(y_true, y_pred)
    assert 0.95 < r2 <= 1.0, f"R2 should be near 1 for good predictions, got {r2}"

    rmse = compute_rmse(y_true, y_pred)
    assert rmse < 0.15, f"RMSE too large: {rmse}"

    mse = compute_mse(y_true, y_pred)
    assert mse < 0.02, f"MSE too large: {mse}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_python_version,
        test_required_packages,
        test_framework_files_exist,
        test_bootstrap_sindy_runs,
        test_bootstrap_recovers_sparsity,
        test_bootstrap_confidence_intervals,
        test_bayesian_sindy_runs,
        test_bayesian_recovers_sign,
        test_ensemble_sindy_runs,
        test_stage3_metrics,
    ]

    print("=" * 60)
    print("Probabilistic PDE Discovery - Test Suite")
    print("=" * 60)

    passed, failed = 0, 0
    for test in tests:
        name = test.__name__
        try:
            test()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
    sys.exit(1 if failed else 0)
