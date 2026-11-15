"""Standalone unit tests for src.math_framework.statistics."""

import math
import random
import pytest

from src.math_framework.statistics import (
    binary_search_cdf,
    compute_cdf,
    histogram_1d,
    max_abs_error,
    mean,
    mse,
    pearson_correlation,
    rmse,
    sample_from_cdf,
    std_dev,
    variance,
)


def test_descriptive_statistics():
    data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    assert mean(data) == 5.0
    assert variance(data, ddof=0) == 4.0
    assert std_dev(data, ddof=0) == 2.0
    assert math.isclose(variance(data, ddof=1), 32.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(std_dev(data, ddof=1), math.sqrt(32.0 / 7.0), rel_tol=1e-12)


def test_error_metrics_and_pearson():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [1.0, 3.0, 2.0, 6.0]
    # pointwise diffs: 0, -1, 1, -2 -> sq: 0, 1, 1, 4 -> sum 6 / 4 = 1.5
    assert math.isclose(mse(a, b), 1.5, rel_tol=1e-12)
    assert math.isclose(rmse(a, b), math.sqrt(1.5), rel_tol=1e-12)
    assert max_abs_error(a, b) == 2.0
    assert math.isclose(pearson_correlation(a, a), 1.0, rel_tol=1e-12)
    assert math.isclose(pearson_correlation(a, [-x for x in a]), -1.0, rel_tol=1e-12)
    assert pearson_correlation([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_cdf_binary_search_and_sampling():
    cdf = compute_cdf([1.0, 2.0, 1.0])
    assert cdf == [0.25, 0.75, 1.0]
    assert binary_search_cdf(cdf, 0.0) == 0
    assert binary_search_cdf(cdf, 0.25) == 0
    assert binary_search_cdf(cdf, 0.26) == 1
    assert binary_search_cdf(cdf, 1.0) == 2

    rng = random.Random(12345)
    samples = sample_from_cdf(cdf, 4000, rng=rng)
    assert len(samples) == 4000
    freq_mid = samples.count(1) / len(samples)
    assert abs(freq_mid - 0.5) < 0.03

    # Default rng argument branch
    default_samples = sample_from_cdf(cdf, 5)
    assert len(default_samples) == 5
    assert all(0 <= idx <= 2 for idx in default_samples)


def test_histogram_1d():
    edges, counts = histogram_1d([-2.0, 0.0, 0.25, 0.5, 0.99, 1.0, 2.0], 2, 0.0, 1.0)
    assert edges == [0.0, 0.5, 1.0]
    # [0.0, 0.5) contains 0.0, 0.25 -> 2; [0.5, 1.0] contains 0.5, 0.99, 1.0 -> 3
    assert counts == [2, 3]
    edges_empty, counts_empty = histogram_1d([], 3, -1.0, 2.0)
    assert edges_empty == [-1.0, 0.0, 1.0, 2.0]
    assert counts_empty == [0, 0, 0]


def test_statistics_validation_errors():
    with pytest.raises(TypeError):
        mean("123")
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(TypeError):
        variance([1.0, 2.0], ddof=True)
    with pytest.raises(ValueError):
        variance([1.0, 2.0], ddof=-1)
    with pytest.raises(ValueError):
        variance([1.0], ddof=1)
    with pytest.raises(ValueError):
        mse([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        compute_cdf([-1.0, 2.0])
    with pytest.raises(ValueError):
        compute_cdf([0.0, 0.0])
    with pytest.raises(ValueError):
        binary_search_cdf([0.5, 1.0], 1.2)
    with pytest.raises(TypeError):
        sample_from_cdf([0.5, 1.0], 2, rng="not rng")
    with pytest.raises(ValueError):
        histogram_1d([0.0], 2, 1.0, 1.0)
    with pytest.raises(TypeError):
        histogram_1d("bad", 2, 0.0, 1.0)
