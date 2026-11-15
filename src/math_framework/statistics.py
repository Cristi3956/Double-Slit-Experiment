"""From-scratch statistics, comparison metrics, CDF sampling, and histogram tools.

Provides pure-Python descriptive statistics, simulation-vs-theory error metrics,
cumulative distribution function (CDF) construction and inverse sampling via binary
search, and uniform-bin histogram binning with strict validation.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

from .complex_numbers import RealScalar, validate_real_number
from .linear_algebra import validate_positive_int


def _validate_real_sequence(values: object, name: str = "values") -> List[float]:
    """Validate a non-empty sequence of finite real numbers.

    Args:
        values: Candidate sequence of real numbers.
        name: Descriptive parameter name used in error messages.

    Returns:
        List of validated Python floats.

    Raises:
        TypeError: If ``values`` is not a sequence or contains non-real elements.
        ValueError: If ``values`` is empty or contains NaN/Inf.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of finite real numbers.")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty.")
    return [validate_real_number(item, f"{name}[{idx}]") for idx, item in enumerate(values)]


def _validate_equal_length_sequences(
    first: object,
    second: object,
    first_name: str = "a",
    second_name: str = "b",
) -> Tuple[List[float], List[float]]:
    """Validate two non-empty real sequences of matching length.

    Args:
        first: First real sequence.
        second: Second real sequence.
        first_name: Name for the first sequence in error messages.
        second_name: Name for the second sequence in error messages.

    Returns:
        Tuple of two validated float lists of equal length.

    Raises:
        TypeError: If either input is not a sequence of real numbers.
        ValueError: If either sequence is empty, has non-finite values, or lengths differ.
    """
    seq_a = _validate_real_sequence(first, first_name)
    seq_b = _validate_real_sequence(second, second_name)
    if len(seq_a) != len(seq_b):
        raise ValueError(
            f"{first_name} and {second_name} must have the same length "
            f"(got {len(seq_a)} and {len(seq_b)})."
        )
    return seq_a, seq_b


def mean(values: Sequence[RealScalar]) -> float:
    """Compute the arithmetic mean of a non-empty real sequence.

    Args:
        values: Non-empty sequence of finite real numbers.

    Returns:
        Arithmetic mean as a float.

    Raises:
        TypeError: If ``values`` is not a valid sequence of real numbers.
        ValueError: If ``values`` is empty or contains non-finite numbers.
    """
    validated = _validate_real_sequence(values, "values")
    return math.fsum(validated) / len(validated)


def variance(values: Sequence[RealScalar], ddof: int = 0) -> float:
    """Compute the variance of a real sequence.

    Args:
        values: Non-empty sequence of finite real numbers.
        ddof: Delta degrees of freedom (0 for population variance, 1 for sample).

    Returns:
        Non-negative variance value.

    Raises:
        TypeError: If ``values`` is invalid or ``ddof`` is not an integer.
        ValueError: If ``ddof < 0`` or ``len(values) <= ddof``.
    """
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        raise TypeError(f"ddof must be an integer, got {type(ddof).__name__}.")
    if ddof < 0:
        raise ValueError(f"ddof must be non-negative, got {ddof}.")

    validated = _validate_real_sequence(values, "values")
    if len(validated) <= ddof:
        raise ValueError(
            f"Number of values ({len(validated)}) must exceed ddof ({ddof})."
        )

    mu = math.fsum(validated) / len(validated)
    sq_diffs = ((val - mu) * (val - mu) for val in validated)
    return math.fsum(sq_diffs) / (len(validated) - ddof)


def std_dev(values: Sequence[RealScalar], ddof: int = 0) -> float:
    """Compute the standard deviation of a real sequence.

    Args:
        values: Non-empty sequence of finite real numbers.
        ddof: Delta degrees of freedom (0 for population, 1 for sample).

    Returns:
        Non-negative standard deviation.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If ``ddof`` is invalid or insufficient values are provided.
    """
    return math.sqrt(variance(values, ddof=ddof))


def mse(a: Sequence[RealScalar], b: Sequence[RealScalar]) -> float:
    """Compute the Mean Squared Error between two equal-length sequences.

    Args:
        a: First sequence of real values.
        b: Second sequence of real values.

    Returns:
        Mean squared difference across all elements.

    Raises:
        TypeError: If either argument is not a sequence of real numbers.
        ValueError: If sequences are empty or have different lengths.
    """
    seq_a, seq_b = _validate_equal_length_sequences(a, b, "a", "b")
    sq_errors = ((x - y) * (x - y) for x, y in zip(seq_a, seq_b))
    return math.fsum(sq_errors) / len(seq_a)


def rmse(a: Sequence[RealScalar], b: Sequence[RealScalar]) -> float:
    """Compute the Root Mean Squared Error between two equal-length sequences.

    Args:
        a: First sequence of real values.
        b: Second sequence of real values.

    Returns:
        Square root of the mean squared error.

    Raises:
        TypeError: If either argument is not a sequence of real numbers.
        ValueError: If sequences are empty or have different lengths.
    """
    return math.sqrt(mse(a, b))


def max_abs_error(a: Sequence[RealScalar], b: Sequence[RealScalar]) -> float:
    """Compute the maximum absolute pointwise error between two sequences.

    Args:
        a: First sequence of real values.
        b: Second sequence of real values.

    Returns:
        Maximum of ``|a[i] - b[i]|``.

    Raises:
        TypeError: If either argument is not a sequence of real numbers.
        ValueError: If sequences are empty or have different lengths.
    """
    seq_a, seq_b = _validate_equal_length_sequences(a, b, "a", "b")
    return max(abs(x - y) for x, y in zip(seq_a, seq_b))


def pearson_correlation(a: Sequence[RealScalar], b: Sequence[RealScalar]) -> float:
    """Compute the Pearson linear correlation coefficient between two sequences.

    If either sequence has zero variance (all elements identical), returns ``1.0``
    if both sequences are constant and proportional/constant zero-centered identically,
    or ``0.0`` when correlation is undefined due to zero denominator.

    Args:
        a: First sequence of real values.
        b: Second sequence of real values.

    Returns:
        Pearson correlation coefficient clamped to ``[-1.0, 1.0]``.

    Raises:
        TypeError: If either argument is not a sequence of real numbers.
        ValueError: If sequences are empty or have different lengths.
    """
    seq_a, seq_b = _validate_equal_length_sequences(a, b, "a", "b")
    n = len(seq_a)
    mean_a = math.fsum(seq_a) / n
    mean_b = math.fsum(seq_b) / n

    cov_num = 0.0
    var_a = 0.0
    var_b = 0.0
    for x, y in zip(seq_a, seq_b):
        dx = x - mean_a
        dy = y - mean_b
        cov_num += dx * dy
        var_a += dx * dx
        var_b += dy * dy

    denom = math.sqrt(var_a * var_b)
    if denom <= 1e-30:
        return 0.0

    corr = cov_num / denom
    return max(-1.0, min(1.0, corr))


def compute_cdf(weights: Sequence[RealScalar]) -> List[float]:
    """Build a normalized Cumulative Distribution Function from non-negative weights.

    Args:
        weights: Non-empty sequence of non-negative probability weights whose sum
            is strictly positive.

    Returns:
        Monotonically non-decreasing list of cumulative probabilities ending at ``1.0``.

    Raises:
        TypeError: If ``weights`` is not a valid sequence of real numbers.
        ValueError: If ``weights`` is empty, contains negative numbers, or sums to zero.
    """
    validated = _validate_real_sequence(weights, "weights")
    for idx, weight in enumerate(validated):
        if weight < 0.0:
            raise ValueError(f"weights[{idx}] must be non-negative, got {weight}.")

    total = math.fsum(validated)
    if total <= 0.0:
        raise ValueError("Sum of weights must be strictly positive.")

    cdf: List[float] = []
    running = 0.0
    for weight in validated:
        running += weight / total
        cdf.append(min(1.0, running))
    cdf[-1] = 1.0
    return cdf


def binary_search_cdf(cdf: Sequence[RealScalar], target: RealScalar) -> int:
    """Find the lowest index whose cumulative probability meets or exceeds ``target``.

    Args:
        cdf: Non-empty monotonically non-decreasing sequence ending at ``1.0``.
        target: Query probability in ``[0.0, 1.0]``.

    Returns:
        Index ``i`` in ``[0, len(cdf) - 1]`` suitable for inverse transform sampling.

    Raises:
        TypeError: If ``cdf`` or ``target`` has an invalid type.
        ValueError: If ``cdf`` is empty or ``target`` is outside ``[0.0, 1.0]``.
    """
    validated_cdf = _validate_real_sequence(cdf, "cdf")
    u = validate_real_number(target, "target")
    if u < 0.0 or u > 1.0:
        raise ValueError(f"target must be in [0.0, 1.0], got {u}.")

    lo = 0
    hi = len(validated_cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if validated_cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sample_from_cdf(
    cdf: Sequence[RealScalar],
    count: int,
    rng: Optional[random.Random] = None,
) -> List[int]:
    """Draw ``count`` discrete indices using inverse transform sampling on a CDF.

    Args:
        cdf: Precomputed non-empty cumulative distribution sequence.
        count: Number of samples to draw (must be a positive integer).
        rng: Optional ``random.Random`` instance for reproducible sampling.

    Returns:
        List of ``count`` sampled bin indices in ``[0, len(cdf) - 1]``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If ``cdf`` is empty or ``count <= 0``.
    """
    validated_cdf = _validate_real_sequence(cdf, "cdf")
    n_samples = validate_positive_int(count, "count")
    generator = rng if rng is not None else random.Random()
    if not isinstance(generator, random.Random):
        raise TypeError("rng must be an instance of random.Random or None.")

    last = len(validated_cdf) - 1
    samples: List[int] = []
    for _ in range(n_samples):
        u = generator.random()
        lo = 0
        hi = last
        while lo < hi:
            mid = (lo + hi) // 2
            if validated_cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        samples.append(lo)
    return samples


def histogram_1d(
    values: Sequence[RealScalar],
    bins: int,
    range_min: RealScalar,
    range_max: RealScalar,
) -> Tuple[List[float], List[int]]:
    """Compute a 1D uniform-width histogram over ``[range_min, range_max]``.

    Values outside ``[range_min, range_max]`` are ignored, matching standard
    bounded histogram behavior; values equal to ``range_max`` fall into the last bin.

    Args:
        values: Sequence of finite real values (may be empty).
        bins: Number of equal-width bins (must be a positive integer).
        range_min: Lower inclusive edge of the histogram range.
        range_max: Upper inclusive edge of the histogram range (must exceed ``range_min``).

    Returns:
        Tuple ``(bin_edges, counts)`` where ``len(bin_edges) == bins + 1`` and
        ``len(counts) == bins``.

    Raises:
        TypeError: If ``values`` is not a sequence or types are invalid.
        ValueError: If ``bins <= 0``, ``range_max <= range_min``, or inputs are non-finite.
    """
    n_bins = validate_positive_int(bins, "bins")
    lo = validate_real_number(range_min, "range_min")
    hi = validate_real_number(range_max, "range_max")
    if hi <= lo:
        raise ValueError(f"range_max ({hi}) must be strictly greater than range_min ({lo}).")

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("values must be a sequence of finite real numbers.")

    width = (hi - lo) / n_bins
    edges = [lo + i * width for i in range(n_bins)] + [hi]
    counts = [0] * n_bins

    inv_width = n_bins / (hi - lo)
    for idx, raw_val in enumerate(values):
        val = validate_real_number(raw_val, f"values[{idx}]")
        if val < lo or val > hi:
            continue
        bin_idx = int((val - lo) * inv_width)
        if bin_idx >= n_bins:
            bin_idx = n_bins - 1
        counts[bin_idx] += 1

    return edges, counts
