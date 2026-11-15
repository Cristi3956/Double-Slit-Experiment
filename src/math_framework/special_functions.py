"""Special mathematical functions implemented from scratch.

Provides pure-Python implementations of normalized ``sinc`` and Bessel
functions of the first kind (``J_1`` via convergent power series and Simpson's
numerical quadrature) used in Fraunhofer and Airy-disk diffraction theory.
"""

from __future__ import annotations

import math

from src.math_framework.complex_numbers import RealScalar, validate_real_number
from src.math_framework.linear_algebra import Vector, validate_positive_int


def sinc_normalized(x: RealScalar) -> float:
    """Computes the normalized sinc function ``sin(pi * x) / (pi * x)``.

    Args:
        x: Real input scalar.

    Returns:
        Exact limit ``1.0`` near ``x = 0``, otherwise ``sin(pi * x) / (pi * x)``.

    Raises:
        TypeError: If ``x`` is not a real number.
        ValueError: If ``x`` is NaN or infinite.
    """
    val = validate_real_number(x, "x")
    if abs(val) < 1e-12:
        return 1.0
    pix = math.pi * val
    return math.sin(pix) / pix


def bessel_j1(x: RealScalar, max_series_terms: int = 40) -> float:
    """Computes the Bessel function of the first kind of order 1, ``J_1(x)``.

    Uses the convergent alternating power series for ``|x| <= 8.0`` and
    composite Simpson's quadrature on Bessel's integral representation
    for ``|x| > 8.0``:
        ``J_1(x) = (1 / pi) * integral_0^pi cos(theta - x * sin(theta)) d_theta``

    Args:
        x: Real argument.
        max_series_terms: Maximum number of terms for series evaluation (``> 0``).

    Returns:
        Evaluated value ``J_1(x)``.

    Raises:
        TypeError: If ``x`` is not real or ``max_series_terms`` is not an int.
        ValueError: If ``x`` is non-finite or ``max_series_terms <= 0``.
    """
    val = validate_real_number(x, "x")
    terms = validate_positive_int(max_series_terms, "max_series_terms")

    if val == 0.0:
        return 0.0

    sign = 1.0
    ax = val
    if ax < 0.0:
        # J_1(-x) = -J_1(x) (odd function)
        sign = -1.0
        ax = -ax

    if ax <= 8.0:
        half_x = 0.5 * ax
        term = half_x
        total = term
        half_x_sq = half_x * half_x
        for m in range(1, terms):
            term *= -half_x_sq / (float(m) * float(m + 1))
            total += term
            if abs(term) <= 1e-16 * (abs(total) + 1e-16):
                break
        return sign * total

    # Composite Simpson's rule on [0, pi] with even subinterval count n
    n = max(128, int(math.ceil(ax * 8.0)))
    if n % 2 != 0:
        n += 1
    h = math.pi / float(n)

    def _integrand(theta: float) -> float:
        """Evaluate Bessel's integral kernel ``cos(theta - x * sin(theta))``."""
        return math.cos(theta - ax * math.sin(theta))

    acc = _integrand(0.0) + _integrand(math.pi)
    for k in range(1, n):
        weight = 4.0 if (k % 2 == 1) else 2.0
        acc += weight * _integrand(k * h)

    return sign * (acc * h / (3.0 * math.pi))


def simpson_integrate(func, a: RealScalar, b: RealScalar, subintervals: int = 100) -> float:
    """Approximates the definite integral of ``func`` over ``[a, b]`` via Simpson's rule.

    Args:
        func: Callable mapping ``float -> float``.
        a: Lower integration bound.
        b: Upper integration bound.
        subintervals: Even positive integer number of subintervals.

    Returns:
        Numerical approximation of ``integral_a^b func(x) dx``.

    Raises:
        TypeError: If ``func`` is not callable or bounds/subintervals have invalid types.
        ValueError: If ``subintervals`` is not a positive even integer or bounds are non-finite.
    """
    if not callable(func):
        raise TypeError("func must be callable.")
    lower = validate_real_number(a, "a")
    upper = validate_real_number(b, "b")
    n = validate_positive_int(subintervals, "subintervals")
    if n % 2 != 0:
        raise ValueError(f"subintervals must be an even integer for Simpson's rule, got {n}.")
    if lower == upper:
        return 0.0

    h = (upper - lower) / float(n)
    acc = validate_real_number(func(lower), "func(a)") + validate_real_number(func(upper), "func(b)")
    for k in range(1, n):
        weight = 4.0 if (k % 2 == 1) else 2.0
        acc += weight * validate_real_number(func(lower + k * h), "func(x)")
    return acc * h / 3.0


def sinc_vector(vec: Vector) -> Vector:
    """Applies :func:`sinc_normalized` elementwise to a real :class:`Vector`."""
    if not isinstance(vec, Vector):
        raise TypeError(f"sinc_vector requires a Vector, got {type(vec).__name__}.")
    return Vector([sinc_normalized(v) for v in vec.to_real_list()])
