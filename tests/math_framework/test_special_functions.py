"""Standalone unit tests for src.math_framework.special_functions."""

import math
import pytest

from src.math_framework.linear_algebra import Vector
from src.math_framework.special_functions import (
    bessel_j1,
    simpson_integrate,
    sinc_normalized,
    sinc_vector,
)


def test_sinc_normalized_and_vector():
    assert sinc_normalized(0.0) == 1.0
    assert sinc_normalized(1e-12) == 1.0
    assert abs(sinc_normalized(1.0)) < 1e-15
    assert abs(sinc_normalized(2.0)) < 1e-15
    expected_half = 2.0 / math.pi
    assert math.isclose(sinc_normalized(0.5), expected_half, rel_tol=1e-12)
    assert math.isclose(sinc_normalized(-0.5), expected_half, rel_tol=1e-12)

    vec = Vector([0.0, 0.5, 1.0])
    out = sinc_vector(vec)
    assert out.to_real_list()[0] == 1.0
    assert math.isclose(out.to_real_list()[1], expected_half, rel_tol=1e-12)
    assert abs(out.to_real_list()[2]) < 1e-15


def test_bessel_j1_reference_values_and_symmetry():
    # Known mathematical values of J1(x):
    # J1(0) = 0, J1(1) = 0.4400505857449335, first zero at x = 3.8317059702075125,
    # J1(10) = 0.04347274616886144 (quadrature branch since |x| > 8)
    assert bessel_j1(0.0) == 0.0
    assert math.isclose(bessel_j1(1.0), 0.4400505857449335, abs_tol=1e-12)
    assert math.isclose(bessel_j1(-1.0), -0.4400505857449335, abs_tol=1e-12)
    assert abs(bessel_j1(3.8317059702075125)) < 1e-11
    assert math.isclose(bessel_j1(10.0), 0.04347274616886144, abs_tol=1e-10)
    assert math.isclose(bessel_j1(-10.0), -0.04347274616886144, abs_tol=1e-10)
    # Odd quadrature bound n triggers n += 1 (16.01 * 8 = 128.08 -> 129 -> 130)
    assert abs(bessel_j1(16.01)) < 0.3
    # Loop exhaustion branch without early break
    assert math.isclose(bessel_j1(1.0, max_series_terms=1), 0.5, abs_tol=1e-12)


def test_simpson_integrate_accuracy():
    # Integral of x^3 from 0 to 2 is exactly 4.0 (Simpson integrates cubics exactly!)
    assert math.isclose(simpson_integrate(lambda t: t ** 3, 0.0, 2.0, 4), 4.0, abs_tol=1e-12)
    assert simpson_integrate(lambda t: t, 1.0, 1.0, 10) == 0.0
    # Reversed bounds negate the integral
    assert math.isclose(simpson_integrate(lambda t: t ** 2, 2.0, 0.0, 20), -8.0 / 3.0, abs_tol=1e-12)


def test_special_functions_validation():
    with pytest.raises(TypeError):
        sinc_normalized("x")
    with pytest.raises(ValueError):
        sinc_normalized(float("nan"))
    with pytest.raises(TypeError):
        sinc_vector([0.0, 1.0])
    with pytest.raises(ValueError):
        from src.math_framework.complex_numbers import Complex
        sinc_vector(Vector([Complex(1.0, 1.0)]))
    with pytest.raises(ValueError):
        bessel_j1(1.0, max_series_terms=0)
    with pytest.raises(TypeError):
        simpson_integrate("not callable", 0.0, 1.0)
    with pytest.raises(ValueError):
        simpson_integrate(lambda x: x, 0.0, 1.0, subintervals=3)
    with pytest.raises(ValueError):
        simpson_integrate(lambda x: x, 0.0, 1.0, subintervals=0)
