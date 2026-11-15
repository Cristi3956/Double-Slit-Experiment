"""Standalone unit tests for src.math_framework.complex_numbers."""

import math
import pytest

from src.math_framework.complex_numbers import Complex, validate_real_number


def test_validate_real_number_accepts_valid_numbers():
    assert validate_real_number(3, "x") == 3.0
    assert validate_real_number(-2.5, "x") == -2.5
    assert isinstance(validate_real_number(0, "x"), float)


@pytest.mark.parametrize("bad_value", [True, False, "1.0", None, [1.0], 1 + 2j])
def test_validate_real_number_rejects_invalid_types(bad_value):
    with pytest.raises(TypeError):
        validate_real_number(bad_value, "bad")


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_validate_real_number_rejects_non_finite(bad_float):
    with pytest.raises(ValueError):
        validate_real_number(bad_float, "non_finite")


def test_complex_construction_and_polar():
    z = Complex(3, -4)
    assert z.real == 3.0
    assert z.imag == -4.0
    assert z.magnitude_squared() == 25.0
    assert z.magnitude() == 5.0
    assert abs(z) == 5.0
    assert z.conjugate() == Complex(3.0, 4.0)
    assert math.isclose(z.phase(), math.atan2(-4.0, 3.0))

    r, theta = z.to_polar()
    rebuilt = Complex.from_polar(r, theta)
    assert z.is_close(rebuilt, tol=1e-12)

    unit = Complex.exp_i(math.pi / 2.0)
    assert unit.is_close(Complex(0.0, 1.0), tol=1e-12)

    with pytest.raises(ValueError):
        Complex.from_polar(-1.0, 0.0)


def test_complex_arithmetic_and_operators():
    a = Complex(2.0, 3.0)
    b = Complex(1.0, -4.0)

    assert (+a) == a
    assert (-a) == Complex(-2.0, -3.0)
    assert (a + b) == Complex(3.0, -1.0)
    assert (a + 5.0) == Complex(7.0, 3.0)
    assert (5.0 + a) == Complex(7.0, 3.0)
    assert (a - b) == Complex(1.0, 7.0)
    assert (a - 2.0) == Complex(0.0, 3.0)
    assert (2.0 - a) == Complex(0.0, -3.0)
    assert (a * b) == Complex(14.0, -5.0)
    assert (a * 2.0) == Complex(4.0, 6.0)
    assert (2.0 * a) == Complex(4.0, 6.0)

    quotient = a / b
    assert (quotient * b).is_close(a, tol=1e-12)
    assert ((a * 2.0) / 2.0).is_close(a, tol=1e-12)
    inv_a = 1.0 / a
    assert (inv_a * a).is_close(Complex(1.0, 0.0), tol=1e-12)

    with pytest.raises(ZeroDivisionError):
        _ = a / 0.0
    with pytest.raises(ZeroDivisionError):
        _ = a / Complex(0.0, 0.0)
    with pytest.raises(ZeroDivisionError):
        _ = 1.0 / Complex(0.0, 0.0)


def test_complex_powers_exp_and_equality():
    z = Complex(1.0, 1.0)
    assert (z ** 0) == Complex(1.0, 0.0)
    assert (z ** 1) == z
    assert (z ** 2).is_close(Complex(0.0, 2.0), tol=1e-12)
    assert (z ** -1).is_close(Complex(0.5, -0.5), tol=1e-12)
    assert (z ** -2).is_close(Complex(0.0, -0.5), tol=1e-12)

    euler = Complex(0.0, math.pi).exp()
    assert euler.is_close(Complex(-1.0, 0.0), tol=1e-12)
    assert Complex(1.0, 2.0).is_close(Complex(1.0, 2.0 + 1e-11))
    assert not Complex(1.0, 0.0).is_close(Complex(2.0, 0.0))
    assert Complex(3.0, 0.0) == 3.0
    assert Complex(3.0, 1.0) != 3.0
    assert Complex(3.0, 0.0) != "not a number"
    assert isinstance(repr(z), str)

    with pytest.raises(TypeError):
        _ = z ** 1.5
    with pytest.raises(TypeError):
        _ = z ** True
    with pytest.raises(ZeroDivisionError):
        _ = Complex(0.0, 0.0) ** -1
    with pytest.raises(TypeError):
        _ = z + "bad"
    with pytest.raises(TypeError):
        _ = "bad" + z
    with pytest.raises(TypeError):
        _ = z - "bad"
    with pytest.raises(TypeError):
        _ = "bad" - z
    with pytest.raises(TypeError):
        _ = z * "bad"
    with pytest.raises(TypeError):
        _ = "bad" * z
    with pytest.raises(TypeError):
        _ = z / "bad"
    with pytest.raises(TypeError):
        _ = "bad" / z
    assert not z.is_close("bad")
    assert z.is_close(3.0) is False
    assert (Complex(1.0, 0.0)).is_close(1)
    assert str(Complex(2.0, -3.0)) == "(2 - 3i)"
    assert str(Complex(2.0, 3.0)) == "(2 + 3i)"
    with pytest.raises(ValueError):
        z.is_close(z, tol=-0.1)
    with pytest.raises(ValueError):
        Complex(1e309, 0.0)
    with pytest.raises(OverflowError):
        _ = Complex(1000.0, 0.0).exp()
