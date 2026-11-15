"""Standalone unit tests for src.math_framework.linear_algebra."""

import math
import pytest

from src.math_framework.complex_numbers import Complex
from src.math_framework.linear_algebra import (
    Matrix,
    Vector,
    validate_positive_int,
    validate_scalar,
)


def test_validation_helpers():
    assert validate_scalar(2) == Complex(2.0, 0.0)
    assert validate_scalar(Complex(1.0, -1.0)) == Complex(1.0, -1.0)
    with pytest.raises(TypeError):
        validate_scalar("nope")

    assert validate_positive_int(4) == 4
    with pytest.raises(TypeError):
        validate_positive_int(True)
    with pytest.raises(TypeError):
        validate_positive_int(2.5)
    with pytest.raises(ValueError):
        validate_positive_int(0)


def test_vector_factories_and_operations():
    v0 = Vector.zeros(3)
    assert len(v0) == 3
    assert v0.to_real_list() == [0.0, 0.0, 0.0]
    assert Vector([Complex(2.0, 0.0)]).to_real_list() == [2.0]

    v1 = Vector.ones(3)
    assert v1.sum() == Complex(3.0, 0.0)

    lin = Vector.linspace(-1.0, 1.0, 5)
    assert lin.to_real_list() == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert Vector.linspace(2.0, 5.0, 1).to_real_list() == [2.0]

    a = Vector([Complex(1.0, 1.0), Complex(2.0, -1.0)])
    b = Vector([Complex(0.0, 1.0), Complex(3.0, 0.0)])

    assert len(list(a)) == 2
    assert a[0] == Complex(1.0, 1.0)
    assert (a + b)[0] == Complex(1.0, 2.0)
    assert (a - b)[1] == Complex(-1.0, -1.0)
    assert (-a)[0] == Complex(-1.0, -1.0)
    assert (a * 2.0)[1] == Complex(4.0, -2.0)
    assert (2.0 * a)[1] == Complex(4.0, -2.0)
    assert (a * b)[0] == Complex(-1.0, 1.0)
    assert (a / 2.0)[0] == Complex(0.5, 0.5)

    assert math.isclose(a.dot(a).real, 3.0)
    assert math.isclose(a.dot(a).imag, -2.0)
    assert math.isclose(a.norm(), math.sqrt(7.0))
    assert a.abs_squared().to_real_list() == [2.0, 5.0]
    assert a.abs_squared().min() == 2.0
    assert a.abs_squared().max() == 5.0
    assert a == Vector([Complex(1.0, 1.0), Complex(2.0, -1.0)])
    assert a != "bad"
    assert isinstance(repr(a), str)

    l2 = a.normalized_l2()
    assert math.isclose(l2.norm(), 1.0, rel_tol=1e-12)
    peak = Vector([0.0, 2.0, 4.0]).normalized_peak()
    assert peak.to_real_list() == [0.0, 0.5, 1.0]

    outer = Vector([1.0, 2.0]).outer(Vector([3.0, 4.0, 5.0]))
    assert outer.shape == (2, 3)
    assert outer.to_real_list() == [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]


def test_vector_validation_and_edge_cases():
    with pytest.raises(TypeError):
        Vector("abc")
    with pytest.raises(ValueError):
        Vector([])
    assert Vector.zeros(2).normalized_l2() == Vector.zeros(2)
    assert Vector.zeros(2).normalized_peak().to_real_list() == [0.0, 0.0]
    with pytest.raises(TypeError):
        Vector([1.0]).outer("bad")
    with pytest.raises(TypeError):
        Matrix.matmul(Matrix.identity(2), "bad")

    a = Vector([1.0, 2.0])
    b = Vector([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        _ = a + b
    with pytest.raises(ValueError):
        _ = a - b
    with pytest.raises(ValueError):
        _ = a * b
    with pytest.raises(ValueError):
        _ = a.dot(b)
    with pytest.raises(TypeError):
        _ = a + "bad"
    with pytest.raises(TypeError):
        _ = a - "bad"
    with pytest.raises(TypeError):
        _ = a * "bad"
    with pytest.raises(TypeError):
        _ = "bad" * a
    with pytest.raises(ZeroDivisionError):
        _ = a / 0.0
    with pytest.raises(ValueError):
        Vector([Complex(1.0, 1.0)]).min()
    with pytest.raises(ValueError):
        Vector([Complex(1.0, 1.0)]).max()


def test_matrix_operations_crop_and_resample():
    eye = Matrix.identity(2)
    assert eye.shape == (2, 2)
    assert eye.rows == 2 and eye.cols == 2
    assert eye.get(0, 0) == Complex(1.0, 0.0)
    assert eye.get(0, 1) == Complex(0.0, 0.0)

    m = Matrix.zeros(2, 2)
    m.set(0, 1, Complex(2.0, 3.0))
    assert m.row(0).to_list() == [Complex(0.0, 0.0), Complex(2.0, 3.0)]
    assert m.col(1).to_list() == [Complex(2.0, 3.0), Complex(0.0, 0.0)]
    assert len(m.flatten()) == 4

    mt = m.transpose()
    assert mt.get(1, 0) == Complex(2.0, 3.0)
    mh = m.conjugate_transpose()
    assert mh.get(1, 0) == Complex(2.0, -3.0)

    a = Matrix([[1.0, 2.0], [3.0, 4.0]])
    b = Matrix([[2.0, 0.0], [1.0, 2.0]])
    assert (a + b).to_real_list() == [[3.0, 2.0], [4.0, 6.0]]
    assert (a - b).to_real_list() == [[-1.0, 2.0], [2.0, 2.0]]
    assert (-a).to_real_list() == [[-1.0, -2.0], [-3.0, -4.0]]
    assert a.scale(2.0).to_real_list() == [[2.0, 4.0], [6.0, 8.0]]
    assert a.hadamard(b).to_real_list() == [[2.0, 0.0], [3.0, 8.0]]
    assert a.matmul(b).to_real_list() == [[4.0, 4.0], [10.0, 8.0]]
    assert a.sum() == Complex(10.0, 0.0)
    assert a.min() == 1.0
    assert a.max() == 4.0
    assert a.abs_squared().to_real_list() == [[1.0, 4.0], [9.0, 16.0]]
    assert a.normalized_peak().max() == 1.0
    assert Matrix.ones(2, 2).sum() == Complex(4.0, 0.0)

    gx, gy = Matrix.meshgrid(Vector([1.0, 2.0]), Vector([10.0, 20.0, 30.0]))
    assert gx.shape == (3, 2)
    assert gy.shape == (3, 2)
    assert gx.to_real_list() == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]
    assert gy.to_real_list() == [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]]

    big = Matrix([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    cropped = big.crop(1, 3, 0, 2)
    assert cropped.to_real_list() == [[3.0, 4.0], [6.0, 7.0]]

    # Bilinear interpolation on linear ramp must reproduce midpoint accurately
    ramp = Matrix([[0.0, 2.0], [2.0, 4.0]])
    up = ramp.resample_bilinear(3, 3)
    assert math.isclose(up.get(1, 1).real, 2.0, abs_tol=1e-12)
    single = ramp.resample_bilinear(1, 1)
    assert single.shape == (1, 1)
    assert ramp.resample_bilinear(2, 2) == ramp
    assert ramp != "bad"
    assert isinstance(repr(ramp), str)


def test_matrix_error_branches():
    with pytest.raises(TypeError):
        Matrix("not rows")
    with pytest.raises(ValueError):
        Matrix([])
    with pytest.raises(ValueError):
        Matrix([[], []])
    with pytest.raises(ValueError):
        Matrix([[1.0, 2.0], [3.0]])
    with pytest.raises(TypeError):
        Matrix([1.0, 2.0])
    with pytest.raises(TypeError):
        Matrix.meshgrid([1.0], Vector([1.0]))

    m22 = Matrix.identity(2)
    with pytest.raises(TypeError):
        m22.get(True, 0)
    with pytest.raises(IndexError):
        m22.get(5, 0)
    with pytest.raises(TypeError):
        m22.row(True)
    with pytest.raises(IndexError):
        m22.row(5)
    with pytest.raises(TypeError):
        m22.col("0")
    with pytest.raises(IndexError):
        m22.col(-1)
    m23 = Matrix.zeros(2, 3)
    with pytest.raises(TypeError):
        _ = m22 + "bad"
    with pytest.raises(ValueError):
        _ = m22 + m23
    with pytest.raises(ValueError):
        _ = m22 - m23
    with pytest.raises(ValueError):
        _ = m22.hadamard(m23)
    with pytest.raises(ValueError):
        _ = m23.matmul(m22)
    with pytest.raises(TypeError):
        m22.crop(True, 1, 0, 2)
    with pytest.raises(ValueError):
        m22.crop(1, 1, 0, 2)
    with pytest.raises(ValueError):
        m22.crop(0, 3, 0, 2)
    assert Matrix.zeros(2, 2).normalized_peak().max() == 0.0
    with pytest.raises(ValueError):
        Matrix([[Complex(1.0, 1.0)]]).min()
    with pytest.raises(ValueError):
        Matrix([[Complex(1.0, 1.0)]]).max()
