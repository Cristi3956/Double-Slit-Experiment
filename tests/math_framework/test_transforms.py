"""Standalone unit tests for src.math_framework.transforms."""

import math
import random
import pytest

from src.math_framework.complex_numbers import Complex
from src.math_framework.linear_algebra import Matrix, Vector
from src.math_framework.transforms import (
    fft_1d,
    fft_2d,
    fftfreq,
    fftshift_1d,
    fftshift_2d,
    ifft_1d,
    ifft_2d,
    ifftshift_1d,
    ifftshift_2d,
    is_power_of_two,
)


def test_is_power_of_two():
    assert is_power_of_two(1)
    assert is_power_of_two(2)
    assert is_power_of_two(16)
    assert is_power_of_two(1024)
    assert not is_power_of_two(0)
    assert not is_power_of_two(-4)
    assert not is_power_of_two(6)
    with pytest.raises(TypeError):
        is_power_of_two(True)


def test_fft_1d_known_signals_and_parseval():
    # Impulse at n=0 transforms to all ones
    impulse = Vector([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    spec_imp = fft_1d(impulse)
    for item in spec_imp:
        assert item.is_close(Complex(1.0, 0.0), tol=1e-12)

    # Pure cosine of frequency 1 over N=8
    n = 8
    cos_sig = Vector([math.cos(2.0 * math.pi * k / n) for k in range(n)])
    spec_cos = fft_1d(cos_sig)
    assert spec_cos[1].is_close(Complex(4.0, 0.0), tol=1e-12)
    assert spec_cos[7].is_close(Complex(4.0, 0.0), tol=1e-12)
    assert spec_cos[0].is_close(Complex(0.0, 0.0), tol=1e-12)

    # Random signal: round-trip IFFT(FFT(x)) == x and Parseval's theorem
    rng = random.Random(42)
    sig = Vector([Complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(32)])
    spec = fft_1d(sig)
    rec = ifft_1d(spec)
    for a, b in zip(sig, rec):
        assert a.is_close(b, tol=1e-11)

    energy_time = sum(c.magnitude_squared() for c in sig)
    energy_freq = sum(c.magnitude_squared() for c in spec) / len(sig)
    assert math.isclose(energy_time, energy_freq, rel_tol=1e-11)

    # Length-1 edge case
    single = Vector([Complex(2.0, -3.0)])
    assert fft_1d(single)[0] == Complex(2.0, -3.0)
    assert ifft_1d(single)[0] == Complex(2.0, -3.0)


def test_fft_2d_roundtrip_and_separable_rank1():
    x = Vector([1.0, 2.0, -1.0, 0.5])
    y = Vector([0.5, -1.5, 2.0, 1.0])
    mat = y.outer(x)

    spec = fft_2d(mat)
    fx = fft_1d(x)
    fy = fft_1d(y)
    expected_spec = fy.outer(fx)
    for r in range(4):
        for c in range(4):
            assert spec.get(r, c).is_close(expected_spec.get(r, c), tol=1e-11)

    rebuilt = ifft_2d(spec)
    for r in range(4):
        for c in range(4):
            assert rebuilt.get(r, c).is_close(mat.get(r, c), tol=1e-11)


def test_shifts_and_fftfreq():
    v_even = Vector([0.0, 1.0, 2.0, 3.0])
    assert fftshift_1d(v_even).to_real_list() == [2.0, 3.0, 0.0, 1.0]
    assert ifftshift_1d(fftshift_1d(v_even)).to_real_list() == [0.0, 1.0, 2.0, 3.0]

    v_odd = Vector([0.0, 1.0, 2.0, 3.0, 4.0])
    shifted_odd = fftshift_1d(v_odd)
    assert shifted_odd.to_real_list() == [3.0, 4.0, 0.0, 1.0, 2.0]
    assert ifftshift_1d(shifted_odd).to_real_list() == [0.0, 1.0, 2.0, 3.0, 4.0]

    mat = Matrix([[0.0, 1.0], [2.0, 3.0]])
    s_mat = fftshift_2d(mat)
    assert s_mat.to_real_list() == [[3.0, 2.0], [1.0, 0.0]]
    assert ifftshift_2d(s_mat).to_real_list() == [[0.0, 1.0], [2.0, 3.0]]

    freqs_even = fftfreq(4, 0.5)
    assert freqs_even.to_real_list() == [0.0, 0.5, -1.0, -0.5]
    freqs_odd = fftfreq(5, 1.0)
    assert [round(x, 6) for x in freqs_odd.to_real_list()] == [0.0, 0.2, 0.4, -0.4, -0.2]


def test_transforms_validation_errors():
    with pytest.raises(TypeError):
        fft_1d([1.0, 2.0])
    with pytest.raises(ValueError):
        fft_1d(Vector([1.0, 2.0, 3.0]))
    with pytest.raises(TypeError):
        ifft_1d([1.0, 2.0])
    with pytest.raises(ValueError):
        ifft_1d(Vector([1.0, 2.0, 3.0]))
    with pytest.raises(TypeError):
        fft_2d([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        fft_2d(Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    with pytest.raises(TypeError):
        ifft_2d("bad")
    with pytest.raises(ValueError):
        fftfreq(4, 0.0)
    with pytest.raises(TypeError):
        fftshift_1d("bad")
    with pytest.raises(TypeError):
        ifftshift_1d("bad")
    with pytest.raises(TypeError):
        fftshift_2d("bad")
    with pytest.raises(TypeError):
        ifftshift_2d("bad")
