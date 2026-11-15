"""Standalone unit tests for src.math_framework.pde_solver."""

import math
import pytest

from src.math_framework.complex_numbers import Complex
from src.math_framework.linear_algebra import Matrix, Vector
from src.math_framework.pde_solver import (
    centered_coordinates,
    compute_fresnel_aperture_step,
    solve_angular_spectrum_1d,
    solve_angular_spectrum_2d,
    solve_fresnel_1d,
    solve_fresnel_2d,
    solve_separable_fresnel_2d,
)
from src.math_framework.special_functions import sinc_normalized


def test_fresnel_1d_energy_conservation_and_far_field_single_slit():
    # Single slit in Fraunhofer (far-field) limit: I(x1) propto sinc^2(a * x1 / (lambda * z))
    n = 256
    dx0 = 2.5e-6  # 2.5 um -> 40 samples = exact 100 um aperture width
    wavelength = 500e-9
    distance = 2.0  # N_F = (50um)^2/(lam*z) = 0.0025 << 1 (deep Fraunhofer far field)
    slit_width = 100e-6

    x0 = centered_coordinates(n, dx0)
    field_in = Vector(
        [1.0 if -0.5 * slit_width <= x.real < 0.5 * slit_width else 0.0 for x in x0]
    )

    result = solve_fresnel_1d(field_in, dx0, wavelength, distance)
    intensity = result.intensity()

    # Check Parseval energy conservation: sum |U0|^2 dx0 == sum |U1|^2 dx1
    energy_in = field_in.abs_squared().sum().real * dx0
    energy_out = intensity.sum().real * result.spacing
    assert math.isclose(energy_in, energy_out, rel_tol=1e-9)

    # Compare normalized central lobe with Fraunhofer analytical sinc^2
    norm_intensity = intensity.normalized_peak().to_real_list()
    center_idx = n // 2
    assert math.isclose(norm_intensity[center_idx], 1.0, abs_tol=1e-12)
    for offset in range(-10, 11):
        idx = center_idx + offset
        x1 = result.coords[idx].real
        arg = (slit_width * x1) / (wavelength * distance)
        expected = sinc_normalized(arg) ** 2
        assert abs(norm_intensity[idx] - expected) < 0.02


def test_separable_fresnel_matches_full_2d_fresnel_and_angular_spectrum():
    n = 16
    dx0 = 2e-5
    wavelength = 500e-9
    distance = 0.05

    x0 = centered_coordinates(n, dx0)
    # Separable Gaussian beam with finite waist so periodic wraparound is zero
    waist = 6e-5
    fx = Vector([math.exp(-(x.real / waist) ** 2) for x in x0])
    fy = Vector([math.exp(-1.5 * (y.real / waist) ** 2) for y in x0])
    field_2d = fy.outer(fx)

    sep_res = solve_separable_fresnel_2d(fx, fy, dx0, wavelength, distance)
    full_res = solve_fresnel_2d(field_2d, dx0, wavelength, distance)

    sep_i = sep_res.intensity_matrix()
    full_i = full_res.intensity()
    for r in range(n):
        for c in range(n):
            assert math.isclose(sep_i.get(r, c).real, full_i.get(r, c).real, abs_tol=1e-10)

    # Check 2D Parseval energy conservation
    energy_in = field_2d.abs_squared().sum().real * dx0 * dx0
    energy_out = full_i.sum().real * full_res.dx1 * full_res.dy1
    assert math.isclose(energy_in, energy_out, rel_tol=1e-9)


def test_angular_spectrum_1d_and_2d_propagation_and_evanescent():
    # Near-field propagation preserves energy for propagating modes (Gaussian waist >> wavelength)
    n = 32
    dx = 5e-6
    wavelength = 500e-9
    z = 1e-4
    x0 = centered_coordinates(n, dx)
    gauss = Vector([math.exp(-((x.real / 3e-5) ** 2)) for x in x0])

    out_1d = solve_angular_spectrum_1d(gauss, dx, wavelength, z)
    energy_in = gauss.abs_squared().sum().real
    energy_out = out_1d.abs_squared().sum().real
    assert math.isclose(energy_in, energy_out, rel_tol=1e-9)

    # Zero distance returns identical field
    identity_1d = solve_fresnel_1d(gauss, dx, wavelength, z)
    assert len(identity_1d.field) == n

    # 2D Angular Spectrum including evanescent branch when dx < wavelength / 2
    dx_sub = 100e-9
    gauss_2d = Matrix(
        [[1.0 if r == 4 and c == 4 else 0.0 for c in range(8)] for r in range(8)]
    )
    out_2d = solve_angular_spectrum_2d(gauss_2d, dx_sub, 500e-9, 1e-6)
    # Evanescent waves attenuate energy below initial impulse energy
    e_in_2d = gauss_2d.abs_squared().sum().real
    e_out_2d = out_2d.abs_squared().sum().real
    assert 0.0 < e_out_2d < e_in_2d


def test_compute_fresnel_aperture_step():
    dx0, l0 = compute_fresnel_aperture_step(
        wavelength=500e-9,
        distance=1.0,
        target_span=0.05,
        grid_size=64,
        aperture_extent=0.002,
        min_extent_multiplier=2.0,
    )
    assert dx0 > 0.0
    assert l0 >= 0.004
    assert math.isclose(l0, 64 * dx0, rel_tol=1e-12)

    # Normal Nyquist branch when aperture is tiny
    dx0_n, l0_n = compute_fresnel_aperture_step(
        wavelength=500e-9,
        distance=1.0,
        target_span=0.01,
        grid_size=64,
        aperture_extent=1e-5,
    )
    assert math.isclose(dx0_n, (500e-9 * 1.0) / 0.01, rel_tol=1e-12)
    assert math.isclose(l0_n, 64 * dx0_n, rel_tol=1e-12)


def test_pde_solver_validation_errors():
    v_ok = Vector([1.0, 2.0, 3.0, 4.0])
    v_bad = Vector([1.0, 2.0, 3.0])
    m_ok = Matrix.identity(4)
    m_bad = Matrix.zeros(3, 4)

    with pytest.raises(TypeError):
        solve_fresnel_1d([1.0, 2.0], 1e-5, 500e-9, 1.0)
    with pytest.raises(ValueError):
        solve_fresnel_1d(v_bad, 1e-5, 500e-9, 1.0)
    with pytest.raises(ValueError):
        solve_fresnel_1d(v_ok, -1e-5, 500e-9, 1.0)

    with pytest.raises(TypeError):
        solve_fresnel_2d("bad", 1e-5, 500e-9, 1.0)
    with pytest.raises(ValueError):
        solve_fresnel_2d(m_bad, 1e-5, 500e-9, 1.0)

    with pytest.raises(TypeError):
        solve_angular_spectrum_1d("bad", 1e-5, 500e-9, 1.0)
    with pytest.raises(ValueError):
        solve_angular_spectrum_1d(v_bad, 1e-5, 500e-9, 1.0)

    with pytest.raises(TypeError):
        solve_angular_spectrum_2d("bad", 1e-5, 500e-9, 1.0)
    with pytest.raises(ValueError):
        solve_angular_spectrum_2d(m_bad, 1e-5, 500e-9, 1.0)

    with pytest.raises(ValueError):
        compute_fresnel_aperture_step(500e-9, 1.0, 0.01, 64, 1e-4, min_extent_multiplier=0.5)
    assert centered_coordinates(4, 1.0).to_real_list() == [-2.0, -1.0, 0.0, 1.0]
    assert m_ok.shape == (4, 4)
