"""From-scratch Helmholtz and Fresnel diffraction PDE solvers.

Solves paraxial (Fresnel) and exact scalar (Angular Spectrum) Helmholtz wave
propagation equations using only custom ``Complex``, ``Vector``, ``Matrix``,
and Cooley-Tukey FFT primitives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .complex_numbers import Complex, RealScalar, validate_real_number
from .linear_algebra import Matrix, Vector, validate_positive_int
from .transforms import (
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


def _validate_positive_real(value: object, name: str) -> float:
    """Validate that ``value`` is a strictly positive finite real number.

    Args:
        value: Input scalar to validate.
        name: Parameter name used in error reporting.

    Returns:
        Validated strictly positive float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is non-finite or ``<= 0``.
    """
    num = validate_real_number(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {num}.")
    return num


def centered_coordinates(count: int, spacing: RealScalar) -> Vector:
    """Generate centered spatial coordinates ``(i - count // 2) * spacing``.

    Args:
        count: Number of grid points (must be a positive integer).
        spacing: Grid step size in physical units (must be strictly positive).

    Returns:
        Real-valued ``Vector`` of length ``count`` centered around 0.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If ``count <= 0`` or ``spacing <= 0``.
    """
    n = validate_positive_int(count, "count")
    dx = _validate_positive_real(spacing, "spacing")
    half = n // 2
    return Vector([float((idx - half) * dx) for idx in range(n)])


@dataclass(frozen=True)
class Fresnel1DResult:
    """Container for 1D Fresnel diffraction propagation output.

    Attributes:
        field: Complex electric field amplitude ``Vector`` at the observation plane.
        coords: Real spatial coordinate ``Vector`` on the observation plane (meters).
        spacing: Observation grid spacing ``dx1`` in meters.
    """

    field: Vector
    coords: Vector
    spacing: float

    def intensity(self) -> Vector:
        """Return pointwise optical intensity ``|field|^2``.

        Returns:
            Real-valued ``Vector`` of squared field magnitudes.
        """
        return self.field.abs_squared()


@dataclass(frozen=True)
class SeparableFresnel2DResult:
    """Container for separable 2D Fresnel diffraction output ``E(x, y) = E_x(x) * E_y(y)``.

    Attributes:
        field_x: Complex electric field ``Vector`` along the X axis.
        field_y: Complex electric field ``Vector`` along the Y axis.
        x_coords: Real observation coordinate ``Vector`` along X (meters).
        y_coords: Real observation coordinate ``Vector`` along Y (meters).
        dx1: Observation spacing along X in meters.
        dy1: Observation spacing along Y in meters.
    """

    field_x: Vector
    field_y: Vector
    x_coords: Vector
    y_coords: Vector
    dx1: float
    dy1: float

    def intensity_matrix(self) -> Matrix:
        """Materialize the full 2D intensity matrix ``|E_x(x)|^2 * |E_y(y)|^2``.

        Returns:
            ``Matrix`` of shape ``(len(field_y), len(field_x))``.
        """
        ix = self.field_x.abs_squared()
        iy = self.field_y.abs_squared()
        return iy.outer(ix)


@dataclass(frozen=True)
class Fresnel2DResult:
    """Container for full 2D Fresnel diffraction propagation output.

    Attributes:
        field: Complex 2D electric field ``Matrix`` on the observation plane.
        x_coords: Real observation coordinate ``Vector`` along X (meters).
        y_coords: Real observation coordinate ``Vector`` along Y (meters).
        dx1: Observation spacing along X in meters.
        dy1: Observation spacing along Y in meters.
    """

    field: Matrix
    x_coords: Vector
    y_coords: Vector
    dx1: float
    dy1: float

    def intensity(self) -> Matrix:
        """Return pointwise 2D optical intensity ``|field|^2``.

        Returns:
            Real-valued ``Matrix`` of squared field magnitudes.
        """
        return self.field.abs_squared()


def solve_fresnel_1d(
    field_x: Vector,
    dx0: RealScalar,
    wavelength: RealScalar,
    distance: RealScalar,
) -> Fresnel1DResult:
    """Propagate a 1D complex wave field using the single-FFT Fresnel integral.

    Solves the paraxial 1D Helmholtz equation over distance ``z``:
    ``U1(x1) = (exp(i*k*z/2) / sqrt(i*lambda*z)) * exp(i*k*x1^2/(2*z)) * dx0 * FFT{U0(x0) * exp(i*k*x0^2/(2*z))}``.
    The output spacing is determined by the Fresnel scaling relation
    ``dx1 = (wavelength * distance) / (N * dx0)``.

    Args:
        field_x: Input complex field ``Vector`` whose length ``N`` is a power of two.
        dx0: Input spatial grid step in meters (must be strictly positive).
        wavelength: Optical wavelength in meters (must be strictly positive).
        distance: Propagation distance in meters (must be strictly positive).

    Returns:
        ``Fresnel1DResult`` containing the propagated complex field, coordinates, and spacing.

    Raises:
        TypeError: If ``field_x`` is not a ``Vector`` or scalar arguments are invalid.
        ValueError: If length is not a power of two or physical constants are ``<= 0``.
    """
    if not isinstance(field_x, Vector):
        raise TypeError("field_x must be a Vector instance.")
    n = len(field_x)
    if not is_power_of_two(n):
        raise ValueError(f"field_x length must be a power of two, got {n}.")

    step_x0 = _validate_positive_real(dx0, "dx0")
    lam = _validate_positive_real(wavelength, "wavelength")
    z = _validate_positive_real(distance, "distance")

    k = (2.0 * math.pi) / lam
    inv_2z = k / (2.0 * z)
    step_x1 = (lam * z) / (n * step_x0)

    x0 = centered_coordinates(n, step_x0)
    x1 = centered_coordinates(n, step_x1)

    chirped_in = Vector(
        [
            field_x[i] * Complex.exp_i(inv_2z * x0[i].real * x0[i].real)
            for i in range(n)
        ]
    )
    spectrum = fftshift_1d(fft_1d(ifftshift_1d(chirped_in)))

    # 1D Fresnel prefactor: exp(i * (k*z/2 - pi/4)) * dx0 / sqrt(lambda * z)
    prefactor = Complex.from_polar(
        step_x0 / math.sqrt(lam * z),
        0.5 * k * z - 0.25 * math.pi,
    )
    field_out = Vector(
        [
            prefactor * Complex.exp_i(inv_2z * x1[i].real * x1[i].real) * spectrum[i]
            for i in range(n)
        ]
    )
    return Fresnel1DResult(field=field_out, coords=x1, spacing=step_x1)


def solve_separable_fresnel_2d(
    field_x: Vector,
    field_y: Vector,
    dx0: RealScalar,
    wavelength: RealScalar,
    distance: RealScalar,
    dy0: Optional[RealScalar] = None,
) -> SeparableFresnel2DResult:
    """Propagate a separable 2D field ``U0(x, y) = U_x(x) * U_y(y)`` in ``O(N log N)`` time.

    Args:
        field_x: Input complex field ``Vector`` along X (power-of-two length).
        field_y: Input complex field ``Vector`` along Y (power-of-two length).
        dx0: Input spatial grid step along X in meters.
        wavelength: Optical wavelength in meters.
        distance: Propagation distance in meters.
        dy0: Optional spatial step along Y in meters; defaults to ``dx0``.

    Returns:
        ``SeparableFresnel2DResult`` with independently propagated X and Y fields.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If grid lengths are not powers of two or parameters are ``<= 0``.
    """
    step_y0 = dx0 if dy0 is None else dy0
    res_x = solve_fresnel_1d(field_x, dx0, wavelength, distance)
    res_y = solve_fresnel_1d(field_y, step_y0, wavelength, distance)
    return SeparableFresnel2DResult(
        field_x=res_x.field,
        field_y=res_y.field,
        x_coords=res_x.coords,
        y_coords=res_y.coords,
        dx1=res_x.spacing,
        dy1=res_y.spacing,
    )


def solve_fresnel_2d(
    field: Matrix,
    dx0: RealScalar,
    wavelength: RealScalar,
    distance: RealScalar,
    dy0: Optional[RealScalar] = None,
) -> Fresnel2DResult:
    """Propagate a general 2D complex wave field using the 2D single-FFT Fresnel integral.

    Evaluates:
    ``U1(x1, y1) = (exp(i*k*z) / (i*lambda*z)) * exp(i*k*(x1^2+y1^2)/(2*z)) * dx0*dy0 * FFT2{U0 * exp(i*k*(x0^2+y0^2)/(2*z))}``.

    Args:
        field: Input 2D complex ``Matrix`` with power-of-two row and column dimensions.
        dx0: Input spatial step along X (columns) in meters.
        wavelength: Optical wavelength in meters.
        distance: Propagation distance in meters.
        dy0: Optional spatial step along Y (rows) in meters; defaults to ``dx0``.

    Returns:
        ``Fresnel2DResult`` holding the 2D complex field, coordinates, and spacings.

    Raises:
        TypeError: If ``field`` is not a ``Matrix`` or scalar arguments have bad types.
        ValueError: If dimensions are not powers of two or physical quantities are ``<= 0``.
    """
    if not isinstance(field, Matrix):
        raise TypeError("field must be a Matrix instance.")
    rows, cols = field.shape
    if not is_power_of_two(rows) or not is_power_of_two(cols):
        raise ValueError(
            f"field dimensions must be powers of two, got ({rows}, {cols})."
        )

    step_x0 = _validate_positive_real(dx0, "dx0")
    step_y0 = step_x0 if dy0 is None else _validate_positive_real(dy0, "dy0")
    lam = _validate_positive_real(wavelength, "wavelength")
    z = _validate_positive_real(distance, "distance")

    k = (2.0 * math.pi) / lam
    inv_2z = k / (2.0 * z)
    step_x1 = (lam * z) / (cols * step_x0)
    step_y1 = (lam * z) / (rows * step_y0)

    x0 = centered_coordinates(cols, step_x0)
    y0 = centered_coordinates(rows, step_y0)
    x1 = centered_coordinates(cols, step_x1)
    y1 = centered_coordinates(rows, step_y1)

    chirp_x0 = [Complex.exp_i(inv_2z * x0[c].real * x0[c].real) for c in range(cols)]
    chirp_y0 = [Complex.exp_i(inv_2z * y0[r].real * y0[r].real) for r in range(rows)]

    raw_rows = field.to_list()
    chirped_rows: List[List[Complex]] = []
    for r in range(rows):
        cy = chirp_y0[r]
        src_row = raw_rows[r]
        chirped_rows.append([src_row[c] * cy * chirp_x0[c] for c in range(cols)])

    spectrum = fftshift_2d(fft_2d(ifftshift_2d(Matrix(chirped_rows))))
    spec_rows = spectrum.to_list()

    # 2D Fresnel prefactor: (exp(i*k*z) / (i*lambda*z)) * dx0 * dy0
    prefactor = Complex.from_polar(
        (step_x0 * step_y0) / (lam * z),
        k * z - 0.5 * math.pi,
    )
    chirp_x1 = [Complex.exp_i(inv_2z * x1[c].real * x1[c].real) for c in range(cols)]
    chirp_y1 = [Complex.exp_i(inv_2z * y1[r].real * y1[r].real) for r in range(rows)]

    out_rows: List[List[Complex]] = []
    for r in range(rows):
        row_scale = prefactor * chirp_y1[r]
        s_row = spec_rows[r]
        out_rows.append([row_scale * chirp_x1[c] * s_row[c] for c in range(cols)])

    return Fresnel2DResult(
        field=Matrix(out_rows),
        x_coords=x1,
        y_coords=y1,
        dx1=step_x1,
        dy1=step_y1,
    )


def _angular_spectrum_transfer(
    k_over_two_pi_sq: float,
    freq_sq: float,
    distance: float,
) -> Complex:
    """Evaluate exact scalar Helmholtz Angular Spectrum propagator ``exp(i*z*kz)``.

    Args:
        k_over_two_pi_sq: Squared optical wavenumber in cycles/m ``(1 / wavelength)^2``.
        freq_sq: Squared spatial frequency ``fx^2 + fy^2`` in ``(cycles/m)^2``.
        distance: Propagation distance in meters.

    Returns:
        Complex propagator factor (unitary for propagating modes, decaying for evanescent).
    """
    diff = k_over_two_pi_sq - freq_sq
    if diff >= 0.0:
        return Complex.exp_i(2.0 * math.pi * distance * math.sqrt(diff))
    attenuation = math.exp(-2.0 * math.pi * distance * math.sqrt(-diff))
    return Complex(attenuation, 0.0)


def solve_angular_spectrum_1d(
    field_x: Vector,
    dx: RealScalar,
    wavelength: RealScalar,
    distance: RealScalar,
) -> Vector:
    """Propagate a 1D complex wave field using the exact Helmholtz Angular Spectrum method.

    Args:
        field_x: Input complex field ``Vector`` of power-of-two length.
        dx: Spatial sampling interval in meters (kept identical at output plane).
        wavelength: Optical wavelength in meters.
        distance: Propagation distance in meters.

    Returns:
        Propagated complex ``Vector`` on the same spatial grid as ``field_x``.

    Raises:
        TypeError: If ``field_x`` is not a ``Vector`` or scalar arguments are invalid.
        ValueError: If length is not a power of two or physical quantities are ``<= 0``.
    """
    if not isinstance(field_x, Vector):
        raise TypeError("field_x must be a Vector instance.")
    n = len(field_x)
    if not is_power_of_two(n):
        raise ValueError(f"field_x length must be a power of two, got {n}.")

    step_x = _validate_positive_real(dx, "dx")
    lam = _validate_positive_real(wavelength, "wavelength")
    z = _validate_positive_real(distance, "distance")

    inv_lam_sq = 1.0 / (lam * lam)
    freqs = fftfreq(n, step_x)
    spectrum = fft_1d(ifftshift_1d(field_x))

    filtered = Vector(
        [
            spectrum[i]
            * _angular_spectrum_transfer(inv_lam_sq, freqs[i].real * freqs[i].real, z)
            for i in range(n)
        ]
    )
    return fftshift_1d(ifft_1d(filtered))


def solve_angular_spectrum_2d(
    field: Matrix,
    dx: RealScalar,
    wavelength: RealScalar,
    distance: RealScalar,
    dy: Optional[RealScalar] = None,
) -> Matrix:
    """Propagate a 2D complex wave field using the exact Helmholtz Angular Spectrum method.

    Args:
        field: Input 2D complex ``Matrix`` with power-of-two dimensions.
        dx: Spatial sampling interval along X in meters.
        wavelength: Optical wavelength in meters.
        distance: Propagation distance in meters.
        dy: Optional sampling interval along Y in meters; defaults to ``dx``.

    Returns:
        Propagated complex ``Matrix`` on the same spatial grid as ``field``.

    Raises:
        TypeError: If ``field`` is not a ``Matrix`` or scalar arguments are invalid.
        ValueError: If dimensions are not powers of two or physical quantities are ``<= 0``.
    """
    if not isinstance(field, Matrix):
        raise TypeError("field must be a Matrix instance.")
    rows, cols = field.shape
    if not is_power_of_two(rows) or not is_power_of_two(cols):
        raise ValueError(
            f"field dimensions must be powers of two, got ({rows}, {cols})."
        )

    step_x = _validate_positive_real(dx, "dx")
    step_y = step_x if dy is None else _validate_positive_real(dy, "dy")
    lam = _validate_positive_real(wavelength, "wavelength")
    z = _validate_positive_real(distance, "distance")

    inv_lam_sq = 1.0 / (lam * lam)
    fx = fftfreq(cols, step_x)
    fy = fftfreq(rows, step_y)
    fx_sq = [fx[c].real * fx[c].real for c in range(cols)]
    fy_sq = [fy[r].real * fy[r].real for r in range(rows)]

    spec_rows = fft_2d(ifftshift_2d(field)).to_list()
    filtered_rows: List[List[Complex]] = []
    for r in range(rows):
        ky2 = fy_sq[r]
        s_row = spec_rows[r]
        filtered_rows.append(
            [
                s_row[c] * _angular_spectrum_transfer(inv_lam_sq, fx_sq[c] + ky2, z)
                for c in range(cols)
            ]
        )

    return fftshift_2d(ifft_2d(Matrix(filtered_rows)))


def compute_fresnel_aperture_step(
    wavelength: RealScalar,
    distance: RealScalar,
    target_span: RealScalar,
    grid_size: int,
    aperture_extent: RealScalar,
    min_extent_multiplier: RealScalar = 2.0,
) -> Tuple[float, float]:
    """Compute aperture plane spacing ``dx0`` and span ``L0`` satisfying Nyquist sampling.

    Chooses ``dx0 <= (wavelength * distance) / target_span`` while also ensuring
    the aperture window ``L0 = grid_size * dx0`` covers at least
    ``min_extent_multiplier * aperture_extent``.

    Args:
        wavelength: Optical wavelength in meters (must be positive).
        distance: Screen distance in meters (must be positive).
        target_span: Desired full observation span in meters (must be positive).
        grid_size: Power-of-two sample count along each axis.
        aperture_extent: Physical width/height occupied by the illuminated slits (meters).
        min_extent_multiplier: Safety margin factor over ``aperture_extent`` (``>= 1.0``).

    Returns:
        Tuple ``(dx0, l0)`` in meters.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If numeric bounds are violated or ``grid_size`` is not positive.
    """
    lam = _validate_positive_real(wavelength, "wavelength")
    z = _validate_positive_real(distance, "distance")
    span = _validate_positive_real(target_span, "target_span")
    n = validate_positive_int(grid_size, "grid_size")
    ext = _validate_positive_real(aperture_extent, "aperture_extent")
    mult = _validate_positive_real(min_extent_multiplier, "min_extent_multiplier")
    if mult < 1.0:
        raise ValueError(f"min_extent_multiplier must be >= 1.0, got {mult}.")

    dx0 = (lam * z) / span
    required_l0 = ext * mult
    if n * dx0 < required_l0:
        dx0 = required_l0 / n
    return dx0, n * dx0
