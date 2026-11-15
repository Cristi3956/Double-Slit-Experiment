"""Pure-Python Fourier optics wave propagation service.

Uses ``src.math_framework`` (Fresnel PDE solvers, Cooley-Tukey FFT, vectors, and
matrices) to propagate coherent and incoherent optical fields from arbitrary slit
apertures to the detector screen with zero numerical third-party dependencies.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from src.config import ApertureType, SimulationConfig
from src.math_framework.linear_algebra import Matrix, Vector
from src.math_framework.pde_solver import (
    centered_coordinates,
    solve_fresnel_1d,
    solve_fresnel_2d,
)
from src.services.validation_service import validate_simulation_config


@dataclass(frozen=True)
class WaveResult:
    """Computed 2D and 1D optical irradiance fields on the detector screen.

    Attributes:
        intensity_2d: Peak-normalized 2D irradiance matrix ``H x W`` in ``[0.0, 1.0]``.
        intensity_1d: Peak-normalized 1D central horizontal slice ``y = 0``.
        x_coordinates: 1D horizontal positions on the detector screen (meters).
        y_coordinates: 1D vertical positions on the detector screen (meters).
        dx_screen: Screen horizontal pixel spacing in meters.
        propagation_method: Descriptive name of the solver branch executed.
        execution_time_ms: Total solver runtime in milliseconds.
        device_name: Execution backend label displayed in the UI status bar.
    """

    intensity_2d: List[List[float]]
    intensity_1d: List[float]
    x_coordinates: List[float]
    y_coordinates: List[float]
    dx_screen: float
    propagation_method: str
    execution_time_ms: float
    device_name: str = "CPU (Pure-Python Math Framework)"


def _linspace_floats(start: float, stop: float, count: int) -> List[float]:
    """Build ``count`` evenly spaced floats over ``[start, stop]``."""
    if count <= 1:
        return [start]
    step = (stop - start) / float(count - 1)
    return [start + i * step for i in range(count)]


def _resample_1d_onto_span(
    values: Sequence[float],
    coords: Sequence[float],
    target_span: float,
    out_count: int,
) -> Tuple[List[float], List[float]]:
    """Interpolate a uniformly spaced 1D profile onto ``[-target_span/2, +target_span/2]``.

    Args:
        values: Input 1D intensity values defined at ``coords``.
        coords: Monotonically increasing uniform coordinates (meters).
        target_span: Full target window width in meters.
        out_count: Desired number of uniform samples across ``target_span``.

    Returns:
        Tuple ``(target_coords, resampled_values)`` with zero padding outside ``coords``.
    """
    n_in = len(coords)
    target_coords = _linspace_floats(-0.5 * target_span, 0.5 * target_span, out_count)
    if n_in < 2:
        val0 = values[0] if n_in == 1 else 0.0
        return target_coords, [val0] * out_count

    c0 = coords[0]
    c_last = coords[-1]
    dx = (c_last - c0) / float(n_in - 1)
    if dx <= 0.0:
        return target_coords, [0.0] * out_count

    inv_dx = 1.0 / dx
    out_vals: List[float] = []
    for x in target_coords:
        if x < c0 or x > c_last:
            out_vals.append(0.0)
            continue
        pos = (x - c0) * inv_dx
        idx0 = int(math.floor(pos))
        if idx0 >= n_in - 1:
            out_vals.append(values[-1])
        else:
            w = pos - idx0
            out_vals.append(values[idx0] * (1.0 - w) + values[idx0 + 1] * w)
    return target_coords, out_vals


def _normalize_peak_1d(values: Sequence[float]) -> List[float]:
    """Normalize a non-negative list by its maximum, returning zeros if peak <= 0."""
    peak = max(values) if values else 0.0
    if peak <= 0.0:
        return [0.0] * len(values)
    inv_peak = 1.0 / peak
    return [v * inv_peak for v in values]


def _normalize_peak_2d(rows: Sequence[Sequence[float]]) -> List[List[float]]:
    """Normalize a non-negative 2D list of rows by its global maximum."""
    peak = 0.0
    for row in rows:
        row_max = max(row) if row else 0.0
        if row_max > peak:
            peak = row_max
    if peak <= 0.0:
        return [[0.0] * len(row) for row in rows]
    inv_peak = 1.0 / peak
    return [[val * inv_peak for val in row] for row in rows]


def _slit_centers(config: SimulationConfig) -> List[float]:
    """Compute horizontal slit center coordinates (meters) for rectangular apertures."""
    if config.aperture_type == ApertureType.SINGLE_SLIT:
        return [0.0]
    n_slits = 2 if config.aperture_type == ApertureType.DOUBLE_SLIT else config.num_slits
    start = -0.5 * (n_slits - 1) * config.slit_separation
    return [start + i * config.slit_separation for i in range(n_slits)]


class WaveService:
    """Computes optical wave diffraction using pure-Python math framework solvers."""

    def __init__(self, preview_2d_limit: int = 256, pinhole_2d_limit: int = 64) -> None:
        """Initialize the wave propagation service.

        Args:
            preview_2d_limit: Maximum 2D output dimension per axis used for OpenGL
                texture display and CDF sampling while keeping full 1D resolution.
            pinhole_2d_limit: Maximum power-of-two grid dimension per axis for
                non-separable 2D circular pinhole FFT solves.
        """
        self.preview_2d_limit: int = max(32, preview_2d_limit)
        self.pinhole_2d_limit: int = max(32, pinhole_2d_limit)
        self.device_name: str = "CPU (Pure-Python Math Framework)"

    def _compute_separable_rectangular(
        self,
        config: SimulationConfig,
    ) -> Tuple[List[List[float]], List[float], List[float], List[float], str]:
        """Solve rectangular single/double/multi-slit diffraction in ``O(N log N)``."""
        n = config.grid_size
        lam = config.wavelength
        z = config.distance_l
        span = config.screen_span
        w0 = config.beam_radius
        w_half = 0.5 * config.slit_width
        h_half = 0.5 * config.slit_height

        centers = _slit_centers(config)
        aperture_width = (max(abs(c) for c in centers) + w_half) * 2.0
        min_l0_x = max(aperture_width * 1.4, min(config.beam_radius * 2.0, aperture_width + 2.0 * config.slit_width), 2.0e-4)
        min_l0_y = max(config.slit_height * 1.4, min(config.beam_radius * 2.0, config.slit_height * 1.5), 2.0e-4)

        dx0_x = max(min(config.slit_width / 8.0, (lam * z) / span), min_l0_x / n)
        dx0_y = max(min(config.slit_height / 8.0, (lam * z) / span), min_l0_y / n)

        x0_vec = centered_coordinates(n, dx0_x)
        y0_vec = centered_coordinates(n, dx0_y)

        gauss_x = [math.exp(-((x.real / w0) ** 2)) for x in x0_vec]
        field_y = Vector(
            [
                math.exp(-((y.real / w0) ** 2)) if abs(y.real) <= h_half else 0.0
                for y in y0_vec
            ]
        )

        res_y = solve_fresnel_1d(field_y, dx0_y, lam, z)
        raw_iy = res_y.intensity().to_real_list()
        y1_coords_nat = res_y.coords.to_real_list()

        if config.which_way_detected and len(centers) > 1:
            method_name = "Separable Fresnel-Fraunhofer (Incoherent Which-Way)"
            accum_ix = [0.0] * n
            x1_coords_nat: List[float] = []
            for cx in centers:
                slit_x = Vector(
                    [
                        gauss_x[i] if abs(x0_vec[i].real - cx) <= w_half else 0.0
                        for i in range(n)
                    ]
                )
                res_x = solve_fresnel_1d(slit_x, dx0_x, lam, z)
                if not x1_coords_nat:
                    x1_coords_nat = res_x.coords.to_real_list()
                ix_part = res_x.intensity().to_real_list()
                for idx in range(n):
                    accum_ix[idx] += ix_part[idx]
            raw_ix = accum_ix
        else:
            method_name = "Separable Fresnel-Fraunhofer (Single-FFT)"
            slit_x = Vector(
                [
                    gauss_x[i]
                    if any(abs(x0_vec[i].real - cx) <= w_half for cx in centers)
                    else 0.0
                    for i in range(n)
                ]
            )
            res_x = solve_fresnel_1d(slit_x, dx0_x, lam, z)
            x1_coords_nat = res_x.coords.to_real_list()
            raw_ix = res_x.intensity().to_real_list()

        # Full-resolution 1D curve across target observation span
        x_coords_1d, ix_1d_raw = _resample_1d_onto_span(raw_ix, x1_coords_nat, span, n)
        intensity_1d = _normalize_peak_1d(ix_1d_raw)

        # Build 2D texture/sampling map capped at preview_2d_limit for high UI speed
        tex_n = min(n, self.preview_2d_limit)
        if tex_n == n:
            ix_2d_raw = ix_1d_raw
        else:
            _, ix_2d_raw = _resample_1d_onto_span(raw_ix, x1_coords_nat, span, tex_n)
        y_coords_2d, iy_2d_raw = _resample_1d_onto_span(raw_iy, y1_coords_nat, span, tex_n)

        ix_2d_norm = _normalize_peak_1d(ix_2d_raw)
        iy_2d_norm = _normalize_peak_1d(iy_2d_raw)
        intensity_2d = [[row_y * col_x for col_x in ix_2d_norm] for row_y in iy_2d_norm]

        return intensity_2d, intensity_1d, x_coords_1d, y_coords_2d, method_name

    def _compute_circular_pinhole(
        self,
        config: SimulationConfig,
    ) -> Tuple[List[List[float]], List[float], List[float], List[float], str]:
        """Solve non-separable 2D circular pinhole diffraction via 2D Fresnel FFT."""
        solve_n = min(config.grid_size, self.pinhole_2d_limit)
        # Ensure solve_n remains a power of two >= 32
        p = 32
        while p * 2 <= solve_n:
            p *= 2
        solve_n = p

        lam = config.wavelength
        z = config.distance_l
        span = config.screen_span
        w0 = config.beam_radius
        radius = 0.5 * config.slit_width
        r_sq = radius * radius

        min_l0 = max(config.slit_width * 2.5, 2.0e-4)
        dx0 = max(min(config.slit_width / 8.0, (lam * z) / span), min_l0 / solve_n)

        coords_vec = centered_coordinates(solve_n, dx0)
        coords_list = coords_vec.to_real_list()

        field_rows: List[List[float]] = []
        w0_sq = w0 * w0
        for y in coords_list:
            y_sq = y * y
            row: List[float] = []
            for x in coords_list:
                r2 = x * x + y_sq
                if r2 <= r_sq:
                    row.append(math.exp(-r2 / w0_sq))
                else:
                    row.append(0.0)
            field_rows.append(row)

        res_2d = solve_fresnel_2d(Matrix(field_rows), dx0, lam, z)
        nat_intensity = res_2d.intensity().to_real_list()
        nat_x = res_2d.x_coords.to_real_list()
        nat_y = res_2d.y_coords.to_real_list()

        tex_n = min(config.grid_size, self.preview_2d_limit)
        x_coords_2d = _linspace_floats(-0.5 * span, 0.5 * span, tex_n)
        y_coords_2d = list(x_coords_2d)

        # Resample rows horizontally then interpolate vertically onto target span
        h_resampled: List[List[float]] = []
        for row in nat_intensity:
            _, row_x = _resample_1d_onto_span(row, nat_x, span, tex_n)
            h_resampled.append(row_x)

        transposed_cols: List[List[float]] = []
        for c in range(tex_n):
            col_vals = [h_resampled[r][c] for r in range(solve_n)]
            _, col_y = _resample_1d_onto_span(col_vals, nat_y, span, tex_n)
            transposed_cols.append(col_y)

        raw_2d = [[transposed_cols[c][r] for c in range(tex_n)] for r in range(tex_n)]
        intensity_2d = _normalize_peak_2d(raw_2d)

        # Extract center horizontal slice at full grid_size resolution
        center_nat = nat_intensity[solve_n // 2]
        x_coords_1d, raw_1d = _resample_1d_onto_span(center_nat, nat_x, span, config.grid_size)
        intensity_1d = _normalize_peak_1d(raw_1d)

        return (
            intensity_2d,
            intensity_1d,
            x_coords_1d,
            y_coords_2d,
            f"2D Fresnel-Fraunhofer ({solve_n}x{solve_n} FFT)",
        )

    def compute_propagation(self, config: SimulationConfig) -> WaveResult:
        """Compute wave propagation from the aperture to the observation screen.

        Args:
            config: Validated ``SimulationConfig`` instance.

        Returns:
            ``WaveResult`` containing normalized 2D/1D intensity distributions and axes.

        Raises:
            ValidationError: If ``config`` fails domain validation.
        """
        cfg = validate_simulation_config(config)
        t_start = time.perf_counter()

        if cfg.aperture_type == ApertureType.CIRCULAR_PINHOLE:
            i2d, i1d, x_coords, y_coords, method_name = self._compute_circular_pinhole(cfg)
        else:
            i2d, i1d, x_coords, y_coords, method_name = self._compute_separable_rectangular(cfg)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        dx_screen = cfg.screen_span / float(max(1, len(x_coords) - 1))

        return WaveResult(
            intensity_2d=i2d,
            intensity_1d=i1d,
            x_coordinates=x_coords,
            y_coordinates=y_coords,
            dx_screen=dx_screen,
            propagation_method=method_name,
            execution_time_ms=elapsed_ms,
            device_name=self.device_name,
        )
