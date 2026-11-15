"""Pure-Python analytical optics formulas and statistical comparison service.

Computes classical Fraunhofer/Fresnel reference metrics, theoretical 1D
intensity profiles across all aperture geometries, and agreement statistics
against numerical wave propagation output without third-party math libraries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from src.config import ApertureType, SimulationConfig
from src.math_framework.special_functions import bessel_j1, sinc_normalized
from src.math_framework.statistics import max_abs_error, mse, pearson_correlation, rmse
from src.services.validation_service import ValidationError, validate_simulation_config


@dataclass(frozen=True)
class AnalyticalMetrics:
    """Analytical optical predictions and diffraction regime classification.

    Attributes:
        fringe_spacing_m: Young's fringe separation ``lambda * L / d`` in meters.
        envelope_width_m: Central single-slit envelope width ``2 * lambda * L / a`` in meters.
        fringe_visibility: Interferometric fringe contrast in ``[0.0, 1.0]``.
        fresnel_number: Dimensionless Fresnel number ``a^2 / (lambda * L)``.
        regime_label: Human-readable diffraction regime string.
    """

    fringe_spacing_m: float
    envelope_width_m: float
    fringe_visibility: float
    fresnel_number: float
    regime_label: str


def calculate_analytical_metrics(config: SimulationConfig) -> AnalyticalMetrics:
    """Calculate analytical fringe spacing, envelope width, and diffraction regime.

    Args:
        config: Validated ``SimulationConfig`` instance.

    Returns:
        Populated ``AnalyticalMetrics`` dataclass.

    Raises:
        ValidationError: If ``config`` fails domain validation.
    """
    cfg = validate_simulation_config(config)

    if cfg.aperture_type in (ApertureType.SINGLE_SLIT, ApertureType.CIRCULAR_PINHOLE):
        fringe_spacing = 0.0
    else:
        fringe_spacing = (
            (cfg.wavelength * cfg.distance_l) / cfg.slit_separation
            if cfg.slit_separation > 0.0
            else 0.0
        )

    envelope_width = 2.0 * (cfg.wavelength * cfg.distance_l) / cfg.slit_width
    if cfg.aperture_type == ApertureType.CIRCULAR_PINHOLE:
        envelope_width = 2.44 * (cfg.wavelength * cfg.distance_l) / cfg.slit_width

    fresnel_num = (cfg.slit_width * cfg.slit_width) / (cfg.wavelength * cfg.distance_l)
    if fresnel_num < 0.1:
        regime = "Fraunhofer (Far-Field)"
    elif fresnel_num < 1.0:
        regime = "Intermediate Fresnel"
    else:
        regime = "Fresnel (Near-Field)"

    if cfg.aperture_type in (ApertureType.DOUBLE_SLIT, ApertureType.MULTI_SLIT):
        visibility = 0.0 if cfg.which_way_detected else 1.0
    else:
        visibility = 0.0

    return AnalyticalMetrics(
        fringe_spacing_m=fringe_spacing,
        envelope_width_m=envelope_width,
        fringe_visibility=visibility,
        fresnel_number=fresnel_num,
        regime_label=regime,
    )


def compute_theoretical_1d_slice(
    config: SimulationConfig,
    x_coords: Sequence[float],
) -> List[float]:
    """Compute theoretical 1D peak-normalized Fraunhofer intensity along ``x_coords``.

    Args:
        config: Validated ``SimulationConfig`` instance.
        x_coords: Non-empty sequence of spatial x positions on the screen (meters).

    Returns:
        Peak-normalized list of intensity values in ``[0.0, 1.0]``.

    Raises:
        ValidationError: If ``config`` or ``x_coords`` is invalid or empty.
    """
    cfg = validate_simulation_config(config)
    if isinstance(x_coords, (str, bytes)) or not isinstance(x_coords, Sequence) or len(x_coords) == 0:
        raise ValidationError("x_coords must be a non-empty sequence of positions.")

    xs: List[float] = []
    for idx, val in enumerate(x_coords):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValidationError(f"x_coords[{idx}] must be a finite real number.")
        xs.append(float(val))

    denom_l = math.sqrt(cfg.distance_l * cfg.distance_l)
    lam = cfg.wavelength
    a = cfg.slit_width
    d = cfg.slit_separation

    raw_intensity: List[float] = []
    for x in xs:
        sin_theta = x / math.hypot(x, denom_l)
        if cfg.aperture_type == ApertureType.CIRCULAR_PINHOLE:
            arg = (math.pi * a * sin_theta) / lam
            if abs(arg) < 1e-7:
                intensity = 1.0
            else:
                factor = 2.0 * bessel_j1(arg) / arg
                intensity = factor * factor
            raw_intensity.append(intensity)
            continue

        beta_norm = (a * sin_theta) / lam
        envelope = sinc_normalized(beta_norm) ** 2

        if cfg.aperture_type == ApertureType.SINGLE_SLIT or cfg.which_way_detected or cfg.num_slits <= 1:
            raw_intensity.append(envelope)
        elif cfg.aperture_type == ApertureType.DOUBLE_SLIT:
            phi = (math.pi * d * sin_theta) / lam
            interference = math.cos(phi) ** 2
            raw_intensity.append(envelope * interference)
        else:
            # N-slit grating interference term: (sin(N*phi) / (N*sin(phi)))^2
            n_slits = cfg.num_slits
            phi = (math.pi * d * sin_theta) / lam
            sin_phi = math.sin(phi)
            if abs(sin_phi) < 1e-8:
                grating_term = 1.0
            else:
                ratio = math.sin(n_slits * phi) / (float(n_slits) * sin_phi)
                grating_term = ratio * ratio
            raw_intensity.append(envelope * grating_term)

    peak = max(raw_intensity)
    if peak <= 0.0:
        return [0.0] * len(raw_intensity)
    return [val / peak for val in raw_intensity]


def compare_simulation_to_theory(
    simulated_1d: Sequence[float],
    theoretical_1d: Sequence[float],
) -> Dict[str, float]:
    """Compare simulated and theoretical 1D normalized intensity distributions.

    Args:
        simulated_1d: Simulated 1D intensity values.
        theoretical_1d: Theoretical 1D intensity values of matching length.

    Returns:
        Dictionary containing ``mse``, ``rmse``, ``max_error``, and ``correlation``.

    Raises:
        ValidationError: If sequences are empty, mismatched, or contain bad values.
    """
    try:
        err_mse = mse(simulated_1d, theoretical_1d)
        err_rmse = rmse(simulated_1d, theoretical_1d)
        err_max = max_abs_error(simulated_1d, theoretical_1d)
        corr = pearson_correlation(simulated_1d, theoretical_1d)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Failed to compare intensity arrays: {exc}") from exc

    return {
        "mse": err_mse,
        "rmse": err_rmse,
        "max_error": err_max,
        "correlation": corr,
    }
