"""Input parsing and strict domain validation service.

Guards the application against out-of-range, non-finite, malformed, or
inconsistent configuration values before numerical computation or file export.
"""

from __future__ import annotations

import math
from typing import Optional

from src.config import (
    GRID_SIZE_OPTIONS,
    MAX_NUM_SLITS,
    MIN_NUM_SLITS,
    PARAMETER_RANGES,
    ApertureType,
    SimulationConfig,
)


class ValidationError(ValueError):
    """Raised when user or programmatic input violates domain constraints."""


def parse_bounded_float(
    raw_value: object,
    field_name: str,
    min_val: float,
    max_val: float,
) -> float:
    """Parse and validate a finite floating-point scalar within ``[min_val, max_val]``.

    Args:
        raw_value: Candidate numeric value or numeric string.
        field_name: Descriptive field name for clear error reporting.
        min_val: Inclusive lower bound.
        max_val: Inclusive upper bound.

    Returns:
        Validated Python float within the specified closed interval.

    Raises:
        ValidationError: If parsing fails, the value is boolean/NaN/Inf, or out of range.
    """
    if isinstance(raw_value, bool):
        raise ValidationError(f"{field_name} cannot be a boolean.")
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
    elif isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} must not be empty.")
        try:
            val = float(stripped)
        except ValueError as exc:
            raise ValidationError(f"{field_name} must be a valid number, got {raw_value!r}.") from exc
    else:
        raise ValidationError(
            f"{field_name} must be a number or numeric string, got {type(raw_value).__name__}."
        )

    if not math.isfinite(val):
        raise ValidationError(f"{field_name} must be finite, got {val}.")
    if val < min_val or val > max_val:
        raise ValidationError(
            f"{field_name} ({val:.6g}) must be within [{min_val:.6g}, {max_val:.6g}]."
        )
    return val


def parse_bounded_int(
    raw_value: object,
    field_name: str,
    min_val: int,
    max_val: int,
) -> int:
    """Parse and validate an integer scalar within ``[min_val, max_val]``.

    Args:
        raw_value: Candidate integer or base-10 integer string.
        field_name: Descriptive field name for error messages.
        min_val: Inclusive minimum integer.
        max_val: Inclusive maximum integer.

    Returns:
        Validated integer within ``[min_val, max_val]``.

    Raises:
        ValidationError: If input is non-integer, boolean, or out of bounds.
    """
    if isinstance(raw_value, bool):
        raise ValidationError(f"{field_name} cannot be a boolean.")
    if isinstance(raw_value, int):
        val = raw_value
    elif isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} must not be empty.")
        try:
            val = int(stripped, 10)
        except ValueError as exc:
            raise ValidationError(f"{field_name} must be an integer, got {raw_value!r}.") from exc
    else:
        raise ValidationError(
            f"{field_name} must be an integer, got {type(raw_value).__name__}."
        )

    if val < min_val or val > max_val:
        raise ValidationError(
            f"{field_name} ({val}) must be within [{min_val}, {max_val}]."
        )
    return val


def validate_grid_size(value: object) -> int:
    """Validate a grid resolution against supported power-of-two options.

    Args:
        value: Candidate grid resolution (integer or integer string).

    Returns:
        Validated grid size integer present in ``GRID_SIZE_OPTIONS``.

    Raises:
        ValidationError: If ``value`` is not one of ``GRID_SIZE_OPTIONS``.
    """
    n = parse_bounded_int(value, "grid_size", min(GRID_SIZE_OPTIONS), max(GRID_SIZE_OPTIONS))
    if n not in GRID_SIZE_OPTIONS:
        raise ValidationError(
            f"grid_size must be one of {GRID_SIZE_OPTIONS}, got {n}."
        )
    return n


def validate_simulation_config(
    config: object,
    strict_ui_ranges: bool = False,
) -> SimulationConfig:
    """Validate a ``SimulationConfig`` instance and optionally enforce UI slider ranges.

    Args:
        config: Candidate configuration object.
        strict_ui_ranges: When ``True``, verifies every SI field falls within its
            corresponding GUI ``PARAMETER_RANGES`` interval (with small tolerance).

    Returns:
        The validated ``SimulationConfig`` instance.

    Raises:
        ValidationError: If ``config`` has wrong type, invalid slit count, or out-of-range values.
    """
    if not isinstance(config, SimulationConfig):
        raise ValidationError(
            f"Expected SimulationConfig instance, got {type(config).__name__}."
        )

    if config.aperture_type == ApertureType.MULTI_SLIT and not (
        MIN_NUM_SLITS <= config.num_slits <= MAX_NUM_SLITS
    ):
        raise ValidationError(
            f"num_slits for MULTI_SLIT must be between {MIN_NUM_SLITS} and {MAX_NUM_SLITS}, "
            f"got {config.num_slits}."
        )

    if strict_ui_ranges:
        rel_eps = 1e-9
        si_fields = [
            ("wavelength", config.wavelength),
            ("slit_width", config.slit_width),
            ("slit_height", config.slit_height),
            ("distance_l", config.distance_l),
            ("beam_radius", config.beam_radius),
            ("screen_span", config.screen_span),
            ("photon_rate", float(config.photon_rate)),
        ]
        if config.aperture_type in (ApertureType.DOUBLE_SLIT, ApertureType.MULTI_SLIT):
            si_fields.append(("slit_separation", config.slit_separation))

        for key, value in si_fields:
            pr = PARAMETER_RANGES[key]
            lo = pr.min_si * (1.0 - rel_eps)
            hi = pr.max_si * (1.0 + rel_eps)
            if value < lo or value > hi:
                raise ValidationError(
                    f"{key} value {value:.6g} is outside allowed UI range "
                    f"[{pr.min_si:.6g}, {pr.max_si:.6g}]."
                )

        validate_grid_size(config.grid_size)

    return config


def clamp_to_parameter_range(key: str, display_value: float) -> Optional[float]:
    """Return ``display_value`` clamped to ``PARAMETER_RANGES[key]``, or ``None`` if unknown.

    Args:
        key: Parameter identifier in ``PARAMETER_RANGES``.
        display_value: Numeric value in GUI display units.

    Returns:
        Clamped display float, or ``None`` if ``key`` is unknown or value is non-finite.
    """
    if key not in PARAMETER_RANGES:
        return None
    if isinstance(display_value, bool) or not isinstance(display_value, (int, float)):
        return None
    val = float(display_value)
    if not math.isfinite(val):
        return None
    pr = PARAMETER_RANGES[key]
    return max(pr.min_val, min(pr.max_val, val))
