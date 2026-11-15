"""Domain configuration module for the Double-Slit Experiment Simulation.

Defines fundamental physical constants, simulation enumerations, parameter
bounds, validated configuration dataclasses, and preset scenarios in pure
Python without any GUI or numerical third-party library dependencies.

All physical quantities stored in ``SimulationConfig`` adhere strictly to SI units:
    - Lengths, positions, wavelengths: meters (m)
    - Energies: Joules (J)
    - Times: seconds (s)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

# ==============================================================================
# 1. Fundamental Physical Constants (SI Units)
# ==============================================================================

SPEED_OF_LIGHT: float = 299_792_458.0
"""Speed of light in vacuum c, in meters per second (m/s)."""

PLANCK_CONSTANT: float = 6.626_070_15e-34
"""Planck's constant h, in Joule-seconds (J*s)."""

HBAR: float = PLANCK_CONSTANT / (2.0 * math.pi)
"""Reduced Planck's constant h-bar = h / (2*pi), in Joule-seconds (J*s)."""

GRID_SIZE_OPTIONS: Tuple[int, ...] = (64, 128, 256, 512, 1024)
"""Supported power-of-two simulation grid resolutions exposed in the GUI."""

MIN_NUM_SLITS: int = 2
"""Minimum number of slits supported for multi-slit grating mode."""

MAX_NUM_SLITS: int = 8
"""Maximum number of slits supported across wave, analytical, and 3D renderers."""


# ==============================================================================
# 2. Simulation Enumerations
# ==============================================================================


class SimulationMode(Enum):
    """Execution mode of the simulation pipeline."""

    CLASSICAL_WAVE = "Classical Wave (Angular Spectrum)"
    """Continuous wave optics using paraxial Fresnel / Helmholtz propagation."""

    QUANTUM_MONTE_CARLO = "Quantum Monte Carlo (Photons)"
    """Probabilistic single-particle hit buildup sampled from |psi(x, y)|^2."""


class ApertureType(Enum):
    """Geometric profile of the aperture plate."""

    DOUBLE_SLIT = "Double Slit"
    """Two identical rectangular slits separated by distance d."""

    SINGLE_SLIT = "Single Slit"
    """A single rectangular slit of width a."""

    MULTI_SLIT = "Diffraction Grating"
    """Array of N equally spaced slits."""

    CIRCULAR_PINHOLE = "Circular Pinhole"
    """Circular opening of diameter a (Airy disk diffraction)."""


# ==============================================================================
# 3. Numeric Parameter Specification and Ranges
# ==============================================================================


@dataclass(frozen=True)
class ParameterRange:
    """Defines numeric boundaries, display scaling, and metadata for a parameter.

    Attributes:
        min_val: Minimum permitted value in display units.
        max_val: Maximum permitted value in display units.
        default_val: Default starting value in display units.
        step: Minimum increment step for UI sliders/spinboxes.
        decimals: Number of decimal places to display in the UI.
        display_unit: Text abbreviation of the unit (e.g. ``nm``, ``um``, ``mm``).
        to_si_scale: Multiplier converting display units to SI units.
        description: Human-readable explanation of the physical parameter.
    """

    min_val: float
    max_val: float
    default_val: float
    step: float
    decimals: int
    display_unit: str
    to_si_scale: float
    description: str

    def __post_init__(self) -> None:
        """Validate range metadata invariants on construction."""
        if not (math.isfinite(self.min_val) and math.isfinite(self.max_val)):
            raise ValueError("ParameterRange bounds must be finite.")
        if self.min_val >= self.max_val:
            raise ValueError(
                f"ParameterRange min_val ({self.min_val}) must be < max_val ({self.max_val})."
            )
        if not (self.min_val <= self.default_val <= self.max_val):
            raise ValueError("ParameterRange default_val must lie within [min_val, max_val].")
        if self.to_si_scale <= 0.0 or not math.isfinite(self.to_si_scale):
            raise ValueError("ParameterRange to_si_scale must be finite and positive.")

    @property
    def min_si(self) -> float:
        """Minimum permitted value in SI units."""
        return self.to_si(self.min_val)

    @property
    def max_si(self) -> float:
        """Maximum permitted value in SI units."""
        return self.to_si(self.max_val)

    def to_si(self, display_value: float) -> float:
        """Convert a value from GUI display units to SI meters.

        Args:
            display_value: Numeric value expressed in ``display_unit``.

        Returns:
            Scaled value in SI units.

        Raises:
            TypeError: If ``display_value`` is not a real scalar.
            ValueError: If ``display_value`` is NaN or infinite.
        """
        if isinstance(display_value, bool) or not isinstance(display_value, (int, float)):
            raise TypeError("display_value must be a real number.")
        val = float(display_value)
        if not math.isfinite(val):
            raise ValueError("display_value must be finite.")
        return val * self.to_si_scale

    def from_si(self, si_value: float) -> float:
        """Convert a value from SI meters to GUI display units.

        Args:
            si_value: Numeric value expressed in SI units.

        Returns:
            Scaled value in ``display_unit``.

        Raises:
            TypeError: If ``si_value`` is not a real scalar.
            ValueError: If ``si_value`` is NaN or infinite.
        """
        if isinstance(si_value, bool) or not isinstance(si_value, (int, float)):
            raise TypeError("si_value must be a real number.")
        val = float(si_value)
        if not math.isfinite(val):
            raise ValueError("si_value must be finite.")
        return val / self.to_si_scale


PARAMETER_RANGES: Dict[str, ParameterRange] = {
    "wavelength": ParameterRange(
        min_val=380.0,
        max_val=750.0,
        default_val=532.0,
        step=1.0,
        decimals=0,
        display_unit="nm",
        to_si_scale=1e-9,
        description="Wavelength of coherent illumination (visible spectrum: 380-750 nm)",
    ),
    "slit_width": ParameterRange(
        min_val=2.0,
        max_val=200.0,
        default_val=20.0,
        step=1.0,
        decimals=1,
        display_unit="µm",
        to_si_scale=1e-6,
        description="Width of each individual slit aperture along x-axis",
    ),
    "slit_separation": ParameterRange(
        min_val=10.0,
        max_val=1000.0,
        default_val=100.0,
        step=5.0,
        decimals=1,
        display_unit="µm",
        to_si_scale=1e-6,
        description="Center-to-center distance between adjacent slits",
    ),
    "slit_height": ParameterRange(
        min_val=0.1,
        max_val=10.0,
        default_val=2.0,
        step=0.1,
        decimals=2,
        display_unit="mm",
        to_si_scale=1e-3,
        description="Vertical height of the rectangular slits along y-axis",
    ),
    "distance_l": ParameterRange(
        min_val=0.05,
        max_val=2.5,
        default_val=0.5,
        step=0.01,
        decimals=3,
        display_unit="m",
        to_si_scale=1.0,
        description="Optical propagation distance from slit plate to detector screen",
    ),
    "beam_radius": ParameterRange(
        min_val=0.2,
        max_val=5.0,
        default_val=1.2,
        step=0.1,
        decimals=2,
        display_unit="mm",
        to_si_scale=1e-3,
        description="Waist radius (w0) of the incident Gaussian laser beam",
    ),
    "screen_span": ParameterRange(
        min_val=5.0,
        max_val=60.0,
        default_val=25.0,
        step=1.0,
        decimals=1,
        display_unit="mm",
        to_si_scale=1e-3,
        description="Physical width and height of the square observation window",
    ),
    "photon_rate": ParameterRange(
        min_val=10.0,
        max_val=10000.0,
        default_val=500.0,
        step=50.0,
        decimals=0,
        display_unit="ph/s",
        to_si_scale=1.0,
        description="Emission rate of individual photons in Monte Carlo quantum mode",
    ),
}


# ==============================================================================
# 4. Simulation State & Parameter Container
# ==============================================================================


def _require_positive_float(value: object, name: str) -> float:
    """Validate a strictly positive finite float domain field."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {num}.")
    return num


def _require_non_negative_float(value: object, name: str) -> float:
    """Validate a non-negative finite float domain field."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {num}.")
    return num


@dataclass
class SimulationConfig:
    """Complete parameter bundle required to compute the physical diffraction field.

    All stored attributes are maintained in SI standard units (meters, seconds)
    and validated on initialization to prevent invalid geometry or states.
    """

    wavelength: float = 532e-9
    beam_radius: float = 1.2e-3
    aperture_type: ApertureType = ApertureType.DOUBLE_SLIT
    slit_width: float = 20e-6
    slit_separation: float = 100e-6
    slit_height: float = 2.0e-3
    num_slits: int = 2
    distance_l: float = 0.5
    screen_span: float = 25e-3
    grid_size: int = 256
    mode: SimulationMode = SimulationMode.CLASSICAL_WAVE
    which_way_detected: bool = False
    photon_rate: int = 500

    def __post_init__(self) -> None:
        """Validate physical types, finiteness, and domain invariants."""
        self.wavelength = _require_positive_float(self.wavelength, "wavelength")
        self.beam_radius = _require_positive_float(self.beam_radius, "beam_radius")
        self.slit_width = _require_positive_float(self.slit_width, "slit_width")
        self.slit_separation = _require_non_negative_float(self.slit_separation, "slit_separation")
        self.slit_height = _require_positive_float(self.slit_height, "slit_height")
        self.distance_l = _require_positive_float(self.distance_l, "distance_l")
        self.screen_span = _require_positive_float(self.screen_span, "screen_span")

        if not isinstance(self.aperture_type, ApertureType):
            raise TypeError("aperture_type must be an ApertureType enum member.")
        if not isinstance(self.mode, SimulationMode):
            raise TypeError("mode must be a SimulationMode enum member.")
        if not isinstance(self.which_way_detected, bool):
            raise TypeError("which_way_detected must be a bool.")

        if isinstance(self.grid_size, bool) or not isinstance(self.grid_size, int):
            raise TypeError("grid_size must be an integer.")
        if self.grid_size < 16 or (self.grid_size & (self.grid_size - 1)) != 0 or self.grid_size > 2048:
            raise ValueError(
                f"grid_size must be a power of two in [16, 2048], got {self.grid_size}."
            )

        if isinstance(self.num_slits, bool) or not isinstance(self.num_slits, int):
            raise TypeError("num_slits must be an integer.")
        if self.aperture_type == ApertureType.MULTI_SLIT:
            if not (MIN_NUM_SLITS <= self.num_slits <= MAX_NUM_SLITS):
                raise ValueError(
                    f"num_slits for multi-slit mode must be in [{MIN_NUM_SLITS}, {MAX_NUM_SLITS}], "
                    f"got {self.num_slits}."
                )
        elif self.num_slits < 1 or self.num_slits > MAX_NUM_SLITS:
            raise ValueError(
                f"num_slits must be in [1, {MAX_NUM_SLITS}], got {self.num_slits}."
            )

        if isinstance(self.photon_rate, bool) or not isinstance(self.photon_rate, int):
            raise TypeError("photon_rate must be an integer.")
        if self.photon_rate < 1 or self.photon_rate > 1_000_000:
            raise ValueError(f"photon_rate must be in [1, 1000000], got {self.photon_rate}.")

    def get_wavenumber(self) -> float:
        """Calculate the optical angular wavenumber ``k = 2 * pi / wavelength``.

        Returns:
            Angular wavenumber in radians per meter.
        """
        return (2.0 * math.pi) / self.wavelength

    def get_fringe_spacing(self) -> float:
        """Calculate theoretical Young's fringe spacing ``Delta_x = lambda * L / d``.

        Returns:
            Fringe spacing in meters, or ``0.0`` if ``slit_separation <= 0``.
        """
        if self.slit_separation <= 0.0:
            return 0.0
        return (self.wavelength * self.distance_l) / self.slit_separation

    def get_central_envelope_width(self) -> float:
        """Calculate the full width between first diffraction minima ``2 * lambda * L / a``.

        Returns:
            Central diffraction envelope width in meters.
        """
        return 2.0 * (self.wavelength * self.distance_l) / self.slit_width


# ==============================================================================
# 5. Experimental Demonstration Presets
# ==============================================================================


@dataclass(frozen=True)
class ExperimentPreset:
    """Pre-configured experimental scenario for quick classroom demonstration."""

    name: str
    description: str
    wavelength_nm: float
    slit_width_um: float
    slit_separation_um: float
    slit_height_mm: float
    distance_l_m: float
    aperture_type: ApertureType
    num_slits: int = 2
    which_way_detected: bool = False


PRESETS: Dict[str, ExperimentPreset] = {
    "green_laser_standard": ExperimentPreset(
        name="Standard Green Laser (532 nm)",
        description="Standard textbook double-slit interference with crisp visible fringes.",
        wavelength_nm=532.0,
        slit_width_um=25.0,
        slit_separation_um=120.0,
        slit_height_mm=2.5,
        distance_l_m=0.8,
        aperture_type=ApertureType.DOUBLE_SLIT,
    ),
    "red_hene_laser": ExperimentPreset(
        name="He-Ne Red Laser (632.8 nm)",
        description="Classic helium-neon gas laser demonstration with wider fringe separation.",
        wavelength_nm=632.8,
        slit_width_um=30.0,
        slit_separation_um=150.0,
        slit_height_mm=3.0,
        distance_l_m=1.0,
        aperture_type=ApertureType.DOUBLE_SLIT,
    ),
    "single_slit_diffraction": ExperimentPreset(
        name="Single Slit Diffraction",
        description="Pure Fraunhofer single-slit envelope illustrating central and secondary maxima.",
        wavelength_nm=532.0,
        slit_width_um=40.0,
        slit_separation_um=0.0,
        slit_height_mm=3.0,
        distance_l_m=0.6,
        aperture_type=ApertureType.SINGLE_SLIT,
        num_slits=1,
    ),
    "diffraction_grating": ExperimentPreset(
        name="Diffraction Grating (N = 5)",
        description="Multi-slit grating showing ultra-sharp principal interference peaks.",
        wavelength_nm=450.0,
        slit_width_um=15.0,
        slit_separation_um=80.0,
        slit_height_mm=2.0,
        distance_l_m=0.7,
        aperture_type=ApertureType.MULTI_SLIT,
        num_slits=5,
    ),
    "fresnel_near_field": ExperimentPreset(
        name="Fresnel Near-Field Regime",
        description="Near-field diffraction showing geometric shadow and Fresnel fringe ripples.",
        wavelength_nm=532.0,
        slit_width_um=80.0,
        slit_separation_um=300.0,
        slit_height_mm=4.0,
        distance_l_m=0.08,
        aperture_type=ApertureType.DOUBLE_SLIT,
    ),
    "quantum_decoherence": ExperimentPreset(
        name="Quantum Decoherence (Which-Way Active)",
        description="Path detector active: wavefunction collapse destroys the interference fringes.",
        wavelength_nm=532.0,
        slit_width_um=25.0,
        slit_separation_um=120.0,
        slit_height_mm=2.5,
        distance_l_m=0.8,
        aperture_type=ApertureType.DOUBLE_SLIT,
        which_way_detected=True,
    ),
}
