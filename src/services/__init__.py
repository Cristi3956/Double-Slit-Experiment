"""Business logic service layer for the Double-Slit Experiment simulation.

Exposes validation, wave propagation, analytical verification, quantum Monte
Carlo sampling, CSV export, and orchestration services built purely on top of
``src.math_framework`` and ``src.config``.
"""

from .analytical_service import (
    AnalyticalMetrics,
    calculate_analytical_metrics,
    compare_simulation_to_theory,
    compute_theoretical_1d_slice,
)
from .export_service import ExportError, export_intensity_csv
from .quantum_service import QuantumAccumulator, QuantumBatch, QuantumService
from .simulation_service import QuantumTickResult, SimulationService, SimulationSnapshot
from .validation_service import (
    ValidationError,
    clamp_to_parameter_range,
    parse_bounded_float,
    parse_bounded_int,
    validate_grid_size,
    validate_simulation_config,
)
from .wave_service import WaveResult, WaveService

__all__ = [
    "AnalyticalMetrics",
    "ExportError",
    "QuantumAccumulator",
    "QuantumBatch",
    "QuantumService",
    "QuantumTickResult",
    "SimulationService",
    "SimulationSnapshot",
    "ValidationError",
    "WaveResult",
    "WaveService",
    "calculate_analytical_metrics",
    "clamp_to_parameter_range",
    "compare_simulation_to_theory",
    "compute_theoretical_1d_slice",
    "export_intensity_csv",
    "parse_bounded_float",
    "parse_bounded_int",
    "validate_grid_size",
    "validate_simulation_config",
]
