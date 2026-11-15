"""Unified application service facade coordinating physics, quantum, and export workflows.

Acts as the single entry point for the GUI layer, separating Qt event handling from
physical wave propagation, analytical verification, quantum photon sampling, and CSV I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import SimulationConfig
from src.services.analytical_service import (
    AnalyticalMetrics,
    calculate_analytical_metrics,
    compare_simulation_to_theory,
    compute_theoretical_1d_slice,
)
from src.services.export_service import export_intensity_csv
from src.services.quantum_service import QuantumAccumulator, QuantumBatch, QuantumService
from src.services.validation_service import ValidationError, validate_simulation_config
from src.services.wave_service import WaveResult, WaveService


@dataclass(frozen=True)
class SimulationSnapshot:
    """Immutable simulation output bundle returned by ``SimulationService.run_wave_step``."""

    config: SimulationConfig
    wave_result: WaveResult
    metrics: AnalyticalMetrics
    theoretical_1d: List[float]
    error_stats: Dict[str, float]


@dataclass(frozen=True)
class QuantumTickResult:
    """Updated photon emission and rolling histogram state produced per tick."""

    batch: QuantumBatch
    active_x: List[float]
    active_y: List[float]
    active_tags: List[int]
    total_photons: int
    histogram_bins_m: List[float]
    histogram_values: List[float]


class SimulationService:
    """Orchestrates domain validation, wave propagation, quantum detection, and CSV export."""

    def __init__(
        self,
        wave_service: Optional[WaveService] = None,
        quantum_service: Optional[QuantumService] = None,
        quantum_accumulator: Optional[QuantumAccumulator] = None,
    ) -> None:
        """Initialize the simulation service with optional injected collaborators.

        Args:
            wave_service: Optical wave solver service instance.
            quantum_service: Stochastic photon sampler instance.
            quantum_accumulator: Photon buffer and 1D histogram accumulator.
        """
        self.wave_service: WaveService = wave_service or WaveService()
        self.quantum_service: QuantumService = quantum_service or QuantumService()
        self.quantum_accumulator: QuantumAccumulator = quantum_accumulator or QuantumAccumulator()

    @property
    def device_name(self) -> str:
        """Return backend compute identifier string for UI display."""
        return self.wave_service.device_name

    def run_wave_step(
        self,
        config: SimulationConfig,
        strict_ui_ranges: bool = False,
    ) -> SimulationSnapshot:
        """Validate ``config``, compute diffraction, and evaluate analytical metrics.

        Args:
            config: Active ``SimulationConfig`` selected by the user or preset.
            strict_ui_ranges: Whether to enforce GUI slider min/max bounds strictly.

        Returns:
            ``SimulationSnapshot`` containing wave fields, analytical curves, and stats.

        Raises:
            ValidationError: If configuration parameters fail domain validation.
        """
        cfg = validate_simulation_config(config, strict_ui_ranges=strict_ui_ranges)
        wave_result = self.wave_service.compute_propagation(cfg)
        metrics = calculate_analytical_metrics(cfg)
        theoretical_1d = compute_theoretical_1d_slice(cfg, wave_result.x_coordinates)
        error_stats = compare_simulation_to_theory(wave_result.intensity_1d, theoretical_1d)

        return SimulationSnapshot(
            config=cfg,
            wave_result=wave_result,
            metrics=metrics,
            theoretical_1d=theoretical_1d,
            error_stats=error_stats,
        )

    def emit_quantum_tick(
        self,
        snapshot: SimulationSnapshot,
        dt_seconds: float,
    ) -> QuantumTickResult:
        """Sample stochastic photons over time interval ``dt_seconds`` and update history.

        Args:
            snapshot: Most recent ``SimulationSnapshot`` providing the probability map.
            dt_seconds: Elapsed frame interval in seconds (clamped safely if positive).

        Returns:
            ``QuantumTickResult`` holding newly emitted hits and updated screen state.

        Raises:
            ValidationError: If ``snapshot`` or ``dt_seconds`` is invalid.
        """
        if not isinstance(snapshot, SimulationSnapshot):
            raise ValidationError("snapshot must be a SimulationSnapshot instance.")
        if isinstance(dt_seconds, bool) or not isinstance(dt_seconds, (int, float)):
            raise ValidationError("dt_seconds must be a real number.")
        dt = float(dt_seconds)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValidationError(f"dt_seconds must be finite and non-negative, got {dt}.")

        cfg = snapshot.config
        wave = snapshot.wave_result
        photons_to_emit = max(1, min(5000, int(round(cfg.photon_rate * dt))))

        batch = self.quantum_service.sample_batch(
            count=photons_to_emit,
            intensity_2d=wave.intensity_2d,
            x_coords=wave.x_coordinates,
            y_coords=wave.y_coordinates,
            which_way_active=cfg.which_way_detected,
        )
        self.quantum_accumulator.add_batch(batch, cfg.screen_span)
        active_x, active_y, active_tags = self.quantum_accumulator.get_active_hits()
        hist_bins, hist_vals = self.quantum_accumulator.get_normalized_1d_histogram()

        return QuantumTickResult(
            batch=batch,
            active_x=active_x,
            active_y=active_y,
            active_tags=active_tags,
            total_photons=self.quantum_accumulator.total_photons,
            histogram_bins_m=hist_bins,
            histogram_values=hist_vals,
        )

    def reset_quantum_state(self, screen_span: float) -> Tuple[List[float], List[float]]:
        """Clear accumulated quantum hits and return empty normalized histogram axes.

        Args:
            screen_span: Current detector observation span in meters.

        Returns:
            Tuple ``(histogram_bins_m, histogram_values)`` with all zero counts.
        """
        self.quantum_accumulator.reset(screen_span)
        return self.quantum_accumulator.get_normalized_1d_histogram()

    def get_quantum_histogram(self) -> Tuple[List[float], List[float]]:
        """Return current normalized 1D photon detection histogram."""
        return self.quantum_accumulator.get_normalized_1d_histogram()

    def export_snapshot_csv(
        self,
        file_path: str | Path,
        snapshot: SimulationSnapshot,
    ) -> int:
        """Persist 1D wave and theoretical intensity curves from ``snapshot`` to CSV.

        Args:
            file_path: Destination CSV path.
            snapshot: Simulation snapshot containing computed 1D profiles.

        Returns:
            Number of rows written.

        Raises:
            ValidationError: If ``snapshot`` is invalid.
            ExportError: If CSV validation or file writing fails.
        """
        if not isinstance(snapshot, SimulationSnapshot):
            raise ValidationError("snapshot must be a SimulationSnapshot instance.")
        return export_intensity_csv(
            file_path=file_path,
            x_coords_m=snapshot.wave_result.x_coordinates,
            simulated_1d=snapshot.wave_result.intensity_1d,
            theoretical_1d=snapshot.theoretical_1d,
        )
