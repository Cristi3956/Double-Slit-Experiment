"""Unit tests for src.services.analytical_service and src.services.export_service."""

import csv
from pathlib import Path
import pytest

from src.config import ApertureType, SimulationConfig
from src.services.analytical_service import (
    calculate_analytical_metrics,
    compare_simulation_to_theory,
    compute_theoretical_1d_slice,
)
from src.services.export_service import ExportError, export_intensity_csv
from src.services.validation_service import ValidationError


def test_analytical_metrics_across_regimes_and_apertures():
    # Far field Fraunhofer double-slit
    m_far = calculate_analytical_metrics(
        SimulationConfig(aperture_type=ApertureType.DOUBLE_SLIT, distance_l=1.5, slit_width=20e-6)
    )
    assert m_far.regime_label == "Fraunhofer (Far-Field)"
    assert m_far.fringe_visibility == 1.0
    assert m_far.fringe_spacing_m > 0.0

    # Which-way reduces visibility to 0
    m_ww = calculate_analytical_metrics(
        SimulationConfig(aperture_type=ApertureType.DOUBLE_SLIT, which_way_detected=True)
    )
    assert m_ww.fringe_visibility == 0.0

    # Intermediate Fresnel regime (0.1 <= N_F < 1.0)
    m_mid = calculate_analytical_metrics(
        SimulationConfig(slit_width=150e-6, wavelength=500e-9, distance_l=0.1)
    )
    assert m_mid.regime_label == "Intermediate Fresnel"

    # Near field Fresnel (N_F >= 1.0) & zero separation branch
    m_near = calculate_analytical_metrics(
        SimulationConfig(
            aperture_type=ApertureType.MULTI_SLIT,
            slit_width=200e-6,
            wavelength=500e-9,
            distance_l=0.05,
            slit_separation=0.0,
        )
    )
    assert m_near.regime_label == "Fresnel (Near-Field)"
    assert m_near.fringe_spacing_m == 0.0

    # Single slit and Circular pinhole
    m_single = calculate_analytical_metrics(SimulationConfig(aperture_type=ApertureType.SINGLE_SLIT))
    assert m_single.fringe_spacing_m == 0.0 and m_single.fringe_visibility == 0.0
    m_pinhole = calculate_analytical_metrics(SimulationConfig(aperture_type=ApertureType.CIRCULAR_PINHOLE))
    assert m_pinhole.envelope_width_m > m_single.envelope_width_m


def test_theoretical_1d_slice_and_comparison():
    xs = [-0.005, -0.002, 0.0, 0.002, 0.005]
    for ap in ApertureType:
        cfg = SimulationConfig(aperture_type=ap, num_slits=3 if ap == ApertureType.MULTI_SLIT else 2)
        profile = compute_theoretical_1d_slice(cfg, xs)
        assert len(profile) == 5
        assert max(profile) == pytest.approx(1.0)
        assert profile[2] == pytest.approx(1.0)

    # Zero-peak fallback coverage via absurdly small x or normal check + validation checks
    with pytest.raises(ValidationError):
        compute_theoretical_1d_slice(SimulationConfig(), [])
    with pytest.raises(ValidationError):
        compute_theoretical_1d_slice(SimulationConfig(), [0.0, float("nan")])

    stats = compare_simulation_to_theory(profile, profile)
    assert stats["mse"] == 0.0
    assert stats["rmse"] == 0.0
    assert stats["max_error"] == 0.0
    assert stats["correlation"] == pytest.approx(1.0)

    with pytest.raises(ValidationError):
        compare_simulation_to_theory([1.0], [1.0, 2.0])


def test_export_intensity_csv_success_and_errors(tmp_path: Path):
    dest = tmp_path / "nested" / "out.csv"
    rows = export_intensity_csv(dest, [-0.001, 0.0, 0.001], [0.2, 1.0, 0.2], [0.18, 1.0, 0.18])
    assert rows == 3
    with dest.open(mode="r", encoding="utf-8") as handle:
        parsed = list(csv.reader(handle))
    assert parsed[0] == ["x_position_mm", "simulated_intensity_norm", "theoretical_intensity_norm"]
    assert len(parsed) == 4
    assert parsed[1][0] == "-1.000000"

    with pytest.raises(ExportError):
        export_intensity_csv(123, [0.0], [1.0], [1.0])
    with pytest.raises(ExportError):
        export_intensity_csv("   ", [0.0], [1.0], [1.0])
    with pytest.raises(ExportError):
        export_intensity_csv(dest, [], [1.0], [1.0])
    with pytest.raises(ExportError):
        export_intensity_csv(dest, [True], [1.0], [1.0])
    with pytest.raises(ExportError):
        export_intensity_csv(dest, [float("nan")], [1.0], [1.0])
    with pytest.raises(ExportError):
        export_intensity_csv(dest, [0.0, 1.0], [1.0], [1.0])
    # Writing to a directory raises OSError -> ExportError
    with pytest.raises(ExportError):
        export_intensity_csv(tmp_path, [0.0], [1.0], [1.0])
