"""Unit tests for src.services.wave_service."""

import pytest

from src.config import ApertureType, SimulationConfig
from src.services.validation_service import ValidationError
from src.services.wave_service import (
    WaveService,
    _linspace_floats,
    _normalize_peak_1d,
    _normalize_peak_2d,
    _resample_1d_onto_span,
)


def test_wave_service_helper_edge_cases():
    assert _linspace_floats(-1.0, 1.0, 1) == [-1.0]
    coords_single, vals_single = _resample_1d_onto_span([3.0], [0.0], 0.01, 4)
    assert len(coords_single) == 4 and vals_single == [3.0, 3.0, 3.0, 3.0]
    _, vals_zero_dx = _resample_1d_onto_span([1.0, 2.0], [0.0, 0.0], 0.01, 3)
    assert vals_zero_dx == [0.0, 0.0, 0.0]

    # Exact outer boundary hit and zero-padding outside solved window
    t_coords, t_vals = _resample_1d_onto_span([0.0, 1.0], [-0.5, 0.5], 2.0, 5)
    assert t_coords == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert t_vals == [0.0, 0.0, 0.5, 1.0, 0.0]

    assert _normalize_peak_1d([0.0, 0.0]) == [0.0, 0.0]
    assert _normalize_peak_2d([[0.0, 0.0], [0.0, 0.0]]) == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize(
    "aperture,which_way,grid_size,num_slits",
    [
        (ApertureType.DOUBLE_SLIT, False, 128, 2),
        (ApertureType.DOUBLE_SLIT, True, 128, 2),
        (ApertureType.SINGLE_SLIT, False, 128, 1),
        (ApertureType.MULTI_SLIT, False, 128, 5),
        (ApertureType.MULTI_SLIT, True, 128, 4),
        (ApertureType.CIRCULAR_PINHOLE, False, 64, 1),
    ],
)
def test_wave_service_all_apertures_and_coherence(aperture, which_way, grid_size, num_slits):
    service = WaveService(preview_2d_limit=64, pinhole_2d_limit=32)
    cfg = SimulationConfig(
        aperture_type=aperture,
        which_way_detected=which_way,
        grid_size=grid_size,
        num_slits=num_slits,
    )
    res = service.compute_propagation(cfg)

    assert len(res.intensity_1d) == grid_size
    assert len(res.x_coordinates) == grid_size
    assert len(res.intensity_2d) == min(grid_size, 64)
    assert len(res.intensity_2d[0]) == min(grid_size, 64)
    assert max(res.intensity_1d) == pytest.approx(1.0)
    assert res.execution_time_ms >= 0.0
    assert res.dx_screen > 0.0


def test_wave_service_preview_downsampling_and_pinhole_min_grid():
    service = WaveService(preview_2d_limit=64, pinhole_2d_limit=64)
    cfg_large = SimulationConfig(aperture_type=ApertureType.DOUBLE_SLIT, grid_size=256)
    res_large = service.compute_propagation(cfg_large)
    assert len(res_large.intensity_1d) == 256
    assert len(res_large.intensity_2d) == 64

    cfg_pinhole_small = SimulationConfig(aperture_type=ApertureType.CIRCULAR_PINHOLE, grid_size=32)
    res_pin = service.compute_propagation(cfg_pinhole_small)
    assert len(res_pin.intensity_1d) == 32
    assert len(res_pin.intensity_2d) == 32

    with pytest.raises(ValidationError):
        service.compute_propagation("invalid")
