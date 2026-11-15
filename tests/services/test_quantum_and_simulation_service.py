"""Unit tests for QuantumService, QuantumAccumulator, SimulationService, and color_utils."""

from pathlib import Path
import pytest

from src.config import SimulationConfig, SimulationMode
from src.rendering.color_utils import wavelength_to_hex, wavelength_to_rgb
from src.services.quantum_service import QuantumAccumulator, QuantumBatch, QuantumService
from src.services.simulation_service import SimulationService
from src.services.validation_service import ValidationError


def test_color_utils_all_spectrum_bands():
    wavelengths = [350.0, 400.0, 460.0, 500.0, 540.0, 610.0, 720.0, 800.0]
    for wl in wavelengths:
        r, g, b = wavelength_to_rgb(wl)
        assert 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0
        hx = wavelength_to_hex(wl)
        assert hx.startswith("#") and len(hx) == 7


def test_quantum_service_and_accumulator():
    qsvc = QuantumService(seed=7)
    intensity_2d = [[0.0, 1.0], [2.0, 1.0]]
    x_coords = [-0.01, 0.01]
    y_coords = [-0.01, 0.01]

    batch = qsvc.sample_batch(50, intensity_2d, x_coords, y_coords, which_way_active=True)
    assert len(batch.x_hits) == 50
    assert set(batch.slit_tags).issubset({1, 2})

    batch_coh = qsvc.sample_batch(20, intensity_2d, x_coords, y_coords, which_way_active=False)
    assert all(t == 0 for t in batch_coh.slit_tags)

    acc = QuantumAccumulator(max_retained_hits=40, histogram_bins=10, screen_span=0.02)
    assert acc.get_normalized_1d_histogram()[1] == [0.0] * 10

    acc.add_batch(batch, 0.02)
    assert acc.total_photons == 50
    hx, hy, tags = acc.get_active_hits()
    assert len(hx) == 40 and len(hy) == 40 and len(tags) == 40
    bins, hist = acc.get_normalized_1d_histogram()
    assert len(bins) == 10 and max(hist) == pytest.approx(1.0)

    # Empty batch does nothing; span change triggers automatic reset
    acc.add_batch(QuantumBatch([], [], []), 0.02)
    assert acc.total_photons == 50
    # Batch strictly outside central y-band triggers False branch of `if central_x`
    acc.add_batch(QuantumBatch([0.0], [0.019], [0]), 0.04)
    assert acc.total_photons == 1

    acc.reset(0.03)
    assert acc.total_photons == 0


def test_quantum_validation_errors():
    qsvc = QuantumService(seed=1)
    with pytest.raises(ValidationError):
        QuantumAccumulator(max_retained_hits=0)
    with pytest.raises(ValidationError):
        QuantumAccumulator(histogram_bins=False)
    with pytest.raises(ValidationError):
        QuantumAccumulator(screen_span=-1.0)

    acc = QuantumAccumulator()
    with pytest.raises(ValidationError):
        acc.reset(-0.5)
    with pytest.raises(ValidationError):
        acc.add_batch("bad", 0.025)
    with pytest.raises(ValidationError):
        acc.add_batch(QuantumBatch([0.0], [0.0], [0]), 0.0)
    with pytest.raises(ValidationError):
        acc.add_batch(QuantumBatch([0.0, 0.1], [0.0], [0]), 0.025)

    with pytest.raises(ValidationError):
        qsvc.sample_batch(0, [[1.0, 1.0], [1.0, 1.0]], [-1, 1], [-1, 1])
    with pytest.raises(ValidationError):
        qsvc.sample_batch(5, [], [-1, 1], [-1, 1])
    with pytest.raises(ValidationError):
        qsvc.sample_batch(5, [[1.0]], [-1, 1], [-1, 1])
    with pytest.raises(ValidationError):
        qsvc.sample_batch(5, [[1.0, 1.0], [1.0, 1.0]], [-1], [-1, 1])
    with pytest.raises(ValidationError):
        qsvc.sample_batch(5, [[1.0, 1.0], [1.0]], [-1, 1], [-1, 1])
    with pytest.raises(ValidationError):
        qsvc.sample_batch(5, [[0.0, 0.0], [0.0, 0.0]], [-1, 1], [-1, 1])


def test_simulation_service_end_to_end(tmp_path: Path):
    svc = SimulationService()
    assert "Pure-Python" in svc.device_name

    cfg = SimulationConfig(mode=SimulationMode.QUANTUM_MONTE_CARLO, grid_size=64, photon_rate=1000)
    snap = svc.run_wave_step(cfg, strict_ui_ranges=True)
    assert snap.error_stats["correlation"] > 0.90

    tick = svc.emit_quantum_tick(snap, 0.05)
    assert tick.total_photons == 50
    assert len(tick.histogram_values) == 200

    out_csv = tmp_path / "sim.csv"
    assert svc.export_snapshot_csv(out_csv, snap) == 64

    bins, vals = svc.get_quantum_histogram()
    assert len(bins) == 200 and max(vals) <= 1.0
    _, reset_vals = svc.reset_quantum_state(cfg.screen_span)
    assert reset_vals == [0.0] * 200

    with pytest.raises(ValidationError):
        svc.emit_quantum_tick("bad", 0.1)
    with pytest.raises(ValidationError):
        svc.emit_quantum_tick(snap, True)
    with pytest.raises(ValidationError):
        svc.emit_quantum_tick(snap, -0.1)
    with pytest.raises(ValidationError):
        svc.export_snapshot_csv(out_csv, "bad")
