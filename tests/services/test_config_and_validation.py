"""Unit tests for domain configuration and validation services."""

import ast
from pathlib import Path
import pytest

from src.config import (
    GRID_SIZE_OPTIONS,
    MAX_NUM_SLITS,
    MIN_NUM_SLITS,
    PARAMETER_RANGES,
    PRESETS,
    ApertureType,
    ParameterRange,
    SimulationConfig,
    SimulationMode,
)
from src.services.validation_service import (
    ValidationError,
    clamp_to_parameter_range,
    parse_bounded_float,
    parse_bounded_int,
    validate_grid_size,
    validate_simulation_config,
)


def test_pure_python_layers_have_no_banned_dependencies():
    banned = {"numpy", "scipy", "cupy", "PyQt6", "OpenGL", "pyqtgraph", "torch"}
    root = Path(__file__).resolve().parents[2] / "src"
    target_files = [root / "config.py"] + list((root / "math_framework").rglob("*.py")) + list((root / "services").rglob("*.py"))
    for file_path in target_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned, f"Banned import {alias.name} in {file_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned, f"Banned import {node.module} in {file_path}"


def test_parameter_range_and_config_helpers():
    pr = PARAMETER_RANGES["wavelength"]
    assert pr.min_si == pytest.approx(380e-9)
    assert pr.max_si == pytest.approx(750e-9)
    assert pr.to_si(500) == pytest.approx(500e-9)
    assert pr.from_si(500e-9) == pytest.approx(500.0)

    with pytest.raises(ValueError):
        ParameterRange(float("nan"), 10.0, 5.0, 1.0, 0, "u", 1.0, "bad")
    with pytest.raises(ValueError):
        ParameterRange(10.0, 5.0, 5.0, 1.0, 0, "u", 1.0, "bad")
    with pytest.raises(ValueError):
        ParameterRange(1.0, 10.0, 20.0, 1.0, 0, "u", 1.0, "bad")
    with pytest.raises(ValueError):
        ParameterRange(1.0, 10.0, 5.0, 1.0, 0, "u", 0.0, "bad")
    with pytest.raises(TypeError):
        pr.to_si(True)
    with pytest.raises(ValueError):
        pr.to_si(float("inf"))
    with pytest.raises(TypeError):
        pr.from_si("1")
    with pytest.raises(ValueError):
        pr.from_si(float("nan"))

    cfg = SimulationConfig()
    assert cfg.get_wavenumber() > 0.0
    assert cfg.get_fringe_spacing() == pytest.approx((532e-9 * 0.5) / 100e-6)
    assert cfg.get_central_envelope_width() == pytest.approx(2.0 * (532e-9 * 0.5) / 20e-6)
    cfg_zero_sep = SimulationConfig(aperture_type=ApertureType.SINGLE_SLIT, slit_separation=0.0)
    assert cfg_zero_sep.get_fringe_spacing() == 0.0
    assert len(PRESETS) >= 5


def test_simulation_config_invariants():
    with pytest.raises(TypeError):
        SimulationConfig(wavelength="532e-9")
    with pytest.raises(ValueError):
        SimulationConfig(wavelength=-1.0)
    with pytest.raises(TypeError):
        SimulationConfig(slit_separation=True)
    with pytest.raises(ValueError):
        SimulationConfig(slit_separation=-1.0)
    with pytest.raises(TypeError):
        SimulationConfig(aperture_type="double")
    with pytest.raises(TypeError):
        SimulationConfig(mode="wave")
    with pytest.raises(TypeError):
        SimulationConfig(which_way_detected="yes")
    with pytest.raises(TypeError):
        SimulationConfig(grid_size=True)
    with pytest.raises(ValueError):
        SimulationConfig(grid_size=300)
    with pytest.raises(TypeError):
        SimulationConfig(num_slits=True)
    with pytest.raises(ValueError):
        SimulationConfig(aperture_type=ApertureType.MULTI_SLIT, num_slits=1)
    with pytest.raises(ValueError):
        SimulationConfig(aperture_type=ApertureType.DOUBLE_SLIT, num_slits=MAX_NUM_SLITS + 1)
    with pytest.raises(TypeError):
        SimulationConfig(photon_rate=True)
    with pytest.raises(ValueError):
        SimulationConfig(photon_rate=0)


def test_validation_service_parsers_and_config_rules():
    assert parse_bounded_float(" 12.5 ", "x", 0.0, 20.0) == 12.5
    assert parse_bounded_float(5, "x", 0.0, 20.0) == 5.0
    assert parse_bounded_int(" 16 ", "n", 1, 32) == 16
    assert validate_grid_size(256) == 256
    assert validate_grid_size("128") == 128

    for bad in [True, "", "abc", [1.0], float("nan"), 100.0, -5.0]:
        with pytest.raises(ValidationError):
            parse_bounded_float(bad, "x", 0.0, 20.0)

    for bad_int in [False, "", "xyz", 3.5, 0, 999]:
        with pytest.raises(ValidationError):
            parse_bounded_int(bad_int, "n", 1, 100)

    with pytest.raises(ValidationError):
        validate_grid_size(100)

    cfg = SimulationConfig()
    assert validate_simulation_config(cfg, strict_ui_ranges=True) is cfg

    with pytest.raises(ValidationError):
        validate_simulation_config("not a config")

    out_of_range = SimulationConfig(wavelength=100e-9)
    with pytest.raises(ValidationError):
        validate_simulation_config(out_of_range, strict_ui_ranges=True)

    cfg_mutated = SimulationConfig()
    cfg_mutated.aperture_type = ApertureType.MULTI_SLIT
    cfg_mutated.num_slits = MIN_NUM_SLITS - 1
    with pytest.raises(ValidationError):
        validate_simulation_config(cfg_mutated)

    assert clamp_to_parameter_range("wavelength", 900.0) == 750.0
    assert clamp_to_parameter_range("unknown", 10.0) is None
    assert clamp_to_parameter_range("wavelength", True) is None
    assert clamp_to_parameter_range("wavelength", float("nan")) is None
    assert all(size in GRID_SIZE_OPTIONS for size in (64, 128, 256, 512, 1024))
