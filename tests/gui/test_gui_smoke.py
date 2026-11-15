"""Offscreen Qt smoke tests validating GUI integration with SimulationService."""

import os
import pytest

from src.config import ApertureType
from src.gui.theme import DarkPalette, LightPalette, get_palette, get_stylesheet


def test_theme_palette_and_stylesheet():
    assert get_palette("light") is LightPalette
    assert get_palette("dark") is DarkPalette
    qss_light = get_stylesheet("light")
    qss_dark = get_stylesheet("dark")
    assert LightPalette.bg_main in qss_light
    assert DarkPalette.bg_main in qss_dark


def test_main_window_offscreen_smoke(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from src.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()

    # Check Grid Resolution selector & aligned num_slits bounds
    assert window.control_panel.combo_grid_size.count() == 5
    assert window.control_panel.spin_num_slits.maximum() == 8

    # Exercise theme switching
    window._toggle_theme()
    assert window.current_theme == "light"
    window._toggle_theme()
    assert window.current_theme == "dark"

    # Exercise aperture change, grid resolution change, and quantum emission
    idx_multi = window.control_panel.combo_aperture.findData(ApertureType.MULTI_SLIT)
    window.control_panel.combo_aperture.setCurrentIndex(idx_multi)
    window.control_panel.combo_grid_size.setCurrentIndex(0)  # 64 x 64
    window.control_panel.radio_quantum.setChecked(True)
    window._on_quantum_timer_tick()
    assert window.simulation_service.quantum_accumulator.total_photons >= 1

    # Exercise laser off/on and reset
    window._toggle_laser_power(False)
    assert not window.laser_enabled
    window._toggle_laser_power(True)
    assert window.laser_enabled
    window._on_reset_photons()
    assert window.simulation_service.quantum_accumulator.total_photons == 0
    window.sim_timer.stop()
    window.close()
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
