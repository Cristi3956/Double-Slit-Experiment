"""Main application window for the Double-Slit Experiment Simulation.

This module integrates all scientific components into a cohesive PyQt6 workstation:
1. Control Panel: Parameter sliders, presets, and mode toggles.
2. 3D Virtual Optical Bench: Hardware-accelerated OpenGL apparatus visualization.
3. 2D Detector Viewport: High-resolution irradiance texture and phosphor hits.
4. 1D Intensity Plot: Real-time curve comparison with Fraunhofer analytical theory.
5. Quantum Simulation Loop: 60 FPS timer driving stochastic photon generation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path when executed directly
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from src.config import SimulationConfig, SimulationMode
from src.gui.control_panel import ControlPanel
from src.gui.plot_widget import IntensityPlotWidget
from src.gui.theme import (
    DarkPalette,
    LightPalette,
    QT_STYLE_SHEET,
    UIColors,
    get_stylesheet,
)
from src.rendering.gl_apparatus import GLApparatusWidget
from src.rendering.gl_detector import GLDetectorWidget
from src.services import (
    ExportError,
    SimulationService,
    SimulationSnapshot,
    ValidationError,
)


class MainWindow(QMainWindow):
    """Main window hosting the complete double-slit simulation laboratory."""

    def __init__(self) -> None:
        """Initializes main window, UI layouts, physics engines, and simulation timers."""
        super().__init__()

        self.setWindowTitle("Double-Slit Experiment & Quantum Wave Optics Laboratory")
        self.resize(1480, 940)
        self.setMinimumSize(1100, 750)
        self.setStyleSheet(QT_STYLE_SHEET)

        # 1. Instantiate Business Simulation Service
        self.simulation_service = SimulationService()

        # Active Data Caches
        self.latest_config: SimulationConfig = SimulationConfig()
        self.latest_snapshot: Optional[SimulationSnapshot] = None
        self.laser_enabled: bool = True
        self.current_theme: str = "dark"

        # 2. Construct User Interface Hierarchy
        self._setup_ui()
        self._setup_menus_and_toolbars()
        self._setup_status_bar()

        # Apply initial theme & button state
        self.gl_apparatus.set_theme(self.current_theme)
        self.gl_detector.set_theme(self.current_theme)
        self.plot_widget.set_theme(self.current_theme)
        self._update_laser_button_style(self.laser_enabled)

        # 3. Quantum Simulation Timer (60 FPS)
        self.sim_timer = QTimer(self)
        self.sim_timer.setInterval(16)  # ~60 FPS
        self.sim_timer.timeout.connect(self._on_quantum_timer_tick)
        self.last_tick_time: float = time.perf_counter()

        # 4. Keyboard Shortcuts (F11 Fullscreen Toggle)
        self.shortcut_fullscreen = QShortcut(QKeySequence("F11"), self)
        self.shortcut_fullscreen.activated.connect(self._toggle_fullscreen)

        # 5. Initial Physics Propagation
        self._on_parameters_changed()

    def _toggle_fullscreen(self) -> None:
        """Toggles between fullscreen and maximized/normal display."""
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def showEvent(self, event) -> None:
        """Configures initial splitter proportions to match the user's preferred layout."""
        super().showEvent(event)
        if not hasattr(self, "_has_initialized_layout"):
            self._has_initialized_layout = True
            # Control panel fixed comfortable width ~330px
            self.main_h_splitter.setSizes([330, max(800, self.width() - 330)])
            # Vertical: 3D Optical Bench ~72% height, 1D graph ~28% height
            total_h = self.right_v_splitter.height()
            top_h = int(total_h * 0.72)
            bot_h = max(150, total_h - top_h)
            self.right_v_splitter.setSizes([top_h, bot_h])

    # ==========================================================================
    # UI Hierarchy Setup
    # ==========================================================================

    def _setup_ui(self) -> None:
        """Constructs layout splitters, dockable panels, and viewports."""
        central_container = QWidget(self)
        self.setCentralWidget(central_container)

        root_layout = QHBoxLayout(central_container)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # Main Horizontal Splitter: [Control Panel | Viewports & Graphs]
        self.main_h_splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Left Column: Parameter Control Panel
        self.control_panel = ControlPanel(self)
        self.control_panel.setMinimumWidth(320)
        self.control_panel.setMaximumWidth(460)
        self.control_panel.parameters_changed.connect(self._on_parameters_changed)
        self.control_panel.reset_photons_requested.connect(self._on_reset_photons)
        self.main_h_splitter.addWidget(self.control_panel)

        # Right Column: Vertical Splitter [Viewports | 1D Intensity Plot]
        self.right_v_splitter = QSplitter(Qt.Orientation.Vertical, self)

        # Upper Area: Tabbed Viewports (3D Apparatus Bench vs. 2D Screen Detector)
        self.viewport_tabs = QTabWidget(self)

        # Tab 1: 3D Interactive Laboratory Bench
        self.gl_apparatus = GLApparatusWidget(self)
        self.viewport_tabs.addTab(self.gl_apparatus, "3D Optical Bench")

        # Tab 2: 2D Screen Detector (Zoomable Irradiance & Phosphor Hits)
        self.gl_detector = GLDetectorWidget(self)
        self.viewport_tabs.addTab(self.gl_detector, "2D Detector Screen")

        self.right_v_splitter.addWidget(self.viewport_tabs)

        # Lower Area: 1D Intensity Cross-Section Plot (Compact, ~28% vertical share)
        self.plot_widget = IntensityPlotWidget(self)
        self.plot_widget.setMinimumHeight(150)
        self.right_v_splitter.addWidget(self.plot_widget)

        # Set vertical proportions: ~72% 3D Viewport, ~28% 1D Graph
        self.right_v_splitter.setStretchFactor(0, 5)
        self.right_v_splitter.setStretchFactor(1, 2)

        self.main_h_splitter.addWidget(self.right_v_splitter)
        self.main_h_splitter.setStretchFactor(0, 0)
        self.main_h_splitter.setStretchFactor(1, 1)

        root_layout.addWidget(self.main_h_splitter)

    # ==========================================================================
    # Menus, Actions, and Status Bar
    # ==========================================================================

    def _setup_menus_and_toolbars(self) -> None:
        """Sets up application menubar and quick action shortcuts."""
        menubar = self.menuBar()

        # File Menu
        menu_file = menubar.addMenu("&File")

        act_export_csv = QAction("Export 1D Intensity Data to CSV...", self)
        act_export_csv.setShortcut(QKeySequence("Ctrl+S"))
        act_export_csv.triggered.connect(self._export_csv)
        menu_file.addAction(act_export_csv)

        menu_file.addSeparator()

        act_exit = QAction("Exit", self)
        act_exit.setShortcut(QKeySequence("Ctrl+Q"))
        act_exit.triggered.connect(self.close)
        menu_file.addAction(act_exit)

        # View Menu
        menu_view = menubar.addMenu("&View")

        act_reset_3d = QAction("Reset 3D Camera Overview", self)
        act_reset_3d.setShortcut(QKeySequence("R"))
        act_reset_3d.triggered.connect(self.gl_apparatus.reset_camera)
        menu_view.addAction(act_reset_3d)

        act_reset_2d = QAction("Reset 2D Detector Zoom/Pan", self)
        act_reset_2d.triggered.connect(self.gl_detector.reset_view)
        menu_view.addAction(act_reset_2d)

        menu_view.addSeparator()

        act_toggle_beam = QAction("Toggle Volumetric Diffraction Beam", self)
        act_toggle_beam.setCheckable(True)
        act_toggle_beam.setChecked(True)
        act_toggle_beam.toggled.connect(self._toggle_beam_volume)
        menu_view.addAction(act_toggle_beam)

        # Help Menu
        menu_help = menubar.addMenu("&Help")
        act_about = QAction("About Double-Slit Laboratory...", self)
        act_about.triggered.connect(self._show_about_dialog)
        menu_help.addAction(act_about)

        # Top-Right Header Corner Controls: Laser Power + Dark/Light Theme
        corner_widget = QWidget(self)
        corner_layout = QHBoxLayout(corner_widget)
        corner_layout.setContentsMargins(0, 2, 10, 2)
        corner_layout.setSpacing(8)

        # 1. Laser Power Toggle Button
        self.btn_laser_power = QPushButton("Laser: ON", self)
        self.btn_laser_power.setCheckable(True)
        self.btn_laser_power.setChecked(True)
        self.btn_laser_power.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_laser_power.toggled.connect(self._toggle_laser_power)
        self._update_laser_button_style(True)
        corner_layout.addWidget(self.btn_laser_power)

        # 2. Dark / Light Mode Toggle Button
        self.btn_theme_toggle = QPushButton("Theme: Dark", self)
        self.btn_theme_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme_toggle.setStyleSheet("""
            QPushButton {
                font-weight: 600;
                padding: 4px 12px;
                border-radius: 5px;
            }
        """)
        self.btn_theme_toggle.clicked.connect(self._toggle_theme)
        corner_layout.addWidget(self.btn_theme_toggle)

        menubar.setCornerWidget(corner_widget, Qt.Corner.TopRightCorner)

    def _setup_status_bar(self) -> None:
        """Initializes status bar with device identifier and performance stats."""
        status = QStatusBar(self)
        self.setStatusBar(status)

        self.lbl_status_device = QLabel(f"Device: {self.simulation_service.device_name}", self)
        self.lbl_status_device.setStyleSheet(f"color: {DarkPalette.accent_cyan}; font-weight: 600; padding: 0 8px;")

        self.lbl_status_perf = QLabel("Solve: — ms | 60 FPS", self)
        self.lbl_status_perf.setStyleSheet(f"color: {DarkPalette.text_secondary}; padding: 0 8px;")

        status.addWidget(self.lbl_status_device)
        status.addWidget(self.lbl_status_perf)

    def _update_laser_button_style(self, is_on: bool) -> None:
        """Applies green active / red standby styling to laser power toggle button."""
        is_light = (self.current_theme == "light")
        if is_on:
            self.btn_laser_power.setText("Laser: ON")
            text_col = "#047857" if is_light else "#10b981"
            bg_col = "rgba(4, 120, 87, 0.15)" if is_light else "rgba(16, 185, 129, 0.22)"
            hover_bg = "rgba(4, 120, 87, 0.25)" if is_light else "rgba(16, 185, 129, 0.38)"
            self.btn_laser_power.setStyleSheet(f"""
                QPushButton {{
                    background-color: {bg_col};
                    border: 1px solid {text_col};
                    color: {text_col};
                    font-weight: 700;
                    padding: 4px 12px;
                    border-radius: 5px;
                }}
                QPushButton:hover {{
                    background-color: {hover_bg};
                }}
            """)
        else:
            self.btn_laser_power.setText("Laser: OFF")
            text_col = "#b91c1c" if is_light else "#ef4444"
            bg_col = "rgba(185, 28, 28, 0.15)" if is_light else "rgba(239, 68, 68, 0.22)"
            hover_bg = "rgba(185, 28, 28, 0.25)" if is_light else "rgba(239, 68, 68, 0.38)"
            self.btn_laser_power.setStyleSheet(f"""
                QPushButton {{
                    background-color: {bg_col};
                    border: 1px solid {text_col};
                    color: {text_col};
                    font-weight: 700;
                    padding: 4px 12px;
                    border-radius: 5px;
                }}
                QPushButton:hover {{
                    background-color: {hover_bg};
                }}
            """)

    def _toggle_laser_power(self, checked: bool) -> None:
        """Toggles optical laser power emission state with Star Wars animation."""
        self.laser_enabled = checked
        self._update_laser_button_style(checked)

        # Update 3D Apparatus and 2D Screen
        self.gl_apparatus.set_laser_enabled(checked)
        self.gl_detector.set_laser_enabled(checked)

        if checked:
            if getattr(self, "_dirty_while_off", False) or self.latest_snapshot is None:
                self._dirty_while_off = False
                self._on_parameters_changed()
            else:
                snap = self.latest_snapshot
                q_bins, q_hist = self.simulation_service.get_quantum_histogram()
                self.plot_widget.update_data(
                    x_coords_m=snap.wave_result.x_coordinates,
                    simulated_1d=snap.wave_result.intensity_1d,
                    theoretical_1d=snap.theoretical_1d,
                    metrics=snap.metrics,
                    error_stats=snap.error_stats,
                    mode=self.latest_config.mode,
                    quantum_bins_m=q_bins if self.latest_config.mode == SimulationMode.QUANTUM_MONTE_CARLO else None,
                    quantum_hist=q_hist if self.latest_config.mode == SimulationMode.QUANTUM_MONTE_CARLO else None,
                )
            self.lbl_status_perf.setText(f"Laser: ON | Emitting {self.latest_config.wavelength * 1e9:.0f} nm")
        else:
            if self.latest_snapshot is not None:
                snap = self.latest_snapshot
                zero_1d = [0.0] * len(snap.wave_result.intensity_1d)
                self.plot_widget.update_data(
                    x_coords_m=snap.wave_result.x_coordinates,
                    simulated_1d=zero_1d,
                    theoretical_1d=zero_1d,
                    metrics=snap.metrics,
                    error_stats={"correlation": 0.0, "rmse": 0.0, "mse": 0.0},
                    mode=self.latest_config.mode,
                )
            self.lbl_status_perf.setText("Laser: OFF | Zero Emission")

    def _toggle_theme(self) -> None:
        """Toggles between scientific dark mode and clean light mode."""
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self.btn_theme_toggle.setText(f"Theme: {self.current_theme.capitalize()}")

        # Update global stylesheet
        new_qss = get_stylesheet(self.current_theme)
        QApplication.instance().setStyleSheet(new_qss)
        self.setStyleSheet(new_qss)

        # Update plot widget and 3D / 2D viewports
        self.plot_widget.set_theme(self.current_theme)
        self.gl_apparatus.set_theme(self.current_theme)
        self.gl_detector.set_theme(self.current_theme)

        pal = LightPalette if self.current_theme == "light" else DarkPalette
        self.lbl_status_device.setStyleSheet(f"color: {pal.accent_cyan}; font-weight: 600; padding: 0 8px;")
        self.lbl_status_perf.setStyleSheet(f"color: {pal.text_secondary}; padding: 0 8px;")

        # Update theme button styling
        if self.current_theme == "light":
            self.btn_theme_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #edf3f8;
                    border: 1px solid #94a3b8;
                    color: #0f172a;
                    font-weight: 600;
                    padding: 4px 12px;
                    border-radius: 5px;
                }
                QPushButton:hover {
                    background-color: #dbe6f0;
                    border-color: #1d4ed8;
                }
            """)
        else:
            self.btn_theme_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #1a1f2b;
                    border: 1px solid #2e3748;
                    color: #f0f4f8;
                    font-weight: 600;
                    padding: 4px 12px;
                    border-radius: 5px;
                }
                QPushButton:hover {
                    background-color: #222938;
                    border-color: #4d7cfe;
                }
            """)

        # Refresh laser button styling
        self._update_laser_button_style(self.laser_enabled)

    # ==========================================================================
    # Core Simulation Pipeline & Event Handlers
    # ==========================================================================

    def _on_parameters_changed(self) -> None:
        """Delegates wave propagation and analytical evaluation to SimulationService."""
        try:
            config = self.control_panel.get_configuration()
        except (ValidationError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid Parameter", str(exc))
            return

        self.latest_config = config
        if not self.laser_enabled:
            self._dirty_while_off = True
            return

        try:
            snapshot = self.simulation_service.run_wave_step(config, strict_ui_ranges=True)
        except ValidationError as exc:
            QMessageBox.warning(self, "Simulation Validation Error", str(exc))
            return

        self.latest_snapshot = snapshot
        res = snapshot.wave_result

        # Refresh 3D Apparatus Viewport
        self.gl_apparatus.update_parameters(
            wavelength_nm=config.wavelength * 1e9,
            distance_l_m=config.distance_l,
            slit_width_m=config.slit_width,
            slit_separation_m=config.slit_separation,
            slit_height_m=config.slit_height,
            screen_span_m=config.screen_span,
            aperture_type=config.aperture_type,
            which_way_active=config.which_way_detected,
            mode=config.mode,
            num_slits=config.num_slits,
        )
        self.gl_apparatus.set_screen_texture(res.intensity_2d)

        # Refresh 2D Detector Viewport
        self.gl_detector.set_simulation_mode(config.mode)
        self.gl_detector.set_wave_field(
            intensity_2d=res.intensity_2d,
            wavelength_nm=config.wavelength * 1e9,
            physical_span_m=config.screen_span,
        )

        # Refresh 1D Plot Widget
        q_bins, q_hist = None, None
        if config.mode == SimulationMode.QUANTUM_MONTE_CARLO:
            q_bins, q_hist = self.simulation_service.get_quantum_histogram()

        self.plot_widget.update_data(
            x_coords_m=res.x_coordinates,
            simulated_1d=res.intensity_1d,
            theoretical_1d=snapshot.theoretical_1d,
            metrics=snapshot.metrics,
            error_stats=snapshot.error_stats,
            mode=config.mode,
            quantum_bins_m=q_bins,
            quantum_hist=q_hist,
        )

        # Update Status Bar Performance Readout
        active_fps = self.gl_apparatus.current_fps if self.viewport_tabs.currentIndex() == 0 else self.gl_detector.current_fps
        self.lbl_status_perf.setText(
            f"Solve Time: {res.execution_time_ms:.2f} ms ({res.propagation_method}) | FPS: {active_fps:.0f} | Grid: {config.grid_size}^2"
        )

        # Manage Quantum Simulation Timer
        if config.mode == SimulationMode.QUANTUM_MONTE_CARLO:
            if not self.sim_timer.isActive():
                self.last_tick_time = time.perf_counter()
                self.sim_timer.start()
        else:
            if self.sim_timer.isActive():
                self.sim_timer.stop()

    def _on_quantum_timer_tick(self) -> None:
        """Advances stochastic photon detections and refreshes visual viewports."""
        if not self.laser_enabled or self.latest_snapshot is None:
            return

        snap = self.latest_snapshot
        cfg = snap.config
        now = time.perf_counter()
        dt = max(0.0, now - self.last_tick_time)
        self.last_tick_time = now

        tick = self.simulation_service.emit_quantum_tick(snap, dt)

        self.gl_apparatus.spawn_in_flight_photons(
            hit_x_m=tick.batch.x_hits,
            hit_y_m=tick.batch.y_hits,
            slit_tags=tick.batch.slit_tags,
        )
        self.gl_apparatus.advance_in_flight_photons(dt)

        self.gl_detector.set_quantum_hits(
            hit_x=tick.active_x,
            hit_y=tick.active_y,
            hit_tags=tick.active_tags,
            total_count=tick.total_photons,
            wavelength_nm=cfg.wavelength * 1e9,
            physical_span_m=cfg.screen_span,
            which_way_active=cfg.which_way_detected,
        )

        self.plot_widget.update_data(
            x_coords_m=snap.wave_result.x_coordinates,
            simulated_1d=snap.wave_result.intensity_1d,
            theoretical_1d=snap.theoretical_1d,
            metrics=snap.metrics,
            error_stats=snap.error_stats,
            mode=cfg.mode,
            quantum_bins_m=tick.histogram_bins_m,
            quantum_hist=tick.histogram_values,
        )

        active_fps = self.gl_apparatus.current_fps if self.viewport_tabs.currentIndex() == 0 else self.gl_detector.current_fps
        self.lbl_status_perf.setText(
            f"Solve: {snap.wave_result.execution_time_ms:.1f} ms | FPS: {active_fps:.0f} | Photons: {tick.total_photons:,}"
        )

    def _on_reset_photons(self) -> None:
        """Clears accumulated quantum particle hits and resets histogram."""
        q_bins, q_hist = self.simulation_service.reset_quantum_state(self.latest_config.screen_span)
        self.gl_apparatus.clear_quantum_hits()
        self.gl_detector.set_quantum_hits(
            hit_x=[],
            hit_y=[],
            hit_tags=[],
            total_count=0,
            wavelength_nm=self.latest_config.wavelength * 1e9,
            physical_span_m=self.latest_config.screen_span,
            which_way_active=self.latest_config.which_way_detected,
        )
        if self.latest_snapshot is not None:
            snap = self.latest_snapshot
            self.plot_widget.update_data(
                x_coords_m=snap.wave_result.x_coordinates,
                simulated_1d=snap.wave_result.intensity_1d,
                theoretical_1d=snap.theoretical_1d,
                metrics=snap.metrics,
                error_stats=snap.error_stats,
                mode=self.latest_config.mode,
                quantum_bins_m=q_bins,
                quantum_hist=q_hist,
            )

    def _toggle_beam_volume(self, checked: bool) -> None:
        """Toggles visibility of the 3D diffraction light cone."""
        self.gl_apparatus.show_beam_volume = checked
        self.gl_apparatus.update()

    # ==========================================================================
    # Export and Dialog Routines
    # ==========================================================================

    def _export_csv(self) -> None:
        """Exports 1D spatial coordinates and intensity values to CSV via SimulationService."""
        if self.latest_snapshot is None:
            QMessageBox.information(
                self,
                "No Simulation Data",
                "Run a wave simulation before exporting CSV data.",
            )
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 1D Intensity Profile",
            "double_slit_intensity_data.csv",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not file_path:
            return

        try:
            row_count = self.simulation_service.export_snapshot_csv(file_path, self.latest_snapshot)
        except (ExportError, ValidationError) as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))
            return

        QMessageBox.information(
            self,
            "Export Successful",
            f"Successfully exported {row_count} data points to:\n{file_path}",
        )

    def _show_about_dialog(self) -> None:
        """Displays academic about dialog."""
        QMessageBox.about(
            self,
            "About Double-Slit Laboratory",
            "<h3>Double-Slit Experiment Simulation</h3>"
            "<p><b>Course:</b> Metode Avansate (Advanced Methods)</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li><b>Custom Math Framework:</b> Pure-Python complex linear algebra, Cooley-Tukey FFT, special functions, and Helmholtz/Fresnel PDE solver.</li>"
            "<li><b>Quantum Monte Carlo:</b> Born's rule particle-by-particle detector accumulation.</li>"
            "<li><b>Decoherence:</b> Which-way detector quantum state collapse demonstration.</li>"
            "<li><b>3D OpenGL Bench:</b> GPU hardware-accelerated 3D apparatus and textured detector screen.</li>"
            "<li><b>Analytical Verification:</b> Live Pearson correlation against Fraunhofer theory.</li>"
            "</ul>",
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())
