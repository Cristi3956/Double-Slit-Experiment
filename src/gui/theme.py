"""GUI color palettes and Qt stylesheet generators for dark and light modes.

Separated from domain configuration so business logic services remain
completely independent of Qt or visual styling libraries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Type

_RESOURCE_DIR = Path(__file__).resolve().parent.parent / "resources"


class DarkPalette:
    """Scientific dark theme color palette."""

    is_dark: bool = True
    bg_main: str = "#12151c"
    surface_card: str = "#1a1f2b"
    surface_input: str = "#222938"
    border_color: str = "#2e3748"
    border_active: str = "#4d7cfe"

    text_primary: str = "#f0f4f8"
    text_secondary: str = "#94a3b8"
    text_muted: str = "#64748b"

    accent_cyan: str = "#00d2ff"
    accent_green: str = "#10b981"
    accent_violet: str = "#8b5cf6"
    accent_amber: str = "#f59e0b"
    accent_red: str = "#ef4444"

    plot_bg: str = "#0d1117"
    plot_grid: str = "#21262d"
    plot_theoretical: str = "#f59e0b"
    plot_simulated: str = "#00d2ff"
    plot_histogram: str = "#10b981"

    arrow_up_file: str = "arrow_up_dark.png"
    arrow_down_file: str = "arrow_down_dark.png"
    arrow_up_hover_file: str = "arrow_up_hover.png"
    arrow_down_hover_file: str = "arrow_down_hover.png"

    scrollbar_track: str = "#161b24"
    scrollbar_handle: str = "#475569"
    scrollbar_handle_hover: str = "#00d2ff"
    scrollbar_handle_pressed: str = "#38bdf8"

    # Compatibility aliases
    BACKGROUND_DARK: str = "#12151c"
    SURFACE_CARD: str = "#1a1f2b"
    SURFACE_INPUT: str = "#222938"
    BORDER_COLOR: str = "#2e3748"
    BORDER_ACTIVE: str = "#4d7cfe"
    TEXT_PRIMARY: str = "#f0f4f8"
    TEXT_SECONDARY: str = "#94a3b8"
    TEXT_MUTED: str = "#64748b"
    ACCENT_CYAN: str = "#00d2ff"
    ACCENT_GREEN: str = "#10b981"
    ACCENT_VIOLET: str = "#8b5cf6"
    ACCENT_AMBER: str = "#f59e0b"
    ACCENT_RED: str = "#ef4444"
    PLOT_BACKGROUND: str = "#0d1117"
    PLOT_GRID: str = "#21262d"
    PLOT_THEORETICAL: str = "#f59e0b"
    PLOT_SIMULATED: str = "#00d2ff"
    PLOT_HISTOGRAM: str = "#10b981"


class LightPalette:
    """Scientific eye-friendly light blue color palette."""

    is_dark: bool = False
    bg_main: str = "#dbe6f0"
    surface_card: str = "#edf3f8"
    surface_input: str = "#f8fbfe"
    border_color: str = "#94a3b8"
    border_active: str = "#1d4ed8"

    text_primary: str = "#0f172a"
    text_secondary: str = "#334155"
    text_muted: str = "#64748b"

    accent_cyan: str = "#0369a1"
    accent_green: str = "#047857"
    accent_violet: str = "#6d28d9"
    accent_amber: str = "#b45309"
    accent_red: str = "#b91c1c"

    plot_bg: str = "#edf3f8"
    plot_grid: str = "#000000"
    plot_theoretical: str = "#b45309"
    plot_simulated: str = "#1d4ed8"
    plot_histogram: str = "#047857"

    arrow_up_file: str = "arrow_up_light.png"
    arrow_down_file: str = "arrow_down_light.png"
    arrow_up_hover_file: str = "arrow_up_light_hover.png"
    arrow_down_hover_file: str = "arrow_down_light_hover.png"

    scrollbar_track: str = "#c8d7e6"
    scrollbar_handle: str = "#64748b"
    scrollbar_handle_hover: str = "#1d4ed8"
    scrollbar_handle_pressed: str = "#1e40af"

    # Compatibility aliases
    BACKGROUND_DARK: str = "#dbe6f0"
    SURFACE_CARD: str = "#edf3f8"
    SURFACE_INPUT: str = "#f8fbfe"
    BORDER_COLOR: str = "#94a3b8"
    BORDER_ACTIVE: str = "#1d4ed8"
    TEXT_PRIMARY: str = "#0f172a"
    TEXT_SECONDARY: str = "#334155"
    TEXT_MUTED: str = "#475569"
    ACCENT_CYAN: str = "#0369a1"
    ACCENT_GREEN: str = "#047857"
    ACCENT_VIOLET: str = "#6d28d9"
    ACCENT_AMBER: str = "#b45309"
    ACCENT_RED: str = "#b91c1c"
    PLOT_BACKGROUND: str = "#edf3f8"
    PLOT_GRID: str = "#000000"
    PLOT_THEORETICAL: str = "#b45309"
    PLOT_SIMULATED: str = "#1d4ed8"
    PLOT_HISTOGRAM: str = "#047857"


UIColors = DarkPalette


def get_palette(theme: str = "dark") -> Type[DarkPalette] | Type[LightPalette]:
    """Return the palette class corresponding to the requested theme name.

    Args:
        theme: Theme identifier (``"dark"`` or ``"light"``, case-insensitive).

    Returns:
        ``LightPalette`` if ``theme`` is ``"light"``, otherwise ``DarkPalette``.
    """
    return LightPalette if theme.strip().lower() == "light" else DarkPalette


def get_stylesheet(theme: str = "dark") -> str:
    """Generate a complete Qt stylesheet for dark or light mode.

    Args:
        theme: Theme name (``"dark"`` or ``"light"``).

    Returns:
        Formatted Qt QSS stylesheet string.
    """
    pal = get_palette(theme)

    arrow_up = (_RESOURCE_DIR / pal.arrow_up_file).as_posix()
    arrow_down = (_RESOURCE_DIR / pal.arrow_down_file).as_posix()
    arrow_up_hover = (_RESOURCE_DIR / pal.arrow_up_hover_file).as_posix()
    arrow_down_hover = (_RESOURCE_DIR / pal.arrow_down_hover_file).as_posix()

    return f"""
QMainWindow {{
    background-color: {pal.bg_main};
}}
QWidget {{
    color: {pal.text_primary};
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    background-color: {pal.surface_card};
    border: 1px solid {pal.border_color};
    border-radius: 8px;
    margin-top: 14px;
    padding: 14px 10px 10px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 4px;
    color: {pal.accent_cyan};
}}
QLabel {{
    color: {pal.text_secondary};
}}
QSlider::groove:horizontal {{
    border: none;
    height: 6px;
    background: {pal.surface_input};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {pal.border_active};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {pal.text_primary};
    border: 2px solid {pal.border_active};
    width: 16px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    background: {pal.accent_cyan};
}}
QDoubleSpinBox, QSpinBox {{
    background-color: {pal.surface_input};
    border: 1px solid {pal.border_color};
    border-radius: 5px;
    padding: 3px 2px 3px 6px;
    color: {pal.text_primary};
    selection-background-color: {pal.border_active};
}}
QDoubleSpinBox::up-button, QSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 17px;
    border-left: 1px solid {pal.border_color};
    border-bottom: 1px solid {pal.border_color};
    background-color: {pal.surface_card};
}}
QDoubleSpinBox::down-button, QSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 17px;
    border-left: 1px solid {pal.border_color};
    background-color: {pal.surface_card};
}}
QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover,
QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{
    background-color: {pal.border_color};
}}
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
    image: url({arrow_up});
    width: 8px;
    height: 5px;
}}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
    image: url({arrow_down});
    width: 8px;
    height: 5px;
}}
QDoubleSpinBox::up-arrow:hover, QSpinBox::up-arrow:hover {{
    image: url({arrow_up_hover});
}}
QDoubleSpinBox::down-arrow:hover, QSpinBox::down-arrow:hover {{
    image: url({arrow_down_hover});
}}
QDoubleSpinBox:focus, QSpinBox:focus {{
    border: 1px solid {pal.border_active};
}}
QComboBox {{
    background-color: {pal.surface_input};
    border: 1px solid {pal.border_color};
    border-radius: 5px;
    padding: 4px 26px 4px 8px;
    color: {pal.text_primary};
    font-weight: 500;
}}
QComboBox:hover {{
    border-color: {pal.border_active};
}}
QComboBox:focus {{
    border: 1px solid {pal.border_active};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid {pal.border_color};
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
    background-color: {pal.surface_card};
}}
QComboBox::drop-down:hover {{
    background-color: {pal.border_color};
}}
QComboBox::down-arrow {{
    image: url({arrow_down});
    width: 8px;
    height: 5px;
}}
QComboBox::down-arrow:hover {{
    image: url({arrow_down_hover});
}}
QComboBox QAbstractItemView, QListView {{
    background-color: {pal.surface_card};
    border: 1px solid {pal.border_color};
    border-radius: 6px;
    color: {pal.text_primary};
    selection-background-color: {pal.border_active};
    selection-color: #ffffff;
    padding: 4px;
    outline: none;
}}
QComboBox QAbstractItemView::item, QListView::item {{
    min-height: 24px;
    padding: 4px 8px;
    border-radius: 4px;
    color: {pal.text_primary};
    background-color: {pal.surface_card};
}}
QComboBox QAbstractItemView::item:selected, QComboBox QAbstractItemView::item:hover,
QListView::item:selected, QListView::item:hover {{
    background-color: {pal.border_active};
    color: #ffffff;
}}
QPushButton {{
    background-color: {pal.surface_input};
    border: 1px solid {pal.border_color};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 600;
    color: {pal.text_primary};
}}
QPushButton:hover {{
    background-color: {pal.border_color};
    border-color: {pal.border_active};
}}
QPushButton:pressed {{
    background-color: {pal.border_active};
    color: #ffffff;
}}
QRadioButton {{
    spacing: 8px;
    color: {pal.text_primary};
    font-weight: 500;
}}
QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 8px;
    border: 1px solid {pal.border_color};
    background-color: {pal.surface_input};
}}
QRadioButton::indicator:hover {{
    border-color: {pal.border_active};
}}
QRadioButton::indicator:checked {{
    background-color: {pal.border_active};
    border: 3px solid {pal.surface_card};
}}
QScrollBar:vertical {{
    background: {pal.scrollbar_track};
    width: 13px;
    margin: 2px 2px 2px 2px;
    border-radius: 5px;
    border: 1px solid {pal.border_color};
}}
QScrollBar::handle:vertical {{
    background: {pal.scrollbar_handle};
    min-height: 28px;
    border-radius: 4px;
    margin: 1px;
}}
QScrollBar::handle:vertical:hover {{
    background: {pal.scrollbar_handle_hover};
}}
QScrollBar::handle:vertical:pressed {{
    background: {pal.scrollbar_handle_pressed};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: transparent;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: {pal.scrollbar_track};
    height: 13px;
    margin: 2px 2px 2px 2px;
    border-radius: 5px;
    border: 1px solid {pal.border_color};
}}
QScrollBar::handle:horizontal {{
    background: {pal.scrollbar_handle};
    min-width: 28px;
    border-radius: 4px;
    margin: 1px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {pal.scrollbar_handle_hover};
}}
QScrollBar::handle:horizontal:pressed {{
    background: {pal.scrollbar_handle_pressed};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    background: transparent;
}}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}
QSplitter::handle {{
    background-color: {pal.border_color};
}}
QSplitter::handle:hover {{
    background-color: {pal.border_active};
}}
QToolTip {{
    background-color: {pal.surface_card};
    color: {pal.text_primary};
    border: 1px solid {pal.border_color};
    border-radius: 4px;
    padding: 4px 8px;
}}
QCheckBox {{
    spacing: 8px;
    color: {pal.text_primary};
}}
QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid {pal.border_color};
    background-color: {pal.surface_input};
}}
QCheckBox::indicator:checked {{
    background-color: {pal.border_active};
    border-color: {pal.border_active};
}}
QStatusBar {{
    background-color: {pal.bg_main};
    border-top: 1px solid {pal.border_color};
    color: {pal.text_secondary};
}}
QMenuBar {{
    background-color: {pal.bg_main};
    border-bottom: 1px solid {pal.border_color};
    color: {pal.text_primary};
}}
QMenuBar::item {{
    background-color: transparent;
    padding: 5px 10px;
}}
QMenuBar::item:selected {{
    background-color: {pal.surface_card};
    border-radius: 4px;
}}
QMenu {{
    background-color: {pal.surface_card};
    border: 1px solid {pal.border_color};
    border-radius: 6px;
    color: {pal.text_primary};
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 20px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {pal.border_active};
    color: #ffffff;
}}
QTabWidget::pane {{
    border: 1px solid {pal.border_color};
    border-radius: 6px;
    background-color: {pal.bg_main};
}}
QTabBar::tab {{
    background-color: {pal.surface_card};
    color: {pal.text_secondary};
    padding: 8px 18px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background-color: {pal.border_active};
    color: #ffffff;
}}
"""


QT_STYLE_SHEET: str = get_stylesheet("dark")
