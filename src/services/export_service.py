"""Business service for safe CSV export of simulation intensity profiles."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence


class ExportError(RuntimeError):
    """Raised when simulation data cannot be validated or written cleanly to disk."""


def _validate_float_series(values: object, name: str) -> list[float]:
    """Validate a non-empty sequence of finite real numbers for CSV export."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
        raise ExportError(f"{name} must be a non-empty sequence of numeric values.")
    cleaned: list[float] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ExportError(f"{name}[{idx}] must be a real number.")
        val = float(item)
        if not math.isfinite(val):
            raise ExportError(f"{name}[{idx}] must be finite, got {val}.")
        cleaned.append(val)
    return cleaned


def export_intensity_csv(
    file_path: str | Path,
    x_coords_m: Sequence[float],
    simulated_1d: Sequence[float],
    theoretical_1d: Sequence[float],
) -> int:
    """Export 1D spatial positions (mm) and intensity profiles to a UTF-8 CSV file.

    Args:
        file_path: Destination filesystem path for the CSV file.
        x_coords_m: Horizontal spatial coordinates in meters.
        simulated_1d: Peak-normalized simulated intensity values.
        theoretical_1d: Peak-normalized theoretical intensity values.

    Returns:
        Number of data rows written (excluding header row).

    Raises:
        ExportError: If path is empty/invalid, input arrays mismatch or contain
            non-finite values, or disk I/O fails.
    """
    if not isinstance(file_path, (str, Path)):
        raise ExportError("file_path must be a string or Path.")
    raw_path = str(file_path).strip()
    if not raw_path:
        raise ExportError("file_path must not be empty.")

    xs = _validate_float_series(x_coords_m, "x_coords_m")
    sim = _validate_float_series(simulated_1d, "simulated_1d")
    theo = _validate_float_series(theoretical_1d, "theoretical_1d")
    if not (len(xs) == len(sim) == len(theo)):
        raise ExportError(
            f"Series length mismatch: x={len(xs)}, simulated={len(sim)}, theoretical={len(theo)}."
        )

    dest = Path(raw_path)
    try:
        if dest.parent and not dest.parent.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open(mode="w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["x_position_mm", "simulated_intensity_norm", "theoretical_intensity_norm"]
            )
            for xm, si, ti in zip(xs, sim, theo):
                writer.writerow([f"{xm * 1e3:.6f}", f"{si:.6f}", f"{ti:.6f}"])
    except OSError as exc:
        raise ExportError(f"Could not write CSV file '{dest}': {exc}") from exc

    return len(xs)
