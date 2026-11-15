"""Pure-Python Quantum Monte Carlo single-photon emission and detector service.

Implements Born's rule probability sampling ``P(x, y) proportional to |psi(x, y)|^2``
using custom CDF construction and binary-search inverse transform sampling, along
with rolling hit accumulation and 1D detector slice histograms.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

from src.math_framework.statistics import compute_cdf, histogram_1d, sample_from_cdf
from src.services.validation_service import ValidationError


@dataclass(frozen=True)
class QuantumBatch:
    """Batch of simulated single-photon detection events on the detector screen.

    Attributes:
        x_hits: Horizontal hit coordinates in meters.
        y_hits: Vertical hit coordinates in meters.
        slit_tags: Integer path tags (``0`` = coherent superposition,
            ``1`` = Slit 1, ``2`` = Slit 2 under which-way collapse).
    """

    x_hits: List[float]
    y_hits: List[float]
    slit_tags: List[int]


class QuantumAccumulator:
    """Maintains accumulated stochastic photon detections and rolling screen history."""

    def __init__(
        self,
        max_retained_hits: int = 150_000,
        histogram_bins: int = 200,
        screen_span: float = 25e-3,
    ) -> None:
        """Initialize the photon hit accumulator.

        Args:
            max_retained_hits: Maximum number of hit events kept for rendering.
            histogram_bins: Number of 1D horizontal bins for empirical distribution plots.
            screen_span: Physical detector screen width/height in meters.

        Raises:
            ValidationError: If any parameter is non-positive or invalid.
        """
        if isinstance(max_retained_hits, bool) or not isinstance(max_retained_hits, int) or max_retained_hits <= 0:
            raise ValidationError("max_retained_hits must be a positive integer.")
        if isinstance(histogram_bins, bool) or not isinstance(histogram_bins, int) or histogram_bins <= 0:
            raise ValidationError("histogram_bins must be a positive integer.")
        if isinstance(screen_span, bool) or not isinstance(screen_span, (int, float)) or not math.isfinite(float(screen_span)) or float(screen_span) <= 0.0:
            raise ValidationError("screen_span must be finite and strictly positive.")

        self.max_retained: int = max_retained_hits
        self.num_bins: int = histogram_bins
        self.target_span: float = float(screen_span)

        self._hit_x: Deque[float] = deque(maxlen=self.max_retained)
        self._hit_y: Deque[float] = deque(maxlen=self.max_retained)
        self._hit_tags: Deque[int] = deque(maxlen=self.max_retained)
        self._hist_counts: List[int] = [0] * self.num_bins
        self.total_photons: int = 0
        self.bin_centers: List[float] = self._build_bin_centers(self.target_span, self.num_bins)

    @staticmethod
    def _build_bin_centers(span: float, num_bins: int) -> List[float]:
        """Compute uniformly spaced histogram bin center coordinates in meters."""
        width = span / float(num_bins)
        half = -0.5 * span
        return [half + (i + 0.5) * width for i in range(num_bins)]

    def reset(self, screen_span: Optional[float] = None) -> None:
        """Clear accumulated photon hits and zero out histogram bin counts.

        Args:
            screen_span: Optional updated detector screen span in meters.

        Raises:
            ValidationError: If ``screen_span`` is provided and not strictly positive.
        """
        if screen_span is not None:
            if isinstance(screen_span, bool) or not isinstance(screen_span, (int, float)) or not math.isfinite(float(screen_span)) or float(screen_span) <= 0.0:
                raise ValidationError("screen_span must be finite and strictly positive.")
            self.target_span = float(screen_span)
            self.bin_centers = self._build_bin_centers(self.target_span, self.num_bins)

        self._hit_x.clear()
        self._hit_y.clear()
        self._hit_tags.clear()
        self._hist_counts = [0] * self.num_bins
        self.total_photons = 0

    def add_batch(self, batch: QuantumBatch, current_span: float) -> None:
        """Append a newly sampled batch of photon hits and update the 1D histogram.

        Args:
            batch: ``QuantumBatch`` instance produced by ``QuantumService``.
            current_span: Active detector screen span in meters.

        Raises:
            ValidationError: If ``batch`` or ``current_span`` is invalid.
        """
        if not isinstance(batch, QuantumBatch):
            raise ValidationError("batch must be a QuantumBatch instance.")
        if isinstance(current_span, bool) or not isinstance(current_span, (int, float)) or not math.isfinite(float(current_span)) or float(current_span) <= 0.0:
            raise ValidationError("current_span must be finite and strictly positive.")

        span = float(current_span)
        if not math.isclose(span, self.target_span, rel_tol=1e-9, abs_tol=1e-12):
            self.reset(span)

        n_new = len(batch.x_hits)
        if n_new == 0:
            return
        if len(batch.y_hits) != n_new or len(batch.slit_tags) != n_new:
            raise ValidationError("QuantumBatch fields must have identical lengths.")

        self._hit_x.extend(batch.x_hits)
        self._hit_y.extend(batch.y_hits)
        self._hit_tags.extend(batch.slit_tags)
        self.total_photons += n_new

        slice_band = 0.2 * self.target_span
        central_x = [
            x for x, y in zip(batch.x_hits, batch.y_hits) if abs(y) <= slice_band
        ]
        if central_x:
            _, batch_counts = histogram_1d(
                central_x,
                bins=self.num_bins,
                range_min=-0.5 * self.target_span,
                range_max=0.5 * self.target_span,
            )
            for idx, c in enumerate(batch_counts):
                self._hist_counts[idx] += c

    def get_active_hits(self) -> Tuple[List[float], List[float], List[int]]:
        """Return currently retained ``(x_hits, y_hits, slit_tags)`` coordinate lists."""
        return list(self._hit_x), list(self._hit_y), list(self._hit_tags)

    def get_normalized_1d_histogram(self) -> Tuple[List[float], List[float]]:
        """Return bin centers and peak-normalized photon counts along the horizontal band."""
        peak = max(self._hist_counts) if self._hist_counts else 0
        if peak <= 0:
            return list(self.bin_centers), [0.0] * self.num_bins
        inv_peak = 1.0 / float(peak)
        return list(self.bin_centers), [float(c) * inv_peak for c in self._hist_counts]


class QuantumService:
    """Samples single-photon screen impacts from 2D probability densities ``|psi(x, y)|^2``."""

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize the quantum Monte Carlo photon sampler.

        Args:
            seed: Optional integer random seed for deterministic testing.
        """
        self._rng: random.Random = random.Random(seed)
        self._cached_matrix_id: Optional[int] = None
        self._cached_shape: Optional[Tuple[int, int]] = None
        self._cached_cdf: Optional[List[float]] = None

    def sample_batch(
        self,
        count: int,
        intensity_2d: Sequence[Sequence[float]],
        x_coords: Sequence[float],
        y_coords: Sequence[float],
        which_way_active: bool = False,
    ) -> QuantumBatch:
        """Sample ``count`` stochastic photon hit positions via 2D inverse CDF transform.

        Args:
            count: Number of photon events to draw (must be a positive integer).
            intensity_2d: 2D non-negative intensity grid ``H x W``.
            x_coords: Horizontal grid coordinate axis (length may match or scale to ``W``).
            y_coords: Vertical grid coordinate axis of length ``H``.
            which_way_active: When ``True``, assigns alternating slit path tags ``1``/``2``.

        Returns:
            ``QuantumBatch`` with sub-pixel jittered hit positions in meters.

        Raises:
            ValidationError: If counts, coordinates, or intensity densities are invalid.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValidationError("count must be a positive integer.")
        if not intensity_2d or not intensity_2d[0]:
            raise ValidationError("intensity_2d must be a non-empty 2D grid.")

        rows = len(intensity_2d)
        cols = len(intensity_2d[0])
        if rows < 2 or cols < 2:
            raise ValidationError("intensity_2d must have at least 2 rows and 2 columns.")
        if len(x_coords) < 2 or len(y_coords) < 2:
            raise ValidationError("x_coords and y_coords must each contain at least 2 coordinates.")

        x_min, x_max = float(x_coords[0]), float(x_coords[-1])
        y_min, y_max = float(y_coords[0]), float(y_coords[-1])
        dx = (x_max - x_min) / float(cols - 1)
        dy = (y_max - y_min) / float(rows - 1)

        cache_key = id(intensity_2d)
        if self._cached_matrix_id != cache_key or self._cached_shape != (rows, cols) or self._cached_cdf is None:
            flat_weights = [val for row in intensity_2d for val in row]
            if len(flat_weights) != rows * cols:
                raise ValidationError("intensity_2d rows must have uniform column counts.")
            try:
                self._cached_cdf = compute_cdf(flat_weights)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Invalid probability density map: {exc}") from exc
            self._cached_matrix_id = cache_key
            self._cached_shape = (rows, cols)

        flat_indices = sample_from_cdf(self._cached_cdf, count, rng=self._rng)
        x_hits: List[float] = []
        y_hits: List[float] = []
        slit_tags: List[int] = []

        for flat_idx in flat_indices:
            row_idx = flat_idx // cols
            col_idx = flat_idx % cols
            jitter_x = self._rng.uniform(-0.5 * dx, 0.5 * dx)
            jitter_y = self._rng.uniform(-0.5 * dy, 0.5 * dy)
            x_hits.append(x_min + float(col_idx) * dx + jitter_x)
            y_hits.append(y_min + float(row_idx) * dy + jitter_y)
            if which_way_active:
                slit_tags.append(1 if self._rng.random() < 0.5 else 2)
            else:
                slit_tags.append(0)

        return QuantumBatch(x_hits=x_hits, y_hits=y_hits, slit_tags=slit_tags)
