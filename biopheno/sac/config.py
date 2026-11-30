"""SAC extraction settings."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SACConfig:
    modules: tuple[str, ...] = ("S", "A", "C")
    pixel_size: float | None = None
    intensity_range: tuple[float, float] | None = None
    apparent_lumen: bool = True
    minimum_area: int = 25
    contour_samples: int = 128
    contour_smoothing: float = 2
    defect_depth_px: float = 2
    gray_levels: int = 32
    glcm_distances: tuple[float, ...] = (1, 2)
    glcm_directions: tuple[tuple[int, int], ...] = ((0, 1), (1, 1), (1, 0), (1, -1))
    local_radius: float = 2
    log_scales: tuple[float, ...] = (1, 2, 4)
    log_truncate: float = 3
    log_threshold: float = 0.04
    log_overlap: float = 0.5
    rim_depth: float = 0.2
    core_depth: float = 0.6
    lumen_min_depth: float = 0.15
    lumen_min_fraction: float = 0.015
    lumen_min_pixels: int = 12
    lumen_contrast: float = 0.08
    lumen_entropy: float = 2
    lumen_boundary_gradient: float = 0.025
    lumen_opening_radius_px: int = 1
    lumen_boundary_width_px: int = 2
    low_gradient_threshold: float = 0.002

    def __post_init__(self):
        if not self.modules or set(self.modules) - {"S", "A", "C"}:
            raise ValueError("Select at least one SAC module from S, A, C")
        if self.pixel_size is not None and not (np.isfinite(self.pixel_size) and self.pixel_size > 0):
            raise ValueError("pixel_size must be a positive finite number")
        if self.intensity_range is not None:
            lo, hi = self.intensity_range
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError("intensity_range must be finite and increasing")
        if not (2 <= self.gray_levels <= 256 and 0 < self.rim_depth < self.core_depth <= 1):
            raise ValueError("Invalid quantization or depth thresholds")
        if not self.log_scales or any(not np.isfinite(s) or s <= 0 for s in self.log_scales):
            raise ValueError("LoG scales must be positive and finite")
        if self.minimum_area < 1 or self.contour_samples < 8 or self.contour_smoothing <= 0:
            raise ValueError("Invalid area or contour settings")
        if self.lumen_opening_radius_px < 0 or self.lumen_boundary_width_px < 1:
            raise ValueError("Invalid apparent-lumen morphology settings")
        scales = (*self.glcm_distances, self.local_radius, self.log_truncate)
        if any(not np.isfinite(s) or s <= 0 for s in scales):
            raise ValueError("Spatial scales must be positive and finite")

    @property
    def scale(self):
        return self.pixel_size if self.pixel_size is not None else 1.0
