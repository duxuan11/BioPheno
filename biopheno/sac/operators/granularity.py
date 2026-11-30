"""Multiscale Laplacian-of-Gaussian particle detection."""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import feature


def detect_particles(gray, mask, cfg):
    scales = sorted({scale / cfg.scale for scale in cfg.log_scales if scale / cfg.scale >= 1})
    responses = []
    usable_scales = []
    support = None
    for sigma in scales:
        radius = int(cfg.log_truncate * sigma + 0.5)
        if 2 * radius + 1 > min(mask.shape):
            continue
        valid = ndi.minimum_filter(mask, size=2 * radius + 1, mode="constant")
        if not valid.any():
            continue
        if support is None:
            support = valid
        response = np.abs(ndi.gaussian_laplace(gray, sigma, truncate=cfg.log_truncate)) * sigma**2
        response[~valid] = 0
        responses.append(response)
        usable_scales.append(sigma)
    if not responses:
        return None, None
    stack = np.stack(responses, axis=-1)
    peaks = feature.peak_local_max(
        stack, threshold_abs=cfg.log_threshold, exclude_border=False,
        footprint=np.ones((3, 3, 3), dtype=bool),
    )
    accepted = []
    # Highest-response peaks first. Suppress nearby detections across scales.
    occupied = np.zeros(mask.shape, dtype=np.float32)
    for row, col, index in peaks:
        sigma = usable_scales[index]
        if occupied[row, col] > 0:
            continue
        accepted.append((row, col, sigma, stack[row, col, index]))
        radius = max(1, round(np.sqrt(2) * sigma * cfg.log_overlap))
        cv2.circle(occupied, (int(col), int(row)), radius, 1, -1)
    return np.asarray(accepted, dtype=float).reshape(-1, 4), support
