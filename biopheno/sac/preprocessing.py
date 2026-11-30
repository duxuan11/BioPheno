"""Foreground grayscale and shared local image statistics."""

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology
from skimage.filters import rank

from biopheno.imaging import _to_luma


def normalize_gray(image, mask, cfg):
    if image is None:
        return None
    image = np.asarray(image)
    if image.ndim not in (2, 3) or image.shape[:2] != mask.shape:
        return None
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        return None
    dtype = image.dtype
    if dtype.kind not in "buif":
        return None
    foreground = _to_luma(image)[mask]
    if not np.isfinite(foreground).all():
        return None
    limits = cfg.intensity_range
    if limits is None:
        limits = (0, np.iinfo(dtype).max) if dtype.kind in "ui" else (0, 1)
    lo, hi = limits
    if (foreground < lo).any() or (foreground > hi).any():
        return None
    gray = np.zeros(mask.shape, dtype=np.float32)
    gray[mask] = (foreground.astype(np.float32) - lo) / (hi - lo)
    return gray


def local_statistics(gray, mask, config):
    quantized = np.minimum((gray * config.gray_levels).astype(np.int32), config.gray_levels - 1).astype(np.uint8)
    sobel_valid = ndi.minimum_filter(mask, size=3, mode="constant")
    gx = ndi.sobel(gray, axis=1, mode="constant")
    gy = ndi.sobel(gray, axis=0, mode="constant")
    gradient = np.hypot(gx, gy) / 8
    gradient[~sobel_valid] = np.nan
    radius = round(config.local_radius / config.scale)
    entropy = np.full(mask.shape, np.nan, dtype=np.float32)
    variance = np.empty(0)
    if 1 <= radius and 2 * radius + 1 <= min(mask.shape):
        footprint = morphology.disk(radius)
        local_valid = ndi.binary_erosion(mask, structure=footprint)
        if local_valid.any():
            entropy[local_valid] = rank.entropy(quantized, footprint, mask=mask)[local_valid]
            if "A" in config.modules:
                kernel = footprint.astype(np.float32) / footprint.sum()
                local_mean = ndi.convolve(gray, kernel, mode="constant")[local_valid]
                local_square = ndi.convolve(gray**2, kernel, mode="constant")[local_valid]
                variance = np.maximum(0, local_square - local_mean**2)
    return quantized, sobel_valid, gradient, entropy, variance
