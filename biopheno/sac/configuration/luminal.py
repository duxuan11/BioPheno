"""Candidate apparent lumen detection."""

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology


def detect_apparent_lumen(gray, mask, depth, entropy, gradient, cfg):
    reliable = (depth >= cfg.lumen_min_depth) & np.isfinite(entropy)
    minimum = max(cfg.lumen_min_pixels, int(np.ceil(cfg.lumen_min_fraction * mask.sum())))
    if reliable.sum() < minimum or not np.isfinite(gradient[reliable]).any():
        return None
    delta = gray - np.median(gray[mask])
    accepted = np.zeros_like(mask)
    for sign in (-1, 1):
        candidate = reliable & (entropy <= cfg.lumen_entropy) & (sign * delta >= cfg.lumen_contrast)
        candidate = ndi.binary_opening(candidate, structure=morphology.disk(cfg.lumen_opening_radius_px))
        width = cfg.lumen_boundary_width_px
        for region in measure.regionprops(measure.label(candidate)):
            if region.area < minimum:
                continue
            r0, c0, r1, c1 = region.bbox
            window = (slice(max(0, r0 - width), r1 + width), slice(max(0, c0 - width), c1 + width))
            blob = np.zeros(accepted[window].shape, dtype=bool)
            rows, cols = (region.coords - [window[0].start, window[1].start]).T
            blob[rows, cols] = True
            ring = ndi.binary_dilation(blob, iterations=width) & ~blob & mask[window]
            boundary = gradient[window][ring]
            boundary = boundary[np.isfinite(boundary)]
            if not boundary.size:
                continue
            contrast = sign * (gray[window][blob].mean() - np.median(gray[window][ring]))
            if contrast >= cfg.lumen_contrast and boundary.mean() >= cfg.lumen_boundary_gradient:
                accepted[window] |= blob
    return accepted
