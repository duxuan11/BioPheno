"""Input mask checks and gradient quality flags."""

import numpy as np
from skimage import measure


def validate_mask(mask, config, touches_border):
    qc = dict(mask_valid=False, roi_valid=False, touches_border=bool(touches_border), fragmented=False,
              low_gradient=None, particles_valid=False, apparent_lumen_valid=False)
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype.kind not in "buif":
        return None, qc
    if mask.dtype.kind != "b" and not np.isin(mask, (0, 1, 255)).all():
        return None, qc
    mask = mask.astype(bool)
    if mask.sum() < config.minimum_area:
        return None, qc
    qc["mask_valid"] = True
    qc["fragmented"] = bool(measure.label(mask).max() > 1)
    return mask, qc


def low_gradient_flag(gradient, support, threshold):
    return bool(gradient[support].mean() < threshold) if support.any() else None
