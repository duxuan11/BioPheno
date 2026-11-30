"""Shape feature family."""

import numpy as np
from skimage import measure

from .contour import record_contour
from .geometry import record_geometry


def record_shape(values, mask, cfg, fragmented):
    region = measure.regionprops(mask.astype(np.uint8))[0]
    record_geometry(values, region, cfg.scale)
    if not fragmented:
        record_contour(values, mask, cfg)
