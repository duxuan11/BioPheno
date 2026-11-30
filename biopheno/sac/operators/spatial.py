"""Mask-aware spatial operations."""

import numpy as np
from scipy import ndimage as ndi


def distance_to_boundary(mask):
    return ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
