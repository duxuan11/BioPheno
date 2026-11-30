"""Size and moment-ellipse geometry."""

import numpy as np
from skimage import measure

from ..feature_registry import record_features


def record_geometry(values, region, scale):
    perimeter = region.perimeter_crofton
    record_features(values, "S.size", (
        region.area * scale**2, perimeter * scale, region.equivalent_diameter_area * scale,
        region.axis_major_length * scale, region.axis_minor_length * scale, region.feret_diameter_max * scale,
    ))
    record_features(values, "S.geometry", (
        4 * np.pi * region.area / perimeter**2,
        region.axis_major_length / region.axis_minor_length if region.axis_minor_length else np.nan,
        region.eccentricity, region.solidity,
        measure.perimeter_crofton(region.image_convex) / perimeter, region.extent,
    ))
