"""Stable feature ordering, units and descriptions."""

from .config import SACConfig


_GROUPS = {
    "S.size": (
        ("area", "area", "Foreground pixel area"),
        ("perimeter", "length", "Crofton perimeter"),
        ("equivalent_diameter", "length", "Diameter of an equal-area circle"),
        ("major_axis", "length", "Major axis of the moment ellipse"),
        ("minor_axis", "length", "Minor axis of the moment ellipse"),
        ("max_feret_diameter", "length", "Maximum Feret diameter of the convex hull"),
    ),
    "S.geometry": (
        ("circularity", "1", "4 pi times area divided by squared perimeter"),
        ("aspect_ratio", "1", "Moment ellipse major divided by minor axis"),
        ("eccentricity", "1", "Eccentricity of the moment ellipse"),
        ("solidity", "1", "Area divided by convex hull area"),
        ("convexity", "1", "Hull perimeter divided by mask perimeter"),
        ("rectangular_fill", "1", "Area divided by axis-aligned bounding box area"),
    ),
    "S.contour": (
        ("roughness", "1", "Relative perimeter excess over the smoothed outer contour"),
        ("curvature_mean", "inverse_length", "Mean absolute curvature of smoothed outer contour"),
        ("curvature_std", "inverse_length", "Standard deviation of absolute curvature"),
        ("defect_count", "count", "Number of outer convexity defects meeting depth threshold"),
        ("defect_mean_depth", "length", "Mean depth of qualifying convexity defects"),
    ),
    "A.intensity": (
        ("mean", "gray", "Mean normalized foreground gray level"),
        ("median", "gray", "Median normalized foreground gray level"),
        ("std", "gray", "Population standard deviation of gray levels"),
        ("skewness", "1", "Third standardized moment"),
        ("kurtosis", "1", "Excess fourth standardized moment"),
        ("entropy", "bit", "Shannon entropy of foreground gray histogram"),
        ("p10", "gray", "10th gray percentile"),
        ("p90", "gray", "90th gray percentile"),
    ),
    "A.contrast": (
        ("p90_p10", "gray", "90th minus 10th gray percentile"),
        ("local_contrast", "gray", "Mean local gray standard deviation"),
        ("gradient_mean", "gray/px", "Mean Sobel gradient with fully foreground support"),
    ),
    "A.texture": tuple(
        (f"glcm_{name}", unit, f"Mean of masked symmetric GLCM {name} across valid offsets")
        for name, unit in (
            ("contrast", "bin²"), ("correlation", "1"), ("energy", "1"),
            ("homogeneity", "1"), ("dissimilarity", "bin"),
        )
    ),
    "A.granularity": (
        ("particle_count", "count", "Count of bright and dark LoG candidates"),
        ("particle_density", "inverse_area", "Candidate count per foreground area"),
        ("mean_scale", "length", "Mean LoG sigma of candidates"),
        ("scale_std", "length", "Standard deviation of candidate LoG sigma"),
        ("mean_response", "gray", "Mean absolute scale-normalized LoG response"),
    ),
    "A.heterogeneity": (
        ("local_variance", "gray²", "Mean local gray variance"),
        ("local_entropy_mean", "bit", "Mean local gray entropy"),
        ("local_entropy_std", "bit", "Standard deviation of local gray entropy"),
    ),
    "C.radial": (
        *((f"layer{i}_{stat}", "gray", f"Layer {i} gray {stat}, numbered from rim to core")
          for i in range(1, 6) for stat in ("mean", "std")),
        ("core_rim_difference", "gray", "Innermost minus outermost layer mean"),
        ("slope", "gray", "Slope of layer means against relative depth"),
    ),
    "C.luminal": (
        ("apparent_count", "count", "Number of apparent lumen candidates"),
        ("apparent_area_ratio", "1", "Total apparent lumen candidate area fraction"),
        ("apparent_largest_ratio", "1", "Largest apparent lumen candidate area fraction"),
    ),
    "C.layered": (
        ("rim_inner_difference", "gray", "Outer minus inner mean gray level"),
        ("rim_gradient", "gray/px", "Mean Sobel gradient within the rim"),
        ("rim_inner_texture_difference", "bit", "Outer minus inner mean local entropy"),
    ),
    "C.granular": (
        ("mean_relative_depth", "1", "Mean relative depth of LoG candidates"),
        ("core_fraction", "1", "Fraction of candidates at or above core depth"),
        ("rim_fraction", "1", "Fraction of candidates at or below rim depth"),
        ("mean_nearest_neighbor", "length", "Mean nearest distinct candidate distance"),
    ),
}

_N_LAYERS = 5
_ABSOLUTE_SIZE = {
    *(f"S.size.{name}" for name, _, _ in _GROUPS["S.size"]),
    "S.contour.defect_mean_depth",
    "A.granularity.mean_scale", "A.granularity.scale_std",
    "C.granular.mean_nearest_neighbor",
}
_CONDITIONAL_GROUPS = {"C.radial", "C.layered", "C.luminal", "C.granular", "A.granularity", "A.heterogeneity"}
_CONDITIONAL_FEATURES = {
    "S.geometry.aspect_ratio", "S.contour.roughness", "S.contour.curvature_mean", "S.contour.curvature_std",
    "S.contour.defect_count", "S.contour.defect_mean_depth",
    "A.intensity.skewness", "A.intensity.kurtosis", "A.contrast.local_contrast", "A.contrast.gradient_mean",
    "A.texture.glcm_correlation",
}


def feature_catalog(config: SACConfig = SACConfig()) -> dict:
    """Return ordered name, category, submodule, unit and description metadata."""
    length = "µm" if config.pixel_size is not None else "px"
    units = {"length": length, "area": f"{length}²", "inverse_length": f"1/{length}",
             "inverse_area": f"1/{length}²"}
    return {
        f"{group}.{name}": {
            "name": f"{group}.{name}",
            "category": group[0], "submodule": group[2:],
            "unit": units.get(unit, unit), "description": description,
            "absolute_size": f"{group}.{name}" in _ABSOLUTE_SIZE,
            "conditional": group in _CONDITIONAL_GROUPS or f"{group}.{name}" in _CONDITIONAL_FEATURES,
            "default_transform": "log1p" if group == "S.size" else "identity",
        }
        for group, specs in _GROUPS.items() if group[0] in config.modules
        for name, unit, description in specs
    }


def record_features(values, group, measurements):
    values.update((f"{group}.{spec[0]}", value)
                  for spec, value in zip(_GROUPS[group], measurements, strict=True))
