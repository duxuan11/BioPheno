"""Coordinate SAC families over one native-resolution instance ROI."""

import numpy as np

from .appearance import record_appearance
from .config import SACConfig
from .configuration import record_configuration
from .feature_registry import feature_catalog
from .operators.granularity import detect_particles
from .operators.spatial import distance_to_boundary
from .preprocessing import local_statistics, normalize_gray
from .quality_control import low_gradient_flag, validate_mask
from .shape import record_shape


def extract_sac(image, mask, config: SACConfig = SACConfig(), *, touches_border=False, debug=False):
    """Measure one native-resolution ROI. Return feature values, QC flags and optional debug arrays."""
    values = dict.fromkeys(feature_catalog(config), np.nan)
    diagnostics = {} if debug else None
    mask, qc = validate_mask(mask, config, touches_border)
    if mask is None:
        return values, qc, diagnostics
    if "S" in config.modules:
        record_shape(values, mask, config, qc["fragmented"])
    if not ({"A", "C"} & set(config.modules)):
        return values, qc, diagnostics
    gray = normalize_gray(image, mask, config)
    if gray is None:
        return values, qc, diagnostics
    qc["roi_valid"] = True
    quantized, sobel_valid, gradient, entropy, variance = local_statistics(gray, mask, config)
    qc["low_gradient"] = low_gradient_flag(gradient, sobel_valid, config.low_gradient_threshold)
    particles, support = detect_particles(gray, mask, config)
    qc["particles_valid"] = particles is not None
    if "A" in config.modules:
        record_appearance(values, gray, quantized, mask, gradient[sobel_valid], variance,
                    entropy[np.isfinite(entropy)], particles, config)
    if diagnostics is not None:
        diagnostics.update(gray=gray, mask=mask, particles=particles)
    if "C" in config.modules:
        distance = distance_to_boundary(mask)
        record_configuration(values, gray, mask, distance, gradient, entropy, particles, support, config, qc, diagnostics)
    return values, qc, diagnostics
