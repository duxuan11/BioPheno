"""Radial, layered, luminal and granular spatial features."""

import numpy as np
from scipy.spatial import cKDTree
from skimage import measure

from ..feature_registry import _N_LAYERS, record_features
from ..operators.statistics import mean_std
from .luminal import detect_apparent_lumen


def record_configuration(values, gray, mask, distance, gradient, entropy, particles, support, cfg, qc, debug):
    depth = distance / distance.max()
    layers = np.minimum((depth * _N_LAYERS).astype(np.uint8) + 1, _N_LAYERS)
    layers[~mask] = 0
    profile = np.asarray([mean_std(gray[layers == layer]) for layer in range(1, _N_LAYERS + 1)])
    means = profile[:, 0]
    valid = np.isfinite(means)
    midpoints = (np.arange(_N_LAYERS) + 0.5) / _N_LAYERS
    slope = np.polyfit(midpoints[valid], means[valid], 1)[0] if valid.sum() >= 2 else np.nan
    record_features(values, "C.radial", (*profile.ravel(), means[-1] - means[0], slope))

    rim = mask & (depth <= cfg.rim_depth)
    inner = mask & ~rim
    record_features(values, "C.layered", (
        mean_std(gray[rim])[0] - mean_std(gray[inner])[0],
        mean_std(gradient[rim & np.isfinite(gradient)])[0],
        mean_std(entropy[rim & np.isfinite(entropy)])[0] - mean_std(entropy[inner & np.isfinite(entropy)])[0],
    ))
    apparent = None
    if cfg.apparent_lumen and not qc["touches_border"] and not qc["fragmented"]:
        apparent = detect_apparent_lumen(gray, mask, depth, entropy, gradient, cfg)
    qc["apparent_lumen_valid"] = apparent is not None
    if apparent is not None:
        _, counts = np.unique(measure.label(apparent)[apparent], return_counts=True)
        record_features(values, "C.luminal", (counts.size, counts.sum() / mask.sum(), counts.max(initial=0) / mask.sum()))

    if particles is not None and len(particles):
        positions = particles[:, :2]
        relative = depth[tuple(positions.astype(int).T)]
        neighbors = np.nan
        if len(positions) > 1:
            distances, _ = cKDTree(positions).query(positions, k=2)
            neighbors = distances[:, 1].mean() * cfg.scale
        record_features(values, "C.granular", (
            relative.mean(),
            (relative >= cfg.core_depth).mean() if (support & (depth >= cfg.core_depth)).any() else np.nan,
            (relative <= cfg.rim_depth).mean() if (support & rim).any() else np.nan,
            neighbors,
        ))
    if debug is not None:
        debug.update(layers=layers, profile=profile, midpoints=midpoints, apparent_lumen=apparent)
