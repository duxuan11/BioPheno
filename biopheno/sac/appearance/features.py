"""Intensity, texture, contrast and granularity features."""

import numpy as np
from scipy import stats

from ..feature_registry import record_features
from ..operators.statistics import mean_std
from ..operators.texture import glcm_properties


def record_appearance(values, gray, quantized, mask, gradient, variance, entropy, particles, cfg):
    gray_fg = gray[mask].astype(np.float64)
    mean, std = mean_std(gray_fg)
    p10, median, p90 = np.percentile(gray_fg, (10, 50, 90))
    skew = stats.skew(gray_fg) if std > 0 else np.nan
    kurtosis = stats.kurtosis(gray_fg) if std > 0 else np.nan
    record_features(values, "A.intensity", (
        mean, median, std, skew, kurtosis, stats.entropy(np.bincount(quantized[mask]), base=2), p10, p90,
    ))
    record_features(values, "A.contrast", (p90 - p10, mean_std(np.sqrt(variance))[0], mean_std(gradient)[0]))
    record_features(values, "A.texture", glcm_properties(quantized, mask, cfg))
    record_features(values, "A.heterogeneity", (mean_std(variance)[0], *mean_std(entropy)))
    if particles is not None:
        record_features(values, "A.granularity", (
            len(particles), len(particles) / (mask.sum() * cfg.scale**2),
            *mean_std(particles[:, 2] * cfg.scale), mean_std(particles[:, 3])[0],
        ))
