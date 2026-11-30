"""Masked gray-level co-occurrence matrices."""

import numpy as np
from skimage import feature


_GL_CM = ("contrast", "correlation", "energy", "homogeneity", "dissimilarity")


def glcm_properties(quantized, mask, cfg):
    matrices = []
    offsets = set()
    for distance in cfg.glcm_distances:
        for dr, dc in cfg.glcm_directions:
            norm = np.hypot(dr, dc)
            if norm:
                offsets.add((round(dr * distance / (norm * cfg.scale)),
                             round(dc * distance / (norm * cfg.scale))))
    h, w = mask.shape
    for dr, dc in sorted(offsets - {(0, 0)}):
        if abs(dr) >= h or abs(dc) >= w:
            continue
        start = (slice(max(0, -dr), min(h, h - dr)), slice(max(0, -dc), min(w, w - dc)))
        end = (slice(max(0, dr), min(h, h + dr)), slice(max(0, dc), min(w, w + dc)))
        valid = mask[start] & mask[end]
        if valid.any():
            pairs = quantized[start][valid].astype(np.int32) * cfg.gray_levels + quantized[end][valid]
            matrix = np.bincount(pairs, minlength=cfg.gray_levels**2).reshape((cfg.gray_levels,) * 2)
            matrices.append(matrix + matrix.T)
    if not matrices:
        return [np.nan] * len(_GL_CM)
    stack = np.stack(matrices, axis=-1)[:, :, None, :]
    # Correlation has no denominator for constant marginals.
    varying = (np.count_nonzero(stack.sum(axis=0), axis=0) > 1).ravel()
    return [
        feature.graycoprops(stack, name).mean() if name != "correlation"
        else (feature.graycoprops(stack[..., varying], name).mean() if varying.any() else np.nan)
        for name in _GL_CM
    ]
