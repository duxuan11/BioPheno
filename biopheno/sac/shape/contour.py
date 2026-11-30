"""Outer contour roughness, curvature and defects."""

import cv2
import numpy as np
from scipy import ndimage as ndi

from biopheno.imaging import _resample_closed
from ..feature_registry import record_features
from ..operators.statistics import mean_std


def record_contour(values, mask, cfg):
    scale = cfg.scale
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5 or cv2.contourArea(contour) == 0:
        return
    x, y = contour[:, 0].T
    x, y = _resample_closed(np.column_stack((x, y)), cfg.contour_samples).T
    xy = np.stack((x, y), axis=1)
    smooth = ndi.gaussian_filter1d(xy, cfg.contour_smoothing, axis=0, mode="wrap")
    forward = np.roll(smooth, -1, axis=0)
    backward = np.roll(smooth, 1, axis=0)
    velocity = (forward - backward) / 2
    acceleration = forward - 2 * smooth + backward
    speed = np.linalg.norm(velocity, axis=1)
    valid = speed > np.finfo(float).eps
    cross = velocity[:, 0] * acceleration[:, 1] - velocity[:, 1] * acceleration[:, 0]
    curvature = np.abs(cross[valid]) / speed[valid]**3 / scale
    roughness = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum()
    roughness = roughness / np.linalg.norm(forward - smooth, axis=1).sum() - 1
    hull = cv2.convexHull(contour, returnPoints=False)
    try:
        defects = cv2.convexityDefects(contour, hull) if len(hull) >= 3 else None
    except cv2.error:
        record_features(values, "S.contour", (roughness, *mean_std(curvature), np.nan, np.nan))
        return
    depths = defects.reshape(-1, 4)[:, 3] / 256 if defects is not None else np.empty(0)
    depths = depths[depths >= cfg.defect_depth_px]
    record_features(values, "S.contour", (
        roughness, *mean_std(curvature), len(depths),
        depths.mean() * scale if depths.size else np.nan,
    ))
