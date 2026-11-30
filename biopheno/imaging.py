"""Image operations shared by manifest extraction and the legacy instance adapter."""

import numpy as np


def _to_luma(image: np.ndarray) -> np.ndarray:
    """转 ITU-R 601 亮度作为 appearance 输入通道（Spec §6-Stage1-2）；已是二维则原样返回。"""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[..., 0]
    rgb = image[..., :3].astype(np.float64)
    luma = rgb @ np.array([0.299, 0.587, 0.114])
    if image.dtype == np.uint8:
        return np.clip(np.rint(luma), 0, 255).astype(np.uint8)
    return luma


def _place(labels: np.ndarray, dy: int, dx: int, shape: tuple[int, int]) -> np.ndarray:
    """把 labels 平移到 shape 大小的全零画布上，偏移 (dy, dx)；越界部分直接裁掉。"""
    out = np.zeros(shape, dtype=labels.dtype)
    h, w = labels.shape
    # 源窗口与目标窗口的重叠区域（dy>0 表示向下移，dy<0 表示裁掉上面几行）
    src_r0, dst_r0 = max(0, -dy), max(0, dy)
    src_c0, dst_c0 = max(0, -dx), max(0, dx)
    n_r = min(h - src_r0, shape[0] - dst_r0)
    n_c = min(w - src_c0, shape[1] - dst_c0)
    if n_r > 0 and n_c > 0:
        out[dst_r0 : dst_r0 + n_r, dst_c0 : dst_c0 + n_c] = labels[src_r0 : src_r0 + n_r, src_c0 : src_c0 + n_c]
    return out


def _resample_closed(contour: np.ndarray, n_points: int) -> np.ndarray:
    """把 (n,2) 轮廓按弧长等间距重采样成 n_points 个闭合点（不重复首尾点）。"""
    pts = np.asarray(contour, dtype=np.float64)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])  # find_contours 对贴边实例不给闭合折线，这里显式闭合
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 0:  # 所有点重合的退化轮廓
        return np.repeat(pts[:1], n_points, axis=0)
    targets = np.linspace(0.0, total, n_points, endpoint=False)
    return np.column_stack([np.interp(targets, s, pts[:, axis]) for axis in (0, 1)])
