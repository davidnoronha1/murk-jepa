"""Backprojection in the original left camera's optical coordinate system."""

from pathlib import Path

import cv2
import numpy as np


def backproject(depth, intrinsics, rgb=None, valid=None, undistort=True):
    depth = np.asarray(depth)
    if depth.shape != (intrinsics["H"], intrinsics["W"]):
        raise ValueError("Depth resolution must match the calibrated image")
    mask = np.isfinite(depth) & (depth > 0)
    if valid is not None:
        if np.shape(valid) != depth.shape:
            raise ValueError("Validity mask must have the depth resolution")
        mask &= np.asarray(valid, dtype=bool)
    y, x = np.nonzero(mask)
    z = depth[y, x].astype(np.float32)
    xy = np.column_stack((x, y)).astype(np.float32)
    fx, fy, cx, cy = (intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
    if undistort and len(z):
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=np.float64)
        xy = cv2.undistortPoints(xy[:, None], K, np.asarray(intrinsics["dist"], dtype=float))[:, 0]
    else:
        xy -= [cx, cy]
        xy /= [fx, fy]
    points = np.column_stack((xy * z[:, None], z))
    if rgb is None:
        colors = np.full(points.shape, 255, np.uint8)
    else:
        rgb = np.asarray(rgb)
        if rgb.shape != (3, *depth.shape) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 CHW RGB at depth resolution")
        colors = rgb[:, y, x].T
    return points, colors


def write_ply(path, points, colors):
    points, colors = np.asarray(points), np.asarray(colors)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape != colors.shape:
        raise ValueError("Expected matching N x 3 points and colors")
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    vertices = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    vertices["xyz"], vertices["rgb"] = points, colors
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
