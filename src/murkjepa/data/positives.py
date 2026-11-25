"""Geometric retrieval labels in database-local coordinates."""

from collections.abc import Sequence

import numpy as np
from sklearn.neighbors import KDTree

from .base import PlaceDataset


def pose_positives(ds: PlaceDataset, q_idx: Sequence[int] | np.ndarray,
                   db_idx: Sequence[int] | np.ndarray, max_dist: float = 5.0,
                   max_yaw_deg: float = 30.0) -> list[set[int]]:
    """Match within each site by planar distance and wrapped heading difference."""
    result: list[set[int]] = [set() for _ in q_idx]
    if not len(q_idx) or not len(db_idx):
        return result

    def geometry(indices: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        poses = np.stack([ds.pose(int(i)) for i in indices])
        sites = np.array([ds.site_id(int(i)) for i in indices])
        return sites, poses[:, :2, 3], np.arctan2(poses[:, 1, 0], poses[:, 0, 0])

    qs, qxy, qyaw = geometry(q_idx)
    ds_sites, dxy, dyaw = geometry(db_idx)
    for site in np.intersect1d(qs, ds_sites):
        queries = np.flatnonzero(qs == site)
        database = np.flatnonzero(ds_sites == site)
        neighbors = KDTree(dxy[database]).query_radius(qxy[queries], r=max_dist)
        for q, local in zip(queries, neighbors):
            candidates = database[local]
            diff = dyaw[candidates] - qyaw[q]
            angle = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
            result[q].update(candidates[angle <= np.deg2rad(max_yaw_deg)].tolist())
    return result
