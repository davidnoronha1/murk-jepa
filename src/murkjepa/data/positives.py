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


def footprint_positives(ds, q_idx, db_idx, min_iou=0.1) -> list[set[int]]:
    """Database-local matches with positive intersection and IoU >= min_iou.

    SEALOC footprints are convex. Their enclosing circles give a conservative
    neighbor search even when camera altitude and footprint size vary.
    """
    from sklearn.neighbors import NearestNeighbors
    try:
        from shapely.geometry import Polygon
    except ImportError:
        Polygon = None

    if not 0 <= min_iou <= 1:
        raise ValueError("min_iou must be in [0, 1]")

    def signed_area(points):
        x, y = points.T
        return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2

    def geometry(indices):
        by_site = {}
        for pos, i in enumerate(indices):
            points = np.asarray(ds.footprint(int(i)), dtype=float)
            if len(points) and np.array_equal(points[0], points[-1]):
                points = points[:-1]
            if len(points) < 3 or not np.isfinite(points).all():
                continue
            area = signed_area(points)
            if area == 0:
                continue
            center = points.mean(axis=0)
            radius = np.linalg.norm(points - center, axis=1).max()
            polygon = Polygon(points) if Polygon else points if area > 0 else points[::-1]
            if Polygon and not polygon.is_valid:
                continue
            by_site.setdefault(ds.site_id(int(i)), []).append(
                (pos, center, radius, polygon, abs(area)))
        return by_site

    def clipped_area(subject, clip):
        # Sutherland-Hodgman clipping against counterclockwise half planes.
        for start, end in zip(clip, np.roll(clip, -1, axis=0)):
            edge = end - start
            distance = (subject - start) @ np.array([-edge[1], edge[0]])
            inside = distance >= 0
            if inside.all():
                continue
            if not inside.any():
                return 0.
            output = []
            for j, point in enumerate(subject):
                if inside[j] != inside[j-1]:
                    fraction = distance[j-1] / (distance[j-1] - distance[j])
                    output.append(subject[j-1] + fraction * (point - subject[j-1]))
                if inside[j]:
                    output.append(point)
            subject = np.asarray(output)
        return abs(signed_area(subject))

    result = [set() for _ in q_idx]
    database = geometry(db_idx)
    for site, queries in geometry(q_idx).items():
        if site not in database:
            continue
        entries = database[site]
        centers = np.stack([row[1] for row in entries])
        max_radius = max(row[2] for row in entries)
        index = NearestNeighbors(algorithm="kd_tree").fit(centers)
        # Batch the search; reject extra candidates using their individual radii.
        radius = max(row[2] for row in queries) + max_radius
        distances, neighbors = index.radius_neighbors([row[1] for row in queries], radius=radius)
        for (q, _, qr, qp, qa), dist, candidates in zip(queries, distances, neighbors):
            for d, neighbor in zip(dist, candidates):
                pos, _, dr, dp, da = entries[neighbor]
                if d >= qr + dr:
                    continue
                overlap = qp.intersection(dp).area if Polygon else clipped_area(qp, dp)
                if overlap > 0 and overlap >= min_iou * (qa + da - overlap):
                    result[q].add(pos)
    return result
