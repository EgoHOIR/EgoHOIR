from __future__ import annotations

import math
from typing import Any

import numpy as np


POOL_SAMPLER = "triangle_area_barycentric_numpy_pcg64_v1"
FPS_SAMPLER = "surface_pool_fps_v1"
MIN_POOL_MULTIPLIER = 16


class FairCorrespondenceError(ValueError):
    """Typed fail-closed fair-correspondence contract error."""

    def __init__(self, code: str, message: str, status: str = "BLOCKED") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.status = status


def _fail(code: str, message: str, status: str = "BLOCKED") -> None:
    raise FairCorrespondenceError(code, message, status)


def _finite_points(value: Any, path: str, count: int) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape != (count, 3) or not np.isfinite(points).all():
        _fail("NONFINITE_GEOMETRY", f"{path}: {count} finite 3D points required")
    return points


def sample_surface_pool(mesh: Any, count: int, seed: int) -> dict[str, Any]:
    """Deterministic area-weighted barycentric pool (same family as the
    accepted registration streams)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        _fail("INVALID_POINT_COUNT", "count must be a positive integer")
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if areas.shape != (len(mesh.faces),) or not np.isfinite(areas).all() or float(areas.sum()) <= 0.0:
        _fail("INVALID_MESH_AREAS", "mesh has invalid face areas")
    rng = np.random.default_rng(seed)
    total = float(areas.sum())
    face_indices = np.searchsorted(np.cumsum(areas), rng.random(count) * total, side="right")
    face_indices = np.minimum(face_indices, len(areas) - 1)
    first = np.sqrt(rng.random(count))
    second = rng.random(count)
    barycentric = np.stack((1.0 - first, first * (1.0 - second), first * second), axis=1)
    triangles = np.asarray(mesh.triangles, dtype=np.float64)[face_indices]
    points = np.einsum("ni,nij->nj", barycentric, triangles)
    _finite_points(points, "pool", count)
    return {
        "points": points,
        "face_index": face_indices.astype(np.int64),
        "barycentric": barycentric,
        "algorithm": POOL_SAMPLER,
        "seed": int(seed),
        "count": int(count),
    }


def farthest_point_selection(points: np.ndarray, count: int) -> list[int]:
    """Deterministic greedy FPS: first point nearest the pool centroid,
    then max-min distance; exact ties resolve to the smallest index."""
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[1:] != (3,) or not np.isfinite(value).all():
        _fail("NONFINITE_GEOMETRY", "finite 3D pool required")
    total = len(value)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= total:
        _fail("INVALID_POINT_COUNT", f"count must be within [1, {total}]")
    centroid = value.mean(axis=0)
    selected: list[int] = []
    min_distance = np.full(total, -1.0, dtype=np.float64)
    first = int(np.argmin(np.linalg.norm(value - centroid, axis=1)))
    selected.append(first)
    min_distance = np.linalg.norm(value - value[first], axis=1)
    min_distance[first] = -1.0
    while len(selected) < count:
        chosen = int(np.argmax(min_distance))
        selected.append(chosen)
        distance = np.linalg.norm(value - value[chosen], axis=1)
        min_distance = np.minimum(min_distance, distance)
        min_distance[chosen] = -1.0
    return selected


def sample_fps_surface(mesh: Any, count: int, seed: int, pool_multiplier: int) -> dict[str, Any]:
    """Deterministic uniform surface sample: seeded area-weighted pool
    followed by FPS, normalized to ascending pool index order."""
    if isinstance(pool_multiplier, bool) or not isinstance(pool_multiplier, int) or pool_multiplier < MIN_POOL_MULTIPLIER:
        _fail("INVALID_POOL_MULTIPLIER", f"pool_multiplier must be >= {MIN_POOL_MULTIPLIER}")
    pool = sample_surface_pool(mesh, count * pool_multiplier, seed)
    order = farthest_point_selection(pool["points"], count)
    chosen = sorted(order)
    return {
        "points": pool["points"][chosen],
        "face_index": pool["face_index"][chosen],
        "barycentric": pool["barycentric"][chosen],
        "pool_indices": [int(index) for index in chosen],
        "pool_size": int(pool["count"]),
        "pool_selection_order": [int(index) for index in order],
        "algorithm": FPS_SAMPLER,
        "pool_algorithm": POOL_SAMPLER,
        "seed": int(seed),
        "count": int(count),
        "pool_multiplier": int(pool_multiplier),
    }


def unit_face_normals(mesh: Any, face_index: np.ndarray) -> np.ndarray:
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    index = np.asarray(face_index, dtype=np.int64)
    if normals.shape[1:] != (3,) or index.ndim != 1 or np.any(index < 0) or np.any(index >= len(normals)):
        _fail("INVALID_FACE_NORMALS", "face normals for the sampled faces required")
    selected = normals[index]
    lengths = np.linalg.norm(selected, axis=1)
    if not np.isfinite(selected).all() or np.any(lengths <= 1e-12):
        _fail("DEGENERATE_FACE_NORMALS", "unit normals require non-degenerate faces")
    return selected / lengths[:, None]
