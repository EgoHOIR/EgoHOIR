from __future__ import annotations

from typing import Any

import numpy as np

from egohoir_eval.eval.core.fair_correspondence import (
    _fail,
    _finite_points,
    sample_surface_pool,
    unit_face_normals,
)


POOL_COUNT = 25_600
LOCAL_RADIUS_M = 0.010


class TriangleMesh:
    """Small validated triangle-mesh view used by the injective assignment."""

    def __init__(self, vertices: Any, faces: Any) -> None:
        value = np.asarray(vertices, dtype=np.float64)
        index = np.asarray(faces, dtype=np.int64)
        if value.ndim != 2 or value.shape[1:] != (3,) or not np.isfinite(value).all():
            _fail("NONFINITE_GEOMETRY", "finite mesh vertices required")
        if index.ndim != 2 or index.shape[1:] != (3,) or np.any(index < 0) or np.any(index >= len(value)):
            _fail("INVALID_MESH_FACES", "valid triangular face indices required")
        if len(index) < 1:
            _fail("INVALID_MESH", "at least one triangle is required")
        self.vertices = value
        self.faces = index
        self.triangles = self.vertices[self.faces]
        cross = np.cross(
            self.triangles[:, 1] - self.triangles[:, 0],
            self.triangles[:, 2] - self.triangles[:, 0],
        )
        lengths = np.linalg.norm(cross, axis=1)
        if not np.isfinite(lengths).all() or float(lengths.sum()) <= 0.0:
            _fail("INVALID_MESH_AREAS", "finite positive total mesh area required")
        self.area_faces = 0.5 * lengths
        self.face_normals = np.divide(
            cross,
            lengths[:, None],
            out=np.zeros_like(cross),
            where=lengths[:, None] > 1e-15,
        )


def closest_point_on_triangles(point: Any, triangles: Any) -> dict[str, np.ndarray]:
    """Exact Euclidean closest point on every closed triangle."""

    query = np.asarray(point, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    if query.shape != (3,) or not np.isfinite(query).all():
        _fail("NONFINITE_GEOMETRY", "one finite 3D query point required")
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or len(tri) < 1 or not np.isfinite(tri).all():
        _fail("NONFINITE_GEOMETRY", "finite triangle mesh required")

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    cross_length = np.linalg.norm(np.cross(ab, ac), axis=1)
    valid_faces = np.isfinite(cross_length) & (cross_length > 1e-15)
    if not np.any(valid_faces):
        _fail("DEGENERATE_FACE_GEOMETRY", "exact point-to-triangle requires a non-degenerate face")
    if not np.all(valid_faces):
        projected = closest_point_on_triangles(point, tri[valid_faces])
        result = np.full((len(tri), 3), np.nan, dtype=np.float64)
        barycentric = np.full((len(tri), 3), np.nan, dtype=np.float64)
        distance = np.full(len(tri), np.inf, dtype=np.float64)
        valid_indices = np.flatnonzero(valid_faces)
        result[valid_indices] = projected["points"]
        barycentric[valid_indices] = projected["barycentric"]
        distance[valid_indices] = projected["distance"]
        return {"points": result, "barycentric": barycentric, "distance": distance}

    ap, bp, cp = query - a, query - b, query - c
    d1 = np.einsum("fi,fi->f", ab, ap)
    d2 = np.einsum("fi,fi->f", ac, ap)
    d3 = np.einsum("fi,fi->f", ab, bp)
    d4 = np.einsum("fi,fi->f", ac, bp)
    d5 = np.einsum("fi,fi->f", ab, cp)
    d6 = np.einsum("fi,fi->f", ac, cp)

    result = np.empty_like(a)
    barycentric = np.empty((len(tri), 3), dtype=np.float64)
    completed = np.zeros(len(tri), dtype=np.bool_)

    vertex_a = (d1 <= 0.0) & (d2 <= 0.0) & ~completed
    result[vertex_a] = a[vertex_a]
    barycentric[vertex_a] = np.array([1.0, 0.0, 0.0])
    completed |= vertex_a

    vertex_b = (d3 >= 0.0) & (d4 <= d3) & ~completed
    result[vertex_b] = b[vertex_b]
    barycentric[vertex_b] = np.array([0.0, 1.0, 0.0])
    completed |= vertex_b

    vertex_c = (d6 >= 0.0) & (d5 <= d6) & ~completed
    result[vertex_c] = c[vertex_c]
    barycentric[vertex_c] = np.array([0.0, 0.0, 1.0])
    completed |= vertex_c

    vc = d1 * d4 - d3 * d2
    edge_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & ~completed
    if np.any(edge_ab):
        denominator = d1[edge_ab] - d3[edge_ab]
        denominator = np.where(denominator == 0.0, 1.0, denominator)
        value = np.clip(d1[edge_ab] / denominator, 0.0, 1.0)
        result[edge_ab] = a[edge_ab] + value[:, None] * ab[edge_ab]
        barycentric[edge_ab] = np.stack((1.0 - value, value, np.zeros_like(value)), axis=1)
        completed |= edge_ab

    vb = d5 * d2 - d1 * d6
    edge_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & ~completed
    if np.any(edge_ac):
        denominator = d2[edge_ac] - d6[edge_ac]
        denominator = np.where(denominator == 0.0, 1.0, denominator)
        value = np.clip(d2[edge_ac] / denominator, 0.0, 1.0)
        result[edge_ac] = a[edge_ac] + value[:, None] * ac[edge_ac]
        barycentric[edge_ac] = np.stack((1.0 - value, np.zeros_like(value), value), axis=1)
        completed |= edge_ac

    va = d3 * d6 - d5 * d4
    edge_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & ~completed
    if np.any(edge_bc):
        denominator = (d4[edge_bc] - d3[edge_bc]) + (d5[edge_bc] - d6[edge_bc])
        denominator = np.where(denominator == 0.0, 1.0, denominator)
        value = np.clip((d4[edge_bc] - d3[edge_bc]) / denominator, 0.0, 1.0)
        result[edge_bc] = b[edge_bc] + value[:, None] * (c[edge_bc] - b[edge_bc])
        barycentric[edge_bc] = np.stack((np.zeros_like(value), 1.0 - value, value), axis=1)
        completed |= edge_bc

    interior = ~completed
    if np.any(interior):
        denominator = va[interior] + vb[interior] + vc[interior]
        denominator = np.where(denominator == 0.0, 1.0, denominator)
        value_b = vb[interior] / denominator
        value_c = vc[interior] / denominator
        result[interior] = a[interior] + value_b[:, None] * ab[interior] + value_c[:, None] * ac[interior]
        barycentric[interior] = np.stack((1.0 - value_b - value_c, value_b, value_c), axis=1)

    distance = np.linalg.norm(result - query[None, :], axis=1)
    if not np.isfinite(result).all() or not np.isfinite(barycentric).all() or not np.isfinite(distance).all():
        _fail("NONFINITE_GEOMETRY", "finite closest-point result required")
    return {"points": result, "barycentric": barycentric, "distance": distance}


def _candidate_identity(face_index: int, barycentric: np.ndarray) -> bytes:
    return int(face_index).to_bytes(8, "little", signed=True) + np.asarray(
        barycentric, dtype=np.float64
    ).tobytes(order="C")


def build_injective_surface_candidates(
    mesh: TriangleMesh,
    star_points: np.ndarray,
    *,
    pool_seed: int,
    pool_count: int = POOL_COUNT,
    local_radius_m: float = LOCAL_RADIUS_M,
) -> dict[str, Any]:
    """Deterministic candidates for the pairing of the exam points: a seeded
    pool on the whole surface, each exam point's exact nearest surface point,
    and its projection on every face within `local_radius_m` of it — without
    duplicates, by (face, barycentric) identity."""

    if isinstance(pool_seed, bool) or not isinstance(pool_seed, int) or pool_seed < 0:
        _fail("INVALID_POOL_SEED", "pool_seed must be a non-negative integer")
    if isinstance(pool_count, bool) or not isinstance(pool_count, int) or pool_count < 1:
        _fail("INVALID_POINT_COUNT", "pool_count must be a positive integer")
    if (
        isinstance(local_radius_m, bool)
        or not isinstance(local_radius_m, (int, float))
        or not np.isfinite(float(local_radius_m))
        or float(local_radius_m) <= 0.0
    ):
        _fail("INVALID_LOCAL_RADIUS", "local_radius_m must be positive and finite")
    stars = _finite_points(star_points, "star_points", len(star_points))
    pool = sample_surface_pool(mesh, pool_count, pool_seed)
    points: list[np.ndarray] = []
    faces: list[int] = []
    barycentric: list[np.ndarray] = []
    identities: set[bytes] = set()

    for index in range(pool_count):
        identity = _candidate_identity(int(pool["face_index"][index]), pool["barycentric"][index])
        if identity in identities:
            continue
        identities.add(identity)
        points.append(pool["points"][index])
        faces.append(int(pool["face_index"][index]))
        barycentric.append(pool["barycentric"][index])

    # the distance of each exam point to its nearest surface point: the floor no pairing may undercut
    exact_nearest_distance = np.empty(len(stars), dtype=np.float64)
    for star_index, star in enumerate(stars):
        projected = closest_point_on_triangles(star, mesh.triangles)
        nearest_index = int(np.argmin(projected["distance"]))
        exact_nearest_distance[star_index] = float(projected["distance"][nearest_index])
        identity = _candidate_identity(nearest_index, projected["barycentric"][nearest_index])
        if identity not in identities:
            identities.add(identity)
            points.append(projected["points"][nearest_index])
            faces.append(nearest_index)
            barycentric.append(projected["barycentric"][nearest_index])

        for face_index in np.flatnonzero(projected["distance"] <= float(local_radius_m)):
            face_index = int(face_index)
            if face_index == nearest_index:
                continue
            identity = _candidate_identity(face_index, projected["barycentric"][face_index])
            if identity in identities:
                continue
            identities.add(identity)
            points.append(projected["points"][face_index])
            faces.append(face_index)
            barycentric.append(projected["barycentric"][face_index])

    candidate_points = _finite_points(np.asarray(points, dtype=np.float64), "candidates", len(points))
    candidate_faces = np.asarray(faces, dtype=np.int64)
    candidate_barycentric = np.asarray(barycentric, dtype=np.float64)
    if (
        candidate_faces.ndim != 1
        or len(candidate_faces) != len(candidate_points)
        or candidate_barycentric.shape != (len(candidate_points), 3)
        or np.any(candidate_faces < 0)
        or np.any(candidate_faces >= len(mesh.faces))
    ):
        _fail("INVALID_CANDIDATE_GEOMETRY", "candidate face/barycentric identity required")
    return {
        "points": candidate_points,
        "face_index": candidate_faces,
        "barycentric": candidate_barycentric,
        "exact_nearest_distance": exact_nearest_distance,
    }


def _solve_assignment(
    star_points: np.ndarray,
    candidate_points: np.ndarray,
    star_normals: np.ndarray,
    candidate_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One candidate per exam point, no candidate paired twice, at the least
    total distance; a pairing of oppositely facing normals costs infinity,
    unless an exam point would otherwise have no candidate at all. Returns the
    candidate index of every exam point, and the distance of each pairing."""
    from scipy import optimize

    distances = np.linalg.norm(star_points[:, None, :] - candidate_points[None, :, :], axis=-1)
    nearest = np.argmin(distances, axis=1)
    nearest_dots = np.einsum("ij,ij->i", star_normals, candidate_normals[nearest])
    legal = int(np.count_nonzero(nearest_dots >= 0.0))
    # the method surface may face the other way from the reference: the normals
    # of its candidates are flipped when that is what most nearest pairs say
    flip = bool(legal < len(nearest_dots) - legal)
    aligned_normals = -candidate_normals if flip else candidate_normals
    dots = star_normals @ aligned_normals.T
    illegal = dots < 0.0
    fallback_rows = np.flatnonzero(illegal.all(axis=1))
    cost = np.where(illegal, np.inf, distances)
    if len(fallback_rows):
        cost[fallback_rows] = distances[fallback_rows]
    if not np.isfinite(cost).any(axis=1).all():
        _fail("ASSIGNMENT_INFEASIBLE", "guard fallback must leave every row a finite candidate")
    rows, columns = optimize.linear_sum_assignment(cost)
    if rows.tolist() != list(range(len(star_points))):
        _fail("ASSIGNMENT_INCOMPLETE", "every exam point requires exactly one pairing")
    if len(set(int(value) for value in columns)) != len(columns):
        _fail("ASSIGNMENT_NOT_ONE_TO_ONE", "distinct exam points paired the same candidate")
    return columns, cost[rows, columns]


def assign_injective_surface(
    star_points: np.ndarray,
    star_normals: np.ndarray,
    mesh: TriangleMesh,
    *,
    pool_seed: int,
    pool_count: int = POOL_COUNT,
    local_radius_m: float = LOCAL_RADIUS_M,
) -> dict[str, Any]:
    """Pair every exam point with a point of its own on `mesh`: where each one
    lands, as a face and barycentric coordinates of the mesh's own frame."""
    stars = _finite_points(star_points, "star_points", len(star_points))
    candidates = build_injective_surface_candidates(
        mesh,
        stars,
        pool_count=pool_count,
        pool_seed=pool_seed,
        local_radius_m=local_radius_m,
    )
    candidate_normals = unit_face_normals(mesh, candidates["face_index"])
    columns, assigned_cost = _solve_assignment(stars, candidates["points"], star_normals, candidate_normals)
    # a pairing may sit farther from its exam point than the nearest surface point does (it has to
    # be the exam point's own), never nearer
    if np.any(assigned_cost - candidates["exact_nearest_distance"] < -1e-12):
        _fail("INJECTIVE_LOWER_BOUND_VIOLATION", "assigned cost may not be below exact nearest cost")
    return {
        "selected_face_index": candidates["face_index"][columns],
        "selected_barycentric": candidates["barycentric"][columns],
    }
