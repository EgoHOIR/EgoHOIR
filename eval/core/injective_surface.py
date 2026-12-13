from __future__ import annotations

import math
from typing import Any

import numpy as np

from eval.core.fair_correspondence import (
    POOL_SAMPLER,
    FairCorrespondenceError,
    _fail,
    sample_surface_pool,
    unit_face_normals,
)


CONTRACT = "gt_fair_injective_surface"
EXACT_SURFACE_ALGORITHM = "point_to_triangle_exact_v1"
CANDIDATE_ALGORITHM = "full_pool_exact_local_triangle_projection_v1"
ASSIGNMENT_ALGORITHM = "rectangular_hungarian_full_pairing_v1"
SOLVER = "scipy.optimize.linear_sum_assignment"
POOL_COUNT = 25_600
LOCAL_RADIUS_M = 0.010
NEAR_DUPLICATE_RADIUS_M = 0.000001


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


def _finite_points(value: Any, path: str, count: int) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape != (count, 3) or not np.isfinite(points).all():
        _fail("NONFINITE_GEOMETRY", f"{path}: {count} finite 3D points required")
    return points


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


def exact_nearest_surface(point: Any, mesh: TriangleMesh) -> dict[str, Any]:
    """Unconstrained exact nearest point on a mesh surface."""

    projected = closest_point_on_triangles(point, mesh.triangles)
    index = int(np.argmin(projected["distance"]))
    return {
        "point": projected["points"][index],
        "face_index": index,
        "barycentric": projected["barycentric"][index],
        "distance_m": float(projected["distance"][index]),
    }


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
    """Build deterministic full-pool plus exact/local-surface candidates."""

    if isinstance(pool_seed, bool) or not isinstance(pool_seed, int) or pool_seed < 0:
        _fail("INVALID_POOL_SEED", "pool_seed must be a non-negative integer")
    if isinstance(pool_count, bool) or not isinstance(pool_count, int) or pool_count < 1:
        _fail("INVALID_POINT_COUNT", "pool_count must be a positive integer")
    if (
        isinstance(local_radius_m, bool)
        or not isinstance(local_radius_m, (int, float))
        or not math.isfinite(float(local_radius_m))
        or float(local_radius_m) <= 0.0
    ):
        _fail("INVALID_LOCAL_RADIUS", "local_radius_m must be positive and finite")
    stars = _finite_points(star_points, "star_points", len(star_points))
    pool = sample_surface_pool(mesh, pool_count, pool_seed)
    points: list[np.ndarray] = []
    faces: list[int] = []
    barycentric: list[np.ndarray] = []
    sources: list[str] = []
    identities: set[bytes] = set()

    for index in range(pool_count):
        identity = _candidate_identity(int(pool["face_index"][index]), pool["barycentric"][index])
        if identity in identities:
            continue
        identities.add(identity)
        points.append(pool["points"][index])
        faces.append(int(pool["face_index"][index]))
        barycentric.append(pool["barycentric"][index])
        sources.append("full_pool")

    exact_nearest: list[dict[str, Any]] = []
    local_projection_count = 0
    for star_index, star in enumerate(stars):
        projected = closest_point_on_triangles(star, mesh.triangles)
        nearest_index = int(np.argmin(projected["distance"]))
        nearest = {
            "point": projected["points"][nearest_index],
            "face_index": nearest_index,
            "barycentric": projected["barycentric"][nearest_index],
            "distance_m": float(projected["distance"][nearest_index]),
        }
        exact_nearest.append(nearest)
        identity = _candidate_identity(nearest_index, nearest["barycentric"])
        if identity not in identities:
            identities.add(identity)
            points.append(nearest["point"])
            faces.append(nearest_index)
            barycentric.append(nearest["barycentric"])
            sources.append(f"exact_nearest:{star_index:04d}")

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
            sources.append(f"triangle_projection:{star_index:04d}:{face_index}")
            local_projection_count += 1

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
        "sources": sources,
        "exact_nearest": exact_nearest,
        "evidence": {
            "contract": CONTRACT,
            "algorithm": CANDIDATE_ALGORITHM,
            "exact_algorithm": EXACT_SURFACE_ALGORITHM,
            "pool_algorithm": POOL_SAMPLER,
            "pool_count": int(pool_count),
            "pool_seed": int(pool_seed),
            "local_radius_m": float(local_radius_m),
            "candidate_count": int(len(candidate_points)),
            "unique_full_pool_count": int(sum(source == "full_pool" for source in sources)),
            "exact_nearest_count": int(len(exact_nearest)),
            "local_projection_count": int(local_projection_count),
            "deduplicate_bit_exact_face_barycentric": True,
        },
    }


def selected_point_diagnostics(points: np.ndarray) -> dict[str, Any]:
    """Spacing and duplicate diagnostics for selected paired points."""

    value = _finite_points(points, "selected_points", len(points))
    if len(value) < 2:
        return {
            "pair_count": 0,
            "min_pairwise_distance_m": None,
            "exact_duplicate_point_count": 0,
            "near_duplicate_count": 0,
            "near_duplicate_radius_m": NEAR_DUPLICATE_RADIUS_M,
        }
    pairwise = np.linalg.norm(value[:, None, :] - value[None, :, :], axis=-1)[
        np.triu_indices(len(value), k=1)
    ]
    return {
        "pair_count": int(len(pairwise)),
        "min_pairwise_distance_m": float(pairwise.min()),
        "max_pairwise_distance_m": float(pairwise.max()),
        "exact_duplicate_point_count": int(np.count_nonzero(pairwise == 0.0)),
        "near_duplicate_count": int(np.count_nonzero(pairwise <= NEAR_DUPLICATE_RADIUS_M)),
        "near_duplicate_radius_m": NEAR_DUPLICATE_RADIUS_M,
    }


def _solve_assignment(
    star_points: np.ndarray,
    candidate_points: np.ndarray,
    star_normals: np.ndarray,
    candidate_normals: np.ndarray,
) -> dict[str, Any]:
    import scipy
    from scipy import optimize

    distances = np.linalg.norm(star_points[:, None, :] - candidate_points[None, :, :], axis=-1)
    nearest = np.argmin(distances, axis=1)
    nearest_dots = np.einsum("ij,ij->i", star_normals, candidate_normals[nearest])
    legal = int(np.count_nonzero(nearest_dots >= 0.0))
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
    selected_cost = cost[rows, columns]
    finite = cost[np.isfinite(cost)]
    return {
        "candidate_indices": np.asarray(columns, dtype=np.int64),
        "pairing_cost": selected_cost,
        "evidence": {
            "algorithm": ASSIGNMENT_ALGORITHM,
            "solver": SOLVER,
            "solver_version": str(scipy.__version__),
            "full_pairing": True,
            "dropped_point_count": 0,
            "exact_tie_count": int(len(finite) - np.unique(finite).size),
            "guard": {
                "policy": "normal_consistency_global_majority_v1",
                "nearest_pair_count": int(len(nearest_dots)),
                "nearest_pair_legal_count": legal,
                "global_flip_applied": flip,
                "majority_margin": abs(legal - (len(nearest_dots) - legal)),
                "fallback_count": int(len(fallback_rows)),
                "fallback_rows": [int(value) for value in fallback_rows],
                "illegal_pair_count": int(np.count_nonzero(illegal)),
            },
        },
    }


def assign_injective_surface(
    star_points: np.ndarray,
    star_normals: np.ndarray,
    mesh: TriangleMesh,
    *,
    pool_seed: int,
    pool_count: int = POOL_COUNT,
    local_radius_m: float = LOCAL_RADIUS_M,
) -> dict[str, Any]:
    """Build exact/local candidates and solve the injective assignment."""

    stars = _finite_points(star_points, "star_points", len(star_points))
    candidates = build_injective_surface_candidates(
        mesh,
        stars,
        pool_count=pool_count,
        pool_seed=pool_seed,
        local_radius_m=local_radius_m,
    )
    candidate_normals = unit_face_normals(mesh, candidates["face_index"])
    assignment = _solve_assignment(stars, candidates["points"], star_normals, candidate_normals)
    selected_indices = assignment["candidate_indices"]
    selected_points = candidates["points"][selected_indices]
    exact = candidates["exact_nearest"]
    assigned_cost = np.asarray(assignment["pairing_cost"], dtype=np.float64)
    exact_cost = np.asarray([item["distance_m"] for item in exact], dtype=np.float64)
    uniqueness = assigned_cost - exact_cost
    if np.any(uniqueness < -1e-12):
        _fail("INJECTIVE_LOWER_BOUND_VIOLATION", "assigned cost may not be below exact nearest cost")
    uniqueness = np.maximum(uniqueness, 0.0)
    selected_faces = candidates["face_index"][selected_indices]
    exact_faces = [int(item["face_index"]) for item in exact]
    return {
        "selected_indices": selected_indices,
        "selected_points": selected_points,
        "selected_face_index": selected_faces,
        "selected_barycentric": candidates["barycentric"][selected_indices],
        "selected_sources": [candidates["sources"][int(index)] for index in selected_indices],
        "exact_nearest": exact,
        "assignment": assignment,
        "candidate_evidence": candidates["evidence"],
        "diagnostics": {
            "assigned_residual_m": {
                "mean": float(assigned_cost.mean()),
                "median": float(np.median(assigned_cost)),
                "p95": float(np.percentile(assigned_cost, 95)),
                "max": float(assigned_cost.max()),
            },
            "exact_nearest_lower_bound_m": {
                "mean": float(exact_cost.mean()),
                "median": float(np.median(exact_cost)),
                "p95": float(np.percentile(exact_cost, 95)),
                "max": float(exact_cost.max()),
            },
            "uniqueness_cost_m": {
                "mean": float(uniqueness.mean()),
                "median": float(np.median(uniqueness)),
                "p95": float(np.percentile(uniqueness, 95)),
                "max": float(uniqueness.max()),
            },
            "selected_point_spacing": selected_point_diagnostics(selected_points),
            "selected_same_face_count": int(len(selected_faces) - np.unique(selected_faces).size),
            "exact_nearest_same_face_count": int(len(exact_faces) - len(set(exact_faces))),
        },
    }


__all__ = [
    "ASSIGNMENT_ALGORITHM",
    "CANDIDATE_ALGORITHM",
    "CONTRACT",
    "EXACT_SURFACE_ALGORITHM",
    "FairCorrespondenceError",
    "TriangleMesh",
    "assign_injective_surface",
    "build_injective_surface_candidates",
    "closest_point_on_triangles",
    "exact_nearest_surface",
    "selected_point_diagnostics",
]
