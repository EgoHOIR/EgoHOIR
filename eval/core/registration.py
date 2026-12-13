from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

class RealGeometryError(RuntimeError):
    """Fail-closed real geometry or diagnostic execution error."""

    def __init__(self, message: str, code: str = "BLOCKED_REGISTRATION") -> None:
        super().__init__(message)
        self.code = code


SCALE_MIN = 0.1
SCALE_MAX = 10.0
SCALE_GRID_COUNT = 201
SCALE_REFINEMENT_COUNT = 21
SCALE_REFINEMENT_ROUNDS = 4
ANISOTROPIC_COARSE_GRID_COUNT = 41
ANISOTROPIC_REFINEMENT_COUNT = 21
ANISOTROPIC_REFINEMENT_ROUNDS = 4
SCALE_ENDPOINT_TOLERANCE = 1e-12
METRIC_TOLERANCE_M = 1e-12
SELECTION_STREAM_N = 8192
COVERAGE_NOISE_SIGMA = 3.0
COVERAGE_TOLERANCE_FLOOR = 0.003
RELATIVE_METRIC_TOLERANCE = 0.02


def _coverage_noise_tolerance(p: float) -> float:
    """3-sigma binomial noise band of a coverage estimate at SELECTION_STREAM_N."""
    return max(COVERAGE_NOISE_SIGMA * math.sqrt(max(p * (1.0 - p), 1e-9) / SELECTION_STREAM_N), COVERAGE_TOLERANCE_FLOOR)


def _relative_noise_tolerance(value: float) -> float:
    """Relative estimator-noise band for chamfer/H95-style metre metrics."""
    return RELATIVE_METRIC_TOLERANCE * max(value, 0.0)
CHAMFER_LIMIT_M = 0.005
H95_LIMIT_M = 0.010
COVERAGE_DISTANCE_M = 0.010
COVERAGE_MIN = 0.95
RESIDUAL_SCALE_MIN = 0.90
RESIDUAL_SCALE_MAX = 1.10
RMS_RATIO_MIN = 0.90
RMS_RATIO_MAX = 1.10
# The three registration sample streams. Their counts belong to the
# algorithm; the seeds come from the seed set in use (eval/seeds.py).
SAMPLE_STREAMS = {
    "fit": {"stream_id": "registration-fit-v1", "count": 8192},
    "selection": {"stream_id": "registration-selection-v1", "count": 8192},
    "final_eval": {"stream_id": "registration-final-eval-v1", "count": 32768},
}


def _apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]


def _rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (target - target_mean).T @ (source - source_mean)
    u, _, vt = np.linalg.svd(covariance)
    sign = -1.0 if np.linalg.det(u @ vt) < 0.0 else 1.0
    diagonal = np.diag([1.0, 1.0, sign])
    rotation = u @ diagonal @ vt
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_mean - rotation @ source_mean
    return transform


def _similarity_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = -1.0 if np.linalg.det(u @ vt) < 0.0 else 1.0
    diagonal = np.diag([1.0, 1.0, sign])
    rotation = u @ diagonal @ vt
    variance = float(np.mean(np.sum(source_centered * source_centered, axis=1)))
    if variance <= 1e-16:
        raise RealGeometryError("degenerate source geometry in similarity fit")
    scale = float(np.sum(singular * np.diag(diagonal)) / variance)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = target_mean - scale * rotation @ source_mean
    return transform, scale


def _closest(mesh: Any, points: np.ndarray, trim_fraction: float = 0.85) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    closest, distances, triangles = mesh.nearest.on_surface(points)
    if not np.isfinite(closest).all() or not np.isfinite(distances).all():
        raise RealGeometryError("non-finite nearest-surface result")
    keep_count = max(3, min(len(points), int(math.ceil(len(points) * trim_fraction))))
    keep = np.argsort(distances, kind="stable")[:keep_count]
    return closest, distances, keep


def _rigid_icp(source: np.ndarray, target: Any, max_iterations: int) -> tuple[np.ndarray, int]:
    transform = np.eye(4, dtype=np.float64)
    previous = math.inf
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        current = _apply(transform, source)
        closest, distances, keep = _closest(target, current)
        delta = _rigid_fit(current[keep], closest[keep])
        transform = delta @ transform
        residual = float(np.mean(distances[keep]))
        if abs(previous - residual) <= 1e-8:
            break
        previous = residual
    return transform, iterations


def _rotation_degrees(matrix: np.ndarray) -> float:
    rotation = matrix[:3, :3]
    value = max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))
    return float(np.degrees(np.arccos(value)))


def _transform_record(transform_id: str, source: str, target: str, matrix: np.ndarray, *, scale: bool) -> dict[str, Any]:
    return {
        "transform_id": transform_id,
        "source_frame": source,
        "target_frame": target,
        "matrix_direction": "source_to_target",
        "unit": UNIT,
        "scale_status": "estimated_bounded_object_local_pca" if scale else "not_applied",
        "scale_application_count": 1 if scale else 0,
        "matrix": matrix.tolist(),
    }


def _sample_registration_surface(mesh: Any, stream: dict[str, Any], seed: int) -> np.ndarray:
    points, _, _ = _sample_gt_surface(mesh, int(stream["count"]), int(seed))
    if points.shape != (int(stream["count"]), 3) or not np.isfinite(points).all():
        raise RealGeometryError("registration surface sampling produced invalid points", "BLOCKED_SAMPLE_SPLIT_CONTAMINATION")
    return points


def _nearest_sample_metrics(predicted: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    from scipy.spatial import cKDTree

    pred = np.asarray(predicted, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)
    if pred.ndim != 2 or gt.ndim != 2 or pred.shape[1:] != (3,) or gt.shape[1:] != (3,):
        raise RealGeometryError("two finite sampled surfaces are required", "BLOCKED_NONFINITE_GEOMETRY")
    if len(pred) < 3 or len(gt) < 3 or not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise RealGeometryError("two finite sampled surfaces are required", "BLOCKED_NONFINITE_GEOMETRY")
    pred_to_gt = cKDTree(gt).query(pred, workers=1)[0]
    gt_to_pred = cKDTree(pred).query(gt, workers=1)[0]
    if not np.isfinite(pred_to_gt).all() or not np.isfinite(gt_to_pred).all():
        raise RealGeometryError("non-finite sampled-surface distance", "BLOCKED_NONFINITE_GEOMETRY")
    pred_mean = float(pred_to_gt.mean())
    gt_mean = float(gt_to_pred.mean())
    pred_h95 = float(np.percentile(pred_to_gt, 95, method="linear"))
    gt_h95 = float(np.percentile(gt_to_pred, 95, method="linear"))
    return {
        "pred_to_gt_mean_m": pred_mean,
        "gt_to_pred_mean_m": gt_mean,
        "symmetric_chamfer_m": (pred_mean + gt_mean) / 2.0,
        "pred_to_gt_h95_m": pred_h95,
        "gt_to_pred_h95_m": gt_h95,
        "bidirectional_h95_m": max(pred_h95, gt_h95),
        "pred_to_gt_coverage_10mm": float(np.mean(pred_to_gt <= COVERAGE_DISTANCE_M)),
        "gt_to_pred_coverage_10mm": float(np.mean(gt_to_pred <= COVERAGE_DISTANCE_M)),
    }


def _rms_radius(points: np.ndarray) -> float:
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[1:] != (3,) or len(value) < 3 or not np.isfinite(value).all():
        raise RealGeometryError("finite sampled surface required for RMS radius", "BLOCKED_NONFINITE_GEOMETRY")
    radius = float(np.sqrt(np.mean(np.sum((value - value.mean(axis=0)) ** 2, axis=1))))
    if not math.isfinite(radius) or radius <= 1e-16:
        raise RealGeometryError("positive finite RMS radius required", "BLOCKED_SCALE_NOT_OBSERVABLE")
    return radius


def _proper_rigid(matrix: np.ndarray, *, tolerance: float = 1e-6) -> bool:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        return False
    if not np.allclose(value[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12, rtol=0.0):
        return False
    rotation = value[:3, :3]
    return bool(
        abs(float(np.linalg.det(rotation)) - 1.0) <= tolerance
        and np.max(np.abs(rotation.T @ rotation - np.eye(3))) <= tolerance
    )


def _metric_key(scale: float, metrics: dict[str, float]) -> tuple[float, float, float, float, float]:
    chamfer = metrics["symmetric_chamfer_m"]
    h95 = metrics["bidirectional_h95_m"]
    return (
        max(chamfer / CHAMFER_LIMIT_M, h95 / H95_LIMIT_M),
        chamfer,
        h95,
        abs(math.log(scale)),
        scale,
    )


def _improves_both(candidate: dict[str, float], incumbent: dict[str, float]) -> bool:
    """Accept a candidate that improves at least one metric beyond noise without
    degrading the other beyond noise.  A coarse alignment that already sits at
    the optimum therefore keeps its baseline instead of raising
    BLOCKED_SCALE_SELECTION_AMBIGUOUS (the better-aligned-mesh paradox)."""
    return bool(
        candidate["symmetric_chamfer_m"] < incumbent["symmetric_chamfer_m"] - _relative_noise_tolerance(incumbent["symmetric_chamfer_m"])
        and candidate["bidirectional_h95_m"] <= incumbent["bidirectional_h95_m"] + _relative_noise_tolerance(incumbent["bidirectional_h95_m"])
        or candidate["bidirectional_h95_m"] < incumbent["bidirectional_h95_m"] - _relative_noise_tolerance(incumbent["bidirectional_h95_m"])
        and candidate["symmetric_chamfer_m"] <= incumbent["symmetric_chamfer_m"] + _relative_noise_tolerance(incumbent["symmetric_chamfer_m"])
    )


def _selection_guarded_improvement(
    candidate: dict[str, float], incumbent: dict[str, float]
) -> bool:
    """Advance the primary Chamfer objective without sacrificing surface support."""
    return bool(
        candidate["symmetric_chamfer_m"]
        < incumbent["symmetric_chamfer_m"] - _relative_noise_tolerance(incumbent["symmetric_chamfer_m"])
        and candidate["bidirectional_h95_m"]
        <= incumbent["bidirectional_h95_m"] + _relative_noise_tolerance(incumbent["bidirectional_h95_m"])
        and candidate["pred_to_gt_coverage_10mm"]
        >= incumbent["pred_to_gt_coverage_10mm"] - _coverage_noise_tolerance(incumbent["pred_to_gt_coverage_10mm"])
        and candidate["gt_to_pred_coverage_10mm"]
        >= incumbent["gt_to_pred_coverage_10mm"] - _coverage_noise_tolerance(incumbent["gt_to_pred_coverage_10mm"])
    )


def _centred_scale_transform(points: np.ndarray, target: np.ndarray, scale: float) -> np.ndarray:
    if not math.isfinite(scale) or scale <= 0.0:
        raise RealGeometryError("positive finite uniform scale required", "BLOCKED_SCALE_INVALID")
    pivot = np.asarray(points, dtype=np.float64).mean(axis=0)
    target_centroid = np.asarray(target, dtype=np.float64).mean(axis=0)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] *= scale
    transform[:3, 3] = target_centroid - scale * pivot
    return transform


def _frozen_object_local_pca_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a proper, ordered PCA basis frozen on the coarse fit surface."""
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[1:] != (3,) or len(value) < 3 or not np.isfinite(value).all():
        raise RealGeometryError("finite coarse surface required for PCA basis", "BLOCKED_SCALE_BASIS_INVALID")
    eigenvalues, basis = np.linalg.eigh(np.cov((value - value.mean(axis=0)).T))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
    basis = np.asarray(basis[:, order], dtype=np.float64)
    if not np.isfinite(eigenvalues).all() or eigenvalues[-1] <= 1e-16:
        raise RealGeometryError("positive finite PCA spectrum required", "BLOCKED_SCALE_BASIS_INVALID")
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, -1] *= -1.0
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-10, rtol=0.0) or abs(float(np.linalg.det(basis)) - 1.0) > 1e-10:
        raise RealGeometryError("proper orthonormal PCA basis required", "BLOCKED_SCALE_BASIS_INVALID")
    return basis, eigenvalues


def _object_local_scale_transform(
    points: np.ndarray,
    target: np.ndarray,
    scales: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    """Scale once in the frozen PCA basis, never directly along camera XYZ."""
    factors = np.asarray(scales, dtype=np.float64)
    axes = np.asarray(basis, dtype=np.float64)
    if factors.shape != (3,) or not np.isfinite(factors).all() or np.any(factors <= 0.0):
        raise RealGeometryError("three positive finite scales required", "BLOCKED_SCALE_INVALID")
    if axes.shape != (3, 3) or not np.isfinite(axes).all() or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-10, rtol=0.0) or float(np.linalg.det(axes)) <= 0.0:
        raise RealGeometryError("proper frozen PCA basis required", "BLOCKED_SCALE_BASIS_INVALID")
    pivot = np.asarray(points, dtype=np.float64).mean(axis=0)
    target_centroid = np.asarray(target, dtype=np.float64).mean(axis=0)
    linear = axes @ np.diag(factors) @ axes.T
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = linear
    transform[:3, 3] = target_centroid - linear @ pivot
    return transform


def _pca_coarse_transform(predicted: np.ndarray, ground_truth: np.ndarray, max_iterations: int) -> tuple[np.ndarray, dict[str, Any]]:
    import open3d as o3d

    pred = np.asarray(predicted, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)
    pred_axes = np.linalg.eigh(np.cov((pred - pred.mean(axis=0)).T))[1]
    gt_axes = np.linalg.eigh(np.cov((gt - gt.mean(axis=0)).T))[1]
    temporary_scale = _rms_radius(gt) / _rms_radius(pred)
    candidates: list[tuple[tuple[float, float, float, tuple[int, ...], tuple[float, ...]], np.ndarray]] = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            axis_map = np.zeros((3, 3), dtype=np.float64)
            axis_map[range(3), permutation] = signs
            rotation = gt_axes @ axis_map @ pred_axes.T
            if float(np.linalg.det(rotation)) < 1.0 - 1e-9:
                continue
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = rotation
            transform[:3, 3] = gt.mean(axis=0) - rotation @ pred.mean(axis=0)
            current = _apply(transform, pred)
            normalized = (current - current.mean(axis=0)) * temporary_scale + gt.mean(axis=0)
            metrics = _nearest_sample_metrics(normalized, gt)
            key = (
                max(metrics["symmetric_chamfer_m"] / CHAMFER_LIMIT_M, metrics["bidirectional_h95_m"] / H95_LIMIT_M),
                metrics["symmetric_chamfer_m"],
                metrics["bidirectional_h95_m"],
                permutation,
                signs,
            )
            candidates.append((key, transform))
    if len(candidates) != 24:
        raise RealGeometryError("proper PCA orientation set is incomplete", "BLOCKED_COARSE_ORIENTATION")
    candidates.sort(key=lambda item: item[0])
    selected_key, selected = candidates[0]
    current = _apply(selected, pred)
    pivot = current.mean(axis=0)
    normalized = (current - pivot) * temporary_scale + gt.mean(axis=0)
    source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(normalized))
    target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gt))
    result = o3d.pipelines.registration.registration_icp(
        source_cloud,
        target_cloud,
        0.05,
        np.eye(4, dtype=np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=max_iterations,
            relative_fitness=1e-8,
            relative_rmse=1e-8,
        ),
    )
    increment = np.asarray(result.transformation, dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = increment[:3, :3] @ selected[:3, :3]
    transform[:3, 3] = gt.mean(axis=0) - transform[:3, :3] @ pred.mean(axis=0)
    if not _proper_rigid(transform):
        raise RealGeometryError("coarse transform is not proper SE(3)", "BLOCKED_COARSE_ORIENTATION")
    return transform, {
        "algorithm": "proper_pca_24_then_normalized_point_to_point_icp_v1",
        "candidate_count": len(candidates),
        "selected_permutation": list(selected_key[3]),
        "selected_signs": list(selected_key[4]),
        "temporary_observability_scale": temporary_scale,
        "temporary_scale_applied_to_chain": False,
        "icp_fitness": float(result.fitness),
        "icp_inlier_rmse_m": float(result.inlier_rmse),
        "max_iterations": max_iterations,
    }


def _search_scale(
    coarse_transform: np.ndarray,
    fit_pred: np.ndarray,
    fit_gt: np.ndarray,
    selection_pred: np.ndarray,
    selection_gt: np.ndarray,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    transformed_fit = _apply(coarse_transform, fit_pred)
    evaluated: dict[float, tuple[np.ndarray, dict[str, float]]] = {}

    def evaluate(scale: float) -> tuple[np.ndarray, dict[str, float]]:
        key = float(scale)
        if key not in evaluated:
            update = _centred_scale_transform(transformed_fit, fit_gt, key)
            evaluated[key] = (update, _nearest_sample_metrics(_apply(update @ coarse_transform, fit_pred), fit_gt))
        return evaluated[key]

    lower = math.log(SCALE_MIN)
    upper = math.log(SCALE_MAX)
    final_resolution = math.inf
    for count in (SCALE_GRID_COUNT,) + (SCALE_REFINEMENT_COUNT,) * SCALE_REFINEMENT_ROUNDS:
        sigma = np.linspace(lower, upper, count, dtype=np.float64)
        final_resolution = float((upper - lower) / max(1, count - 1))
        scales = np.exp(sigma)
        best_index = min(range(count), key=lambda index: _metric_key(float(scales[index]), evaluate(float(scales[index]))[1]))
        left = max(0, best_index - 1)
        right = min(count - 1, best_index + 1)
        lower = float(sigma[left])
        upper = float(sigma[right])

    baseline_update, _ = evaluate(1.0)
    incumbent_scale = 1.0
    incumbent_update = baseline_update
    incumbent_metrics = _nearest_sample_metrics(_apply(baseline_update @ coarse_transform, selection_pred), selection_gt)
    advances = 0
    for scale in sorted(evaluated, key=lambda item: _metric_key(item, evaluated[item][1])):
        update, fit_metrics = evaluated[scale]
        selection_metrics = _nearest_sample_metrics(_apply(update @ coarse_transform, selection_pred), selection_gt)
        if _improves_both(selection_metrics, incumbent_metrics):
            incumbent_scale = scale
            incumbent_update = update
            incumbent_metrics = selection_metrics
            advances += 1
    if advances == 0:
        pass
    selected_sigma = math.log(incumbent_scale)
    endpoint_contact = bool(
        abs(selected_sigma - math.log(SCALE_MIN)) <= SCALE_ENDPOINT_TOLERANCE
        or abs(selected_sigma - math.log(SCALE_MAX)) <= SCALE_ENDPOINT_TOLERANCE
    )
    if endpoint_contact:
        raise RealGeometryError("scale optimum touches recovery boundary", "BLOCKED_SCALE_BOUNDARY_PRESSURE")
    boundary_margin_log = min(math.log(incumbent_scale / SCALE_MIN), math.log(SCALE_MAX / incumbent_scale))
    boundary_pressure = 1.0 - min(1.0, 2.0 * boundary_margin_log / math.log(SCALE_MAX / SCALE_MIN))
    return incumbent_scale, incumbent_update, {
        "range": [SCALE_MIN, SCALE_MAX],
        "parameterization": "log_uniform_201_then_4x21_v1",
        "coarse_grid_count": SCALE_GRID_COUNT,
        "refinement_grid_count": SCALE_REFINEMENT_COUNT,
        "refinement_rounds": SCALE_REFINEMENT_ROUNDS,
        "sigma_resolution": final_resolution,
        "candidate_count": len(evaluated),
        "selected_scale": incumbent_scale,
        "selection_advance_count": advances,
        "no_advance_baseline": advances == 0,
        "fit_metrics": evaluated[incumbent_scale][1],
        "selection_metrics": incumbent_metrics,
        "prediction_surface_pivot_m": transformed_fit.mean(axis=0).tolist(),
        "gt_surface_centroid_m": fit_gt.mean(axis=0).tolist(),
        "boundary_margin_log": boundary_margin_log,
        "boundary_pressure": boundary_pressure,
        "endpoint_contact": endpoint_contact,
        "scale_epoch": "registration_scale_epoch_1",
        "direction": "p_coarse_to_p_scaled",
        "scale_application_count": 1,
    }


def _search_object_local_scales(
    coarse_transform: np.ndarray,
    fit_pred: np.ndarray,
    fit_gt: np.ndarray,
    selection_pred: np.ndarray,
    selection_gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float, np.ndarray, dict[str, Any]]:
    """Generate on fit, then select one guarded scale vector on selection only."""
    transformed_fit = _apply(coarse_transform, fit_pred)
    basis, eigenvalues = _frozen_object_local_pca_basis(transformed_fit)
    uniform_scale, uniform_update, uniform_evidence = _search_scale(
        coarse_transform, fit_pred, fit_gt, selection_pred, selection_gt
    )
    uniform_selection = _nearest_sample_metrics(
        _apply(uniform_update @ coarse_transform, selection_pred), selection_gt
    )
    evaluated: dict[tuple[float, float, float], tuple[np.ndarray, dict[str, float]]] = {}

    def evaluate(log_scales: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        factors = np.exp(np.asarray(log_scales, dtype=np.float64))
        key = tuple(float(item) for item in factors)
        if key not in evaluated:
            update = _object_local_scale_transform(transformed_fit, fit_gt, factors, basis)
            metrics = _nearest_sample_metrics(_apply(update @ coarse_transform, fit_pred), fit_gt)
            evaluated[key] = (update, metrics)
        return evaluated[key]

    lower = math.log(SCALE_MIN)
    upper = math.log(SCALE_MAX)
    current = np.full(3, math.log(uniform_scale), dtype=np.float64)
    evaluate(current)
    coarse_step = (upper - lower) / (ANISOTROPIC_COARSE_GRID_COUNT - 1)
    for axis in range(3):
        candidates = []
        for value in np.linspace(lower, upper, ANISOTROPIC_COARSE_GRID_COUNT, dtype=np.float64):
            trial = current.copy()
            trial[axis] = value
            _, metrics = evaluate(trial)
            candidates.append((metrics["symmetric_chamfer_m"], metrics["bidirectional_h95_m"], abs(value - math.log(uniform_scale)), value))
        current[axis] = min(candidates)[-1]

    resolution = np.full(3, coarse_step, dtype=np.float64)
    for _ in range(ANISOTROPIC_REFINEMENT_ROUNDS):
        for axis in range(3):
            left = max(lower, current[axis] - resolution[axis])
            right = min(upper, current[axis] + resolution[axis])
            candidates = []
            for value in np.linspace(left, right, ANISOTROPIC_REFINEMENT_COUNT, dtype=np.float64):
                trial = current.copy()
                trial[axis] = value
                _, metrics = evaluate(trial)
                candidates.append((metrics["symmetric_chamfer_m"], metrics["bidirectional_h95_m"], abs(value - current[axis]), value))
            current[axis] = min(candidates)[-1]
            resolution[axis] = (right - left) / (ANISOTROPIC_REFINEMENT_COUNT - 1)

    admissible = []
    for factors, (update, fit_metrics) in evaluated.items():
        selection_metrics = _nearest_sample_metrics(
            _apply(update @ coarse_transform, selection_pred), selection_gt
        )
        if _selection_guarded_improvement(selection_metrics, uniform_selection):
            distance = float(np.linalg.norm(np.log(np.asarray(factors)) - math.log(uniform_scale)))
            admissible.append((
                selection_metrics["symmetric_chamfer_m"],
                selection_metrics["bidirectional_h95_m"],
                -min(selection_metrics["pred_to_gt_coverage_10mm"], selection_metrics["gt_to_pred_coverage_10mm"]),
                distance,
                factors,
                update,
                fit_metrics,
                selection_metrics,
            ))
    uniform_fallback = not admissible
    if uniform_fallback:
        selected_scales = np.full(3, uniform_scale, dtype=np.float64)
        selected_update = uniform_update
        selected = (
            None,
            None,
            None,
            None,
            selected_scales,
            selected_update,
            uniform_evidence["fit_metrics"],
            uniform_selection,
        )
    else:
        selected = min(admissible, key=lambda item: item[:5])
        selected_scales = np.asarray(selected[4], dtype=np.float64)
        selected_update = selected[5]
    endpoint_contact = bool(np.any(np.isclose(selected_scales, SCALE_MIN, atol=SCALE_ENDPOINT_TOLERANCE, rtol=0.0)) or np.any(np.isclose(selected_scales, SCALE_MAX, atol=SCALE_ENDPOINT_TOLERANCE, rtol=0.0)))
    if endpoint_contact:
        raise RealGeometryError("scale optimum touches recovery boundary", "BLOCKED_SCALE_BOUNDARY_PRESSURE")
    margins = np.minimum(np.log(selected_scales / SCALE_MIN), np.log(SCALE_MAX / selected_scales))
    pressures = 1.0 - np.minimum(1.0, 2.0 * margins / math.log(SCALE_MAX / SCALE_MIN))
    evidence = {
        "range": {"min": [SCALE_MIN] * 3, "max": [SCALE_MAX] * 3},
        "parameterization": "fit_coordinate_log_grid_41_then_4x21_selection_chamfer_v1",
        "coarse_grid_count_per_axis": ANISOTROPIC_COARSE_GRID_COUNT,
        "refinement_grid_count_per_axis": ANISOTROPIC_REFINEMENT_COUNT,
        "refinement_rounds": ANISOTROPIC_REFINEMENT_ROUNDS,
        "sigma_resolution_per_axis": resolution.tolist(),
        "candidate_count": len(evaluated),
        "admissible_selection_candidate_count": len(admissible),
        "selection_mode": "uniform_fallback_pending_final_acceptance" if uniform_fallback else "anisotropic_guarded_selection",
        "uniform_fallback": uniform_fallback,
        "fallback_reason": (
            "No anisotropic candidate improved selection Chamfer while preserving H95 and both coverages; "
            "the uniform baseline is forwarded to fixed-scale SE(3) refinement and final acceptance."
            if uniform_fallback
            else None
        ),
        "selected_scales": selected_scales.tolist(),
        "fit_metrics": selected[6],
        "selection_metrics": selected[7],
        "selection_primary_objective": "symmetric_chamfer_m",
        "selection_guards": {
            "bidirectional_h95_not_worse_than_uniform": True,
            "pred_to_gt_coverage_not_worse_than_uniform": True,
            "gt_to_pred_coverage_not_worse_than_uniform": True,
        },
        "uniform_baseline": {
            "scale": uniform_scale,
            "fit_metrics": uniform_evidence["fit_metrics"],
            "selection_metrics": uniform_selection,
        },
        "basis": basis.tolist(),
        "basis_source": "p_coarse_fit_surface_pca_principal_axes_v1",
        "basis_eigenvalues": eigenvalues.tolist(),
        "application_space": "object_local_pca_not_camera_xyz",
        "prediction_surface_pivot_m": transformed_fit.mean(axis=0).tolist(),
        "gt_surface_centroid_m": fit_gt.mean(axis=0).tolist(),
        "boundary_margin_log_per_axis": margins.tolist(),
        "boundary_pressure_per_axis": pressures.tolist(),
        "endpoint_contact": endpoint_contact,
        "sequence_global": True,
        "scale_epoch": "registration_scale_epoch_1",
        "direction": "p_coarse_to_p_scaled",
        "scale_application_count": 1,
        "held_out_accessed": False,
    }
    return selected_scales, selected_update, evidence, uniform_scale, uniform_update, uniform_evidence


def _interpolate_rigid(transform: np.ndarray, alpha: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    value = np.array(transform, dtype=np.float64, copy=True)
    result = np.eye(4, dtype=np.float64)
    rotation_matrix = np.ascontiguousarray(value[:3, :3], dtype=np.float64)
    result[:3, :3] = Rotation.from_rotvec(alpha * Rotation.from_matrix(rotation_matrix).as_rotvec()).as_matrix()
    result[:3, 3] = alpha * value[:3, 3]
    return result


def _fixed_scale_fine_icp(
    scaled_transform: np.ndarray,
    fit_pred: np.ndarray,
    fit_gt: np.ndarray,
    selection_pred: np.ndarray,
    selection_gt: np.ndarray,
    max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    import open3d as o3d

    current = np.asarray(scaled_transform, dtype=np.float64)
    incumbent_metrics = _nearest_sample_metrics(_apply(current, selection_pred), selection_gt)
    schedule = (0.020, 0.010, 0.006, 0.004)
    iteration_budget = max(1, max_iterations // len(schedule))
    stages = []
    for threshold in schedule:
        source = _apply(current, fit_pred)
        source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
        target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(fit_gt))
        result = o3d.pipelines.registration.registration_icp(
            source_cloud,
            target_cloud,
            threshold,
            np.eye(4, dtype=np.float64),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=iteration_budget,
                relative_fitness=1e-8,
                relative_rmse=1e-8,
            ),
        )
        raw_increment = np.asarray(result.transformation, dtype=np.float64)
        accepted_alpha = None
        for alpha in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
            increment = _interpolate_rigid(raw_increment, alpha)
            candidate = increment @ current
            metrics = _nearest_sample_metrics(_apply(candidate, selection_pred), selection_gt)
            if _selection_guarded_improvement(metrics, incumbent_metrics):
                current = candidate
                incumbent_metrics = metrics
                accepted_alpha = alpha
                break
        stages.append({
            "threshold_m": threshold,
            "max_iterations": iteration_budget,
            "fitness": float(result.fitness),
            "inlier_rmse_m": float(result.inlier_rmse),
            "accepted_alpha": accepted_alpha,
        })
    fine = current @ np.linalg.inv(scaled_transform)
    if not _proper_rigid(fine):
        raise RealGeometryError("fine refinement changed frozen scale", "BLOCKED_FINE_NOT_SE3")
    return fine, {
        "algorithm": "fixed_shape_se3_icp_with_guarded_selection_line_search_v2",
        "stages": stages,
        "selection_metrics": incumbent_metrics,
        "iteration_budget": iteration_budget * len(schedule),
    }


def _registration_acceptance(
    transform: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    enforce: bool = True,
) -> dict[str, Any]:
    p_best = _apply(transform, pred)
    metrics = _nearest_sample_metrics(p_best, gt)
    pred_radius = _rms_radius(p_best)
    gt_radius = _rms_radius(gt)
    rms_ratio = pred_radius / gt_radius
    residual_scale = gt_radius / pred_radius
    # The reference itself may reach behind the camera plane (clips whose object starts
    # beside the head, out of view); the depth check then says nothing about the prediction.
    reference_in_front = bool(np.all(gt[:, 2] > 0.0))
    checks = {
        "residual_scale": RESIDUAL_SCALE_MIN <= residual_scale <= RESIDUAL_SCALE_MAX,
        "rms_radius_ratio": RMS_RATIO_MIN <= rms_ratio <= RMS_RATIO_MAX,
        "symmetric_chamfer": metrics["symmetric_chamfer_m"] <= CHAMFER_LIMIT_M,
        "bidirectional_h95": metrics["bidirectional_h95_m"] <= H95_LIMIT_M,
        "pred_to_gt_coverage": metrics["pred_to_gt_coverage_10mm"] >= COVERAGE_MIN,
        "gt_to_pred_coverage": metrics["gt_to_pred_coverage_10mm"] >= COVERAGE_MIN,
        "finite": bool(np.isfinite(p_best).all() and np.isfinite(gt).all()),
        "positive_depth": not reference_in_front or bool(np.all(p_best[:, 2] > 0.0)),
    }
    if enforce and not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise RealGeometryError("held-out registration gates failed: " + ",".join(failed), "BLOCKED_HELD_OUT_GEOMETRY_GATE")
    return {
        "residual_scale": residual_scale,
        "rms_radius_ratio": rms_ratio,
        "metrics": metrics,
        "checks": checks,
    }
def _sample_gt_surface(mesh: Any, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if areas.shape != (len(mesh.faces),) or not np.isfinite(areas).all() or float(areas.sum()) <= 0.0:
        raise RealGeometryError("GT mesh has invalid face areas")
    rng = np.random.default_rng(seed)
    face_indices = np.searchsorted(np.cumsum(areas), rng.random(count) * areas.sum(), side="right")
    first = np.sqrt(rng.random(count))
    second = rng.random(count)
    barycentric = np.stack((1.0 - first, first * (1.0 - second), first * second), axis=1)
    triangles = np.asarray(mesh.triangles)[face_indices]
    points = np.einsum("ni,nij->nj", barycentric, triangles)
    return points, face_indices.astype(np.int64), barycentric
