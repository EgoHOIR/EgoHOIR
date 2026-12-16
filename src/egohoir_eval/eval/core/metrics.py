from __future__ import annotations

from typing import Any

import numpy as np

from egohoir_eval.eval.core import fair_correspondence as fair
from egohoir_eval.eval.core import injective_surface as inj
from egohoir_eval.eval.case import EvalCase

TOP_K = 50
POOL_MULTIPLIER = 64


def hand_metrics(prediction: EvalCase, ground_truth: EvalCase) -> dict[str, Any]:
    valid = (
        prediction.hand_valid
        & ground_truth.hand_valid
        & np.isfinite(prediction.hand_joints).all(axis=(2, 3))
        & np.isfinite(ground_truth.hand_joints).all(axis=(2, 3))
    )
    # Paper protocol: the denominator is the GT-annotated hand-frame
    # instances of the clip (a single-hand clip expects its annotated hand
    # only), not frames*2. The loader already guarantees GT finiteness
    # wherever GT validity is set, so this counts usable annotations.
    expected = int(ground_truth.hand_valid.sum())
    eligible = int(valid.sum())
    if eligible:
        pred = prediction.hand_joints
        gt = ground_truth.hand_joints
        global_value = float(np.linalg.norm(pred[valid] - gt[valid], axis=-1).mean())
        pred_rr = pred - pred[:, :, :1, :]
        gt_rr = gt - gt[:, :, :1, :]
        rr_value = float(np.linalg.norm(pred_rr[valid] - gt_rr[valid], axis=-1).mean())
    else:
        global_value = rr_value = None
    reason = None if eligible else "N/A_NO_VALID_HAND_ROWS"
    return {
        "mpjpe_cam": _metric("mpjpe_cam", global_value, eligible, expected, reason),
        "mpjpe_rr": _metric("mpjpe_rr", rr_value, eligible, expected, reason),
    }


def exam_points(ground_truth: EvalCase, anchor: int, exam_seed: int) -> dict[str, np.ndarray]:
    """FPS k=50 exam points on the GT mesh, plus their anchor placement."""
    gt_mesh = inj.TriangleMesh(ground_truth.object_vertices, ground_truth.object_faces)
    star = fair.sample_fps_surface(gt_mesh, TOP_K, exam_seed, POOL_MULTIPLIER)
    points_local = np.asarray(star["points"], dtype=np.float64)
    pose = ground_truth.object_pose[anchor]
    points_anchor = points_local @ pose[:3, :3].T + pose[:3, 3]
    normals_anchor = (
        fair.unit_face_normals(gt_mesh, np.asarray(star["face_index"])) @ pose[:3, :3].T
    )
    return {"local": points_local, "anchor": points_anchor, "normals_anchor": normals_anchor}


def exam_answers(
    prediction: EvalCase,
    star: dict[str, np.ndarray],
    transform: np.ndarray,
    anchor: int,
    pool_seed: int,
) -> np.ndarray:
    """One-to-one answers on the registered surface, read in the raw local frame.

    The registration transform maps the method surface PLACED AT ITS OWN
    anchor pose (camera frame) onto the GT anchor surface; the raw local
    vertices must first be placed at the method anchor before applying it.
    """
    anchor_pose = prediction.object_pose[anchor]
    method_anchor = prediction.object_vertices @ anchor_pose[:3, :3].T + anchor_pose[:3, 3]
    registered_anchor = method_anchor @ transform[:3, :3].T + transform[:3, 3]
    registered = inj.TriangleMesh(registered_anchor, prediction.object_faces)
    assignment = inj.assign_injective_surface(star["anchor"], star["normals_anchor"], registered,
                                              pool_seed=pool_seed)
    faces = np.asarray(assignment["selected_face_index"], dtype=np.int64)
    bary = np.asarray(assignment["selected_barycentric"], dtype=np.float64)
    triangles = prediction.object_vertices[prediction.object_faces[faces]]
    return np.einsum("ni,nij->nj", bary, triangles)


def _object_trajectories(
    prediction: EvalCase,
    ground_truth: EvalCase,
    star_local: np.ndarray,
    answers_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the exam points are, frame by frame, on each side: the
    reference's points carried by the reference pose, the method's answers by
    the method's pose, in every frame both sides mark the object valid (NaN
    elsewhere). Returns (gt, pred, the valid frames)."""
    frames = prediction.frames
    valid_frames = np.flatnonzero(prediction.object_valid & ground_truth.object_valid)
    gt_traj = np.full((frames, TOP_K, 3), np.nan)
    pred_traj = np.full((frames, TOP_K, 3), np.nan)
    for t in valid_frames:
        gt_pose = ground_truth.object_pose[t]
        gt_traj[t] = star_local @ gt_pose[:3, :3].T + gt_pose[:3, 3]
        pr_pose = prediction.object_pose[t]
        pred_traj[t] = answers_local @ pr_pose[:3, :3].T + pr_pose[:3, 3]
    return gt_traj, pred_traj, valid_frames


def object_metrics(
    prediction: EvalCase,
    ground_truth: EvalCase,
    transform: np.ndarray,
    anchor: int,
    exam_seed: int,
    pool_seed: int,
) -> dict[str, Any]:
    star = exam_points(ground_truth, anchor, exam_seed)
    answers_local = exam_answers(prediction, star, transform, anchor, pool_seed)
    frames = prediction.frames
    gt_traj, pred_traj, valid_frames = _object_trajectories(
        prediction, ground_truth, star["local"], answers_local)

    n_valid = len(valid_frames)
    pair_expected = frames * TOP_K * (TOP_K - 1) // 2
    if n_valid:
        err = np.linalg.norm(pred_traj[valid_frames] - gt_traj[valid_frames], axis=-1)
        d_n = float(err.mean())
        dp = pred_traj[valid_frames][:, :, None, :] - pred_traj[valid_frames][:, None, :, :]
        dg = gt_traj[valid_frames][:, :, None, :] - gt_traj[valid_frames][:, None, :, :]
        iu = np.triu_indices(TOP_K, k=1)
        dvec = dp[:, iu[0], iu[1], :] - dg[:, iu[0], iu[1], :]
        d_v = float(np.linalg.norm(dvec, axis=-1).mean())
        dlen = np.linalg.norm(dp[:, iu[0], iu[1], :], axis=-1) - np.linalg.norm(
            dg[:, iu[0], iu[1], :], axis=-1
        )
        d_l = float(np.abs(dlen).mean())
        pair_valid = n_valid * TOP_K * (TOP_K - 1) // 2
    else:
        d_n = d_v = d_l = None
        pair_valid = 0
    reason = None if n_valid else "N/A_NO_COMMON_VALID_OBJECT_FRAMES"
    return {
        "D_N": _metric("D_N", d_n, n_valid * TOP_K, frames * TOP_K, reason),
        "D_V": _metric("D_V", d_v, pair_valid, pair_expected, reason),
        "D_L": _metric("D_L", d_l, pair_valid, pair_expected, reason),
        # for the interaction metrics, which relate the hands to these same trajectories
        "_gt_traj": gt_traj,
        "_pred_traj": pred_traj,
    }


def interaction_metrics(
    prediction: EvalCase,
    ground_truth: EvalCase,
    object_state: dict[str, Any],
) -> dict[str, Any]:
    frames = prediction.frames
    gt_traj = object_state["_gt_traj"]
    pred_traj = object_state["_pred_traj"]
    both_object = prediction.object_valid & ground_truth.object_valid

    valid = (
        prediction.hand_valid
        & ground_truth.hand_valid
        & both_object[:, None]
        & np.isfinite(prediction.hand_joints).all(axis=(2, 3))
        & np.isfinite(ground_truth.hand_joints).all(axis=(2, 3))
    )
    if not valid.any():
        # Same count unit as the VALID branch (hand x object-point x joint
        # relation samples), so a reader never sees one field switch units
        # between VALID and N/A.
        expected = frames * 2 * TOP_K * 21
        return {
            "D_HO_V": _metric("D_HO_V", None, 0, expected, "N/A_NO_VALID_INTERACTION_ROWS"),
            "D_HO_L": _metric("D_HO_L", None, 0, expected, "N/A_NO_VALID_INTERACTION_ROWS"),
        }

    gp = prediction.hand_joints[:, :, None, :, :] - pred_traj[:, None, :, None, :]
    gg = ground_truth.hand_joints[:, :, None, :, :] - gt_traj[:, None, :, None, :]
    mask_full = np.broadcast_to(valid[:, :, None, None], gp.shape[:-1])
    gp_f = gp[mask_full]
    gg_f = gg[mask_full]
    d_ho_v = float(np.linalg.norm(gp_f - gg_f, axis=-1).mean())
    d_ho_l = float(
        np.abs(np.linalg.norm(gp_f, axis=-1) - np.linalg.norm(gg_f, axis=-1)).mean()
    )
    count = int(mask_full.sum())
    return {
        "D_HO_V": _metric("D_HO_V", d_ho_v, count, frames * 2 * TOP_K * 21, None),
        "D_HO_L": _metric("D_HO_L", d_ho_l, count, frames * 2 * TOP_K * 21, None),
    }


def _metric(name: str, value: float | None, eligible: int, expected: int, reason: str | None) -> dict[str, Any]:
    return {
        "name": name,
        "value": None if value is None else round(float(value), 9),
        "unit": "metre",
        "eligible_count": int(eligible),
        "expected_count": int(expected),
        "status": "VALID" if eligible else "N/A",
        "reason_code": reason if not eligible else None,
    }
