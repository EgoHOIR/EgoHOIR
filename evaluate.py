from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.core import registration as reg
from eval.case import EvalCase, EvalCaseError, common_anchor, load_case
from eval.core.metrics import hand_metrics, interaction_metrics, object_metrics
from eval.seeds import SeedSet, SeedSetError, load_seed_set

SCHEMA = "egohoir-eval.report.v1"
EVALUATOR_VERSION = "v1"

NA_METHOD_SIDE = "N/A_METHOD_SIDE_UNDELIVERED"
NA_GT_SIDE = "N/A_GT_SIDE_UNAVAILABLE"
NA_GATE_BLOCKED = "N/A_HIGH_GATE_BLOCKED"

HAND_METRICS = ("mpjpe_cam", "mpjpe_rr")
OBJECT_METRICS = ("D_N", "D_V", "D_L")
INTERACTION_METRICS = ("D_HO_V", "D_HO_L")


def run_registration(prediction: EvalCase, ground_truth: EvalCase, anchor: int,
                     seeds: SeedSet, max_iterations: int = 80):
    """The registration gate of one clip: PASS, BLOCKED on a failed check, or BLOCKED
    because the registration could not end on the prediction's geometry.

    A registration that cannot end — its scale optimum on the search boundary, a
    prediction surface without area — is not evaluable for reasons of the method's
    own output (SPEC.md, "Official scoring"): a failed gate that scores zero, never
    an evaluator error, so nothing is raised for it.  The reference's surfaces are
    sampled outside that rule: a reference that cannot be sampled is not the
    prediction's doing, and is raised.
    """
    import trimesh

    method_anchor = prediction.object_vertices @ prediction.object_pose[anchor][:3, :3].T \
        + prediction.object_pose[anchor][:3, 3]
    gt_anchor = ground_truth.object_vertices @ ground_truth.object_pose[anchor][:3, :3].T \
        + ground_truth.object_pose[anchor][:3, 3]
    method_mesh = trimesh.Trimesh(vertices=method_anchor, faces=prediction.object_faces, process=False)
    gt_mesh = trimesh.Trimesh(vertices=gt_anchor, faces=ground_truth.object_faces, process=False)

    samples = {name: {"gt": reg._sample_registration_surface(gt_mesh, stream, seeds.stream(name)[1])}
               for name, stream in reg.SAMPLE_STREAMS.items()}
    try:
        for name, stream in reg.SAMPLE_STREAMS.items():
            samples[name]["method"] = reg._sample_registration_surface(
                method_mesh, stream, seeds.stream(name)[0]
            )
        coarse, _coarse_evidence = reg._pca_coarse_transform(
            samples["fit"]["method"], samples["fit"]["gt"], max_iterations
        )
        scales, scaled_update, _scale_evidence, _uniform, _uniform_update, _uniform_evidence = (
            reg._search_object_local_scales(
                coarse,
                samples["fit"]["method"], samples["fit"]["gt"],
                samples["selection"]["method"], samples["selection"]["gt"],
            )
        )
        scaled_transform = scaled_update @ coarse
        fine, _fine_evidence = reg._fixed_scale_fine_icp(
            scaled_transform,
            samples["fit"]["method"], samples["fit"]["gt"],
            samples["selection"]["method"], samples["selection"]["gt"],
            max_iterations,
        )
        total = fine @ scaled_transform
        acceptance = reg._registration_acceptance(
            total, samples["final_eval"]["method"], samples["final_eval"]["gt"], enforce=False
        )
    except reg.RealGeometryError as error:
        return {
            "status": "BLOCKED",
            "reason_code": error.code,
            "failed_checks": [],
            "detail": str(error),
        }
    checks = dict(acceptance["checks"])
    failed = sorted(name for name, passed in checks.items() if not passed)
    return {
        "status": "PASS" if not failed else "BLOCKED",
        "reason_code": None if not failed else "BLOCKED_HELD_OUT_GEOMETRY_GATE:" + ",".join(failed),
        "failed_checks": failed,
        "T_best_from_method": np.asarray(total, dtype=np.float64),
        "checks": checks,
        "metrics_raw": acceptance["metrics"],
    }


def _na_metric(name: str, reason: str) -> dict:
    return {
        "name": name,
        "value": None,
        "unit": "metre",
        "eligible_count": 0,
        "expected_count": 0,
        "status": "N/A",
        "reason_code": reason,
    }


def _lane_reason(prediction: EvalCase, ground_truth: EvalCase, lanes: tuple[str, ...]) -> str | None:
    """Typed N/A reason for a metric group, or None when both sides deliver.

    The method side is checked first; the report's
    lanes block states each side's availability explicitly.
    """
    has = {"hand": (lambda c: c.has_hand), "object": (lambda c: c.has_object)}
    if any(not has[lane](prediction) for lane in lanes):
        return NA_METHOD_SIDE
    if any(not has[lane](ground_truth) for lane in lanes):
        return NA_GT_SIDE
    return None


def evaluate(prediction_path: str, ground_truth_path: str, max_iterations: int = 80,
             seed_set: str | SeedSet | None = None) -> dict:
    """One report. ``seed_set`` names a bundled set, paths a seed-set file, or is a
    loaded SeedSet; without it the bundled public set is used."""
    seeds = load_seed_set(seed_set)
    prediction = load_case(prediction_path, "prediction")
    ground_truth = load_case(ground_truth_path, "ground_truth")
    if prediction.frames != ground_truth.frames:
        raise EvalCaseError(
            f"frame count mismatch: prediction {prediction.frames} "
            f"vs ground_truth {ground_truth.frames}"
        )

    hand_reason = _lane_reason(prediction, ground_truth, ("hand",))
    object_reason = _lane_reason(prediction, ground_truth, ("object",))
    interaction_reason = _lane_reason(prediction, ground_truth, ("hand", "object"))

    report: dict = {
        "schema": SCHEMA,
        "evaluator_version": EVALUATOR_VERSION,
        "seed_set": seeds.name,
        "tiers": {"prediction": prediction.tier, "ground_truth": ground_truth.tier},
        "lanes": {
            "hand": {"prediction": prediction.has_hand, "ground_truth": ground_truth.has_hand},
            "object": {"prediction": prediction.has_object, "ground_truth": ground_truth.has_object},
        },
        "frames": prediction.frames,
    }

    registration = None
    if object_reason is None:
        anchor = common_anchor(prediction, ground_truth)
        registration = run_registration(prediction, ground_truth, anchor, seeds, max_iterations)
        report["anchor_frame"] = anchor
        outcome = {
            "status": registration["status"],
            "reason_code": registration["reason_code"],
            "failed_checks": registration["failed_checks"],
        }
        if "checks" in registration:          # the registration ended: what it measured
            report["gate"] = {
                "headline": {
                    "symmetric_chamfer_5mm": registration["checks"]["symmetric_chamfer"],
                    "bidirectional_h95_10mm": registration["checks"]["bidirectional_h95"],
                    "coverage_10mm_bi_095": bool(
                        registration["checks"]["pred_to_gt_coverage"]
                        and registration["checks"]["gt_to_pred_coverage"]
                    ),
                },
                "sanity": {
                    "residual_scale_band": registration["checks"]["residual_scale"],
                    "rms_radius_ratio_band": registration["checks"]["rms_radius_ratio"],
                    "finite": registration["checks"]["finite"],
                    "positive_depth": registration["checks"]["positive_depth"],
                },
                **outcome,
            }
        else:                                 # it could not end: no check was reached
            report["gate"] = {**outcome, "detail": registration["detail"]}

    metrics: dict = {}
    if hand_reason is None:
        metrics.update(hand_metrics(prediction, ground_truth))
    else:
        metrics.update({name: _na_metric(name, hand_reason) for name in HAND_METRICS})

    if object_reason is None and registration is not None and registration["status"] == "PASS":
        object_state = object_metrics(prediction, ground_truth, registration["T_best_from_method"],
                                      report["anchor_frame"], seeds.exam_points, seeds.assignment_pool)
        metrics.update({name: object_state[name] for name in OBJECT_METRICS})
        if interaction_reason is None:
            interaction = interaction_metrics(prediction, ground_truth, object_state)
            metrics.update({name: interaction[name] for name in INTERACTION_METRICS})
        else:
            metrics.update({name: _na_metric(name, interaction_reason)
                            for name in INTERACTION_METRICS})
    else:
        object_na = object_reason or NA_GATE_BLOCKED
        metrics.update({name: _na_metric(name, object_na) for name in OBJECT_METRICS})
        interaction_na = interaction_reason or NA_GATE_BLOCKED
        metrics.update({name: _na_metric(name, interaction_na) for name in INTERACTION_METRICS})

    report["metrics"] = metrics
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one prediction/ground-truth pair and write report.json.")
    parser.add_argument("prediction", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--seed-set", default=None, metavar="NAME_OR_FILE",
                        help="seed set: a name bundled under seeds/ (default public-v1) or a path to a seed-set file")
    args = parser.parse_args(argv)
    try:
        report = evaluate(str(args.prediction), str(args.ground_truth), args.max_iterations, args.seed_set)
    except SeedSetError as error:
        parser.error(str(error))
    except EvalCaseError as error:
        print(json.dumps({"schema": SCHEMA, "status": "BLOCKED", "reason_code": str(error)}, indent=2))
        return 1
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report.get("gate", {}).get("status", "OK"),
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
