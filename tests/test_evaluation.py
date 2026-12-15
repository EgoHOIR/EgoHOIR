"""Evaluation: case loader, metrics, registration gate, scoring, and the
benchmark runner — all on synthetic data."""
from __future__ import annotations

# ======================================================================
# from tests/test_evaluator.py
# ======================================================================

import json
import re
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from egohoir_eval.eval.case import EvalCaseError, load_case
from egohoir_eval.eval.seeds import PUBLIC_SEED_SET, STREAMS, SeedSetError, load_seed_set
from egohoir_eval.evaluate import evaluate
from egohoir_eval.example.synthetic.generate_demo import generate_ground_truth, perturb

SYNTHETIC = ROOT / "src" / "egohoir_eval" / "example" / "synthetic"
META = SYNTHETIC / "meta.json"

HAND_KEYS = ("hand_joints", "hand_valid")
OBJECT_KEYS = ("object_vertices", "object_faces", "object_pose", "object_valid")
LANE_NA_METRICS = ("mpjpe_cam", "mpjpe_rr", "D_N", "D_V", "D_L", "D_HO_V", "D_HO_L")

# A directory outside the tree for the synthetic files. The TemporaryDirectory
# object stays bound to a name: while it lives the directory lives, and it goes
# when the interpreter exits — a plain mkdtemp stayed in the temp dir for good.
_SYNTH = tempfile.TemporaryDirectory(prefix="egohoir-synth-", ignore_cleanup_errors=True)
_SYNTH_DIR = Path(_SYNTH.name)


def _write_npz(path: Path, arrays: dict) -> Path:
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def _synthetic_pair() -> dict:
    ground_truth = generate_ground_truth()
    prediction = perturb(ground_truth)
    return {
        "ground_truth": _write_npz(_SYNTH_DIR / "ground_truth.npz", ground_truth),
        "prediction": _write_npz(_SYNTH_DIR / "prediction.npz", prediction),
        "prediction_hand_only": _write_npz(
            _SYNTH_DIR / "prediction_hand_only.npz",
            {k: prediction[k] for k in HAND_KEYS}),
        "hand_only_reference": _write_npz(
            _SYNTH_DIR / "hand_only_reference.npz",
            {k: ground_truth[k] for k in HAND_KEYS}),
    }


SYNTHETIC_FILES = _synthetic_pair()
PREDICTION = SYNTHETIC_FILES["prediction"]
GROUND_TRUTH = SYNTHETIC_FILES["ground_truth"]
PREDICTION_HAND_ONLY = SYNTHETIC_FILES["prediction_hand_only"]
HAND_ONLY_REFERENCE = SYNTHETIC_FILES["hand_only_reference"]


def _subset_npz(source: Path, keys, target: Path) -> Path:
    with np.load(source, allow_pickle=False) as archive:
        return _write_npz(target, {k: archive[k] for k in keys})


@pytest.fixture(scope="module")
def report() -> dict:
    return evaluate(str(PREDICTION), str(GROUND_TRUTH))


@pytest.fixture(scope="module")
def tier_files(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("tiers")
    return {
        "pred_hand": _subset_npz(PREDICTION, HAND_KEYS, out / "pred_hand.npz"),
        "gt_hand": _subset_npz(HAND_ONLY_REFERENCE, HAND_KEYS, out / "gt_hand.npz"),
        "pred_object": _subset_npz(PREDICTION, OBJECT_KEYS, out / "pred_object.npz"),
        "gt_object": _subset_npz(GROUND_TRUTH, OBJECT_KEYS, out / "gt_object.npz"),
    }


# ------------------------------------------------------------ synthetic demo

def test_example_meta_declares_synthetic_nature():
    meta = json.loads(META.read_text())
    assert meta["schema"] == "egohoir-eval.example.synthetic.v1"
    assert "no benchmark data" in meta["nature"]
    assert meta["frames"] == 150
    # every file the generator writes is declared here, and nothing else
    assert set(meta["files"]) == {"ground_truth.npz", "prediction.npz",
                                  "prediction_hand_only.npz", "demo_manifest.tsv",
                                  "reference.jsonl"}
    assert meta["submission_protocol"] == "egohoir-eval.submission.v1"


def test_ground_truth_matches_declared_meta():
    gt = load_case(GROUND_TRUTH, "ground_truth")
    meta = json.loads(META.read_text())
    assert gt.frames == meta["frames"]


def test_gate_pass_and_anchor_rule(report):
    assert report["gate"]["status"] == "PASS"
    assert report["gate"]["failed_checks"] == []
    assert all(report["gate"]["headline"].values())
    assert all(report["gate"]["sanity"].values())
    assert report["anchor_frame"] == 0


def test_hand_metrics_match_injected_offset(report):
    hand = report["metrics"]
    assert hand["mpjpe_cam"]["status"] == "VALID"
    assert abs(hand["mpjpe_cam"]["value"] - 0.008) < 1e-9
    assert abs(hand["mpjpe_rr"]["value"] - 0.0) < 1e-9


def test_object_metrics_match_injected_pose_error(report):
    metrics = report["metrics"]
    assert metrics["D_N"]["status"] == "VALID"
    assert abs(metrics["D_N"]["value"] - 0.004) < 0.001
    assert metrics["D_L"]["value"] < 1e-4
    assert metrics["D_V"]["value"] < 0.005
    assert metrics["D_HO_V"]["status"] == "VALID"
    assert metrics["D_HO_L"]["value"] < 0.012


def test_determinism(report):
    again = evaluate(str(PREDICTION), str(GROUND_TRUTH))
    assert json.dumps(again, sort_keys=True) == json.dumps(report, sort_keys=True)


# --------------------------------------------- registration that cannot end

def _object_mesh_replaced(source: Path, vertices: np.ndarray, target: Path) -> Path:
    """``source`` with its object mesh vertices replaced, written to ``target``."""
    with np.load(source, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    return _write_npz(target, {**arrays, "object_vertices": vertices})


def test_registration_that_cannot_end_is_a_failed_gate(report, tmp_path):
    """A registration that cannot end on the prediction's geometry — here a mesh twelve
    times too large, whose scale optimum sits on the search boundary — is not evaluable
    for reasons of the method's own output (docs/spec.md, "Official scoring"): the gate fails
    and nothing is raised, so the clip scores zero instead of failing the evaluation."""
    with np.load(PREDICTION, allow_pickle=False) as archive:
        vertices = archive["object_vertices"]
    too_large = _object_mesh_replaced(PREDICTION, vertices * 12.0, tmp_path / "too_large.npz")
    blocked = evaluate(str(too_large), str(GROUND_TRUTH))
    gate = blocked["gate"]
    assert gate["status"] == "BLOCKED"
    assert gate["reason_code"] == "BLOCKED_SCALE_BOUNDARY_PRESSURE"
    assert gate["failed_checks"] == []                    # no check was reached: nothing was measured
    assert "headline" not in gate and "sanity" not in gate
    assert gate["detail"] == "scale optimum touches recovery boundary"
    assert blocked["anchor_frame"] == 0
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        metric = blocked["metrics"][name]
        assert metric["status"] == "N/A" and metric["value"] is None
        assert metric["reason_code"] == "N/A_HIGH_GATE_BLOCKED"
    for name in ("mpjpe_cam", "mpjpe_rr"):                # the hand measurements are still reported
        assert blocked["metrics"][name] == report["metrics"][name]


def test_prediction_surface_without_area_fails_the_gate(tmp_path):
    """A prediction mesh collapsed to a point is a legal file that no registration can
    sample. It is the method's own output as well: a failed gate under the
    registration's reason, which the runner scores zero."""
    from egohoir_eval.evaluate_benchmark import evaluate_clip

    with np.load(PREDICTION, allow_pickle=False) as archive:
        vertices = archive["object_vertices"]
    flat = _object_mesh_replaced(PREDICTION, np.zeros_like(vertices), tmp_path / "flat.npz")
    blocked = evaluate(str(flat), str(GROUND_TRUTH))
    assert blocked["gate"]["status"] == "BLOCKED"
    assert blocked["gate"]["failed_checks"] == [] and "headline" not in blocked["gate"]
    outcome = evaluate_clip({"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
                            flat, load_seed_set())
    assert outcome["status"] == "GATE_FAILED"
    assert outcome["gate_reason_code"] == blocked["gate"]["reason_code"]
    assert outcome["gate_status"] == "BLOCKED"


def test_reference_surface_without_area_is_not_the_predictions_failure(tmp_path):
    """The reference's surfaces are sampled outside the rule above: a reference that
    cannot be sampled is the organizer's side. It is raised, and the runner keeps it as
    an infrastructure failure — never a zero of the method (docs/protocol.md, section 8)."""
    from egohoir_eval.eval.core.registration import RealGeometryError
    from egohoir_eval.evaluate_benchmark import INFRASTRUCTURE_STATUSES, evaluate_clip

    with np.load(GROUND_TRUTH, allow_pickle=False) as archive:
        vertices = archive["object_vertices"]
    flat_reference = _object_mesh_replaced(GROUND_TRUTH, np.zeros_like(vertices),
                                           tmp_path / "flat_reference.npz")
    with pytest.raises(RealGeometryError):
        evaluate(str(PREDICTION), str(flat_reference))
    outcome = evaluate_clip({"clip_id": "demo", "gt_path": str(flat_reference), "frames": 150},
                            PREDICTION, load_seed_set())
    assert outcome["status"] in INFRASTRUCTURE_STATUSES


# --------------------------------------------------------------- seed sets

def _eight_seeds(seeds):
    return [value for name in STREAMS for value in seeds.stream(name)] + [
        seeds.exam_points, seeds.assignment_pool]


def _seed_set_file(tmp_path, **changes) -> Path:
    document = load_seed_set().to_dict()
    for key, value in changes.items():
        document[key] = value
    path = tmp_path / "seed_set.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_public_seed_set_is_bundled():
    """The default is the bundled public set: a name and eight distinct seeds in range."""
    seeds = load_seed_set()
    assert seeds.name == PUBLIC_SEED_SET == "public-v1"
    assert load_seed_set("public-v1") == seeds
    assert load_seed_set(str(ROOT / "src" / "egohoir_eval" / "seeds" / "public-v1.json")) == seeds
    values = _eight_seeds(seeds)
    assert len(values) == 8 and len(set(values)) == 8
    assert all(isinstance(value, int) and 0 <= value < 2 ** 32 for value in values)
    document = json.loads((ROOT / "src" / "egohoir_eval" / "seeds" / "public-v1.json").read_text(encoding="utf-8"))
    assert seeds.to_dict() == {key: document[key] for key in seeds.to_dict()}


def test_public_seed_set_follows_its_documented_derivation():
    """Every public seed is the number the published rule derives from its role."""
    import hashlib
    document = json.loads((ROOT / "src" / "egohoir_eval" / "seeds" / "public-v1.json").read_text(encoding="utf-8"))
    roles = [f"registration/{stream}/{side}" for stream in STREAMS for side in ("method", "gt")]
    roles += ["exam_points", "assignment_pool"]
    derived = [int.from_bytes(hashlib.sha256(
        f"egohoir-eval/seed-set/{document['name']}/{role}".encode()).digest()[:4], "big") for role in roles]
    assert _eight_seeds(load_seed_set()) == derived


def test_a_seed_set_given_by_object_leaves_no_value_in_the_report():
    """A report carries the name of its seed set, whichever set that is — never one of its seeds."""
    from egohoir_eval.eval.seeds import SeedSet
    seeds = SeedSet(name="private-set", fit=(4_000_000_011, 4_000_000_012),
                    selection=(4_000_000_021, 4_000_000_022), final_eval=(4_000_000_031, 4_000_000_032),
                    exam_points=4_000_000_041, assignment_pool=4_000_000_042)
    report = evaluate(str(PREDICTION), str(GROUND_TRUTH), seed_set=seeds)
    assert report["seed_set"] == "private-set"
    dumped = json.dumps(report)
    for value in _eight_seeds(seeds):
        assert re.search(rf"(?<![\d.]){value}(?![\d.])", dumped) is None, value


def test_report_names_the_seed_set_and_carries_no_seed_value(report):
    """A report says which seed set it ran with; the seeds themselves stay out of it."""
    assert report["seed_set"] == "public-v1"

    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    assert [key for key in keys(report) if "seed" in key] == ["seed_set"]
    dumped = json.dumps(report)
    for value in _eight_seeds(load_seed_set()):
        assert re.search(rf"(?<![\d.]){value}(?![\d.])", dumped) is None, value


def test_seed_set_file_controls_the_draws(tmp_path):
    """A seed set given by file is used and named; the same file reproduces the report."""
    path = _seed_set_file(tmp_path, name="test-set", registration={
        "fit": {"method": 11, "gt": 12}, "selection": {"method": 21, "gt": 22},
        "final_eval": {"method": 31, "gt": 32}}, exam_points=41, assignment_pool=42)
    first = evaluate(str(PREDICTION), str(GROUND_TRUTH), seed_set=str(path))
    assert first["seed_set"] == "test-set"
    assert evaluate(str(PREDICTION), str(GROUND_TRUTH), seed_set=load_seed_set(path)) == first
    default = evaluate(str(PREDICTION), str(GROUND_TRUTH))
    assert default["seed_set"] == "public-v1"
    assert first["gate"]["status"] == default["gate"]["status"] == "PASS"
    # hand metrics draw nothing and do not move; the object metrics draw and do
    assert first["metrics"]["mpjpe_cam"] == default["metrics"]["mpjpe_cam"]
    assert any(first["metrics"][name]["value"] != default["metrics"][name]["value"]
               for name in ("D_N", "D_V", "D_L"))


@pytest.mark.parametrize("change", [
    dict(schema="egohoir-eval.seed-set.v2"),
    dict(name=" "),
    dict(extra=1),
    dict(registration={"fit": {"method": 1, "gt": 2}}),
    dict(registration={"fit": {"method": 1, "gt": 2}, "selection": {"method": 3, "gt": 4},
                       "final_eval": {"method": 5}}),
    dict(exam_points=2 ** 32),
    dict(assignment_pool=True),
    dict(exam_points=None),
])
def test_invalid_seed_set_file_is_rejected(tmp_path, change):
    path = _seed_set_file(tmp_path, **change)
    with pytest.raises(SeedSetError, match="SEED_SET_INVALID"):
        load_seed_set(str(path))


def test_unknown_or_unreadable_seed_set_is_rejected(tmp_path):
    with pytest.raises(SeedSetError, match="SEED_SET_NOT_FOUND"):
        load_seed_set("no-such-set")
    with pytest.raises(SeedSetError, match="SEED_SET_NOT_FOUND"):
        evaluate(str(PREDICTION), str(GROUND_TRUTH), seed_set=str(tmp_path / "missing.json"))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SeedSetError, match="SEED_SET_UNREADABLE"):
        load_seed_set(str(broken))


def test_evaluate_cli_takes_a_seed_set(tmp_path):
    """``--seed-set`` takes a bundled name or a file; a set that cannot be used is a usage error."""
    def run(*extra):
        return subprocess.run(
            [sys.executable, "-m", "egohoir_eval.evaluate", str(PREDICTION), str(GROUND_TRUTH),
             *extra], capture_output=True, text=True)

    out = tmp_path / "report.json"
    done = run("--output", str(out), "--seed-set", "public-v1")
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["seed_set"] == "public-v1"
    named = tmp_path / "named.json"
    done = run("--output", str(named), "--seed-set", str(_seed_set_file(tmp_path, name="from-file")))
    assert done.returncode == 0, done.stderr
    assert json.loads(named.read_text(encoding="utf-8"))["seed_set"] == "from-file"
    refused = run("--output", str(tmp_path / "never.json"), "--seed-set", "no-such-set")
    assert refused.returncode == 2 and "SEED_SET_NOT_FOUND" in refused.stderr
    assert not (tmp_path / "never.json").exists()


def test_synthetic_generation_is_deterministic():
    """Same seed -> byte-identical arrays; the injected errors are the ones
    the value assertions below pin."""
    ground_truth = generate_ground_truth()
    prediction = perturb(ground_truth)
    with np.load(PREDICTION, allow_pickle=False) as recorded:
        for key in ("hand_joints", "object_vertices", "object_pose"):
            assert np.array_equal(prediction[key], recorded[key]), key
    assert np.allclose(prediction["hand_joints"] - ground_truth["hand_joints"],
                       [0.008, 0.0, 0.0])
    assert prediction["object_vertices"].shape == ground_truth["object_vertices"].shape
    assert np.array_equal(prediction["object_faces"], ground_truth["object_faces"])


def test_frame_count_mismatch_blocked(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    for key in ("hand_joints", "hand_valid", "object_pose", "object_valid"):
        arrays[key] = arrays[key][:-1]
    trimmed = tmp_path / "prediction_short.npz"
    with trimmed.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    with pytest.raises(EvalCaseError, match="frame count mismatch"):
        evaluate(str(trimmed), str(GROUND_TRUTH))


def test_no_common_anchor_blocked(tmp_path):
    with np.load(GROUND_TRUTH, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_valid"][:] = False
    broken = tmp_path / "ground_truth_no_anchor.npz"
    with broken.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    with pytest.raises(EvalCaseError, match="BLOCKED_NO_COMMON_VALID_ANCHOR"):
        evaluate(str(PREDICTION), str(broken))


# -------------------------------------------------------------- tier loading

def test_six_array_file_parses_as_full_tier():
    case = load_case(PREDICTION, "prediction")
    assert case.tier == "full"
    assert case.has_hand and case.has_object
    assert case.frames == 150


def test_hand_only_file_loads_with_hand_tier(tmp_path):
    hand_only = _subset_npz(PREDICTION, HAND_KEYS, tmp_path / "hand_only.npz")
    case = load_case(hand_only, "prediction")
    assert case.tier == "hand"
    assert case.has_hand and not case.has_object
    assert case.object_pose is None and case.hand_joints is not None
    assert case.frames == 150


def test_object_only_file_loads_with_object_tier(tmp_path):
    object_only = _subset_npz(PREDICTION, OBJECT_KEYS, tmp_path / "object_only.npz")
    case = load_case(object_only, "prediction")
    assert case.tier == "object"
    assert not case.has_hand and case.has_object
    assert case.hand_joints is None and case.object_pose is not None
    assert case.frames == 150


def test_missing_array_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "object_faces"}
    incomplete = tmp_path / "prediction_incomplete.npz"
    with incomplete.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    with pytest.raises(EvalCaseError, match="TIER_INVALID"):
        load_case(incomplete, "prediction")


def test_partial_object_lane_rejected_as_tier_invalid(tmp_path):
    keys = HAND_KEYS + ("object_vertices",)
    partial = _subset_npz(PREDICTION, keys, tmp_path / "partial.npz")
    with pytest.raises(EvalCaseError, match="TIER_INVALID"):
        load_case(partial, "prediction")


def test_object_lane_without_valid_mask_rejected_as_tier_invalid(tmp_path):
    keys = ("object_vertices", "object_faces", "object_pose")
    partial = _subset_npz(PREDICTION, keys, tmp_path / "partial2.npz")
    with pytest.raises(EvalCaseError, match="TIER_INVALID"):
        load_case(partial, "prediction")


def test_empty_npz_rejected_as_tier_invalid(tmp_path):
    empty = _write_npz(tmp_path / "empty_arrays.npz", {})
    with pytest.raises(EvalCaseError, match="TIER_INVALID"):
        load_case(empty, "prediction")


def test_extra_array_rejected_as_tier_invalid(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["extra"] = np.zeros(3)
    extra = _write_npz(tmp_path / "extra.npz", arrays)
    with pytest.raises(EvalCaseError, match="TIER_INVALID"):
        load_case(extra, "prediction")


# ---------------------------------------------------------- tiered reporting

def test_report_schema_declares_tiers_and_lanes(report):
    assert report["schema"] == "egohoir-eval.report.v1"
    assert report["evaluator_version"] == "v1"
    assert report["tiers"] == {"prediction": "full", "ground_truth": "full"}
    assert report["lanes"] == {
        "hand": {"prediction": True, "ground_truth": True},
        "object": {"prediction": True, "ground_truth": True},
    }
    assert set(report["metrics"]) == set(LANE_NA_METRICS)


def test_hand_expected_count_is_annotated_hand_frames(tmp_path):
    """The hand denominator is the clip's GT-annotated hand-frame
    instances, not frames*2 (paper protocol; single-hand clips expect one
    hand)."""
    with np.load(GROUND_TRUTH, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["hand_valid"] = arrays["hand_valid"].copy()
    arrays["hand_valid"][:, 0] = False          # left hand not annotated
    arrays["hand_joints"] = arrays["hand_joints"].copy()
    arrays["hand_joints"][:, 0] = np.nan        # invalid rows keep unloaded values
    single_hand = _write_npz(tmp_path / "gt_single_hand.npz", arrays)
    case = load_case(single_hand, "ground_truth")
    result = evaluate(str(PREDICTION), str(single_hand))
    assert case.tier == "full"
    hand = result["metrics"]["mpjpe_cam"]
    assert hand["expected_count"] == 150
    assert hand["eligible_count"] == 150        # right hand only
    assert hand["status"] == "VALID"


def test_interaction_na_expected_count_uses_valid_unit(tmp_path):
    """The N/A interaction branch reports the same count unit as the
    VALID branch (hand x surface-point x joint relation samples)."""
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["hand_valid"] = np.zeros_like(arrays["hand_valid"])
    no_hands = _write_npz(tmp_path / "pred_no_hands.npz", arrays)
    result = evaluate(str(no_hands), str(GROUND_TRUTH))
    expected = 150 * 2 * 50 * 21
    for name in ("D_HO_V", "D_HO_L"):
        metric = result["metrics"][name]
        assert metric["status"] == "N/A"
        assert metric["reason_code"] == "N/A_NO_VALID_INTERACTION_ROWS"
        assert metric["expected_count"] == expected
        assert metric["eligible_count"] == 0


# ------------------------------------------------------- loader strictness

def test_mask_with_illegal_integer_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in HAND_KEYS}
    arrays["hand_valid"] = arrays["hand_valid"].astype(np.int64)
    arrays["hand_valid"][0, 0] = 2              # a value with real semantics, not a mask
    illegal = _write_npz(tmp_path / "illegal_mask.npz", arrays)
    with pytest.raises(EvalCaseError, match="hand_valid must be a bool mask"):
        load_case(illegal, "prediction")


def test_numeric_zero_one_mask_accepted(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in HAND_KEYS}
    arrays["hand_valid"] = arrays["hand_valid"].astype(np.uint8)
    numeric = _write_npz(tmp_path / "numeric_mask.npz", arrays)
    case = load_case(numeric, "prediction")
    assert case.tier == "hand" and case.frames == 150


def test_float_face_indices_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_faces"] = arrays["object_faces"].astype(np.float64)
    floats = _write_npz(tmp_path / "float_faces.npz", arrays)
    with pytest.raises(EvalCaseError, match="object_faces must be an integer"):
        load_case(floats, "prediction")


def test_integer_width_face_indices_accepted(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_faces"] = arrays["object_faces"].astype(np.int32)
    narrow = _write_npz(tmp_path / "int32_faces.npz", arrays)
    case = load_case(narrow, "prediction")
    assert case.tier == "full"


def test_empty_face_array_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_faces"] = np.zeros((0, 3), dtype=np.int64)
    empty = _write_npz(tmp_path / "empty_faces.npz", arrays)
    with pytest.raises(EvalCaseError, match=r"object_faces must be \(F,3\) with F>=1"):
        load_case(empty, "prediction")


# ------------------------------------------------------ raw-dtype strictness

def test_numeric_string_joints_rejected(tmp_path):
    """Numeric strings coerce silently through astype(float64); the loader
    must check the raw dtype first."""
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["hand_joints"] = arrays["hand_joints"].astype(np.str_)
    strings = _write_npz(tmp_path / "string_joints.npz", arrays)
    with pytest.raises(EvalCaseError, match="hand_joints must be a floating-point"):
        load_case(strings, "prediction")


def test_complex_dtype_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_pose"] = arrays["object_pose"].astype(np.complex128)
    complexed = _write_npz(tmp_path / "complex_pose.npz", arrays)
    with pytest.raises(EvalCaseError, match="object_pose must be a floating-point"):
        load_case(complexed, "prediction")


def test_integer_vertices_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["object_vertices"] = (arrays["object_vertices"] * 1000).astype(np.int64)
    integers = _write_npz(tmp_path / "int_vertices.npz", arrays)
    with pytest.raises(EvalCaseError, match="object_vertices must be a floating-point"):
        load_case(integers, "prediction")


def test_float32_inputs_accepted_and_widened(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    for key in ("hand_joints", "object_vertices", "object_pose"):
        arrays[key] = arrays[key].astype(np.float32)
    single = _write_npz(tmp_path / "float32.npz", arrays)
    case = load_case(single, "prediction")
    assert case.tier == "full"
    assert case.hand_joints.dtype == np.float64


def test_validator_rejects_string_joints(tmp_path):
    """Prediction validator and evaluator loader share one format rule."""
    import egohoir_eval.tools.validate_predictions as vp
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in HAND_KEYS}
    arrays["hand_joints"] = arrays["hand_joints"].astype(np.str_)
    _write_npz(predictions / "demo.npz", arrays)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"clip_id": "demo", "frames": 150}\n')
    report = vp.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert "floating-point" in report["invalid"][0]["detail"]


def test_corrupt_npz_rejected_by_both_validators(tmp_path):
    import egohoir_eval.tools.validate_predictions as vp
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "demo.npz").write_bytes(b"PK\x03\x04 not really a zip")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"clip_id": "demo", "frames": 150}\n')
    report = vp.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert "unreadable NPZ" in report["invalid"][0]["detail"]


def test_hand_only_pair_scores_hand_lane_only(report, tier_files):
    hand_report = evaluate(str(tier_files["pred_hand"]), str(tier_files["gt_hand"]))
    assert hand_report["tiers"] == {"prediction": "hand", "ground_truth": "hand"}
    assert hand_report["lanes"]["object"] == {"prediction": False, "ground_truth": False}
    assert "gate" not in hand_report
    assert "anchor_frame" not in hand_report
    for name in ("mpjpe_cam", "mpjpe_rr"):
        assert hand_report["metrics"][name] == report["metrics"][name]
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        metric = hand_report["metrics"][name]
        assert metric["status"] == "N/A"
        assert metric["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"
        assert metric["value"] is None and metric["eligible_count"] == 0


def test_object_only_pair_scores_object_lane_only(report, tier_files):
    object_report = evaluate(str(tier_files["pred_object"]), str(tier_files["gt_object"]))
    assert object_report["tiers"] == {"prediction": "object", "ground_truth": "object"}
    assert object_report["gate"]["status"] == report["gate"]["status"] == "PASS"
    assert object_report["anchor_frame"] == report["anchor_frame"]
    assert object_report["gate"]["failed_checks"] == report["gate"]["failed_checks"]
    for name in ("D_N", "D_V", "D_L"):
        assert object_report["metrics"][name] == report["metrics"][name]
    for name in ("mpjpe_cam", "mpjpe_rr", "D_HO_V", "D_HO_L"):
        metric = object_report["metrics"][name]
        assert metric["status"] == "N/A"
        assert metric["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"


def test_pred_hand_gt_full_reports_method_side_undelivered(report, tier_files):
    mixed = evaluate(str(tier_files["pred_hand"]), str(GROUND_TRUTH))
    assert mixed["tiers"] == {"prediction": "hand", "ground_truth": "full"}
    assert mixed["lanes"]["object"] == {"prediction": False, "ground_truth": True}
    for name in ("mpjpe_cam", "mpjpe_rr"):
        assert mixed["metrics"][name] == report["metrics"][name]
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        assert mixed["metrics"][name]["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"
    assert "gate" not in mixed and "anchor_frame" not in mixed


def test_pred_full_gt_hand_reports_gt_side_unavailable(report, tier_files):
    mixed = evaluate(str(PREDICTION), str(tier_files["gt_hand"]))
    assert mixed["tiers"] == {"prediction": "full", "ground_truth": "hand"}
    assert mixed["lanes"]["object"] == {"prediction": True, "ground_truth": False}
    for name in ("mpjpe_cam", "mpjpe_rr"):
        assert mixed["metrics"][name] == report["metrics"][name]
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        assert mixed["metrics"][name]["reason_code"] == "N/A_GT_SIDE_UNAVAILABLE"
    assert "gate" not in mixed and "anchor_frame" not in mixed


def test_pred_object_gt_full_reports_method_side_undelivered(report, tier_files):
    mixed = evaluate(str(tier_files["pred_object"]), str(GROUND_TRUTH))
    assert mixed["tiers"] == {"prediction": "object", "ground_truth": "full"}
    assert mixed["lanes"]["hand"] == {"prediction": False, "ground_truth": True}
    assert mixed["gate"]["status"] == "PASS" and mixed["anchor_frame"] == 0
    for name in ("D_N", "D_V", "D_L"):
        assert mixed["metrics"][name] == report["metrics"][name]
    for name in ("mpjpe_cam", "mpjpe_rr", "D_HO_V", "D_HO_L"):
        assert mixed["metrics"][name]["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"


def test_pred_full_gt_object_reports_gt_side_unavailable(report, tier_files):
    mixed = evaluate(str(PREDICTION), str(tier_files["gt_object"]))
    assert mixed["tiers"] == {"prediction": "full", "ground_truth": "object"}
    assert mixed["lanes"]["hand"] == {"prediction": True, "ground_truth": False}
    for name in ("D_N", "D_V", "D_L"):
        assert mixed["metrics"][name] == report["metrics"][name]
    for name in ("mpjpe_cam", "mpjpe_rr", "D_HO_V", "D_HO_L"):
        assert mixed["metrics"][name]["reason_code"] == "N/A_GT_SIDE_UNAVAILABLE"


def test_pred_hand_gt_object_checks_method_side_first(tier_files):
    crossed = evaluate(str(tier_files["pred_hand"]), str(tier_files["gt_object"]))
    assert crossed["tiers"] == {"prediction": "hand", "ground_truth": "object"}
    assert crossed["lanes"] == {
        "hand": {"prediction": True, "ground_truth": False},
        "object": {"prediction": False, "ground_truth": True},
    }
    for name in ("mpjpe_cam", "mpjpe_rr"):
        assert crossed["metrics"][name]["reason_code"] == "N/A_GT_SIDE_UNAVAILABLE"
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        assert crossed["metrics"][name]["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"
    for name in LANE_NA_METRICS:
        assert crossed["metrics"][name]["status"] == "N/A"
        assert crossed["metrics"][name]["value"] is None


def test_hand_only_frame_count_mismatch_blocked(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in HAND_KEYS}
    arrays["hand_joints"] = arrays["hand_joints"][:-1]
    arrays["hand_valid"] = arrays["hand_valid"][:-1]
    short = _write_npz(tmp_path / "pred_hand_short.npz", arrays)
    with pytest.raises(EvalCaseError, match="frame count mismatch"):
        evaluate(str(short), str(GROUND_TRUTH))


def test_object_only_frame_count_mismatch_blocked(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in OBJECT_KEYS}
    arrays["object_pose"] = arrays["object_pose"][:-1]
    arrays["object_valid"] = arrays["object_valid"][:-1]
    short = _write_npz(tmp_path / "pred_object_short.npz", arrays)
    with pytest.raises(EvalCaseError, match="frame count mismatch"):
        evaluate(str(short), str(GROUND_TRUTH))


def test_registration_runs_only_with_object_lane_on_both_sides(monkeypatch, report, tier_files):
    module = sys.modules[evaluate.__module__]
    real_registration = module.run_registration
    calls = []

    def spy(prediction, ground_truth, anchor, seeds, max_iterations=80):
        calls.append((prediction.tier, ground_truth.tier, anchor, seeds.name))
        return real_registration(prediction, ground_truth, anchor, seeds, max_iterations)

    monkeypatch.setattr(module, "run_registration", spy)
    gated = [
        evaluate(str(tier_files["pred_hand"]), str(tier_files["gt_hand"])),
        evaluate(str(tier_files["pred_hand"]), str(GROUND_TRUTH)),
        evaluate(str(PREDICTION), str(tier_files["gt_hand"])),
    ]
    for mixed in gated:
        assert "gate" not in mixed and "anchor_frame" not in mixed
    assert calls == []

    evaluate(str(PREDICTION), str(GROUND_TRUTH))
    assert calls == [("full", "full", report["anchor_frame"], "public-v1")]


# ======================================================================
# from tests/test_scoring.py
# ======================================================================

import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

from egohoir_eval.eval.scoring import (
    CAPS_M,
    HAND_TRACK_METRICS,
    HO_TRACK_METRICS,
    aggregate_metric_means,
    clip_availability_quality,
    normalized_accuracy,
    score_population,
)


def hand_report(mpjpe_cam, mpjpe_rr, eligible=300, expected=300):
    return {
        "gate": {"status": "PASS"},
        "metrics": {
            "mpjpe_cam": {"value": mpjpe_cam, "status": "VALID",
                          "eligible_count": eligible, "expected_count": expected},
            "mpjpe_rr": {"value": mpjpe_rr, "status": "VALID",
                         "eligible_count": eligible, "expected_count": expected},
        },
    }


def ho_report(d_n=0.05, d_v=0.05, d_l=0.005, d_ho_v=None, d_ho_l=None, gate="PASS"):
    metrics = {
        "mpjpe_cam": {"value": 0.05, "status": "VALID", "eligible_count": 300, "expected_count": 300},
        "D_N": {"value": d_n, "status": "VALID", "eligible_count": 7500, "expected_count": 7500},
        "D_V": {"value": d_v, "status": "VALID", "eligible_count": 183750, "expected_count": 183750},
        "D_L": {"value": d_l, "status": "VALID", "eligible_count": 183750, "expected_count": 183750},
        "D_HO_V": {"value": d_ho_v, "status": "VALID" if d_ho_v is not None else "N/A",
                   "eligible_count": 315000, "expected_count": 315000,
                   **({} if d_ho_v is not None else {"reason_code": "N/A_NO_VALID_INTERACTION_ROWS"})},
        "D_HO_L": {"value": d_ho_l, "status": "VALID" if d_ho_l is not None else "N/A",
                   "eligible_count": 315000, "expected_count": 315000},
    }
    return {"gate": {"status": gate}, "metrics": metrics}


# ------------------------------------------------------------ paper protocol

def test_caps_match_paper_protocol():
    assert CAPS_M == {
        "mpjpe_cam": 0.300, "mpjpe_rr": 0.100,
        "D_N": 0.450, "D_V": 0.200, "D_L": 0.050, "D_HO_V": 0.400, "D_HO_L": 0.350,
    }


def test_normalized_accuracy_bounds():
    assert normalized_accuracy(0.0, 0.300) == 1.0
    assert normalized_accuracy(0.150, 0.300) == 0.5
    assert normalized_accuracy(0.300, 0.300) == 0.0
    assert normalized_accuracy(0.500, 0.300) == 0.0
    assert normalized_accuracy(None, 0.300) == 0.0


def test_perfect_hand_prediction_full_score():
    aq = clip_availability_quality(hand_report(0.0, 0.0), "hand")
    assert aq["availability"] == 1.0 and aq["quality"] == 1.0 and aq["slot"] == 1.0


def test_cap_saturation_scores_zero():
    aq = clip_availability_quality(hand_report(0.4, 0.2), "hand")
    assert aq["quality"] == 0.0


def test_hand_quality_is_half_half():
    aq = clip_availability_quality(hand_report(0.15, 0.0), "hand")
    assert math.isclose(aq["quality"], 0.75)


def test_partial_availability():
    aq = clip_availability_quality(hand_report(0.0, 0.0, eligible=150, expected=300), "hand")
    assert aq["availability"] == 0.5
    assert math.isclose(aq["slot"], 0.5)


def test_no_valid_hand_rows_zero_availability():
    aq = clip_availability_quality(hand_report(None, None, eligible=0, expected=300), "hand")
    assert aq["availability"] == 0.0 and aq["quality"] is None and aq["slot"] == 0.0


def test_gate_failure_zero_availability():
    aq = clip_availability_quality(ho_report(gate="BLOCKED"), "hand_object")
    assert aq["availability"] == 0.0 and aq["quality"] is None and aq["slot"] == 0.0


def test_missing_interaction_zero_terms_retained():
    """Gate passes, interaction outputs missing: interaction accuracies are
    zero and all five terms stay in the mean."""
    aq = clip_availability_quality(ho_report(d_ho_v=None, d_ho_l=None), "hand_object")
    assert aq["availability"] == 1.0
    object_only = (
        normalized_accuracy(0.05, CAPS_M["D_N"])
        + normalized_accuracy(0.05, CAPS_M["D_V"])
        + normalized_accuracy(0.005, CAPS_M["D_L"])
    ) / 5.0
    assert math.isclose(aq["quality"], object_only)


def test_hand_mpjpe_not_in_ho_track():
    """Hand MPJPE never enters the hand-object quality: a report with
    perfect object/interaction errors and a terrible hand error still
    scores quality 1.0."""
    perfect_ho = ho_report(d_n=0.0, d_v=0.0, d_l=0.0, d_ho_v=0.0, d_ho_l=0.0)
    perfect_ho["metrics"]["mpjpe_cam"]["value"] = 0.5  # far beyond the hand cap
    aq = clip_availability_quality(perfect_ho, "hand_object")
    assert math.isclose(aq["quality"], 1.0)


def test_population_missing_clip_zero_credit():
    clips = [
        {"slice_id": "a", "status": "VALID", "report": hand_report(0.0, 0.0)},
        {"slice_id": "b", "status": "MISSING_PREDICTION", "expected_hand_frames": 300},
    ]
    result = score_population(clips, "hand", population=2)
    assert math.isclose(result["S"], 0.5) and math.isclose(result["a"], 0.5)
    assert math.isclose(result["q"], 1.0)
    assert result["expected_hand_frames"] == 600            # the missing clip's stay in the denominator
    assert [record["expected_hand_frames"] for record in result["per_clip"]] == [300, 300]


def test_hand_track_weighs_a_clip_by_its_annotated_hand_frames():
    """A clip with 300 annotated hand-frame instances weighs twice a clip with 150; a clip that
    delivered half of its instances contributes half of its quality, weighed the same."""
    clips = [
        {"slice_id": "a", "status": "VALID", "report": hand_report(0.0, 0.0, eligible=150, expected=300)},
        {"slice_id": "b", "status": "VALID", "report": hand_report(0.0, 0.0, eligible=150, expected=150)},
        {"slice_id": "c", "status": "MISSING_PREDICTION", "expected_hand_frames": 150},
    ]
    result = score_population(clips, "hand", population=3)
    assert result["expected_hand_frames"] == 600
    assert math.isclose(result["S"], (300 * 0.5 + 150 * 1.0) / 600)      # 0.375; a clip mean would read 0.5
    assert math.isclose(result["a"], (150 + 150) / 600)
    assert math.isclose(result["q"], 1.0)
    # the order the clips are listed in does not change a figure
    shuffled = score_population(list(reversed(clips)), "hand", population=3)
    assert (shuffled["S"], shuffled["a"], shuffled["q"]) == (result["S"], result["a"], result["q"])


def test_hand_track_clip_without_its_hand_frame_count_is_refused():
    """A clip cannot silently leave a denominator of hand-frame instances."""
    with pytest.raises(ValueError, match="annotated hand-frame count"):
        score_population([{"slice_id": "a", "status": "MISSING_PREDICTION"}], "hand", population=1)
    with pytest.raises(ValueError, match="every clip of the population"):
        score_population([{"slice_id": "a", "status": "VALID", "report": hand_report(0, 0)}], "hand", population=2)


def test_hand_track_mean_error_is_also_weighed_by_valid_hand_frames():
    """The summary keeps the per-clip mean and adds the mean over every valid hand-frame instance: each
    clip's error weighs the clip's valid instances. A clip whose metric is N/A enters neither."""
    unavailable = hand_report(None, None, eligible=0, expected=300)
    unavailable["metrics"]["mpjpe_cam"].update(status="N/A")
    unavailable["metrics"]["mpjpe_rr"].update(status="N/A")
    clips = [
        {"slice_id": "a", "status": "VALID", "report": hand_report(0.10, 0.030, eligible=300, expected=300)},
        {"slice_id": "b", "status": "VALID", "report": hand_report(0.20, 0.050, eligible=100, expected=150)},
        {"slice_id": "c", "status": "VALID", "report": unavailable},
    ]
    means = aggregate_metric_means(clips, HAND_TRACK_METRICS, "hand")
    assert means["mpjpe_cam"] == {
        "mean_m": pytest.approx(0.15),
        "clips": 2,
        "hand_frame_mean_m": pytest.approx((0.10 * 300 + 0.20 * 100) / 400),        # 0.125
        "valid_hand_frames": 400,
    }
    assert means["mpjpe_rr"]["hand_frame_mean_m"] == pytest.approx((0.030 * 300 + 0.050 * 100) / 400)
    assert means["mpjpe_rr"]["valid_hand_frames"] == 400
    # the order the clips are listed in does not change a figure
    assert aggregate_metric_means(list(reversed(clips)), HAND_TRACK_METRICS, "hand") == means
    nothing = aggregate_metric_means([clips[2], {"slice_id": "d", "status": "MISSING_PREDICTION"}],
                                     HAND_TRACK_METRICS, "hand")
    assert nothing["mpjpe_cam"] == {"mean_m": None, "clips": 0, "hand_frame_mean_m": None, "valid_hand_frames": 0}


def test_hand_object_track_keeps_the_per_clip_mean_alone():
    """The hand-object track's mean errors stay per-clip means: no hand-frame figure there."""
    clips = [
        {"slice_id": "a", "status": "VALID", "report": ho_report()},
        {"slice_id": "c", "status": "MISSING_PREDICTION"},
    ]
    means = aggregate_metric_means(clips, HO_TRACK_METRICS, "hand_object")
    assert means["D_N"] == {"mean_m": 0.05, "clips": 1}
    assert all(set(entry) == {"mean_m", "clips"} for entry in means.values())
    with pytest.raises(ValueError, match="track"):
        aggregate_metric_means(clips, HO_TRACK_METRICS, "objects_only")


def test_all_zero_availability_q_is_null():
    clips = [{"slice_id": "a", "status": "MISSING_PREDICTION", "expected_hand_frames": 300}]
    result = score_population(clips, "hand", population=1)
    assert result["S"] == 0.0 and result["a"] == 0.0 and result["q"] is None


def test_identity_s_equals_a_times_q():
    clips = [
        {"slice_id": "a", "status": "VALID", "report": hand_report(0.1, 0.02, 200, 300)},
        {"slice_id": "b", "status": "VALID", "report": hand_report(0.25, 0.09, 300, 300)},
        {"slice_id": "c", "status": "MISSING_PREDICTION", "expected_hand_frames": 150},
    ]
    result = score_population(clips, "hand", population=3)
    assert result["q"] is not None
    assert math.isclose(result["S"], result["a"] * result["q"], rel_tol=1e-12)


def test_infrastructure_error_marks_incomplete():
    clips = [
        {"slice_id": "a", "status": "VALID", "report": hand_report(0.0, 0.0)},
        {"slice_id": "b", "status": "EVALUATOR_ERROR", "infrastructure_error": True, "expected_hand_frames": 300},
    ]
    result = score_population(clips, "hand", population=2)
    assert result["infrastructure_error_clip_ids"] == ["b"]
    assert result["evaluation_completed"] is False
    assert math.isclose(result["S"], 0.5)  # zero credit, denominator kept


def test_population_must_cover_clips():
    with pytest.raises(ValueError, match="population"):
        score_population([{"slice_id": "a", "status": "VALID", "report": hand_report(0, 0)}],
                         "hand", population=0)


def test_unknown_track_rejected():
    with pytest.raises(ValueError, match="track"):
        clip_availability_quality(hand_report(0, 0), "objects_only")


def test_track_metric_groups():
    assert HAND_TRACK_METRICS == ("mpjpe_cam", "mpjpe_rr")
    assert HO_TRACK_METRICS == ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L")


# ======================================================================
# from tests/test_benchmark.py
# ======================================================================

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from egohoir_eval.evaluate_benchmark import run_benchmark
from egohoir_eval.example.synthetic.generate_demo import generate_ground_truth, perturb

# A second directory for this section's files; the first one (_SYNTH) is still in use above.
_SYNTH_2 = tempfile.TemporaryDirectory(prefix="egohoir-synth-", ignore_cleanup_errors=True)
_SYNTH_DIR = Path(_SYNTH_2.name)


_GT = generate_ground_truth()
_PRED = perturb(_GT)
PREDICTION = _write_npz(_SYNTH_DIR / "prediction.npz", _PRED)
GROUND_TRUTH = _write_npz(_SYNTH_DIR / "ground_truth.npz", _GT)


def _write_manifest(path: Path, records: list[dict]) -> Path:
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path


@pytest.fixture()
def manifest(tmp_path: Path) -> Path:
    return _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
    ])


def _copy_prediction(predictions: Path, name: str = "demo.npz", source: Path = PREDICTION) -> Path:
    predictions.mkdir(parents=True, exist_ok=True)
    target = predictions / name
    with np.load(source, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with target.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return predictions


# --------------------------------------------------------------------- happy

def test_benchmark_hand_object_track_on_demo(manifest, tmp_path):
    predictions = _copy_prediction(tmp_path / "predictions")
    summary = run_benchmark("egohoir-v1-native-hoi", manifest, predictions,
                            "hand_object", tmp_path / "results")
    assert summary["status"] == "completed"
    assert summary["evaluation_completed"] is True
    assert summary["population"] == {"expected_clips": 1, "evaluated_clips": 1}
    assert summary["scores"]["a"] == 1.0
    assert summary["scores"]["q"] is not None and 0 < summary["scores"]["q"] < 1
    assert summary["scores"]["S"] == summary["scores"]["q"]
    assert summary["status_counts"] == {"VALID": 1}
    assert summary["scores"]["caps_m"] == {
        "D_N": 0.45, "D_V": 0.2, "D_L": 0.05, "D_HO_V": 0.4, "D_HO_L": 0.35}
    assert summary["metric_means"]["D_N"]["mean_m"] == pytest.approx(0.004141707, abs=1e-6)


def test_benchmark_hand_track_on_demo(manifest, tmp_path):
    predictions = _copy_prediction(tmp_path / "predictions")
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions,
                            "hand", tmp_path / "results")
    # mpjpe_cam = 8 mm -> acc = 1 - 0.008/0.3; mpjpe_rr = 0 -> acc = 1.
    expected_q = 0.5 * (1 - 0.008 / 0.3) + 0.5 * 1.0
    assert summary["scores"]["q"] == pytest.approx(expected_q)
    assert summary["scores"]["S"] == pytest.approx(expected_q)
    assert summary["population"] == {"expected_clips": 1, "evaluated_clips": 1, "expected_hand_frames": 300}
    assert "E_i" in summary["scores"]["formula"]
    for name, error in (("mpjpe_cam", 0.008), ("mpjpe_rr", 0.0)):
        assert summary["metric_means"][name] == {"mean_m": pytest.approx(error), "clips": 1,
                                                 "hand_frame_mean_m": pytest.approx(error), "valid_hand_frames": 300}


def test_benchmark_in_worker_processes_gives_the_same_numbers(manifest, tmp_path):
    """`--jobs` above 1 evaluates the clips in worker processes: the same per-clip records and summary,
    the elapsed time apart."""
    predictions = _copy_prediction(tmp_path / "predictions")
    one = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "one")
    many = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "many", jobs=2)
    assert (tmp_path / "many" / "per_clip.jsonl").read_text() == (tmp_path / "one" / "per_clip.jsonl").read_text()
    del one["elapsed_seconds"], many["elapsed_seconds"]
    assert many == one


def test_benchmark_names_its_track(manifest, tmp_path):
    """A benchmark id names one track: the run takes its track from the id, a track that is
    not the benchmark's own stops the run, and so does an id that is not a benchmark."""
    predictions = _copy_prediction(tmp_path / "predictions")
    own = run_benchmark("egohoir-v1-native-hand", manifest, predictions, None, tmp_path / "own")
    assert own["track"] == "hand" and own["benchmark_id"] == "egohoir-v1-native-hand"
    with pytest.raises(SystemExit, match="is not the track of"):
        run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand_object", tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()
    with pytest.raises(SystemExit, match="unknown benchmark"):
        run_benchmark("egohoir-v1-native-hoii", manifest, predictions, "hand_object", tmp_path / "typo")
    assert not (tmp_path / "typo").exists()


def test_hand_track_summary_weighs_the_mean_error_by_valid_hand_frames(tmp_path):
    """Two delivered clips, 300 and 150 valid hand-frame instances, with different errors: the summary keeps
    the per-clip mean and adds the mean over every valid hand frame, which weighs the larger clip twice."""
    with np.load(GROUND_TRUTH, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["hand_valid"][:75] = False
    short = _write_npz(tmp_path / "short_gt.npz", arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
        {"clip_id": "short", "gt_path": str(short), "frames": 150},
    ])
    predictions = _copy_prediction(tmp_path / "predictions")                    # demo.npz
    with np.load(PREDICTION, allow_pickle=False) as archive:
        moved = {k: archive[k] for k in archive.files}
    moved["hand_joints"] = moved["hand_joints"] + np.array([0.0, 0.0, 0.05])     # the hands 5 cm further along z
    _write_npz(predictions / "short.npz", moved)
    out = tmp_path / "results"
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", out)
    assert summary["status"] == "completed" and summary["population"]["evaluated_clips"] == 2
    rows = {row["clip_id"]: row for row in
            (json.loads(line) for line in (out / "per_clip.jsonl").read_text().splitlines())}
    assert [rows[c]["metrics"]["mpjpe_cam"]["eligible_count"] for c in ("demo", "short")] == [300, 150]
    for name in HAND_TRACK_METRICS:
        large, small = (rows[c]["metrics"][name]["value"] for c in ("demo", "short"))
        assert summary["metric_means"][name] == {
            "mean_m": pytest.approx((large + small) / 2),
            "clips": 2,
            "hand_frame_mean_m": pytest.approx((large * 300 + small * 150) / 450),
            "valid_hand_frames": 450,
        }
    camera = summary["metric_means"]["mpjpe_cam"]
    assert not math.isclose(camera["mean_m"], camera["hand_frame_mean_m"])       # the two means differ here


def test_hand_track_weighs_a_missing_clip_by_its_reference(tmp_path):
    """Two clips, 300 and 150 annotated hand-frame instances; the smaller one is not delivered. Its
    instances are read from the reference and stay in the denominator of S and a."""
    with np.load(GROUND_TRUTH, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    arrays["hand_valid"][:75] = False
    short = _write_npz(tmp_path / "short_gt.npz", arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
        {"clip_id": "short", "gt_path": str(short), "frames": 150},
    ])
    predictions = _copy_prediction(tmp_path / "predictions")          # demo.npz only
    out = tmp_path / "results"
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", out)
    assert summary["status"] == "completed" and summary["evaluation_completed"] is True
    assert summary["population"] == {"expected_clips": 2, "evaluated_clips": 1, "expected_hand_frames": 450}
    expected_q = 0.5 * (1 - 0.008 / 0.3) + 0.5 * 1.0
    assert summary["scores"]["q"] == pytest.approx(expected_q)
    assert summary["scores"]["S"] == pytest.approx(expected_q * 300 / 450)     # a clip mean would read q / 2
    assert summary["scores"]["a"] == pytest.approx(300 / 450)
    rows = {row["clip_id"]: row for row in
            (json.loads(line) for line in (out / "per_clip.jsonl").read_text().splitlines())}
    assert rows["demo"]["expected_hand_frames"] == 300 == rows["demo"]["metrics"]["mpjpe_cam"]["expected_count"]
    assert rows["short"]["status"] == "MISSING_PREDICTION" and rows["short"]["expected_hand_frames"] == 150
    # the per-clip records re-aggregate to the summary, exactly
    again = score_population([{"slice_id": r["clip_id"], "status": r["status"], "expected_hand_frames": r["expected_hand_frames"],
                               "aq": {"availability": r["availability"], "quality": r["quality"], "slot": r["slot"]}}
                              for r in rows.values()], "hand", population=2)
    assert (again["S"], again["a"], again["q"]) == (summary["scores"]["S"], summary["scores"]["a"], summary["scores"]["q"])


def test_hand_object_track_keeps_every_clip_weighing_one(tmp_path):
    """The hand–object track's denominator is its clips: a clip without a report needs no count."""
    clips = [
        {"slice_id": "a", "status": "VALID", "report": ho_report()},
        {"slice_id": "b", "status": "GATE_FAILED", "report": ho_report(gate="BLOCKED")},
        {"slice_id": "c", "status": "MISSING_PREDICTION"},
    ]
    result = score_population(clips, "hand_object", population=3)
    quality = clip_availability_quality(ho_report(), "hand_object")["quality"]
    assert math.isclose(result["S"], quality / 3) and math.isclose(result["a"], 1 / 3)
    assert math.isclose(result["q"], quality)
    assert "expected_hand_frames" not in result and "expected_hand_frames" not in result["per_clip"][0]


def test_benchmark_outputs_and_reaggregation(manifest, tmp_path):
    predictions = _copy_prediction(tmp_path / "predictions")
    out = tmp_path / "results"
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", out)
    for name in ("summary.json", "per_clip.jsonl", "evaluation_metadata.json"):
        assert (out / name).is_file()
    rows = [json.loads(line) for line in (out / "per_clip.jsonl").read_text().splitlines()]
    assert [row["clip_id"] for row in rows] == ["demo"]
    assert rows[0]["status"] == "VALID"
    assert rows[0]["availability"] == 1.0
    assert rows[0]["slot"] == pytest.approx(summary["scores"]["S"])
    # the records' metric blocks re-aggregate to the summary's means, exactly
    again = aggregate_metric_means([{"slice_id": r["clip_id"], "status": r["status"], "report": {"metrics": r["metrics"]}}
                                    for r in rows], HAND_TRACK_METRICS, "hand")
    assert again == summary["metric_means"]
    metadata = json.loads((out / "evaluation_metadata.json").read_text())
    assert metadata["evaluator_version"] == summary["evaluator_version"]
    assert metadata["seed_set"] == summary["seed_set"] == "public-v1"
    assert metadata["manifest_clips"] == 1


def test_benchmark_runner_names_its_seed_set(manifest, tmp_path):
    """The runner takes a seed set too: a file by path, and its name lands in the summary
    and the run metadata; a set that cannot be used stops the run."""
    predictions = _copy_prediction(tmp_path / "predictions")
    default = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "default")
    assert default["seed_set"] == "public-v1"
    named = _seed_set_file(tmp_path, name="run-set")
    custom = run_benchmark("egohoir-v1-native-hoi", manifest, predictions, "hand_object",
                           tmp_path / "custom", seed_set=str(named))
    assert custom["seed_set"] == "run-set"
    metadata = json.loads((tmp_path / "custom" / "evaluation_metadata.json").read_text())
    assert metadata["seed_set"] == "run-set"
    with pytest.raises(SystemExit, match="SEED_SET_NOT_FOUND"):
        run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand",
                      tmp_path / "never", seed_set="no-such-set")
    assert not (tmp_path / "never").exists()


def test_result_schema_required_fields(manifest, tmp_path):
    """The summary satisfies schemas/result.schema.json (required fields,
    enums, and null-instead-of-NaN policy checked structurally)."""
    predictions = _copy_prediction(tmp_path / "predictions")
    summary = run_benchmark("egohoir-v1-native-hoi", manifest, predictions,
                            "hand_object", tmp_path / "results")
    schema = json.loads((ROOT / "src" / "egohoir_eval" / "schemas" / "result.schema.json").read_text())
    for field in schema["required"]:
        assert field in summary, field
    assert summary["schema"] == schema["properties"]["schema"]["const"]
    assert summary["track"] in schema["properties"]["track"]["enum"]
    assert summary["status"] in schema["properties"]["status"]["enum"]
    assert isinstance(summary["evaluation_completed"], bool)
    for name, record in summary["metric_means"].items():
        assert set(record) == {"mean_m", "clips"}                   # the hand-object track: per-clip means alone
    assert set(schema["properties"]["metric_means"]["additionalProperties"]["properties"]) == {
        "mean_m", "clips", "hand_frame_mean_m", "valid_hand_frames"}
    assert "null" in schema["properties"]["scores"]["properties"]["q"]["type"]
    text = (tmp_path / "results" / "summary.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    example = json.loads((ROOT / "src" / "egohoir_eval" / "schemas" / "result.example.json").read_text())
    for field in schema["required"]:
        assert field in example, field


# ------------------------------------------------------- zero-credit states

def test_missing_prediction_is_zero_credit_not_error(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
    ])
    summary = run_benchmark("egohoir-v1-native-hand", manifest, tmp_path / "empty_predictions",
                            "hand", tmp_path / "results")
    assert summary["status"] == "completed"
    assert summary["evaluation_completed"] is True
    assert summary["status_counts"] == {"MISSING_PREDICTION": 1}
    assert summary["scores"] == {"S": 0.0, "a": 0.0, "q": None,
                                 "formula": summary["scores"]["formula"],
                                 "caps_m": summary["scores"]["caps_m"]}
    assert summary["population"] == {"expected_clips": 1, "evaluated_clips": 0, "expected_hand_frames": 300}


def test_hand_track_missing_clip_with_an_unreadable_reference_is_not_completed(tmp_path):
    """On the hand track a clip that was not delivered is weighed by its reference: a reference that
    cannot be read is the organizer's failure, so the run is not a completed evaluation."""
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(tmp_path / "missing_gt.npz"), "frames": 150},
    ])
    summary = run_benchmark("egohoir-v1-native-hand", manifest, tmp_path / "empty_predictions",
                            "hand", tmp_path / "results")
    assert summary["status"] == "completed_with_infrastructure_errors"
    assert summary["evaluation_completed"] is False
    assert summary["status_counts"] == {"REFERENCE_ERROR": 1}


def test_invalid_format_prediction(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
    ])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "object_valid"}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "results")
    assert summary["status_counts"] == {"INVALID_FORMAT": 1}
    assert summary["scores"]["S"] == 0.0
    rows = [json.loads(line) for line in (tmp_path / "results" / "per_clip.jsonl").read_text().splitlines()]
    assert "TIER_INVALID" in rows[0]["reason_code"]


def test_frame_count_mismatch_is_invalid_format(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 149},
    ])
    predictions = _copy_prediction(tmp_path / "predictions")
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "results")
    assert summary["status_counts"] == {"INVALID_FORMAT": 1}
    assert summary["population"]["evaluated_clips"] == 0


def test_reference_error_blocks_official_claim(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(tmp_path / "missing_gt.npz"), "frames": 150},
    ])
    predictions = _copy_prediction(tmp_path / "predictions")
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "results")
    assert summary["status"] == "completed_with_infrastructure_errors"
    assert summary["evaluation_completed"] is False
    assert summary["status_counts"] == {"REFERENCE_ERROR": 1}


def test_registration_that_cannot_end_scores_zero_and_the_run_completes(tmp_path):
    """A submission cannot make its own evaluation incomplete: the clip whose
    registration cannot end stays in the denominator at zero credit, and the run is a
    completed evaluation."""
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "ok", "gt_path": str(GROUND_TRUTH), "frames": 150},
        {"clip_id": "too_large", "gt_path": str(GROUND_TRUTH), "frames": 150},
    ])
    predictions = _copy_prediction(tmp_path / "predictions", "ok.npz")
    with np.load(PREDICTION, allow_pickle=False) as archive:
        vertices = archive["object_vertices"]
    _object_mesh_replaced(PREDICTION, vertices * 12.0, predictions / "too_large.npz")
    out = tmp_path / "results"
    summary = run_benchmark("egohoir-v1-native-hoi", manifest, predictions, "hand_object", out)
    assert summary["status"] == "completed"
    assert summary["evaluation_completed"] is True
    assert summary["status_counts"] == {"VALID": 1, "GATE_FAILED": 1}
    assert summary["population"]["evaluated_clips"] == 2
    rows = {row["clip_id"]: row for row in
            (json.loads(line) for line in (out / "per_clip.jsonl").read_text().splitlines())}
    assert rows["ok"]["status"] == "VALID"
    failed = rows["too_large"]
    assert failed["status"] == "GATE_FAILED"
    assert failed["gate_reason_code"] == "BLOCKED_SCALE_BOUNDARY_PRESSURE"
    assert failed["availability"] == 0.0 and failed["quality"] is None and failed["slot"] == 0.0
    assert "infrastructure_error" not in failed
    assert summary["scores"]["S"] == pytest.approx(rows["ok"]["slot"] / 2)
    assert summary["scores"]["a"] == pytest.approx(0.5)


def test_unknown_prediction_files_are_listed(manifest, tmp_path):
    predictions = _copy_prediction(tmp_path / "predictions")
    np.savez_compressed(predictions / "stray.npz", junk=np.zeros(2))
    summary = run_benchmark("egohoir-v1-native-hand", manifest, predictions, "hand", tmp_path / "results")
    assert summary["unknown_prediction_files"] == ["stray.npz"]
    assert summary["status_counts"] == {"VALID": 1}


def test_duplicate_manifest_clip_ids_rejected(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
        {"clip_id": "demo", "gt_path": str(GROUND_TRUTH), "frames": 150},
    ])
    with pytest.raises(SystemExit, match="MANIFEST_DUPLICATE_CLIP_ID"):
        run_benchmark("egohoir-v1-native-hand", manifest, tmp_path / "predictions", "hand", tmp_path / "results")


def test_cli_runs_and_exits_zero(manifest, tmp_path):
    predictions = _copy_prediction(tmp_path / "predictions")
    result = subprocess.run(
        [sys.executable, "-m", "egohoir_eval.evaluate_benchmark",
         "--benchmark", "egohoir-v1-native-hand", "--manifest", str(manifest),
         "--predictions", str(predictions), "--track", "hand",
         "--seed-set", "public-v1",
         "--output", str(tmp_path / "cli_results")],
        check=True, capture_output=True,
    )
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed" and payload["population"] == 1
    assert payload["seed_set"] == "public-v1"




def test_hand_only_prediction_vs_full_gt_skips_registration(report, tier_files):
    """A hand-only submission against a FULL six-array GT
    reference must never enter object registration or the gate; hand
    metrics still compute, object metrics are typed N/A."""
    mixed = evaluate(str(tier_files["pred_hand"]), str(GROUND_TRUTH))
    assert mixed["tiers"] == {"prediction": "hand", "ground_truth": "full"}
    assert mixed["lanes"]["object"] == {"prediction": False, "ground_truth": True}
    assert "gate" not in mixed and "anchor_frame" not in mixed
    for name in ("mpjpe_cam", "mpjpe_rr"):
        assert mixed["metrics"][name]["status"] != "N/A"
    for name in ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L"):
        metric = mixed["metrics"][name]
        assert metric["status"] == "N/A"
        assert metric["reason_code"] == "N/A_METHOD_SIDE_UNDELIVERED"
