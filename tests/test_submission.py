"""Submission tooling: prediction validation, packaging, bundle gate,
and archive safety — synthetic data only."""
from __future__ import annotations

# ======================================================================
# from tests/test_tools.py
# ======================================================================

import json
from pathlib import Path
import zipfile
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from egohoir_eval.example.synthetic.generate_demo import generate_ground_truth, perturb
from egohoir_eval.tools import pack_submission, validate_predictions, validate_submission

HAND_KEYS = ("hand_joints", "hand_valid")
OBJECT_KEYS = ("object_vertices", "object_faces", "object_pose", "object_valid")

# A directory outside the tree for the synthetic files. The TemporaryDirectory
# object stays bound to a name: while it lives the directory lives, and it goes
# when the interpreter exits — a plain mkdtemp stayed in the temp dir for good.
_SYNTH = tempfile.TemporaryDirectory(prefix="egohoir-synth-", ignore_cleanup_errors=True)
_SYNTH_DIR = Path(_SYNTH.name)
_GT = generate_ground_truth()
_PRED = perturb(_GT)


def _write_npz(path: Path, arrays: dict) -> Path:
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


PREDICTION = _write_npz(_SYNTH_DIR / "prediction.npz", _PRED)
GROUND_TRUTH = _write_npz(_SYNTH_DIR / "ground_truth.npz", _GT)

# The fixed population of the gate tests: a one-clip manifest, read through the
# same loader the gate uses for the frozen Source Manifest. There is no split
# roster any more — the manifest is the population.
DEMO_MANIFEST = _SYNTH_DIR / "demo_manifest.tsv"
DEMO_MANIFEST.write_text("slice_id\tdataset\tframe_count\tfps\tresolution\n"
                         "demo\tsynthetic\t150\t30\t1280x720\n", encoding="utf-8")
ROSTER = validate_predictions.load_roster(DEMO_MANIFEST)


def test_every_directory_of_the_package_is_a_regular_package():
    """No implicit namespace package: every directory of the toolkit that holds
    Python carries its __init__.py, so what an import resolves to never depends
    on what else is installed next to it. The data directories (the schemas,
    the seed sets, the manifest) hold none and are left as they are."""
    package = ROOT / "src" / "egohoir_eval"
    directories = [package, *(path for path in package.rglob("*")
                              if path.is_dir() and path.name != "__pycache__")]
    assert len(directories) > 8
    with_python = [directory for directory in directories if any(directory.glob("*.py"))]
    assert len(with_python) >= 8
    for directory in with_python:
        assert (directory / "__init__.py").is_file(), directory
    assert (ROOT / "tests" / "__init__.py").is_file()


def _declaration() -> dict:
    return {
        "public_sets_used": [],
        "source_recordings_used": ["none"],
        "evaluated_overlap": "none",
        "license_acknowledged": True,
        "notes": "",
    }


def build_bundle(tmp_path: Path, *, manifest: dict | None = None,
                 prediction: Path = PREDICTION, write_manifest: bool = True) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    target = bundle / "pred.npz"
    with np.load(prediction, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with target.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    if write_manifest:
        data = manifest or _manifest({"demo": {"path": "pred.npz"}})
        (bundle / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return bundle


def _write_subset(source: Path, keys, target: Path) -> Path:
    with np.load(source, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in keys}
    with target.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return target


def _manifest(files: dict, benchmark_id: str = "egohoir-v1-native-hoi") -> dict:
    """A valid manifest under the only submission protocol."""
    return {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": benchmark_id,
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": _declaration(),
        "files": files,
    }


# ---------------------------------------------------------------- positive

def test_demo_bundle_passes(tmp_path):
    bundle = build_bundle(tmp_path)
    (bundle / "README.md").write_text("demo bundle\n", encoding="utf-8")
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "PASS"
    assert report["findings"] == []
    assert report["slices"]["demo"]["frames"] == 150
    assert report["slices"]["demo"]["tier"] == "full"
    assert report["evaluator_version"] == "v1"
    assert report["schema"] == "egohoir-eval.submission.validation.v1"
    assert validate_submission.main([str(bundle), "--manifest", str(DEMO_MANIFEST)]) == 0


def test_hand_only_bundle_passes(tmp_path):
    hand_only = _write_subset(PREDICTION, HAND_KEYS, tmp_path / "hand_only.npz")
    bundle = build_bundle(tmp_path, prediction=hand_only,
                          manifest=_manifest({"demo": {"path": "pred.npz"}},
                                             benchmark_id="egohoir-v1-native-hand"))
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "PASS"
    assert report["findings"] == []
    assert report["slices"]["demo"]["tier"] == "hand"
    assert report["slices"]["demo"]["frames"] == 150


def test_object_only_file_is_rejected_by_the_track_contract(tmp_path):
    """Object-only files are an evaluator diagnostic, not a submission tier:
    neither benchmark accepts them."""
    object_only = _write_subset(PREDICTION, OBJECT_KEYS, tmp_path / "object_only.npz")
    bundle = build_bundle(tmp_path, prediction=object_only)
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["TIER_INCOMPATIBLE_WITH_BENCHMARK"]


def test_tier_invalid_npz_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "object_valid"}
    broken = tmp_path / "broken.npz"
    with broken.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    bundle = build_bundle(tmp_path, prediction=broken)
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "REJECTED"
    case_findings = [f for f in report["findings"] if f["code"] == "CASE_INVALID"]
    assert case_findings and "TIER_INVALID" in case_findings[0]["detail"]
    assert report["slices"]["demo"]["tier"] is None


# ---------------------------------------------------------------- negative

def test_missing_manifest_rejected(tmp_path):
    bundle = build_bundle(tmp_path, write_manifest=False)
    with pytest.raises(validate_submission.Rejected, match="MANIFEST_MISSING"):
        validate_submission.validate(bundle, ROSTER)


def test_missing_declaration_rejected(tmp_path):
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "files": {"demo": {"path": "pred.npz"}},
    }
    with pytest.raises(validate_submission.Rejected, match="MANIFEST_MISSING_FIELD.*training_data_declaration"):
        validate_submission.validate(build_bundle(tmp_path, manifest=manifest), ROSTER)


def test_license_not_acknowledged_rejected(tmp_path):
    declaration = _declaration()
    declaration["license_acknowledged"] = False
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": declaration,
        "files": {"demo": {"path": "pred.npz"}},
    }
    with pytest.raises(validate_submission.Rejected, match="license_acknowledged"):
        validate_submission.validate(build_bundle(tmp_path, manifest=manifest), ROSTER)


def test_unknown_slice_rejected(tmp_path):
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": _declaration(),
        "files": {"not_a_slice": {"path": "pred.npz"}},
    }
    report = validate_submission.validate(build_bundle(tmp_path, manifest=manifest), ROSTER)
    assert report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["SLICE_UNKNOWN"]


def test_path_escape_rejected(tmp_path):
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": _declaration(),
        "files": {"demo": {"path": "../outside.npz"}},
    }
    report = validate_submission.validate(build_bundle(tmp_path, manifest=manifest), ROSTER)
    assert "FILE_PATH_ESCAPE" in {f["code"] for f in report["findings"]}


def test_case_invalid_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "object_faces"}
    broken = tmp_path / "broken.npz"
    with broken.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": _declaration(),
        "files": {"demo": {"path": "pred.npz"}},
    }
    report = validate_submission.validate(build_bundle(tmp_path, manifest=manifest, prediction=broken), ROSTER)
    assert "CASE_INVALID" in {f["code"] for f in report["findings"]}


def test_frame_count_mismatch_rejected(tmp_path):
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    for key in ("hand_joints", "hand_valid", "object_pose", "object_valid"):
        arrays[key] = arrays[key][:-1]
    short = tmp_path / "short.npz"
    with short.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = {
        "schema": "egohoir-eval.submission.v1",
        "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "demo-method",
        "contact": "demo-method@example.org",
        "training_data_declaration": _declaration(),
        "files": {"demo": {"path": "pred.npz"}},
    }
    report = validate_submission.validate(build_bundle(tmp_path, manifest=manifest, prediction=short), ROSTER)
    assert "FRAME_COUNT_MISMATCH" in {f["code"] for f in report["findings"]}
    assert report["slices"]["demo"]["frames"] == 149


def test_unlisted_npz_rejected(tmp_path):
    bundle = build_bundle(tmp_path)
    np.savez_compressed(bundle / "smuggle.npz", extra=np.zeros(3))
    report = validate_submission.validate(bundle, ROSTER)
    assert "FILE_NOT_LISTED" in {f["code"] for f in report["findings"]}


def test_disallowed_file_type_rejected(tmp_path):
    bundle = build_bundle(tmp_path)
    (bundle / "model_weights.bin").write_bytes(b"\x00\x01")
    report = validate_submission.validate(bundle, ROSTER)
    assert "FILE_NOT_ALLOWED" in {f["code"] for f in report["findings"]}


# ------------------------------------------------------- validate_predictions



def _write_manifest(path: Path, records: list[dict]) -> Path:
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path


def test_validate_predictions_passes(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    hand_only = _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 150, "dataset": "H2O"},
    ])
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "PASS"
    assert report["counts"] == {"valid": 1, "missing": 0, "invalid": 0, "unknown": 0}
    assert report["valid"][0]["tier"] == "hand"
    assert validate_predictions.main(["--predictions", str(predictions),
                                      "--manifest", str(manifest)]) == 0


def test_validate_predictions_lists_legal_missing(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 150},
        {"clip_id": "another", "frames": 150},
    ])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "PASS"  # a missing prediction is legal, listed only
    assert report["counts"]["missing"] == 1
    assert report["missing"][0]["finding"] == "MISSING_PREDICTION"


def test_validate_predictions_rejects_invalid_and_unknown(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 150},
    ])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if k != "object_faces"}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    np.savez_compressed(predictions / "rogue.npz", junk=np.zeros(1))
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert report["counts"] == {"valid": 0, "missing": 0, "invalid": 1, "unknown": 1}
    assert "TIER_INVALID" in report["invalid"][0]["detail"]
    assert report["unknown_files"][0]["finding"] == "UNKNOWN_CLIP_ID"


def test_validate_predictions_rejects_frame_mismatch(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 149},
    ])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert report["invalid"][0]["finding"] == "FRAME_COUNT_MISMATCH"


# ------------------------------------------------ submission / track gate



def test_submission_full_tier_passes_hoi_benchmark(tmp_path):
    bundle = build_bundle(tmp_path)
    (bundle / "manifest.json").write_text(
        json.dumps(_manifest({"demo": {"path": "pred.npz"}})), encoding="utf-8")
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "PASS"
    assert report["benchmark_id"] == "egohoir-v1-native-hoi"


def test_submission_rejects_wrong_tier_for_benchmark(tmp_path):
    hand_only = _write_subset(PREDICTION, HAND_KEYS, tmp_path / "hand.npz")
    bundle = build_bundle(tmp_path, prediction=hand_only)
    (bundle / "manifest.json").write_text(
        json.dumps(_manifest({"demo": {"path": "pred.npz"}})), encoding="utf-8")
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "REJECTED"
    assert {f["code"] for f in report["findings"]} == {"TIER_INCOMPATIBLE_WITH_BENCHMARK"}


def test_submission_unknown_benchmark_rejected(tmp_path):
    bundle = build_bundle(tmp_path)
    (bundle / "manifest.json").write_text(
        json.dumps(_manifest({"demo": {"path": "pred.npz"}},
                                benchmark_id="egohoir-v0-unknown")), encoding="utf-8")
    with pytest.raises(validate_submission.Rejected, match="BENCHMARK_UNKNOWN"):
        validate_submission.validate(bundle, ROSTER)


def test_submission_other_schema_id_is_rejected_as_unsupported(tmp_path):
    """One submission protocol only; a manifest carrying any other schema id
    gets a clear refusal that names both ids — never a pass, never a
    traceback."""
    manifest = _manifest({"demo": {"path": "pred.npz"}})
    manifest["schema"] = "egohoir-eval.submission.v0"
    manifest.pop("benchmark_id")                 # as a foreign manifest looked
    bundle = build_bundle(tmp_path, manifest=manifest)
    with pytest.raises(validate_submission.Rejected) as info:
        validate_submission.validate(bundle, ROSTER)
    text = str(info.value)
    assert "MANIFEST_SCHEMA_MISMATCH: $.schema: unsupported schema version" in text
    assert "'egohoir-eval.submission.v0'" in text and "'egohoir-eval.submission.v1'" in text


def test_submission_predictions_subdir_layout(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "predictions").mkdir(parents=True)
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (bundle / "predictions" / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    (bundle / "manifest.json").write_text(
        json.dumps(_manifest({"demo": {"path": "predictions/demo.npz"}})), encoding="utf-8")
    report = validate_submission.validate(bundle, ROSTER)
    assert report["status"] == "PASS"


# ------------------------------------------------- bundle gate CLI (one roster)

def _tsv_manifest(path: Path, frames: int = 150) -> Path:
    path.write_text("slice_id\tdataset\tframe_count\n"
                    f"demo\tHOT3D\t{frames}\n", encoding="utf-8")
    return path


def test_gate_cli_derives_roster_from_the_public_tsv(tmp_path, capsys):
    bundle = build_bundle(tmp_path)
    report_path = tmp_path / "gate.json"
    code = validate_submission.main([str(bundle), "--manifest",
                                      str(_tsv_manifest(tmp_path / "m.tsv")),
                                      "--output", str(report_path)])
    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["status"] == "PASS" and report["slices_validated"] == 1
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


def test_gate_cli_checks_the_frame_counts_of_the_tsv(tmp_path, capsys):
    """No third roster: a bundle is checked against the TSV's frame counts."""
    bundle = build_bundle(tmp_path)             # the prediction carries 150 frames
    code = validate_submission.main([str(bundle), "--manifest",
                                      str(_tsv_manifest(tmp_path / "m.tsv", frames=149))])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["FRAME_COUNT_MISMATCH"]


def test_gate_cli_accepts_a_zip_bundle(tmp_path, capsys):
    import shutil
    import zipfile
    bundle = build_bundle(tmp_path)
    archive = tmp_path / "submission.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(bundle).as_posix())
    shutil.rmtree(bundle)                        # only the zip remains
    code = validate_submission.main([str(archive), "--manifest",
                                      str(_tsv_manifest(tmp_path / "m.tsv"))])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["status"] == "PASS"
    assert report["bundle"] == str(archive) and report["slices_validated"] == 1


def test_gate_cli_names_a_path_without_a_bundle(tmp_path, capsys):
    """A path with no bundle at it is BUNDLE_MISSING."""
    code = validate_submission.main([str(tmp_path / "submission.zip"), "--manifest",
                                     str(_tsv_manifest(tmp_path / "m.tsv"))])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["BUNDLE_MISSING"]


def test_gate_cli_leaves_no_scratch_behind_for_a_directory_bundle(tmp_path):
    """No roster file is derived on disk any more: gating a directory creates
    nothing under TMPDIR."""
    import os
    import subprocess
    bundle = build_bundle(tmp_path)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    result = subprocess.run(
        [sys.executable, "-m", "egohoir_eval.tools.validate_submission", str(bundle),
         "--manifest", str(_tsv_manifest(tmp_path / "m.tsv"))],
        env={**os.environ, "TMPDIR": str(scratch)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert list(scratch.iterdir()) == []


# ------------------------------------------- validate_predictions surface

def test_validate_predictions_tsv_manifest_ignores_internal_columns(tmp_path):
    """The authoritative public manifest (TSV) is consumed for
    slice_id/frame_count only; a gt_tier column present in the file is
    never a dependency of the user flow."""
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    manifest = tmp_path / "source_manifest.tsv"
    manifest.write_text(
        "slice_id\tdataset\tframe_count\tfps\tresolution\tgt_tier\n"
        "demo\tsynthetic\t150\t30\t1280x720\tHANDS_ONLY\n", encoding="utf-8")
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "PASS"
    assert report["counts"]["valid"] == 1
    assert report["valid"][0]["tier"] == "hand"


def test_validate_predictions_benchmark_tier_gate(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    hand = validate_predictions.validate(predictions, manifest, "egohoir-v1-native-hand")
    assert hand["status"] == "PASS"
    assert hand["required_tier"] == "hand"
    hoi = validate_predictions.validate(predictions, manifest, "egohoir-v1-native-hoi")
    assert hoi["status"] == "REJECTED"
    assert hoi["invalid"][0]["finding"] == "TIER_INCOMPATIBLE_WITH_BENCHMARK"


def test_validate_predictions_unknown_benchmark(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    report = validate_predictions.validate(predictions, manifest, "egohoir-v9")
    assert report["status"] == "REJECTED"
    assert report["findings"][0]["code"] == "UNKNOWN_BENCHMARK"


def test_validate_predictions_corrupt_npz_clean_error(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "demo.npz").write_bytes(b"this is not a zip archive")
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert report["invalid"][0]["finding"] == "INVALID_FORMAT"
    assert "unreadable NPZ" in report["invalid"][0]["detail"]


def test_validate_predictions_manifest_duplicates_rejected(tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 150},
        {"clip_id": "demo", "frames": 150},
    ])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with pytest.raises(SystemExit, match="MANIFEST_DUPLICATE_CLIP_ID"):
        validate_predictions.validate(predictions, manifest)


# ---------------------------------------------------------- pack_submission



def _write_declaration(path, *, overlap="none", public=("none",)):
    declaration = {
        "public_sets_used": list(public),
        "source_recordings_used": ["none"],
        "evaluated_overlap": overlap,
        "license_acknowledged": True,
        "notes": "test declaration",
    }
    path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
    return path



def test_pack_submission_happy_path(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    declaration = _write_declaration(tmp_path / "declaration.json")
    output = tmp_path / "submission.zip"
    report = pack_submission.pack(
        predictions, manifest, "egohoir-v1-native-hoi",
        "demo-method", "demo@example.org", output, declaration)
    assert report["status"] == "PASS"
    assert report["packed_clips"] == 1
    assert output.is_file() and output.stat().st_size > 1000
    import zipfile
    with zipfile.ZipFile(output) as archive:
        names = sorted(archive.namelist())
        staged = json.loads(archive.read("manifest.json"))
    assert names == ["manifest.json", "predictions/demo.npz"]
    assert staged["schema"] == "egohoir-eval.submission.v1"
    assert staged["benchmark_id"] == "egohoir-v1-native-hoi"


def test_pack_submission_rejects_tier_mismatch(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    with pytest.raises(pack_submission.PackError, match="PREDICTIONS_INVALID"):
        pack_submission.pack(predictions, manifest, "egohoir-v1-native-hoi",
                             "demo-method", "demo@example.org",
                             tmp_path / "submission.zip",
                             _write_declaration(tmp_path / "declaration.json"))
    assert not (tmp_path / "submission.zip").exists()


def test_pack_submission_cli(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    assert pack_submission.main([
        "--predictions", str(predictions), "--manifest", str(manifest),
        "--benchmark", "egohoir-v1-native-hoi",
        "--method-name", "demo-method", "--contact", "demo@example.org",
        "--declaration", str(_write_declaration(tmp_path / "declaration.json")),
        "--output", str(tmp_path / "submission.zip")]) == 0


def test_pack_submission_requires_explicit_declaration(tmp_path):
    """The packager never fills a declaration on the user's behalf."""
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    with pytest.raises(pack_submission.PackError, match="DECLARATION_MISSING"):
        pack_submission.pack(predictions, manifest, "egohoir-v1-native-hoi",
                             "demo-method", "demo@example.org",
                             tmp_path / "submission.zip",
                             tmp_path / "absent.json")
    assert not (tmp_path / "submission.zip").exists()


def test_pack_submission_declaration_flows_verbatim(tmp_path):
    import zipfile
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    declaration = _write_declaration(tmp_path / "declaration.json",
                                     overlap="declared: h2o subject 3",
                                     public=["H2O"])
    output = tmp_path / "submission.zip"
    pack_submission.pack(predictions, manifest, "egohoir-v1-native-hoi",
                         "demo-method", "demo@example.org", output,
                         declaration)
    staged = json.loads(zipfile.ZipFile(output).read("manifest.json"))
    assert staged["training_data_declaration"]["evaluated_overlap"] == "declared: h2o subject 3"
    assert staged["training_data_declaration"]["public_sets_used"] == ["H2O"]


def test_pack_submission_rejects_unacknowledged_license(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest = _write_manifest(tmp_path / "manifest.jsonl",
                               [{"clip_id": "demo", "frames": 150}])
    declaration = _write_declaration(tmp_path / "declaration.json")
    declaration_data = json.loads(declaration.read_text())
    declaration_data["license_acknowledged"] = False
    declaration.write_text(json.dumps(declaration_data))
    with pytest.raises(pack_submission.PackError, match="license_acknowledged"):
        pack_submission.pack(predictions, manifest, "egohoir-v1-native-hoi",
                             "demo-method", "demo@example.org",
                             tmp_path / "submission.zip", declaration)


def test_declaration_template_ships_with_the_package():
    template = ROOT / "src" / "egohoir_eval" / "schemas" / "declaration.example.json"
    assert template.is_file()
    data = json.loads(template.read_text())
    for field in ("public_sets_used", "source_recordings_used",
                  "evaluated_overlap", "license_acknowledged"):
        assert field in data
    assert data["license_acknowledged"] is False


def test_submission_unknown_fields_rejected(tmp_path):
    bundle = build_bundle(tmp_path)
    manifest = _manifest({"demo": {"path": "pred.npz"}})
    manifest["secret_field"] = "not in the schema"
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(validate_submission.Rejected, match="MANIFEST_UNKNOWN_FIELDS"):
        validate_submission.validate(bundle, ROSTER)


def test_packed_manifest_validates_against_the_schema(tmp_path):
    """The packager's output is checked with a real JSON Schema validator —
    the same document the gate treats as the authority — and carries the
    identity of the manifest it was built against."""
    import zipfile
    import jsonschema
    from egohoir_eval.datasets.manifest import manifest_identity
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with (predictions / "demo.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest_path = _write_manifest(tmp_path / "manifest.jsonl",
                                    [{"clip_id": "demo", "frames": 150}])
    output = tmp_path / "submission.zip"
    pack_submission.pack(predictions, manifest_path, "egohoir-v1-native-hoi",
                         "demo-method", "demo@example.org", output,
                         _write_declaration(tmp_path / "declaration.json"))
    staged = json.loads(zipfile.ZipFile(output).read("manifest.json"))
    schema = json.loads((ROOT / "src" / "egohoir_eval" / "schemas" / "submission.schema.json").read_text())
    jsonschema.Draft7Validator(schema).validate(staged)          # raises on any violation
    identity = manifest_identity(manifest_path)
    assert staged["source_manifest"]["sha256"] == identity["sha256"]
    assert staged["source_manifest"]["format"] == "jsonl"
    assert "schema" not in staged["source_manifest"]            # not the frozen roster


def test_unfilled_declaration_template_is_rejected(tmp_path):
    """Copying the template without filling it in must fail —
    placeholders and a pre-set license confirmation are not a declaration."""
    import json
    import shutil
    import subprocess
    import sys
    demo = tmp_path / "demo"
    demo_pred = demo / "synthetic" / "prediction.npz"
    subprocess.run([sys.executable, "-m", "egohoir_eval.example.synthetic.generate_demo",
                    "--output", str(demo / "synthetic")],
                   check=True, stdout=subprocess.DEVNULL)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    shutil.copyfile(demo_pred, predictions / "demo.npz")

    template = json.loads((ROOT / "src" / "egohoir_eval" / "schemas" / "declaration.example.json")
                          .read_text(encoding="utf-8"))
    assert template["license_acknowledged"] is False  # template never pre-confirms
    declaration = tmp_path / "declaration.json"
    declaration.write_text(json.dumps(template))
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("slice_id\tdataset\tframe_count\n"
                        "demo\tsynthetic\t150\n")
    with pytest.raises(pack_submission.PackError, match="license_acknowledged"):
        pack_submission.pack(predictions, manifest,
                             "egohoir-v1-native-hoi", "demo-method",
                             "demo@example.org", tmp_path / "s.zip",
                             declaration)
    template["license_acknowledged"] = True  # confirm but leave placeholders
    declaration.write_text(json.dumps(template))
    with pytest.raises(pack_submission.PackError, match="DECLARATION_UNFILLED"):
        pack_submission.pack(predictions, manifest,
                             "egohoir-v1-native-hoi", "demo-method",
                             "demo@example.org", tmp_path / "s.zip",
                             declaration)


# ---------------------------------------- JSON Schema is the authority (P0)

def _schema():
    import jsonschema
    assert jsonschema, "jsonschema is a declared dependency of the package"
    return jsonschema, json.loads((ROOT / "src" / "egohoir_eval" / "schemas" / "submission.schema.json").read_text())


def test_schema_violating_metadata_is_rejected_and_names_the_fields(tmp_path):
    """The manifest an external audit built: the hand-written gate passed it,
    the JSON Schema rejected it. The gate now reports every violated field
    and stops before any prediction file is read."""
    manifest = _manifest({"demo": {"path": "pred.npz"}})
    manifest["runtime_metadata"] = 42
    manifest["training_data_declaration"].update({"notes": 1, "extra": "x"})
    bundle = build_bundle(tmp_path, manifest=manifest)
    (bundle / "pred.npz").unlink()       # rejected for the metadata, not for the file
    with pytest.raises(validate_submission.Rejected) as info:
        validate_submission.validate(bundle, ROSTER)
    text = str(info.value)
    assert "MANIFEST_FIELD_INVALID: $.runtime_metadata: 42 is not of type 'object'" in text
    assert "MANIFEST_FIELD_INVALID: $.training_data_declaration.notes: 1 is not of type 'string'" in text
    assert "MANIFEST_UNKNOWN_FIELDS: $.training_data_declaration" in text
    assert "FILE_MISSING" not in text


def _pop(key):
    return lambda manifest: manifest.pop(key)


def _set(path, value):
    def apply(manifest):
        target = manifest
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value
    return apply


_SCHEMA_CASES = [
    # invalid
    ("no schema id", _pop("schema")),
    ("unknown schema id", _set(["schema"], "egohoir-eval.submission.v9")),
    ("unknown benchmark", _set(["benchmark_id"], "egohoir-v9")),
    ("missing contact", _pop("contact")),
    ("missing declaration", _pop("training_data_declaration")),
    ("missing files", _pop("files")),
    ("empty method name", _set(["method_name"], "")),
    ("overlong method name", _set(["method_name"], "x" * 129)),
    ("overlong contact", _set(["contact"], "x" * 129)),
    ("numeric method version", _set(["method_version"], 7)),
    ("overlong paper url", _set(["paper_url"], "x" * 257)),
    ("numeric code url", _set(["code_url"], 7)),
    ("runtime metadata not an object", _set(["runtime_metadata"], "gpu: rtx")),
    ("runtime metadata is a number", _set(["runtime_metadata"], 42)),
    ("declaration is a list", _set(["training_data_declaration"], [])),
    ("declaration misses a key", lambda m: m["training_data_declaration"].pop("license_acknowledged")),
    ("license not acknowledged", _set(["training_data_declaration", "license_acknowledged"], False)),
    ("license is a string", _set(["training_data_declaration", "license_acknowledged"], "true")),
    ("notes is a number", _set(["training_data_declaration", "notes"], 1)),
    ("declaration extra field", _set(["training_data_declaration", "extra"], "x")),
    ("public sets is a string", _set(["training_data_declaration", "public_sets_used"], "none")),
    ("public sets has a number", _set(["training_data_declaration", "public_sets_used"], [1])),
    ("no source recording", _set(["training_data_declaration", "source_recordings_used"], [])),
    ("empty overlap", _set(["training_data_declaration", "evaluated_overlap"], "")),
    ("no files", _set(["files"], {})),
    ("files is a list", _set(["files"], ["pred.npz"])),
    ("file entry has an extra key", _set(["files", "demo", "extra"], 1)),
    ("file entry lacks path", lambda m: m["files"]["demo"].pop("path")),
    ("prediction path is a number", _set(["files", "demo", "path"], 42)),
    ("prediction path is not .npz", _set(["files", "demo", "path"], "pred.txt")),
    ("prediction path has a space", _set(["files", "demo", "path"], "sub dir/pred.npz")),
    ("top-level extra field", _set(["secret_field"], "x")),
    ("evaluator_version is not a field", _set(["evaluator_version"], "v1")),
    ("source manifest digest malformed", _set(["source_manifest"], {"sha256": "abc"})),
    ("source manifest digest is a number", _set(["source_manifest"], {"sha256": 7})),
    ("source manifest has an extra key", _set(["source_manifest"], {"sha256": "a" * 64, "why": "x"})),
    ("source manifest format unknown", _set(["source_manifest"], {"sha256": "a" * 64, "format": "csv"})),
    # valid
    ("as documented", lambda m: None),
    ("free-form runtime metadata", _set(["runtime_metadata"],
                                        {"gpu": "rtx", "seconds": 12.5, "nested": {"a": [1, 2]}})),
    ("optional urls and version", lambda m: m.update(method_version="1.0", paper_url="https://example.org/paper",
                                            code_url="https://example.org/code")),
    ("long notes", _set(["training_data_declaration", "notes"], "n" * 5000)),
    ("no notes", lambda m: m["training_data_declaration"].pop("notes")),
    ("source manifest identity", _set(["source_manifest"], {"sha256": "a" * 64, "format": "tsv",
                                                           "schema": "egohoir-eval.datasets.source_manifest.v1",
                                                           "dataset_version": "v1"})),
]


@pytest.mark.parametrize("description,mutate", _SCHEMA_CASES, ids=[case[0] for case in _SCHEMA_CASES])
def test_gate_and_json_schema_agree(tmp_path, description, mutate):
    """For every mutation of a valid manifest the gate rejects exactly when
    the schema does, and names a field the schema complains about."""
    jsonschema, schema = _schema()
    manifest = _manifest({"demo": {"path": "pred.npz"}})
    mutate(manifest)
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(manifest))
    bundle = build_bundle(tmp_path, manifest=manifest)
    try:
        validate_submission.validate(bundle, ROSTER)
        rejected = None
    except validate_submission.Rejected as error:
        rejected = str(error)
    assert (rejected is not None) == bool(errors), description
    if errors:
        assert rejected.startswith(("MANIFEST_", "BENCHMARK_")), description
        violated = [error for error in errors
                    if validate_submission._json_path(error) in rejected
                    or error.validator == "required"
                    or error.validator == "additionalProperties" and "MANIFEST_UNKNOWN_FIELDS" in rejected]
        assert violated, (description, rejected)


def test_integer_prediction_path_is_rejected_before_any_file_access(tmp_path):
    manifest = _manifest({"demo": {"path": 42}})
    bundle = build_bundle(tmp_path, manifest=manifest)
    with pytest.raises(validate_submission.Rejected,
                       match=r"MANIFEST_FIELD_INVALID: \$\.files\.demo\.path") as info:
        validate_submission.validate(bundle, ROSTER)
    assert "is not of type 'string'" in str(info.value)


def test_schema_benchmark_ids_equal_the_registry():
    _, schema = _schema()
    from egohoir_eval.eval.tracks import BENCHMARKS
    assert set(schema["properties"]["benchmark_id"]["enum"]) == set(BENCHMARKS)


def test_packer_rejects_a_declaration_that_violates_the_schema(tmp_path):
    for bad in ({"notes": 1}, {"extra": "x"}, {"public_sets_used": "none"}):
        declaration = _declaration()
        declaration.update(bad)
        path = tmp_path / "declaration.json"
        path.write_text(json.dumps(declaration), encoding="utf-8")
        with pytest.raises(pack_submission.PackError, match="DECLARATION_SCHEMA_INVALID"):
            pack_submission._load_declaration(path)


# ------------------------------------------------- archive safety (P0)

def _prediction_bytes(source: Path = PREDICTION) -> bytes:
    import io
    buffer = io.BytesIO()
    with np.load(source, allow_pickle=False) as archive:
        np.savez_compressed(buffer, **{k: archive[k] for k in archive.files})
    return buffer.getvalue()


def _members(manifest: dict | None = None, prediction: bytes | None = None) -> list:
    manifest = manifest or _manifest({"demo": {"path": "predictions/demo.npz"}})
    return [("manifest.json", json.dumps(manifest).encode("utf-8")),
            ("predictions/demo.npz", _prediction_bytes() if prediction is None else prediction)]


def _write_zip(path: Path, members: list) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members:
            archive.writestr(name, content)
    return path


def _gate_zip(tmp_path: Path, members: list, *argv: str) -> tuple[int, dict, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive = _write_zip(tmp_path / "submission.zip", members)
    report_path = tmp_path / "report.json"
    code = validate_submission.main([str(archive), "--manifest", str(DEMO_MANIFEST),
                                     "--output", str(report_path), *argv])
    return code, json.loads(report_path.read_text()), archive


def test_corrupted_zip_is_a_structured_rejection_not_a_traceback(tmp_path):
    archive = _write_zip(tmp_path / "whole.zip", _members())
    truncated = tmp_path / "truncated.zip"
    truncated.write_bytes(archive.read_bytes()[: archive.stat().st_size // 3])
    not_a_zip = tmp_path / "text.zip"
    not_a_zip.write_bytes(b"PK\x03\x04 this is not an archive")
    empty = tmp_path / "empty.zip"
    empty.write_bytes(b"")
    for path in (truncated, not_a_zip, empty):
        code = validate_submission.main([str(path)])
        assert code == 1
    code, report, _ = _gate_zip(tmp_path / "a", _members())
    assert code == 0 and report["status"] == "PASS"
    (tmp_path / "b").mkdir()
    for path in (truncated, not_a_zip, empty):
        report_path = tmp_path / "b" / "report.json"
        assert validate_submission.main([str(path), "--output", str(report_path)]) == 1
        report = json.loads(report_path.read_text())
        assert report["status"] == "REJECTED"
        assert report["findings"][0]["code"] == "ZIP_INVALID", path.name


def test_duplicate_zip_members_rejected(tmp_path):
    code, report, _ = _gate_zip(tmp_path, _members() + [("manifest.json", b"{}")])
    assert code == 1 and report["findings"][0]["code"] == "ZIP_DUPLICATE_MEMBERS"
    code, report, _ = _gate_zip(tmp_path / "normalised", [
        ("predictions/demo.npz", _prediction_bytes()), ("predictions//demo.npz", b"x"),
        ("manifest.json", json.dumps(_manifest({"demo": {"path": "predictions/demo.npz"}})).encode())])
    assert code == 1 and report["findings"][0]["code"] == "ZIP_DUPLICATE_MEMBERS"


@pytest.mark.parametrize("name", ["/etc/egohoir.npz", "../escape.npz", "sub/../../escape.npz",
                                  "..\\escape.npz", "C:/escape.npz", "bad\x01name.npz", "./"])
def test_unsafe_archive_paths_rejected_before_extraction(tmp_path, name):
    import zipfile as zf
    members = _members() + [(name, b"x")]
    archive = tmp_path / "submission.zip"
    with zf.ZipFile(archive, "w") as handle:
        for member, content in members:
            handle.writestr(member, content)
    report_path = tmp_path / "report.json"
    assert validate_submission.main([str(archive), "--output", str(report_path)]) == 1
    report = json.loads(report_path.read_text())
    assert report["findings"][0]["code"] == "ZIP_UNSAFE_MEMBER", name
    assert not (tmp_path / "escape.npz").exists()


def test_encrypted_and_symlink_members_rejected(tmp_path):
    import stat as stat_module
    for flag, attribute, code in ((0x1, 0, "ZIP_ENCRYPTED_MEMBER"), (0, stat_module.S_IFLNK, "ZIP_UNSAFE_MEMBER")):
        archive = tmp_path / f"{code}.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for member, content in _members():
                handle.writestr(member, content)
            victim = handle.filelist[-1]
            victim.flag_bits |= flag
            victim.external_attr = (attribute | 0o777) << 16
        report_path = tmp_path / f"{code}.json"
        assert validate_submission.main([str(archive), "--output", str(report_path)]) == 1
        assert json.loads(report_path.read_text())["findings"][0]["code"] == code


def test_invalid_prediction_path_type_in_a_zip_is_rejected_cleanly(tmp_path):
    manifest = _manifest({"demo": {"path": 42}})
    code, report, _ = _gate_zip(tmp_path, _members(manifest))
    assert code == 1 and report["status"] == "REJECTED"
    assert report["findings"] == [{"code": "MANIFEST_FIELD_INVALID",
                                   "detail": "$.files.demo.path: 42 is not of type 'string'"}]


def test_archive_limits_are_enforced_and_configurable(tmp_path):
    members = _members()
    manifest_size, prediction_size = (len(content) for _, content in members)
    _, report, _ = _gate_zip(tmp_path / "members", members, "--max-zip-members", "1")
    assert report["findings"][0]["code"] == "ZIP_TOO_MANY_MEMBERS"
    _, report, _ = _gate_zip(tmp_path / "total", members, "--max-zip-total-bytes",
                             str(manifest_size + prediction_size - 1))
    assert report["findings"][0]["code"] == "ZIP_TOO_LARGE"
    _, report, _ = _gate_zip(tmp_path / "member", members, "--max-zip-member-bytes",
                             str(prediction_size - 1))
    assert report["findings"][0]["code"] == "ZIP_MEMBER_TOO_LARGE"
    code, report, _ = _gate_zip(tmp_path / "raised", members, "--max-zip-total-bytes",
                                str(manifest_size + prediction_size))
    assert code == 0 and report["status"] == "PASS"
    import subprocess
    refused = subprocess.run([sys.executable, "-m", "egohoir_eval.tools.validate_submission",
                              str(tmp_path / "raised" / "submission.zip"), "--max-zip-members", "0"],
                             capture_output=True, text=True)
    finding = json.loads(refused.stdout)["findings"][0]
    assert refused.returncode == 1
    assert finding == {"code": "ARGUMENT_INVALID", "detail": "--max-zip-members must be a positive integer"}


def test_default_archive_limits_admit_a_complete_522_clip_submission(tmp_path):
    """The limits are sized for the real thing: 522 prediction files plus the
    manifest pass with the defaults."""
    import io
    roster = tmp_path / "roster.tsv"
    roster.write_text("slice_id\tframe_count\n" + "".join(f"clip-{i:04d}\t150\n" for i in range(522)))
    buffer = io.BytesIO()
    with np.load(PREDICTION, allow_pickle=False) as archive:
        np.savez_compressed(buffer, **{k: archive[k] for k in HAND_KEYS})
    prediction = buffer.getvalue()
    manifest = _manifest({f"clip-{i:04d}": {"path": f"predictions/clip-{i:04d}.npz"} for i in range(522)},
                            benchmark_id="egohoir-v1-native-hand")
    archive = _write_zip(tmp_path / "submission.zip",
                         [("manifest.json", json.dumps(manifest).encode("utf-8"))]
                         + [(f"predictions/clip-{i:04d}.npz", prediction) for i in range(522)])
    assert len(zipfile.ZipFile(archive).namelist()) == 523
    report_path = tmp_path / "report.json"
    assert validate_submission.main([str(archive), "--manifest", str(roster),
                                     "--output", str(report_path)]) == 0
    report = json.loads(report_path.read_text())
    assert report["status"] == "PASS" and report["slices_validated"] == 522
    assert report["source_manifest"]["roster"]["sha256"] == pack_submission.manifest_identity(roster)["sha256"]
    assert report["source_manifest"]["match"] is None            # the bundle states none


def test_declared_and_actual_members_must_agree(tmp_path):
    manifest = json.dumps(_manifest({"demo": {"path": "predictions/demo.npz"}})).encode("utf-8")
    prediction = _prediction_bytes()
    cases = {
        "FILE_MISSING": [("manifest.json", manifest)],                               # declared, absent
        "FILE_NOT_LISTED": [("manifest.json", manifest), ("predictions/demo.npz", prediction),
                            ("predictions/other.npz", prediction)],                # present, undeclared
        "FILE_NOT_ALLOWED": [("manifest.json", manifest), ("predictions/demo.npz", prediction),
                             ("notes.txt", b"hi")],                                 # undeclared non-README
    }
    for code, members in cases.items():
        target = tmp_path / code
        target.mkdir()
        result, report, _ = _gate_zip(target, members)
        assert result == 1 and [f["code"] for f in report["findings"]] == [code], code
    result, report, _ = _gate_zip(tmp_path / "readme", [("manifest.json", manifest),
                                                        ("predictions/demo.npz", prediction),
                                                        ("README.md", b"hi")])
    assert result == 0 and report["status"] == "PASS"


def test_bundle_nested_in_a_folder_names_the_folder(tmp_path):
    code, report, _ = _gate_zip(tmp_path, [("submission/" + name, content) for name, content in _members()])
    assert code == 1
    finding = report["findings"][0]
    assert finding["code"] == "MANIFEST_MISSING" and "'submission'" in finding["detail"]


def test_external_zip_report_states_both_sides_manifest_identity(tmp_path):
    """A bundle built for one manifest version, gated against another: the
    report shows both digests and the mismatch — the per-clip checks decide."""
    roster = tmp_path / "roster.tsv"
    roster.write_text("slice_id\tframe_count\ndemo\t150\n")
    other = {"sha256": "b" * 64, "format": "tsv"}
    same = {key: value for key, value in pack_submission.manifest_identity(roster).items()
            if value is not None}                      # None fields are omitted, as the packager does
    for stated, expected in ((other, False), (same, True)):
        manifest = _manifest({"demo": {"path": "predictions/demo.npz"}})
        manifest["source_manifest"] = stated
        code, report, _ = _gate_zip(tmp_path / str(expected), _members(manifest), "--manifest", str(roster))
        assert code == 0 and report["status"] == "PASS"
        assert report["source_manifest"]["match"] is expected
        assert report["source_manifest"]["roster"]["sha256"] == same["sha256"]


# ------------------------------------- one roster, one protocol (no legacy)

def test_gate_cli_defaults_to_the_frozen_source_manifest(tmp_path):
    """Without --manifest the population is the packaged frozen Source
    Manifest; the synthetic demo clip is not part of it."""
    bundle = build_bundle(tmp_path)
    code = validate_submission.main([str(bundle), "--output", str(tmp_path / "g.json")])
    report = json.loads((tmp_path / "g.json").read_text())
    assert code == 1 and report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["SLICE_UNKNOWN"]
    from egohoir_eval.datasets.manifest import FROZEN_MANIFEST_SHA256
    assert report["source_manifest"]["roster"]["sha256"] == FROZEN_MANIFEST_SHA256
    assert validate_submission.DEFAULT_MANIFEST.name == "source_manifest.tsv"


def test_population_is_the_manifest_never_the_files_on_disk(tmp_path):
    """The gate walks the roster, not the directory: a delivered file that the
    manifest does not declare is a finding even when its clip is in the
    roster, and a roster clip without a file is a legal missing prediction."""
    roster_manifest = tmp_path / "roster.tsv"
    roster_manifest.write_text("slice_id\tdataset\tframe_count\ndemo\tsynthetic\t150\n"
                               "other\tsynthetic\t150\n", encoding="utf-8")
    roster = validate_predictions.load_roster(roster_manifest)
    bundle = build_bundle(tmp_path)
    report = validate_submission.validate(bundle, roster)
    assert report["status"] == "PASS" and report["slices_validated"] == 1   # 'other' may be missing
    np.savez_compressed(bundle / "other.npz", hand_joints=np.zeros((150, 2, 21, 3)),
                        hand_valid=np.ones((150, 2), bool))
    report = validate_submission.validate(bundle, roster)
    assert report["status"] == "REJECTED"
    assert [f["code"] for f in report["findings"]] == ["FILE_NOT_LISTED"]
    assert "other" not in report["slices"]


def test_no_split_interface_remains():
    """No split interface remains in the CLIs, the package or the gate
    module."""
    import subprocess
    assert not (ROOT / "splits").exists()
    for name in ("load_splits", "_derive_splits_dir", "SLICE_SCHEMA_PREFIX", "MANIFEST_SCHEMA_V1"):
        assert not hasattr(validate_submission, name), name
    assert not hasattr(pack_submission, "_derive_splits_dir")
    gate = subprocess.run([sys.executable, "-m", "egohoir_eval.tools.validate_submission",
                           "x", "--splits", "y"], capture_output=True, text=True)
    assert gate.returncode == 2 and "unrecognized arguments: --splits" in gate.stderr
    packer = subprocess.run([sys.executable, "-m", "egohoir_eval.tools.pack_submission",
                             "--predictions", "p", "--manifest", "m", "--benchmark", "b",
                             "--method-name", "n", "--contact", "c", "--declaration", "d",
                             "--output", "o", "--splits", "y"], capture_output=True, text=True)
    assert packer.returncode == 2 and "unrecognized arguments: --splits" in packer.stderr


# ------------------------------- hand slot of a single-hand dataset (FPHA)

def _hand_prediction(path: Path, valid_slots) -> Path:
    valid = np.zeros((150, 2), bool)
    for slot in valid_slots:
        valid[:, slot] = True
    np.savez_compressed(path, hand_joints=np.zeros((150, 2, 21, 3)), hand_valid=valid)
    return path


def _single_hand_check(tmp_path: Path, dataset: str, valid_slots):
    predictions = tmp_path / "predictions"
    predictions.mkdir(exist_ok=True)
    _hand_prediction(predictions / "demo.npz", valid_slots)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(f"slice_id\tdataset\tframe_count\ndemo\t{dataset}\t150\n", encoding="utf-8")
    report = validate_predictions.validate(predictions, manifest, "egohoir-v1-native-hand")
    return predictions, manifest, report


@pytest.mark.parametrize("dataset, slots, warned", [
    ("FPHA", (0,), True),          # the right hand in the left slot
    ("FPHA", (1,), False),         # where it belongs
    ("FPHA", (0, 1), False),       # the annotated slot is valid
    ("FPHA", (), False),           # a model failure, not a slot mistake
    ("HOT3D", (0,), False),        # two-hand datasets have no fixed slot
    ("H2O", (0,), False),
    ("", (0,), False),             # a manifest without the dataset column
])
def test_hand_in_the_other_slot_of_a_single_hand_dataset_is_a_warning(tmp_path, dataset, slots, warned):
    """FPHA is recorded with the right hand alone (slot 1). A hand in slot 0
    is a legal file that cannot score, so the validator warns and still passes."""
    _, _, report = _single_hand_check(tmp_path, dataset, slots)
    assert report["status"] == "PASS"
    assert bool(report["warnings"]) is warned
    if warned:
        warning = report["warnings"][0]
        assert warning["clip_id"] == "demo" and warning["code"] == "HAND_SLOT_SIDE_MISMATCH"
        assert "recorded with the right hand" in warning["detail"]
        assert "scores zero" in warning["detail"] and "put the hand in slot 1" in warning["detail"]


def test_packager_and_gate_carry_the_slot_warning_without_rejecting(tmp_path):
    predictions, manifest, _ = _single_hand_check(tmp_path, "FPHA", (0,))
    declaration = _write_declaration(tmp_path / "declaration.json")
    output = tmp_path / "submission.zip"
    packed = pack_submission.pack(predictions, manifest, "egohoir-v1-native-hand",
                                  "demo-method", "demo@example.org", output, declaration)
    assert packed["status"] == "PASS" and output.is_file()
    assert [w["code"] for w in packed["warnings"]] == ["HAND_SLOT_SIDE_MISMATCH"]
    roster = validate_predictions.load_roster(manifest)
    import zipfile
    zipfile.ZipFile(output).extractall(tmp_path / "unpacked")
    report = validate_submission.validate(tmp_path / "unpacked", roster)
    assert report["status"] == "PASS" and report["findings"] == []
    assert [(w["clip_id"], w["code"]) for w in report["warnings"]] == [("demo", "HAND_SLOT_SIDE_MISMATCH")]


# ------------------------------------------------- prediction directory layout

def _two_clip_manifest(tmp_path: Path) -> Path:
    return _write_manifest(tmp_path / "manifest.jsonl", [
        {"clip_id": "demo", "frames": 150, "dataset": "H2O"},
        {"clip_id": "other", "frames": 150, "dataset": "HOT3D"},
    ])


def test_predictions_may_sit_in_sub_folders(tmp_path):
    """Files may sit at the top level or in sub-folders of any name and
    depth — one folder per dataset is the common layout. The file name
    alone identifies the clip; the report says where each file was found."""
    predictions = tmp_path / "predictions"
    (predictions / "H2O").mkdir(parents=True)
    (predictions / "HOT3D" / "batch-1").mkdir(parents=True)
    _write_subset(PREDICTION, HAND_KEYS, predictions / "H2O" / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "HOT3D" / "batch-1" / "other.npz")
    report = validate_predictions.validate(predictions, _two_clip_manifest(tmp_path))
    assert report["status"] == "PASS"
    assert report["counts"] == {"valid": 2, "missing": 0, "invalid": 0, "unknown": 0}
    assert [entry["path"] for entry in report["valid"]] == ["H2O/demo.npz", "HOT3D/batch-1/other.npz"]


def test_a_slice_found_twice_is_rejected(tmp_path):
    predictions = tmp_path / "predictions"
    (predictions / "H2O").mkdir(parents=True)
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "H2O" / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "other.npz")
    manifest = _two_clip_manifest(tmp_path)
    report = validate_predictions.validate(predictions, manifest)
    assert report["status"] == "REJECTED"
    assert report["counts"] == {"valid": 1, "missing": 0, "invalid": 1, "unknown": 0}
    assert report["invalid"][0]["finding"] == "DUPLICATE_PREDICTION"
    assert report["invalid"][0]["clip_id"] == "demo"
    assert "demo.npz" in report["invalid"][0]["detail"]
    assert "H2O/demo.npz" in report["invalid"][0]["detail"]
    assert validate_predictions.main(["--predictions", str(predictions),
                                      "--manifest", str(manifest)]) == 1


def test_unknown_files_are_rejected_wherever_they_sit(tmp_path):
    predictions = tmp_path / "predictions"
    (predictions / "H2O").mkdir(parents=True)
    _write_subset(PREDICTION, HAND_KEYS, predictions / "H2O" / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "other.npz")
    np.savez_compressed(predictions / "H2O" / "demo (1).npz", junk=np.zeros(1))
    (predictions / "H2O" / "notes.txt").write_text("not a prediction", encoding="utf-8")
    report = validate_predictions.validate(predictions, _two_clip_manifest(tmp_path))
    assert report["status"] == "REJECTED"
    assert report["counts"]["valid"] == 2  # the well-named files are still read
    assert report["unknown_files"] == [{"file": "H2O/demo (1).npz",
                                        "finding": "UNKNOWN_CLIP_ID"}]


def test_findings_name_the_file_where_it_sits(tmp_path):
    predictions = tmp_path / "predictions"
    (predictions / "run-2").mkdir(parents=True)
    with np.load(PREDICTION, allow_pickle=False) as archive:
        short = {key: archive[key][:149] for key in HAND_KEYS}
    _write_npz(predictions / "run-2" / "other.npz", short)
    report = validate_predictions.validate(predictions, _two_clip_manifest(tmp_path))
    assert report["invalid"][0]["finding"] == "FRAME_COUNT_MISMATCH"
    assert report["invalid"][0]["path"] == "run-2/other.npz"


def test_packager_accepts_sub_folders_and_writes_a_flat_bundle(tmp_path):
    predictions = tmp_path / "predictions"
    (predictions / "H2O").mkdir(parents=True)
    _write_subset(PREDICTION, HAND_KEYS, predictions / "H2O" / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "other.npz")
    manifest = _two_clip_manifest(tmp_path)
    output = tmp_path / "submission.zip"
    packed = pack_submission.pack(predictions, manifest, "egohoir-v1-native-hand",
                                  "demo-method", "demo@example.org", output,
                                  _write_declaration(tmp_path / "declaration.json"))
    assert packed["status"] == "PASS" and packed["packed_clips"] == 2
    with zipfile.ZipFile(output) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "predictions/demo.npz",
                                              "predictions/other.npz"]
    unpacked = tmp_path / "unpacked"
    zipfile.ZipFile(output).extractall(unpacked)
    report = validate_submission.validate(unpacked, validate_predictions.load_roster(manifest))
    assert report["status"] == "PASS" and report["findings"] == []


def test_packager_refuses_a_slice_found_twice(tmp_path):
    predictions = tmp_path / "predictions"
    (predictions / "H2O").mkdir(parents=True)
    _write_subset(PREDICTION, HAND_KEYS, predictions / "demo.npz")
    _write_subset(PREDICTION, HAND_KEYS, predictions / "H2O" / "demo.npz")
    output = tmp_path / "submission.zip"
    with pytest.raises(pack_submission.PackError, match="PREDICTIONS_INVALID"):
        pack_submission.pack(predictions, _two_clip_manifest(tmp_path), "egohoir-v1-native-hand",
                             "demo-method", "demo@example.org", output,
                             _write_declaration(tmp_path / "declaration.json"))
    assert not output.exists()
