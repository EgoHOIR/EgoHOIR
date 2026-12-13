#!/usr/bin/env python3
"""Build a standard submission package (local; no HTTP API).

Flow (each step fail-closed):
  1. load the submitter's own training-data declaration from an explicit
     file (--declaration; template schemas/declaration.example.json) —
     nothing in it is filled, defaulted, or confirmed on the user's behalf —
     and hold it to schemas/submission.schema.json;
  2. validate the prediction directory against the public manifest
     (tools/validate_predictions semantics, including the benchmark
     tier contract; legal missing predictions are listed, not rejected).
     The files may sit at the top level or in sub-folders of any name;
  3. stage a bundle: manifest.json (egohoir-eval.submission.v1, carrying
     the identity of the manifest it was built against) plus a flat
     predictions/<clip_id>.npz for every delivered clip;
  4. run the bundle gate (tools/validate_submission) on the staging
     directory, against the same manifest — the one fixed population;
  5. zip the staging directory as submission.zip;
  6. independently verify the final ZIP with the same archive inspection
     the public gate applies to external archives (readable, no path
     traversal, no duplicate member names, no absolute paths, size limits):
     extract to a temp directory and re-run the bundle gate.

Usage:
  python tools/pack_submission.py \
      --predictions ./predictions \
      --manifest datasets/manifests/source_manifest.tsv \
      --benchmark egohoir-v1-native-hoi \
      --method-name "my-method" --contact "me@example.org" \
      --declaration declaration.json \
      --output submission.zip

The submission channel itself is opened by the organizers; this tool
only produces the standard package.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
for _path in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from datasets.manifest import manifest_identity
from eval.tracks import benchmark
from validate_predictions import load_roster, validate as validate_predictions
from validate_submission import Rejected as BundleRejected
from validate_submission import declaration_findings, extract_zip, validate as validate_bundle

MANIFEST_SCHEMA = "egohoir-eval.submission.v1"


class PackError(RuntimeError):
    pass


DECLARATION_FIELDS = ("public_sets_used", "source_recordings_used",
                      "evaluated_overlap", "license_acknowledged")


def _load_declaration(path: Path) -> dict:
    """The training-data declaration is the submitter's own statement; the
    packager never fills, defaults, or "corrects" it. It must come from an
    explicit file (template: schemas/declaration.example.json)."""
    if not path.is_file():
        raise PackError(f"DECLARATION_MISSING: {path} not found — copy "
                        f"schemas/declaration.example.json, fill it in truthfully, and "
                        f"pass it with --declaration")
    try:
        declaration = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise PackError(f"DECLARATION_INVALID_JSON: {path}: {error}")
    if not isinstance(declaration, dict) or any(field not in declaration for field in DECLARATION_FIELDS):
        raise PackError(f"DECLARATION_INVALID: required fields {DECLARATION_FIELDS}")
    if declaration["license_acknowledged"] is not True:
        raise PackError("DECLARATION_INVALID: license_acknowledged must be true "
                        "(edit the template truthfully; a false declaration is "
                        "disqualification grounds, PROTOCOL §9)")

    def _unfilled(value):
        if isinstance(value, str):
            return value.startswith("<") and value.endswith(">")
        if isinstance(value, list):
            return any(_unfilled(entry) for entry in value)
        return False

    for field in ("public_sets_used", "source_recordings_used",
                  "evaluated_overlap", "notes"):
        if _unfilled(declaration.get(field)):
            raise PackError(f"DECLARATION_UNFILLED: {field} still carries "
                            "the template placeholder — fill it in truthfully")
    # the schema file is the authority for the declaration's structure
    findings = declaration_findings(declaration)
    if findings:
        raise PackError("DECLARATION_SCHEMA_INVALID: " + "; ".join(findings)
                        + " (schemas/submission.schema.json)")
    return declaration


def _stage(predictions_dir: Path, manifest_path: Path, benchmark_id: str,
           method_name: str, contact: str, staging: Path, declaration: dict,
           method_version: str | None, paper_url: str | None, code_url: str | None) -> dict:
    entry = benchmark(benchmark_id)
    if entry is None:
        raise PackError(f"BENCHMARK_UNKNOWN: {benchmark_id!r}")
    report = validate_predictions(predictions_dir, manifest_path, benchmark_id)
    if report.get("status") not in ("PASS",):
        raise PackError(f"PREDICTIONS_INVALID: {json.dumps(report['counts'])}; "
                        f"fix the reported findings before packing")
    if not report["valid"]:
        raise PackError("PREDICTIONS_EMPTY: no valid prediction files to pack")
    predictions_out = staging / "predictions"
    predictions_out.mkdir(parents=True)
    files = {}
    for record in report["valid"]:
        target = predictions_out / f"{record['clip_id']}.npz"
        shutil.copy2(predictions_dir / record["path"], target)
        files[record["clip_id"]] = {"path": f"predictions/{record['clip_id']}.npz"}
    identity = manifest_identity(manifest_path)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "benchmark_id": benchmark_id,
        "method_name": method_name,
        "contact": contact,
        # which data population this bundle was built for
        "source_manifest": {key: value for key, value in identity.items() if value is not None},
        "training_data_declaration": declaration,
        "files": files,
    }
    for field, value in (("method_version", method_version),
                         ("paper_url", paper_url), ("code_url", code_url)):
        if value:
            manifest[field] = value
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")
    return report


def _zip(staging: Path, output: Path) -> None:
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging).as_posix())


def _verify_zip(output: Path, roster: dict[str, dict], roster_manifest: dict | None = None) -> dict:
    """The public gate's archive inspection, applied to our own ZIP, then the
    bundle gate on the extracted contents."""
    with tempfile.TemporaryDirectory() as tmp:
        extracted = Path(tmp) / "bundle"
        try:
            with zipfile.ZipFile(output) as archive:
                extract_zip(archive, extracted)
        except (BundleRejected, zipfile.BadZipFile) as error:
            raise PackError(f"ZIP_UNSAFE: {error}") from error
        return validate_bundle(extracted, roster, roster_manifest)


def pack(predictions_dir: Path, manifest_path: Path, benchmark_id: str,
         method_name: str, contact: str, output: Path, declaration_path: Path,
         method_version: str | None = None, paper_url: str | None = None,
         code_url: str | None = None) -> dict:
    if output.exists():
        raise PackError(f"OUTPUT_EXISTS: {output} already exists")
    # One roster: the manifest is the fixed population for the prediction
    # check, the bundle gate on the staging directory and the gate on the ZIP.
    identity = manifest_identity(manifest_path)
    roster = load_roster(manifest_path)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "staging"
        staging.mkdir()
        declaration = _load_declaration(declaration_path)
        prediction_report = _stage(predictions_dir, manifest_path, benchmark_id,
                                   method_name, contact, staging, declaration,
                                   method_version, paper_url, code_url)
        bundle_report = validate_bundle(staging, roster, identity)
        if bundle_report["status"] != "PASS":
            raise PackError("BUNDLE_GATE_FAILED: "
                            + json.dumps(bundle_report["findings"])[:500])
        output.parent.mkdir(parents=True, exist_ok=True)
        _zip(staging, output)
        verification = _verify_zip(output, roster, identity)
        if verification["status"] != "PASS":
            raise PackError("ZIP_VERIFICATION_FAILED: "
                            + json.dumps(verification["findings"])[:500])
    return {
        "schema": "egohoir-eval.submission.pack.v1",
        "status": "PASS",
        "output": str(output),
        "benchmark_id": benchmark_id,
        "packed_clips": len(prediction_report["valid"]),
        "missing_clips": prediction_report["counts"]["missing"],
        "warnings": prediction_report.get("warnings", []),
        "zip_bytes": output.stat().st_size,
        "bundle_validation": verification["status"],
        "source_manifest": identity,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a standard submission ZIP.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="public clip manifest (.tsv or .jsonl); the bundle-gate "
                             "roster is derived from it automatically")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--contact", required=True)
    parser.add_argument("--declaration", required=True, type=Path,
                        help="your filled-in training-data declaration "
                             "(template: schemas/declaration.example.json)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method-version", default=None)
    parser.add_argument("--paper-url", default=None)
    parser.add_argument("--code-url", default=None)
    args = parser.parse_args(argv)
    try:
        report = pack(args.predictions, args.manifest, args.benchmark,
                      args.method_name, args.contact, args.output, args.declaration,
                      args.method_version, args.paper_url, args.code_url)
    except PackError as error:
        print(json.dumps({"schema": "egohoir-eval.submission.pack.v1",
                          "status": "REJECTED", "detail": str(error)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
