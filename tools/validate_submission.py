#!/usr/bin/env python3
"""Validate a submission bundle before scoring. Fail-closed: a bundle with
any finding below is REJECTED and is not scored (PROTOCOL.md §3).

Usage:
  python tools/validate_submission.py <bundle_dir_or_zip> \
      [--manifest <tsv_or_jsonl>] [--output report.json] \
      [--max-zip-members N] [--max-zip-total-bytes N] [--max-zip-member-bytes N]

The population is a clip manifest — the frozen Source Manifest by default,
or the one given with --manifest (a Native Manifest JSONL is accepted too)
— read through the same loader as the prediction validator and the
packager. There is no other roster: the bundle is checked against that
fixed population clip by clip, never by walking the files it happens to
contain.

Pipeline, in this order:
  load manifest.json -> JSON Schema validation (schemas/submission.schema.json
  is the single authority for field types, required fields, enums, unknown
  fields and nested structure) -> benchmark / track check (eval/tracks.py)
  -> roster check -> prediction files.

`egohoir-eval.submission.v1` is the only accepted manifest schema; any
other id is rejected as an unsupported schema version.

This Python side only adds what a schema cannot express: benchmark ids known
to the scorer, clip ids in the roster, frame counts, files on disk, and the
NPZ payloads.

A *.zip bundle is untrusted input: the archive is inspected (readable,
member names, count, declared sizes) before anything is extracted to a
temporary directory, then validated like a directory.
"""
from __future__ import annotations

import argparse
import json
import re
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets.manifest import manifest_identity
from eval.case import EvalCaseError, try_load_case
from eval.tracks import benchmark, tier_allowed
from validate_predictions import DEFAULT_MANIFEST, hand_slot_warning, load_roster

SCHEMA = "egohoir-eval.submission.validation.v1"
MANIFEST_SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schemas" / "submission.schema.json"
MANIFEST_SCHEMA = "egohoir-eval.submission.v1"
EVALUATOR_VERSION = "v1"

ALLOWED_EXTRA_FILES = {"readme.md", "readme.txt", "readme"}

# Structural limits for an archive that comes from outside. They are sized
# for a complete submission — manifest.json, up to 522 prediction files of a
# few MB each and an optional README — so a legitimate bundle stays far below
# them; each can be overridden on the command line.
ZIP_LIMITS = {
    "max_members": 4096,
    "max_total_bytes": 32 * 1024 ** 3,
    "max_member_bytes": 2 * 1024 ** 3,
}
_DRIVE_LETTER = re.compile(r"^[A-Za-z]:")

class Rejected(Exception):
    """Typed fail-closed bundle rejection."""

# ------------------------------------------------------------- JSON Schema

def _schema_document() -> dict:
    """The packaged submission schema, as a Draft-7 document — the one
    authority for the structure of manifest.json."""
    import jsonschema  # declared in pyproject.toml; imported lazily for tools that do not reach here
    document = json.loads(MANIFEST_SCHEMA_FILE.read_text(encoding="utf-8"))
    jsonschema.Draft7Validator.check_schema(document)
    return document

def _json_path(error) -> str:
    parts = list(error.absolute_path)
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in parts)

def _schema_findings(manifest: dict) -> list[str]:
    """Every way `manifest` violates the schema, one line per violation, each
    naming the field. Codes stay the ones the gate has always reported."""
    import jsonschema
    validator = jsonschema.Draft7Validator(_schema_document())
    findings = []
    for error in sorted(validator.iter_errors(manifest),
                        key=lambda item: (list(map(str, item.absolute_path)), item.message)):
        path = list(error.absolute_path)
        if error.validator == "required":
            code = "MANIFEST_MISSING_FIELD"
        elif error.validator == "additionalProperties":
            code = "MANIFEST_UNKNOWN_FIELDS"
        elif error.validator == "const" and path == ["schema"]:
            code = "MANIFEST_SCHEMA_MISMATCH"
            findings.append(f"{code}: $.schema: unsupported schema version "
                            f"{manifest.get('schema')!r}; only {MANIFEST_SCHEMA!r} is accepted")
            continue
        elif error.validator == "enum" and path == ["benchmark_id"]:
            code = "BENCHMARK_UNKNOWN"
        else:
            code = "MANIFEST_FIELD_INVALID"
        findings.append(f"{code}: {_json_path(error)}: {error.message}")
    return findings

def declaration_findings(declaration) -> list[str]:
    """Schema violations of a training-data declaration on its own (used by
    the packager before anything is staged)."""
    if not isinstance(declaration, dict):
        return ["MANIFEST_FIELD_INVALID: $.training_data_declaration: "
                f"{declaration!r} is not of type 'object'"]
    return [line for line in _schema_findings({
        "schema": MANIFEST_SCHEMA, "benchmark_id": "egohoir-v1-native-hoi",
        "method_name": "x", "contact": "x", "training_data_declaration": declaration,
        "files": {"x": {"path": "x.npz"}}})
        if ".training_data_declaration" in line]

def _check_manifest_shape(manifest: dict) -> str:
    """Structure first (the schema file is the authority), then what the
    schema cannot express: the benchmark must be known to the scorer. Returns
    the benchmark id, which fixes the tier of every file in the bundle."""
    findings = _schema_findings(manifest)
    if findings:
        raise Rejected("; ".join(findings))
    benchmark_id = manifest["benchmark_id"]
    if benchmark(benchmark_id) is None:
        raise Rejected(f"BENCHMARK_UNKNOWN: {benchmark_id!r} is not a known benchmark")
    return benchmark_id

# ---------------------------------------------------------- archive safety

def inspect_zip(archive: zipfile.ZipFile, limits: dict | None = None) -> list[str]:
    """Check an archive's central directory before any member is extracted.

    Raises Rejected on: unreadable layout, duplicate member names (also after
    normalisation), absolute / drive-letter / traversing / backslash / control
    character names, encrypted or symlink members, too many members, a member
    or a total declared size above the limits. Returns the member names.
    """
    limits = dict(ZIP_LIMITS, **(limits or {}))
    try:
        infos = archive.infolist()
    except (zipfile.BadZipFile, NotImplementedError, ValueError) as error:
        raise Rejected(f"ZIP_INVALID: central directory unreadable: {error}") from error
    names = []
    normalized = {}
    for info in infos:
        name = info.filename
        path = PurePosixPath(name)
        if (name.startswith(("/", "\\")) or _DRIVE_LETTER.match(name) or path.is_absolute()
                or ".." in path.parts or "\\" in name or ":" in name
                or any(ord(character) < 32 or ord(character) == 127 for character in name)):
            raise Rejected(f"ZIP_UNSAFE_MEMBER: {name!r} is not a plain bundle-relative path")
        canonical = "/".join(part for part in path.parts if part not in ("", "."))
        if not canonical:
            raise Rejected(f"ZIP_UNSAFE_MEMBER: {name!r} has no file name")
        if canonical.rstrip("/") in normalized:
            raise Rejected(f"ZIP_DUPLICATE_MEMBERS: {name!r} names the same file as "
                           f"{normalized[canonical.rstrip('/')]!r}")
        normalized[canonical.rstrip("/")] = name
        names.append(name)
    files = [info for info in infos if not info.is_dir()]
    if len(files) > limits["max_members"]:
        raise Rejected(f"ZIP_TOO_MANY_MEMBERS: {len(files)} files, limit {limits['max_members']}")
    total = 0
    for info in files:
        name = info.filename
        if info.flag_bits & 0x1:
            raise Rejected(f"ZIP_ENCRYPTED_MEMBER: {name!r} needs a password")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise Rejected(f"ZIP_UNSAFE_MEMBER: {name!r} is a symlink")
        if info.file_size > limits["max_member_bytes"]:
            raise Rejected(f"ZIP_MEMBER_TOO_LARGE: {name!r} declares {info.file_size} bytes, "
                           f"limit {limits['max_member_bytes']}")
        total += info.file_size
    if total > limits["max_total_bytes"]:
        raise Rejected(f"ZIP_TOO_LARGE: {total} bytes declared in total, "
                       f"limit {limits['max_total_bytes']}")
    return names

def extract_zip(archive: zipfile.ZipFile, destination: Path,
                limits: dict | None = None) -> list[str]:
    """Inspect, then extract member by member into an empty directory."""
    names = inspect_zip(archive, limits)
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    for info in archive.infolist():
        if info.is_dir():
            continue
        target = (destination / info.filename).resolve()
        if not target.is_relative_to(root):
            raise Rejected(f"ZIP_UNSAFE_MEMBER: {info.filename!r} escapes the extraction directory")
        archive.extract(info, destination)
    return names

def _zip_limits(args: argparse.Namespace) -> dict:
    limits = dict(ZIP_LIMITS)
    for key, flag, value in (("max_members", "--max-zip-members", args.max_zip_members),
                             ("max_total_bytes", "--max-zip-total-bytes", args.max_zip_total_bytes),
                             ("max_member_bytes", "--max-zip-member-bytes", args.max_zip_member_bytes)):
        if value is not None:
            if value < 1:
                raise Rejected(f"ARGUMENT_INVALID: {flag} must be a positive integer")
            limits[key] = value
    return limits

def validate(bundle_dir: Path, roster: dict[str, dict],
             roster_manifest: dict | None = None) -> dict:
    """Gate one bundle directory against the fixed population `roster`
    (clip id -> frames, from tools.validate_predictions.load_roster).
    `roster_manifest` is the identity of the manifest the roster was read
    from, when known; it is recorded next to the bundle's own statement so
    the report shows which data population each side used."""
    findings: list[dict] = []

    def reject(code: str, detail: str) -> None:
        findings.append({"code": code, "detail": detail})

    bundle = bundle_dir.resolve()
    if not bundle.is_dir():
        raise Rejected(f"BUNDLE_DIR_MISSING: {bundle_dir}")

    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        entries = [entry for entry in bundle.iterdir() if not entry.name.startswith(".")]
        if len(entries) == 1 and entries[0].is_dir() and (entries[0] / "manifest.json").is_file():
            raise Rejected(f"MANIFEST_MISSING: manifest.json not found at the bundle root — it sits "
                           f"inside {entries[0].name!r}; zip the bundle contents, not the folder")
        raise Rejected("MANIFEST_MISSING: manifest.json not found in bundle")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise Rejected(f"MANIFEST_INVALID_JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise Rejected("MANIFEST_INVALID_JSON: top level must be an object")
    benchmark_id = _check_manifest_shape(manifest)

    slice_results: dict[str, dict] = {}
    warnings: list[dict] = []
    seen_paths: dict[str, str] = {}
    for slice_id, entry in manifest["files"].items():
        if slice_id not in roster:
            reject("SLICE_UNKNOWN", f"{slice_id}: not declared in the roster manifest")
            continue
        if not isinstance(entry, dict) or set(entry) != {"path"}:
            reject("FILE_ENTRY_INVALID", f"{slice_id}: entry must be exactly {{path}}")
            continue
        relative = entry["path"]
        if not isinstance(relative, str):
            # unreachable after the schema gate; kept so a directory bundle can never reach the
            # filesystem with a non-path value
            reject("MANIFEST_FIELD_INVALID", f"$.files[{slice_id!r}].path: {relative!r} is not of type 'string'")
            continue
        target = (bundle / relative).resolve()
        if not target.is_relative_to(bundle):
            reject("FILE_PATH_ESCAPE", f"{slice_id}: {relative!r} escapes the bundle")
            continue
        if target.suffix != ".npz":
            reject("FILE_TYPE", f"{slice_id}: {relative!r} is not an .npz")
            continue
        if not target.is_file():
            reject("FILE_MISSING", f"{slice_id}: {relative!r} not found")
            continue
        if str(target) in seen_paths:
            reject("FILE_DUPLICATE", f"{slice_id}: same file as slice {seen_paths[str(target)]}")
            continue
        seen_paths[str(target)] = slice_id

        result: dict = {"path": relative, "tier": None, "frames": None,
                        "expected_frames": roster[slice_id]["frames"]}
        case, load_error = try_load_case(target, "prediction")
        if case is None:
            reject("CASE_INVALID", f"{slice_id}: {load_error}")
        else:
            result["tier"] = case.tier
            result["frames"] = case.frames
            warning = hand_slot_warning(roster[slice_id].get("dataset"), case.hand_valid)
            if warning:
                warnings.append({"clip_id": slice_id, **warning})
            if not tier_allowed(benchmark_id, case.tier):
                reject("TIER_INCOMPATIBLE_WITH_BENCHMARK",
                       f"{slice_id}: {benchmark_id} requires "
                       f"'{benchmark(benchmark_id)['required_tier']}' tier, file is '{case.tier}'")
            if case.frames != roster[slice_id]["frames"]:
                reject("FRAME_COUNT_MISMATCH", f"{slice_id}: bundle has {case.frames} frames, "
                                              f"slice declares {roster[slice_id]['frames']}")
        slice_results[slice_id] = result

    declared = {str((bundle / entry["path"]).resolve())
                for entry in manifest["files"].values()
                if isinstance(entry, dict) and isinstance(entry.get("path"), str)}
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        if str(path.resolve()) not in declared:
            if path.suffix == ".npz":
                reject("FILE_NOT_LISTED", f"{path.relative_to(bundle)}: .npz not mapped in manifest.files")
            elif path.name.lower() not in ALLOWED_EXTRA_FILES:
                reject("FILE_NOT_ALLOWED", f"{path.relative_to(bundle)}: only manifest.json, mapped .npz files, "
                                          f"and a README are allowed")

    declared_manifest = manifest.get("source_manifest")
    declared_sha = declared_manifest.get("sha256") if isinstance(declared_manifest, dict) else None
    roster_sha = (roster_manifest or {}).get("sha256")
    report = {
        "schema": SCHEMA,
        "status": "REJECTED" if findings else "PASS",
        "bundle": str(bundle_dir),
        "evaluator_version": EVALUATOR_VERSION,
        "benchmark_id": benchmark_id,
        "method_name": manifest.get("method_name"),
        "slices_validated": len(slice_results),
        "slices": slice_results,
        "findings": findings,
        # legal files that cannot score as submitted (a hand in the wrong
        # slot of a single-hand dataset); reported, never a rejection
        "warnings": warnings,
        # which data population each side used: the bundle's own statement
        # (optional, stamped by the packager) and the roster the gate was run
        # against. A mismatch is reported, never silent, but does not by
        # itself reject a bundle — the per-clip checks decide that.
        "source_manifest": {
            "bundle": declared_manifest,
            "roster": roster_manifest,
            "match": (declared_sha == roster_sha) if (declared_sha and roster_sha) else None,
        },
    }
    return report

def _rejected(bundle, error: Exception) -> dict:
    text = str(error)
    code, _, detail = text.partition(":")
    return {"schema": SCHEMA, "status": "REJECTED", "bundle": str(bundle),
            "findings": [{"code": code.strip(), "detail": detail.strip() or text}]}

def validate_archive(bundle: Path, roster: dict[str, dict], limits: dict | None = None,
                     roster_manifest: dict | None = None) -> dict:
    """Inspect a submission ZIP, extract it safely to a temporary directory
    and run the directory gate on the contents."""
    with tempfile.TemporaryDirectory(prefix="egohoir-bundle-") as tmp:
        extracted = Path(tmp) / "bundle"
        try:
            with zipfile.ZipFile(bundle) as archive:
                extract_zip(archive, extracted, limits)
        except zipfile.BadZipFile as error:
            raise Rejected(f"ZIP_INVALID: {bundle.name} is not a readable ZIP archive: {error}") from error
        except (NotImplementedError, RuntimeError, ValueError) as error:
            raise Rejected(f"ZIP_INVALID: {bundle.name} cannot be read: "
                           f"{type(error).__name__}: {error}") from error
        report = validate(extracted, roster, roster_manifest)
    return report

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a submission bundle (fail-closed).")
    parser.add_argument("bundle", type=Path,
                        help="bundle directory, or a submission .zip")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="clip manifest that defines the population — the frozen "
                             "Source Manifest by default, or a Native Manifest JSONL")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-zip-members", type=int, default=None,
                        help=f"reject a ZIP with more files than this (default {ZIP_LIMITS['max_members']})")
    parser.add_argument("--max-zip-total-bytes", type=int, default=None,
                        help="reject a ZIP whose declared uncompressed total exceeds this "
                             f"(default {ZIP_LIMITS['max_total_bytes']})")
    parser.add_argument("--max-zip-member-bytes", type=int, default=None,
                        help="reject a ZIP with a member larger than this "
                             f"(default {ZIP_LIMITS['max_member_bytes']})")
    args = parser.parse_args(argv)
    bundle = args.bundle
    try:
        limits = _zip_limits(args)
        roster_manifest = manifest_identity(args.manifest)
        roster = load_roster(args.manifest)
        if bundle.is_file() and bundle.suffix.lower() == ".zip":
            report = validate_archive(bundle, roster, limits, roster_manifest)
            report["bundle"] = str(bundle)
        elif bundle.is_file():
            raise Rejected(f"BUNDLE_NOT_ZIP: {bundle} is a file; pass a directory or a .zip")
        else:
            report = validate(bundle, roster, roster_manifest)
    except Rejected as error:
        report = _rejected(args.bundle, error)
    except SystemExit as error:            # the loader's typed manifest errors
        if not isinstance(error.code, str):
            raise
        report = _rejected(args.bundle, Rejected(f"ROSTER_MANIFEST_INVALID: {error.code}"))
    except OSError as error:
        report = _rejected(args.bundle, Rejected(
            f"BUNDLE_UNREADABLE: {error}: {error.strerror or error}"))
    except Exception as error:  # a clean CLI error, never a traceback, for malformed input
        report = {"schema": SCHEMA, "status": "ERROR", "bundle": str(args.bundle),
                  "findings": [{"code": "INTERNAL_ERROR",
                                "detail": f"{type(error).__name__}: {error}"}]}
        print(json.dumps(report, indent=2))
        return 2
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
