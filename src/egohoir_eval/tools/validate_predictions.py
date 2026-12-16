#!/usr/bin/env python3
"""Validate prediction files against the public clip manifest (user side).

No ground truth and no registration are involved: this is the
participant's format check. It validates exactly what a static file
check can validate — array names, shapes, dtypes, masks, face indices,
rigid-pose structure, frame counts against the manifest, tier
compatibility with the benchmark, and clip-id bookkeeping. Coordinate
conventions, physical scale, and privileged inputs are declared
conventions (docs/spec.md) that no static validator can prove.

Manifest formats (auto-detected by extension):
  .tsv   the authoritative public manifest (header row, tab-separated;
         required columns slice_id, frame_count; extra columns such as
         dataset are reported but never consumed as validation input)
  .jsonl one JSON object per clip: {"clip_id", "frames", ...}

Usage:
  uv run egohoir-validate-predictions \
      --predictions ./predictions \
      --manifest datasets/manifests/source_manifest.tsv \
      --benchmark egohoir-v1-native-hoi

A legal missing prediction is listed, never rejected.

Layout: prediction files may sit at the top level of --predictions or in
sub-folders of any name and depth (one folder per dataset, for instance).
Only the file name identifies the clip — <slice_id>.npz, exactly as in
the manifest. A slice found more than once is rejected
(DUPLICATE_PREDICTION); so is any .npz whose name is not a declared
slice id. Files of other types are ignored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from egohoir_eval.datasets.manifest import DEFAULT_MANIFEST_PATH, SINGLE_HAND_SLOT, manifest_digest
from egohoir_eval.eval.case import EvalCase, try_load_case
from egohoir_eval.eval.tracks import BENCHMARKS, benchmark, tier_allowed

SCHEMA = "egohoir-eval.predictions.validation.v1"
# the authoritative roster: used by both validators when no manifest is given
DEFAULT_MANIFEST = DEFAULT_MANIFEST_PATH       # the frozen Source Manifest


class ManifestError(SystemExit):
    pass


def _clip_id_sane(clip_id: str) -> bool:
    return bool(clip_id) and "/" not in clip_id and "\\" not in clip_id \
        and clip_id not in (".", "..")


def load_manifest(path: Path) -> list[dict]:
    records: list[dict] = []
    if path.suffix == ".tsv":
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ManifestError(f"MANIFEST_EMPTY: {path}")
        header = lines[0].split("\t")
        for column in ("slice_id", "frame_count"):
            if column not in header:
                raise ManifestError(f"MANIFEST_MISSING_COLUMN: {column}")
        for line in lines[1:]:
            row = dict(zip(header, line.split("\t")))
            records.append({"clip_id": row["slice_id"],
                            "frames": row["frame_count"],
                            "dataset": row.get("dataset", "")})
    else:
        for number, line in enumerate(path.open(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ManifestError(f"MANIFEST_INVALID_JSON (line {number}): {error}")
            records.append({"clip_id": row.get("clip_id"),
                            "frames": row.get("frames"),
                            "dataset": row.get("dataset", "")})
    seen: set[str] = set()
    for row in records:
        if not isinstance(row["clip_id"], str) or not _clip_id_sane(row["clip_id"]):
            raise ManifestError(f"MANIFEST_INVALID_CLIP_ID: {row['clip_id']!r}")
        try:
            row["frames"] = int(row["frames"])
        except (TypeError, ValueError):
            raise ManifestError(f"MANIFEST_INVALID_FRAMES: {row['clip_id']}: {row['frames']!r}")
        if row["frames"] < 1:
            raise ManifestError(f"MANIFEST_INVALID_FRAMES: {row['clip_id']}: {row['frames']}")
        if row["clip_id"] in seen:
            raise ManifestError(f"MANIFEST_DUPLICATE_CLIP_ID: {row['clip_id']}")
        seen.add(row["clip_id"])
    if not records:
        raise ManifestError(f"MANIFEST_EMPTY: {path}")
    return records


def load_roster(path: str | Path = DEFAULT_MANIFEST) -> dict[str, dict]:
    """The fixed evaluation population as one in-memory roster —
    clip id -> {frames, dataset} — read through the same loader as the
    prediction validator. The submission gate consumes it directly; no
    second roster (a split file) is derived or maintained."""
    return {record["clip_id"]: {"frames": record["frames"], "dataset": record["dataset"]}
            for record in load_manifest(Path(path))}


def clip_findings(case: EvalCase, benchmark_id: str | None, frames: int) -> list[tuple[str, str]]:
    """What makes a loaded prediction file unusable where the manifest expects
    `frames` frames on `benchmark_id`'s track: (code, detail) pairs, none when
    the file passes both checks. The prediction validator and the bundle gate
    hold every file to these; what a file is otherwise is the loader's to judge."""
    findings: list[tuple[str, str]] = []
    entry = benchmark(benchmark_id)
    if entry is not None and not tier_allowed(benchmark_id, case.tier):
        findings.append(("TIER_INCOMPATIBLE_WITH_BENCHMARK",
                         f"{benchmark_id} requires '{entry['required_tier']}' tier, "
                         f"file is '{case.tier}'"))
    if case.frames != frames:
        findings.append(("FRAME_COUNT_MISMATCH",
                         f"file has {case.frames} frames, manifest declares {frames}"))
    return findings


def find_prediction_files(predictions_dir: Path) -> dict[str, list[Path]]:
    """Every .npz file under `predictions_dir`, at any depth, grouped by file
    name without the extension. Sub-folders are allowed — a folder name
    carries no meaning, the file name alone identifies the clip."""
    found: dict[str, list[Path]] = {}
    for path in sorted(predictions_dir.rglob("*.npz")):
        if path.is_file():
            found.setdefault(path.name[:-4], []).append(path)
    return found


def _located(predictions_dir: Path, path: Path) -> str:
    """A found file's path relative to the predictions directory."""
    return path.relative_to(predictions_dir).as_posix()


def hand_slot_warning(dataset, hand_valid) -> dict | None:
    """A single-hand dataset (FPHA: the right hand, slot 1) with a
    prediction whose only valid rows sit in the other slot. The arrays are
    legal, so this is a warning, not a rejection — but the hand metrics pair
    rows slot by slot, so as submitted the clip scores zero for them."""
    slot = SINGLE_HAND_SLOT.get(dataset or "")
    if slot is None or hand_valid is None or hand_valid.ndim != 2 or hand_valid.shape[1] != 2:
        return None
    side = {0: "left", 1: "right"}
    other = 1 - slot
    if int(hand_valid[:, slot].sum()) == 0 and int(hand_valid[:, other].sum()) > 0:
        return {"code": "HAND_SLOT_SIDE_MISMATCH",
                "detail": f"{dataset} is a single-hand dataset recorded with the {side[slot]} "
                          f"hand, but this prediction's only valid rows are in slot {other} "
                          f"({side[other]}). Hand metrics pair rows slot by slot, so as "
                          f"submitted the clip scores zero for them; put the hand in slot "
                          f"{slot} ({side[slot]})."}
    return None


def validate(predictions_dir: Path, manifest_path: Path,
             benchmark_id: str | None = None) -> dict:
    manifest = load_manifest(manifest_path)
    benchmark_entry = benchmark(benchmark_id)
    if benchmark_id is not None and benchmark_entry is None:
        return {
            "schema": SCHEMA, "status": "REJECTED",
            "findings": [{"code": "UNKNOWN_BENCHMARK",
                          "detail": f"{benchmark_id!r} is not a known benchmark "
                                    f"(known: {sorted(BENCHMARKS)})"}],
        }
    found = find_prediction_files(predictions_dir)
    valid, invalid, missing, warnings = [], [], [], []
    for record in manifest:
        clip_id = record["clip_id"]
        entry = {"clip_id": clip_id, "frames": record["frames"]}
        if record.get("dataset"):
            entry["dataset"] = record["dataset"]
        paths = found.get(clip_id, [])
        if not paths:
            missing.append({**entry, "finding": "MISSING_PREDICTION"})
            continue
        if len(paths) > 1:
            invalid.append({**entry, "finding": "DUPLICATE_PREDICTION",
                            "detail": "found more than once: " + ", ".join(
                                _located(predictions_dir, path) for path in paths)})
            continue
        path = paths[0]
        entry["path"] = _located(predictions_dir, path)
        case, error = try_load_case(path, "prediction")
        if case is None:
            invalid.append({**entry, "finding": "INVALID_FORMAT", "detail": error})
            continue
        entry["tier"] = case.tier
        findings = clip_findings(case, benchmark_id, record["frames"])
        if findings:
            code, detail = findings[0]
            invalid.append({**entry, "finding": code, "detail": detail})
            continue
        warning = hand_slot_warning(record.get("dataset"), case.hand_valid)
        if warning:
            warnings.append({**entry, **warning})
        valid.append(entry)
    declared = {record["clip_id"] for record in manifest}
    unknown = [
        {"file": _located(predictions_dir, path), "finding": "UNKNOWN_CLIP_ID"}
        for name, paths in found.items() if name not in declared
        for path in paths
    ]
    return {
        "schema": SCHEMA,
        "status": "REJECTED" if (invalid or unknown) else "PASS",
        "benchmark_id": benchmark_id,
        "required_tier": benchmark_entry["required_tier"] if benchmark_entry else None,
        "predictions_dir": str(predictions_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_digest(manifest_path),
        "manifest_clips": len(manifest),
        "valid": valid,
        "missing": missing,
        "invalid": invalid,
        "unknown_files": unknown,
        # not a rejection: a legal file that cannot score as submitted
        "warnings": warnings,
        "counts": {
            "valid": len(valid),
            "missing": len(missing),
            "invalid": len(invalid),
            "unknown": len(unknown),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate predictions against a clip manifest.")
    parser.add_argument("--predictions", required=True, type=Path,
                        help="directory of prediction files; they may sit at the top "
                             "level or in sub-folders — the file name must be "
                             "<slice_id>.npz")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--benchmark", default=None,
                        help="benchmark id, e.g. egohoir-v1-native-hoi; enables the "
                             "tier-compatibility check")
    args = parser.parse_args(argv)
    if not args.predictions.is_dir():
        print(json.dumps({"schema": SCHEMA, "status": "REJECTED",
                          "findings": [{"code": "PREDICTIONS_DIR_MISSING",
                                        "detail": str(args.predictions)}]}))
        return 1
    try:
        report = validate(args.predictions, args.manifest, args.benchmark)
    except ManifestError as error:
        print(json.dumps({"schema": SCHEMA, "status": "REJECTED",
                          "findings": [{"code": str(error).split(":", 1)[0],
                                        "detail": str(error)}]}))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
