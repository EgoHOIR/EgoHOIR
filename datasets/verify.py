#!/usr/bin/env python3
"""Dataset verifier — check a built native dataset against the frozen manifest.

No ground truth is involved: this checks that the prepared clips exist,
decode, and match the manifest's declared population (clip ids, frame
counts, resolutions, fps), that image-sequence outputs are real
decodable images in the mandated naming, and that the native manifest
records what is actually on disk. Provenance beyond what the build
recorded cannot be re-derived from pixels alone — the verifier reads the
builder's completion markers (name-based provenance) and cross-checks
them against the manifest instead of claiming source verification it
cannot do.

  python datasets/verify.py --root ./egohoir-data
  python datasets/verify.py --root ./egohoir-data --dataset hot3d

Outcomes (never conflated): full_dataset_verified /
selected_dataset_verified / partial_dataset / invalid_dataset.
Verifying a dataset subset never reports the full-population status.
Exit code 0 only for the two *_verified outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

if __package__ in (None, ""):
    sys = __import__("sys")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.manifest import (
    DATASETS, DEFAULT_MANIFEST_PATH, SliceRecord, load_source_manifest,
    manifest_identity, records_for_dataset, resolve_dataset,
)

def _version_label(identity: dict) -> str:
    """One line for the CLI: the dataset version when the frozen roster is
    used, otherwise the digest, which identifies any manifest version."""
    version = identity.get("dataset_version")
    return (f"dataset version {version}, " if version else "") + f"manifest sha256 {identity['sha256']}"


STATUS_VALID = "VALID"
STATUS_MISSING = "MISSING"
STATUS_FRAME_COUNT_MISMATCH = "FRAME_COUNT_MISMATCH"
STATUS_RESOLUTION_MISMATCH = "RESOLUTION_MISMATCH"
STATUS_FPS_MISMATCH = "FPS_MISMATCH"
STATUS_INVALID_VIDEO = "INVALID_VIDEO"
STATUS_PROVENANCE_MISMATCH = "PROVENANCE_MISMATCH"
STATUS_INVALID_FRAMES = "INVALID_FRAMES"
STATUS_NATIVE_MANIFEST_INVALID = "NATIVE_MANIFEST_INVALID"

FPS_TOLERANCE_HZ = 0.5
FRAME_NAME = re.compile(r"^(\d{6})\.(jpg|jpeg|png)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify a prepared EgoHOIR native dataset directory.")
    parser.add_argument("--root", type=Path, required=True,
                        help="native dataset root (the --output of prepare.py)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH,
                        help="frozen source manifest TSV")
    parser.add_argument("--dataset", default=None,
                        help="verify only one dataset (hot3d|hoi4d|h2o|fpha)")
    parser.add_argument("--skip-decode", action="store_true",
                        help="skip media decoding (names/counts/probes only)")
    parser.add_argument("--report", type=Path, default=None,
                        help="where to write verification_report.json "
                             "(default: <root>/verification_report.json)")
    parser.add_argument("--relaxed-manifest", action="store_true",
                        help="skip the frozen 522-population hard check "
                             "(engineering tests with synthetic manifests only)")
    args = parser.parse_args(argv)
    args.records = load_source_manifest(
        args.manifest, strict_population=not args.relaxed_manifest)
    return args


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


FFPROBE_MISSING = ("ffprobe not found on PATH — verifying a prepared dataset needs it; "
                   "install ffmpeg (e.g. apt-get install ffmpeg)")


def _ffprobe(arguments: list[str]) -> "subprocess.CompletedProcess":
    try:
        return subprocess.run(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:            # ffprobe absent: a condition to report, not a crash
        raise ValueError(FFPROBE_MISSING) from error


def _probe_video(path: Path) -> dict:
    result = _ffprobe(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames",
         "-of", "json", str(path)])
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed on {path}")
    streams = json.loads(result.stdout.decode("utf-8")).get("streams") or []
    if not streams:
        raise ValueError(f"no video stream in {path}")
    return streams[0]


def _count_decoded_frames(path: Path) -> int:
    """Frames actually DECODED (-count_frames decodes the stream; packet
    counts can diverge from decodable frames on damaged media)."""
    result = _ffprobe(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)])
    if result.returncode != 0:
        raise ValueError(f"decode count failed for {path}")
    streams = json.loads(result.stdout.decode("utf-8")).get("streams") or [{}]
    frames = streams[0].get("nb_read_frames")
    if frames is None:
        raise ValueError(f"no decoded-frame count for {path}")
    return int(frames)


def _probe_image(path: Path) -> tuple[int, int]:
    result = _ffprobe(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)])
    if result.returncode != 0:
        raise ValueError(f"not a decodable image: {path.name}")
    streams = json.loads(result.stdout.decode("utf-8")).get("streams") or []
    if not streams:
        raise ValueError(f"not a decodable image: {path.name}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def _parse_frame_rate(value) -> float | None:
    if not value or not isinstance(value, str) or "/" not in value:
        try:
            return float(value) if value else None
        except (TypeError, ValueError):
            return None
    numerator, denominator = value.split("/", 1)
    try:
        num, den = float(numerator), float(denominator)
    except ValueError:
        return None
    return num / den if den else None


def _marker_for(record: SliceRecord, clip_dir: Path) -> dict | None:
    marker_path = clip_dir / ".complete"
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def verify_clip(record: SliceRecord, clip_dir: Path, *, skip_decode: bool
                ) -> tuple[str, dict]:
    detail: dict = {}
    video_path = clip_dir / "video.mp4"
    frames_dir = clip_dir / "frames"
    if not clip_dir.is_dir():
        return STATUS_MISSING, detail
    marker = _marker_for(record, clip_dir)
    if marker is None:
        return STATUS_INVALID_VIDEO, {"note": "clip directory exists without "
                                              "completion marker (interrupted build)"}

    provenance = marker.get("provenance", {})
    expected_provenance = {
        "dataset": record.dataset,
        "source_release": record.source_release,
        "source_sequence": record.source_sequence,
        "camera_stream": record.camera_stream,
        "object_prompt": record.object_prompt,
    }
    drift = {key: (provenance.get(key), value)
             for key, value in expected_provenance.items()
             if provenance.get(key) != value}
    if drift:
        return STATUS_PROVENANCE_MISMATCH, {**detail, "provenance_drift": drift}

    if marker.get("format") == "video":
        if not video_path.is_file():
            return STATUS_MISSING, {**detail, "note": "video.mp4 absent"}
        try:
            stream = _probe_video(video_path)
        except ValueError as error:
            return STATUS_INVALID_VIDEO, {**detail, "note": str(error)}
        width, height = stream.get("width"), stream.get("height")
        expected_w, expected_h = record.resolution_wh
        if (width, height) != (expected_w, expected_h):
            return STATUS_RESOLUTION_MISMATCH, {
                **detail, "note": f"{width}x{height} != {expected_w}x{expected_h}"}
        rate = _parse_frame_rate(stream.get("avg_frame_rate")
                                 or stream.get("r_frame_rate"))
        if rate is not None and abs(rate - record.fps) > FPS_TOLERANCE_HZ:
            return STATUS_FPS_MISMATCH, {
                **detail, "note": f"{rate} Hz != {record.fps} Hz"}
        if skip_decode:
            header_frames = stream.get("nb_frames")
            if header_frames is not None and int(header_frames) != record.frame_count:
                return STATUS_FRAME_COUNT_MISMATCH, {
                    **detail, "note": f"header {header_frames} != "
                                     f"{record.frame_count}"}
        else:
            try:
                decoded = _count_decoded_frames(video_path)
            except ValueError as error:
                return STATUS_INVALID_VIDEO, {**detail, "note": str(error)}
            if decoded != record.frame_count:
                return STATUS_FRAME_COUNT_MISMATCH, {
                    **detail, "note": f"decoded {decoded} != {record.frame_count}"}
        detail["video_sha256"] = _sha256_file(video_path)
        return STATUS_VALID, detail

    if marker.get("format") == "frames":
        if not frames_dir.is_dir():
            return STATUS_MISSING, {**detail, "note": "frames/ absent"}
        entries = sorted((p.name for p in frames_dir.iterdir() if p.is_file()))
        indices: list[int] = []
        for name in entries:
            match = FRAME_NAME.match(name)
            if match is None:
                return STATUS_INVALID_FRAMES, {
                    **detail, "note": f"non-conforming frame name: {name}"}
            indices.append(int(match.group(1)))
        if len(indices) != record.frame_count:
            return STATUS_FRAME_COUNT_MISMATCH, {
                **detail, "note": f"{len(indices)} frame files != "
                                 f"{record.frame_count}"}
        expected_indices = list(range(record.frame_count))
        if indices != expected_indices:
            missing = sorted(set(expected_indices) - set(indices))
            duplicated = sorted({i for i in indices
                                 if indices.count(i) > 1})
            return STATUS_INVALID_FRAMES, {
                **detail,
                "note": "frame numbering must be exactly 0..N-1",
                "missing": missing[:10], "duplicated": duplicated[:10]}
        expected_w, expected_h = record.resolution_wh
        if not skip_decode:
            for name in entries:  # every file must be a real decodable image
                try:
                    width, height = _probe_image(frames_dir / name)
                except ValueError as error:
                    return STATUS_INVALID_FRAMES, {**detail, "note": str(error)}
                if (width, height) != (expected_w, expected_h):
                    return STATUS_RESOLUTION_MISMATCH, {
                        **detail, "note": f"{name}: {width}x{height} != "
                                         f"{expected_w}x{expected_h}"}
        digest = hashlib.sha256()
        for name in entries:
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(hashlib.sha256(
                (frames_dir / name).read_bytes()).digest())
        detail["frames_digest"] = digest.hexdigest()
        return STATUS_VALID, detail

    return STATUS_INVALID_VIDEO, {**detail,
                                  "note": f"unknown artifact format: "
                                          f"{marker.get('format')!r}"}


def verify_native_manifest(root: Path, all_records: list[SliceRecord],
                           clip_status: dict[str, str]) -> dict:
    """Cross-check native_manifest.jsonl against disk and the roster.

    Media paths are held to the standard output layout exactly:
    `clips/<clip_id>/video.mp4` or `clips/<clip_id>/frames` — a record
    without a path field, one pointing at another clip, an absolute
    path, or one escaping the dataset root is rejected.
    """
    path = root / "native_manifest.jsonl"
    report: dict = {"present": path.is_file(), "issues": []}
    if not report["present"]:
        report["issues"].append({"kind": "MANIFEST_ABSENT",
                                 "detail": "native_manifest.jsonl missing"})
        return report
    rows: list[dict] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as error:
            report["issues"].append({"kind": "RECORD_UNPARSEABLE",
                                     "detail": f"line {number}: {error}"})
    report["records"] = len(rows)
    by_id = {record.slice_id: record for record in all_records}
    seen: set[str] = set()
    for row in rows:
        clip_id = row.get("clip_id")
        if clip_id in seen:
            report["issues"].append({"kind": "DUPLICATE_CLIP_ID",
                                     "detail": clip_id})
            continue
        seen.add(clip_id)
        record = by_id.get(clip_id)
        if record is None:
            report["issues"].append({"kind": "UNKNOWN_CLIP_ID",
                                     "detail": clip_id})
            continue
        for field, expected in (("frames", record.frame_count),
                                ("dataset", record.dataset),
                                ("fps", record.fps),
                                ("resolution", record.resolution),
                                ("object_prompt", record.object_prompt),
                                ("source_frame_ids", record.source_frame_ids)):
            if row.get(field) != expected:
                report["issues"].append({
                    "kind": "FIELD_MISMATCH", "detail":
                        f"{clip_id}: {field}={row.get(field)!r} != {expected!r}"})
        # media path: exactly one of the two canonical fields, canonical form
        path_fields = [key for key in ("video_path", "frames_path")
                       if row.get(key) is not None]
        if not path_fields:
            report["issues"].append({"kind": "MISSING_PATH_FIELD",
                                     "detail": clip_id})
            continue
        if len(path_fields) > 1:
            report["issues"].append({"kind": "AMBIGUOUS_PATH_FIELD",
                                     "detail": clip_id})
            continue
        key = path_fields[0]
        relative = row[key]
        canonical = (f"clips/{clip_id}/video.mp4" if key == "video_path"
                     else f"clips/{clip_id}/frames")
        if (not isinstance(relative, str) or relative != canonical
                or relative.startswith(("/", "\\")) or ".." in relative):
            report["issues"].append({"kind": "PATH_NOT_CANONICAL",
                                     "detail": f"{clip_id}: {relative!r} "
                                               f"(expected {canonical!r})"})
            continue
        if not (root / relative).exists():
            report["issues"].append({"kind": "DANGLING_PATH",
                                     "detail": f"{clip_id}: {relative}"})
        # the declared format must match the artifact actually on disk
        if clip_status.get(clip_id) == STATUS_VALID:
            marker = _marker_for(record, root / "clips" / clip_id) or {}
            on_disk = marker.get("format")
            declared = "video" if key == "video_path" else "frames"
            if on_disk is not None and on_disk != declared:
                report["issues"].append({"kind": "FORMAT_MISMATCH",
                                         "detail": f"{clip_id}: manifest says "
                                                   f"{declared}, disk has {on_disk}"})
    for slice_id, status in clip_status.items():
        if status == STATUS_VALID and slice_id not in seen:
            report["issues"].append({"kind": "VALID_BUILD_UNLISTED",
                                     "detail": slice_id})
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if shutil.which("ffprobe") is None:
        print(f"Verification not run: {FFPROBE_MISSING}. "
              "(Building --format frames from HOT3D and FPHA is the only step that works without it.)")
        return 1
    all_records = args.records
    if args.dataset:
        chosen = resolve_dataset(args.dataset)
        records = records_for_dataset(all_records, chosen)
        subset = True
    else:
        chosen = None
        records = all_records
        subset = False

    slice_reports: list[dict] = []
    for record in records:
        clip_dir = args.root / "clips" / record.slice_id
        status, detail = verify_clip(record, clip_dir,
                                     skip_decode=args.skip_decode)
        entry = {"slice_id": record.slice_id, "dataset": record.dataset,
                 "status": status}
        if detail:
            entry["detail"] = detail
        slice_reports.append(entry)
    clip_status = {entry["slice_id"]: entry["status"] for entry in slice_reports}

    counts: dict[str, int] = {}
    for entry in slice_reports:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    per_dataset: dict[str, dict] = {}
    for dataset in (DATASETS if not subset else [chosen]):
        dataset_entries = [entry for entry in slice_reports
                           if entry["dataset"] == dataset]
        per_dataset[dataset] = {
            "expected": len(dataset_entries),
            "valid": sum(1 for entry in dataset_entries
                         if entry["status"] == STATUS_VALID)}

    full_roster = set(record.slice_id for record in all_records)
    extra = sorted(
        path.name for path in (args.root / "clips").glob("*")
        if path.is_dir() and path.name not in full_roster) \
        if (args.root / "clips").is_dir() else []

    native = verify_native_manifest(args.root, all_records, clip_status)

    verified = counts.get(STATUS_VALID, 0)
    invalid_present = any(status not in (STATUS_VALID, STATUS_MISSING)
                          for status in counts)
    if invalid_present or native["issues"]:
        outcome = "invalid_dataset"
    elif verified == len(records):
        outcome = "selected_dataset_verified" if subset else "full_dataset_verified"
    else:
        outcome = "partial_dataset"
    complete = outcome.endswith("_verified") and not extra

    identity = manifest_identity(args.manifest)
    assert identity["sha256"] == _sha256_file(Path(args.manifest))
    report = {
        "schema": "egohoir-eval.datasets.verification.v1",
        "root": str(args.root),
        "manifest": str(args.manifest),
        "manifest_digest": _sha256_file(Path(args.manifest)),
        "manifest_schema": identity.get("schema"),
        "dataset_version": identity.get("dataset_version"),
        "subset": subset,
        "datasets_checked": [chosen] if subset else list(DATASETS),
        "expected_clips": len(records),
        "available_clips": len(records) - counts.get(STATUS_MISSING, 0),
        "verified_clips": verified,
        "missing_clips": [entry["slice_id"] for entry in slice_reports
                          if entry["status"] == STATUS_MISSING],
        "invalid_clips": [entry["slice_id"] for entry in slice_reports
                          if entry["status"] not in (STATUS_VALID, STATUS_MISSING)],
        "status_counts": dict(counts),
        "datasets": per_dataset,
        "extra_clip_directories": extra,
        "native_manifest": native,
        "outcome": outcome,
        "status": ("complete" if complete and not subset
                   else "complete_subset" if complete else "incomplete"),
        "scope_note": ("subset verification passing does not certify the full "
                       "522-clip population" if subset else ""),
        "slices": slice_reports,
    }
    report_path = args.report or (args.root / "verification_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"Verification {outcome}: {verified}/{len(records)} clips VALID")
    for dataset, summary in per_dataset.items():
        print(f"  {dataset}: {summary['valid']}/{summary['expected']}")
    if native["issues"]:
        print(f"  native manifest issues: {len(native['issues'])} "
              f"(e.g. {native['issues'][0]['kind']})")
    if extra:
        print(f"  unexpected clip directories: {extra[:5]}{'...' if len(extra) > 5 else ''}")
    if counts.get(STATUS_MISSING):
        print(f"  missing: {counts.get(STATUS_MISSING)} clips")
    print(f"  roster:          {_version_label(identity)}")
    print(f"  report: {report_path}")
    if subset:
        print("  NOTE: subset verification passed != full dataset preparation.")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
