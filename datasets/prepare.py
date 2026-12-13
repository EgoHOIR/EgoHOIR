#!/usr/bin/env python3
"""Unified dataset preparation CLI for the EgoHOIR benchmark inputs.

Workflow (PROTOCOL.md §3): the frozen Source Manifest is the single
roster; this tool turns it into a native dataset directory of standard
RGB clips. It never re-selects samples and never touches GT.

  python datasets/prepare.py --plan                       # what is needed
  python datasets/prepare.py --output ./egohoir-data ...  # download/build

Modes and datasets:
  --dataset all|hot3d|hoi4d|h2o|fpha      (default all)
  --plan                                  (dry-run: nothing is fetched/built)
  --source-root PATH                      local source root (single dataset)
  --sources-json FILE                     {"hot3d": "...", "h2o": "..."} map
  --cache-dir DIR                         download cache (default ./dataset-cache)
  --format video|frames                   clip output format (default video)

HOT3D is downloaded automatically from the official Hugging Face
distribution (verify with --plan). HOI4D/H2O/FPHA require a manual,
official acquisition step first — the plan prints exactly what to get
and where to put it; other datasets continue around the gap.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.adapters import get_adapter
from datasets.adapters.base import ExtractionError, SourceMissingError
from datasets.download import DownloadError, env_token, execute_plan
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
STATUS_MISSING_SOURCE = "MISSING_SOURCE"
STATUS_DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
STATUS_ACCESS_REQUIRED = "ACCESS_REQUIRED"
STATUS_EXTRACTION_FAILED = "EXTRACTION_FAILED"

HF_REPO = "bop-benchmark/hot3d"
PROGRESS_EVERY = 25               # clips between two build progress lines


def log_to_stdout(message: str) -> None:
    """Progress must reach a redirected log file (`nohup … > log`) at once,
    not when Python's block buffer happens to fill."""
    print(message, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the EgoHOIR benchmark RGB clips from official sources.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH,
                        help="frozen source manifest TSV (default: the packaged one)")
    parser.add_argument("--dataset", default="all",
                        help="all | hot3d | hoi4d | h2o | fpha")
    parser.add_argument("--plan", action="store_true",
                        help="print the acquisition/build plan and exit")
    parser.add_argument("--output", type=Path, default=None,
                        help="native dataset output root (required to build)")
    parser.add_argument("--cache-dir", type=Path, default=Path("dataset-cache"),
                        help="download cache directory")
    parser.add_argument("--source-root", type=Path, default=None,
                        help="local source root for the single selected dataset")
    parser.add_argument("--sources-json", type=Path, default=None,
                        help='JSON file mapping datasets to local source roots, '
                             'e.g. {"hot3d": "/data/hot3d", "h2o": "/data/H2O"}')
    parser.add_argument("--format", choices=("video", "frames"), default="video",
                        help="clip output format (video.mp4 or frames/ images)")
    parser.add_argument("--force", action="store_true",
                        help="rebuild clips even if the output already exists")
    parser.add_argument("--relaxed-manifest", action="store_true",
                        help="skip the frozen 522-population hard check "
                             "(engineering tests with synthetic manifests only)")
    return parser.parse_args(argv)


def selected_datasets(name: str) -> list[str]:
    if name.strip().lower() == "all":
        return list(DATASETS)
    return [resolve_dataset(name)]


def load_sources_map(args: argparse.Namespace) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    if args.sources_json is not None:
        payload = json.loads(args.sources_json.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("--sources-json must contain a JSON object")
        for key, value in payload.items():
            roots[resolve_dataset(str(key))] = Path(value)
    if args.source_root is not None:
        chosen = selected_datasets(args.dataset)
        if len(chosen) != 1:
            raise SystemExit("--source-root needs exactly one --dataset "
                             "(use --sources-json to map several)")
        roots[chosen[0]] = args.source_root
    return roots


def discover_default_roots(datasets: list[str], base: Path = Path("sources")
                           ) -> dict[str, Path]:
    """Convention: sources placed under ./sources/<dataset>/ are picked up
    automatically — no flags needed (the usual GitHub 'put data here' rule)."""
    roots: dict[str, Path] = {}
    if base.is_dir():
        for dataset in datasets:
            candidate = base / dataset.lower()
            if candidate.is_dir():
                roots.setdefault(dataset, candidate)
    return roots


def plan_for(records: list[SliceRecord], dataset: str, cache_dir: Path):
    adapter = get_adapter(dataset)
    dataset_records = records_for_dataset(records, dataset)
    keys = adapter.unique_source_keys(dataset_records)
    items = adapter.download_items(dataset_records, cache_dir)
    return adapter, dataset_records, keys, items


def human_size(size: int | None) -> str:
    if size is None:
        return "unknown"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def print_plan(records: list[SliceRecord], datasets: list[str],
               cache_dir: Path, roots: dict[str, Path]) -> None:
    print("EgoHOIR dataset preparation plan")
    print(f"  manifest population: {len(records)} clips")
    print(f"  download cache: {cache_dir.resolve()}\n")
    for dataset in datasets:
        adapter, dataset_records, keys, items = plan_for(records, dataset, cache_dir)
        print(f"[{dataset}] {len(dataset_records)} clips, "
              f"{len(keys)} unique source media, "
              f"acquisition: {'automatic' if adapter.auto_download else 'MANUAL'}")
        root = roots.get(dataset)
        if root is not None:
            resolved = sum(1 for record in dataset_records
                           if _source_present(adapter, record, root))
            print(f"  local source root: {root} "
                  f"({resolved}/{len(dataset_records)} clips resolvable)")
        url_items = [item for item in items if item.kind == "url"]
        manual_items = [item for item in items if item.kind == "manual"]
        if adapter.auto_download and url_items:
            from datasets.download import item_is_cached, refresh_hf_metadata
            present = [item for item in url_items if item.dest.is_file()]
            if present:
                # the same size/sha256 basis the build uses; without it a local
                # file is present, but never "cached"
                refresh_hf_metadata(present, HF_REPO, token=env_token())
            cached = sum(1 for item in url_items if item_is_cached(item))
            pending = len(url_items) - cached
            print(f"  download: {len(url_items)} files from the official "
                  f"Hugging Face dataset ({cached} cached, {pending} to fetch)")
            if len(present) > cached:
                print(f"    {len(present) - cached} file(s) already in the cache "
                      "could not be verified this run (hub metadata unavailable) "
                      "and are not counted; the build re-checks every file")
            print(f"    repository: https://huggingface.co/datasets/{HF_REPO}")
        if manual_items:
            print(f"  manual acquisition: {len(manual_items)} source media "
                  "need a human step (official channel, license acceptance)")
            print(f"    {manual_items[0].instructions}")
            print(f"    full walkthrough (registration steps, expected trees): "
                  "datasets/README.md §5")
            if root is None:
                print("    -> or simply place it under ./sources/<dataset>/ "
                     "(picked up automatically)")
        sizes = ", ".join(f"{key}" for key in keys[:3])
        print(f"  source media sample: {sizes}"
              f"{' ...' if len(keys) > 3 else ''}\n")


def _source_present(adapter, record: SliceRecord, root: Path) -> bool:
    try:
        adapter.locate_source(record, root)
        return True
    except SourceMissingError:
        return False


def build_dataset(records: list[SliceRecord], dataset: str, output: Path,
                  cache_dir: Path, fmt: str, root: Path | None,
                  force: bool, log=print) -> list[dict]:
    adapter, dataset_records, keys, items = plan_for(records, dataset, cache_dir)

    # 1) automatic downloads (HOT3D); manual sources are reported, not fetched
    downloaded_roots: list[Path] = []
    no_source_status = STATUS_MISSING_SOURCE
    if adapter.auto_download and root is None:
        execute_plan(items, token=env_token(), hf_repo=HF_REPO, log=log)
        failures = [item for item in items
                    if item.kind == "url" and item.status == "failed"]
        if failures:
            log(f"[{dataset}] {len(failures)} downloads failed "
                "(see preparation report)")
            no_source_status = STATUS_DOWNLOAD_FAILED
        cache_root = cache_dir / "train_aria"
        if cache_root.is_dir():
            downloaded_roots.append(cache_root)
    elif root is None:
        no_source_status = STATUS_ACCESS_REQUIRED

    roots_to_try = ([root] if root is not None else []) + downloaded_roots

    results: list[dict] = []
    total = len(dataset_records)
    for index, record in enumerate(dataset_records, 1):
        results.append(_build_one(adapter, record, output, fmt,
                                  roots_to_try, force, no_source_status))
        if index % PROGRESS_EVERY == 0 or index == total:
            built = sum(1 for entry in results if entry["status"] == STATUS_VALID)
            log(f"[{dataset}] {index}/{total} clips processed, {built} valid")
    acquisition = {"mode": "automatic" if adapter.auto_download else "manual"}
    if not adapter.auto_download:
        acquisition["instructions"] = adapter.manual_instructions
    if root is None and not adapter.auto_download:
        log(f"[{dataset}] no --source-root given and acquisition is manual "
            "(the full official-channel instructions are recorded in "
            "preparation_report.json under 'acquisition'); all clips "
            "reported ACCESS_REQUIRED")
    return results, acquisition


def _load_marker(clip_dir: Path) -> dict | None:
    marker_path = clip_dir / ".complete"
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def artifact_state(record: SliceRecord, output: Path,
                   fmt: str | None = None) -> tuple[str | None, dict | None]:
    """Lightweight validity of one built clip: the completion marker agrees
    with the frozen manifest and the declared output actually exists.

    Returns ("video"|"frames", marker) when the artifact can be trusted as
    already built, else (None, None). No decoding here — full media
    validation is the Dataset Verifier's job, this only refuses to trust
    markers whose outputs are gone, inconsistent, or from a different
    configuration.
    """
    clip_dir = output / "clips" / record.slice_id
    marker = _load_marker(clip_dir)
    if marker is None:
        return None, None
    if marker.get("slice_id") != record.slice_id:
        return None, None
    if marker.get("frame_count") != record.frame_count:
        return None, None
    if fmt is not None and marker.get("format") != fmt:
        return None, None  # configuration changed (e.g. video -> frames)
    provenance = marker.get("provenance") or {}
    for key in ("dataset", "source_release", "source_sequence",
                "camera_stream", "object_prompt", "frame_ids"):
        expected = (record.source_frame_ids if key == "frame_ids"
                    else getattr(record, key))
        if provenance.get(key) != expected:
            return None, None  # stale marker: source or frame selection changed
    artifact_format = marker.get("format")
    if artifact_format == "video":
        video = clip_dir / "video.mp4"
        if not video.is_file() or video.stat().st_size == 0:
            return None, None
    elif artifact_format == "frames":
        frames_dir = clip_dir / "frames"
        if not frames_dir.is_dir():
            return None, None
        files = [p for p in frames_dir.iterdir() if p.is_file()]
        if len(files) != record.frame_count:
            return None, None
    else:
        return None, None
    return artifact_format, marker


def _build_one(adapter, record: SliceRecord, output: Path, fmt: str,
               roots: list[Path], force: bool,
               no_source_status: str) -> dict:
    entry: dict = {"slice_id": record.slice_id, "dataset": record.dataset,
                   "frame_count": record.frame_count, "status": None}
    if not force:
        existing_format, _ = artifact_state(record, output, fmt=fmt)
        if existing_format is not None:
            entry["status"] = STATUS_VALID
            entry["note"] = "already built (validated idempotent skip)"
            return entry

    handle = None
    missing_notes: list[str] = []
    for root in roots:
        try:
            handle = adapter.locate_source(record, root)
            break
        except SourceMissingError as error:
            missing_notes.append(str(error))
    if handle is None:
        entry["status"] = no_source_status
        if no_source_status == STATUS_ACCESS_REQUIRED:
            entry["note"] = ("manual acquisition required — official-channel "
                             "instructions in preparation_report.json "
                             "('acquisition') and datasets/README.md §5")
        else:
            entry["note"] = missing_notes[0] if missing_notes else "no source root"
        return entry
    clip_dir = output / "clips" / record.slice_id
    try:
        if clip_dir.exists():
            import shutil
            shutil.rmtree(clip_dir)
        build = adapter.extract_clip(record, handle, clip_dir, fmt)
        (clip_dir / ".complete").write_text(
            json.dumps({"slice_id": record.slice_id,
                        "format": build.format,
                        "frame_count": build.frame_count,
                        "provenance": _public_provenance(record, build)},
                       indent=1) + "\n", encoding="utf-8")
        entry["status"] = STATUS_VALID
        entry["clip_dir"] = str(clip_dir)
    except ExtractionError as error:
        entry["status"] = STATUS_EXTRACTION_FAILED
        entry["note"] = str(error)
    except OSError as error:
        # the disk, not the source: full, over quota, not writable
        entry["status"] = STATUS_EXTRACTION_FAILED
        entry["note"] = (f"I/O error while writing {clip_dir.name}: "
                         f"{error.strerror or error}. Check free disk space "
                         "and permissions, then re-run the same command")
    return entry


def _public_provenance(record: SliceRecord, build) -> dict:
    """Provenance written into the completion marker (no private paths)."""
    provenance = dict(build.provenance)
    provenance.update({
        "dataset": record.dataset,
        "source_release": record.source_release,
        "source_sequence": record.source_sequence,
        "camera_stream": record.camera_stream,
        "object_prompt": record.object_prompt,
    })
    return provenance


def write_native_manifest(records: list[SliceRecord], output: Path) -> Path:
    """Regenerate native_manifest.jsonl from the authoritative Source
    Manifest plus the actually-valid local artifacts.

    Batch-build safe: building dataset B never drops dataset A's records
    (the whole output root is rescanned), deleted outputs drop out (no
    stale records), and slice ids are unique by construction. Written
    atomically (temp file + rename) so an interrupted write cannot
    corrupt an existing manifest. Record keys align with the evaluation
    toolkit's JSONL manifest branch (clip_id/frames first-class).
    """
    lines = []
    for record in records:
        artifact_format, _ = artifact_state(record, output)
        if artifact_format is None:
            continue
        row = {
            "clip_id": record.slice_id,
            "frames": record.frame_count,
            "dataset": record.dataset,
            "fps": record.fps,
            "resolution": record.resolution,
            "object_prompt": record.object_prompt,
            "source_release": record.source_release,
            "source_sequence": record.source_sequence,
            "camera_stream": record.camera_stream,
            "source_frame_ids": record.source_frame_ids,
        }
        if artifact_format == "video":
            row["video_path"] = f"clips/{record.slice_id}/video.mp4"
        else:
            row["frames_path"] = f"clips/{record.slice_id}/frames"
        lines.append(json.dumps(row, ensure_ascii=False))
    path = output / "native_manifest.jsonl"
    temp = output / ".native_manifest.jsonl.tmp"
    temp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    import os
    os.replace(temp, path)
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.plan and args.output is None:
        raise SystemExit("--output is required when building (or pass --plan)")
    records = load_source_manifest(args.manifest,
                                   strict_population=not args.relaxed_manifest)
    datasets = selected_datasets(args.dataset)
    if args.source_root is not None and args.dataset.lower() == "all":
        raise SystemExit("--source-root requires a single --dataset")
    roots = load_sources_map(args)
    for dataset, path in discover_default_roots(datasets).items():
        roots.setdefault(dataset, path)

    if args.plan:
        print_plan(records, datasets, args.cache_dir, roots)
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    all_results: list[dict] = []
    acquisition: dict[str, dict] = {}
    for dataset in datasets:
        results, info = build_dataset(
            records, dataset, args.output, args.cache_dir, args.format,
            roots.get(dataset), args.force, log=log_to_stdout)
        all_results.extend(results)
        acquisition[dataset] = info
    manifest_path = write_native_manifest(records, args.output)

    counts = Counter(entry["status"] for entry in all_results)
    expected = sum(len(records_for_dataset(records, dataset))
                   for dataset in datasets)
    complete = counts.get(STATUS_VALID, 0) == expected and expected > 0
    report = {
        "schema": "egohoir-eval.datasets.preparation.v1",
        "manifest": str(args.manifest),
        # which manifest version this build used (digest identifies any
        # version; schema and dataset_version name the frozen roster)
        "manifest_identity": manifest_identity(args.manifest),
        "output": str(args.output),
        "format": args.format,
        "requested_datasets": datasets,
        "acquisition": acquisition,
        "expected_clips": expected,
        "built_clips": counts.get(STATUS_VALID, 0),
        "status_counts": dict(counts),
        "status": "complete" if complete else "incomplete",
        "native_manifest": str(manifest_path),
        "total_frames_built": sum(
            entry["frame_count"] for entry in all_results
            if entry["status"] == STATUS_VALID),
        "elapsed_seconds": round(time.time() - started, 1),
        "slices": all_results,
    }
    report_path = args.output / "preparation_report.json"
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"\nPreparation {'COMPLETE' if complete else 'INCOMPLETE'}: "
          f"{counts.get(STATUS_VALID, 0)}/{expected} clips built "
          f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})")
    print(f"  native manifest: {manifest_path}")
    print(f"  built against:   {_version_label(report['manifest_identity'])}")
    print(f"  report:          {report_path}")
    if not complete:
        print("  Resolve the reported ACCESS_REQUIRED / MISSING_SOURCE items, "
              "then re-run — completed clips are skipped (idempotent).")
        print("  A partial build is a valid intermediate state; verify with "
              "datasets/verify.py before submitting predictions.")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
