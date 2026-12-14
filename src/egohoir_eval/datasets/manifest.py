"""Frozen Source Manifest loading and validation (public, self-contained).

The Source Manifest (`manifests/source_manifest.tsv` next to this module, schema
`egohoir-eval.datasets.source_manifest.v1`) is the single participant-side
roster of the EgoHOIR v1 benchmark inputs: 522 RGB clips — HOT3D 281,
HOI4D 133, H2O 60, FPHA 48 — in windows of at most 150 frames. It is a
generated, frozen artifact: never hand-edited, never re-derived
client-side.

This module validates and parses the manifest so the adapters, the
preparation CLI, and the verifier all share one reading of it. The TSV is
also directly consumable by `egohoir-validate-predictions` (it requires
the `slice_id` and `frame_count` columns and ignores the rest).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from egohoir_eval.datasets.artifacts import file_sha256

DATASETS = ("HOT3D", "HOI4D", "H2O", "FPHA")
DATASET_ALIASES = {name.lower(): name for name in DATASETS}
EXPECTED_PER_DATASET = {"HOT3D": 281, "HOI4D": 133, "H2O": 60, "FPHA": 48}
EXPECTED_TOTAL = 522
EXPECTED_TOTAL_FRAMES = 75_391   # sum of the published windows
MANIFEST_SCHEMA = "egohoir-eval.datasets.source_manifest.v1"
# Identity of the frozen roster. The schema id names the file format; a
# manifest version is identified by the sha256 of the file itself, and
# DATASET_VERSION is the human-readable label of the one version shipped in
# this package. Both change together with the TSV (tests pin the pair).
DATASET_VERSION = "v1"          # the roster frozen on 2026-12-03
# Datasets whose recordings contain one hand only, and the slot that hand
# occupies on axis 1 of hand_joints (0 = left, 1 = right). FPHA is recorded
# with the right hand alone. Hand metrics pair rows slot by slot, so a hand
# placed in the other slot never pairs with the reference rows.
SINGLE_HAND_SLOT = {"FPHA": 1}
FROZEN_MANIFEST_SHA256 = "1a217cf6a647c978d2797cf474797a77adb5c230ca23db7a4b4280e1caca46b3"

REQUIRED_COLUMNS = (
    "slice_id", "dataset", "frame_count", "fps", "resolution",
    "source_release", "source_sequence", "camera_stream",
    "source_frame_ids", "object_prompt",
)

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "manifests" / "source_manifest.tsv"

_FRAME_IDS = re.compile(r"^0-based:(\d+)\.\.(\d+)$")


class ManifestError(ValueError):
    """The manifest file is malformed or violates the frozen population."""


@dataclass(frozen=True)
class SliceRecord:
    slice_id: str
    dataset: str
    frame_count: int
    fps: int
    resolution: str
    source_release: str
    source_sequence: str
    camera_stream: str
    source_frame_ids: str
    object_prompt: str

    @property
    def window_bounds(self) -> tuple[int, int]:
        match = _FRAME_IDS.match(self.source_frame_ids)
        if match is None:
            raise ManifestError(f"bad source_frame_ids cell: {self.source_frame_ids!r}")
        return int(match.group(1)), int(match.group(2))

    @property
    def resolution_wh(self) -> tuple[int, int]:
        width, height = self.resolution.lower().split("x")
        return int(width), int(height)

    def object_prompt_display(self) -> str:
        """Prompt wording convention: underscores become spaces."""
        return self.object_prompt.replace("_", " ")


def parse_frame_ids(cell: str) -> tuple[int, int]:
    match = _FRAME_IDS.match(cell.strip())
    if match is None:
        raise ManifestError(
            f"source_frame_ids must look like '0-based:<first>..<last>', got {cell!r}")
    first, last = int(match.group(1)), int(match.group(2))
    if last < first:
        raise ManifestError(f"empty frame window in {cell!r}")
    return first, last


def load_source_manifest(path: str | Path = DEFAULT_MANIFEST_PATH,
                         *, strict_population: bool = True) -> list[SliceRecord]:
    """Parse the frozen TSV; with strict_population, hard-check the 522 roster."""
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = [column for column in REQUIRED_COLUMNS
                   if column not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError(f"manifest missing columns: {missing}")
        records: list[SliceRecord] = []
        for row in reader:
            if not any((value or "").strip() for value in row.values()):
                continue
            first, last = parse_frame_ids(row["source_frame_ids"])
            frames = last - first + 1
            declared = int(row["frame_count"])
            if declared != frames:
                raise ManifestError(
                    f"{row['slice_id']}: frame_count {declared} != window extent {frames}")
            if row["dataset"] not in DATASETS:
                raise ManifestError(f"{row['slice_id']}: unknown dataset {row['dataset']!r}")
            records.append(SliceRecord(
                slice_id=row["slice_id"].strip(),
                dataset=row["dataset"],
                frame_count=declared,
                fps=int(row["fps"]),
                resolution=row["resolution"].strip(),
                source_release=row["source_release"].strip(),
                source_sequence=row["source_sequence"].strip(),
                camera_stream=row["camera_stream"].strip(),
                source_frame_ids=row["source_frame_ids"].strip(),
                object_prompt=row["object_prompt"].strip(),
            ))
    if len(set(ids := [record.slice_id for record in records])) != len(ids):
        duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
        raise ManifestError(f"duplicate slice ids: {duplicates}")
    if strict_population:
        validate_population(records)
    return records


def validate_population(records: list[SliceRecord]) -> None:
    ids = [record.slice_id for record in records]
    if len(set(ids)) != len(ids):
        duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
        raise ManifestError(f"duplicate slice ids: {duplicates}")
    counts: dict[str, int] = {name: 0 for name in DATASETS}
    for record in records:
        counts[record.dataset] += 1
    if counts != EXPECTED_PER_DATASET:
        raise ManifestError(f"per-dataset counts {counts} != {EXPECTED_PER_DATASET}")
    total_frames = sum(record.frame_count for record in records)
    if total_frames != EXPECTED_TOTAL_FRAMES:
        raise ManifestError(
            f"total frames {total_frames} != {EXPECTED_TOTAL_FRAMES}")


def resolve_dataset(name: str) -> str:
    key = name.strip().lower()
    if key == "all":
        raise ManifestError("'all' is not a single dataset; iterate DATASETS instead")
    if key not in DATASET_ALIASES:
        raise ManifestError(f"unknown dataset {name!r} (known: {list(DATASETS)})")
    return DATASET_ALIASES[key]


def records_for_dataset(records: list[SliceRecord], dataset: str) -> list[SliceRecord]:
    canonical = resolve_dataset(dataset)
    return [record for record in records if record.dataset == canonical]


def manifest_digest(path: str | Path = DEFAULT_MANIFEST_PATH) -> str:
    """sha256 of a manifest file's bytes — the deterministic identity of one
    manifest version (no source media and no GT is involved)."""
    return file_sha256(path)


def manifest_identity(path: str | Path = DEFAULT_MANIFEST_PATH) -> dict:
    """Identify a clip manifest for reports and submission metadata.

    `schema` and `dataset_version` are set only when the file is byte for
    byte the frozen Source Manifest of this package; any other manifest
    (another version, a JSONL clip list) is identified by its digest and
    format alone.
    """
    path = Path(path)
    digest = manifest_digest(path)
    frozen = digest == FROZEN_MANIFEST_SHA256
    return {
        "sha256": digest,
        "format": "jsonl" if path.suffix.lower() == ".jsonl" else "tsv",
        "schema": MANIFEST_SCHEMA if frozen else None,
        "dataset_version": DATASET_VERSION if frozen else None,
    }


def version_label(identity: dict) -> str:
    """One line for the CLIs: the dataset version when the frozen roster is
    used, then the digest, which identifies any manifest version."""
    version = identity.get("dataset_version")
    return (f"dataset version {version}, " if version else "") + f"manifest sha256 {identity['sha256']}"
