"""What the builder and the verifier share about a built dataset on disk.

A built clip is the directory `clips/<slice_id>/` with its frames or its video and a completion marker
the builder writes once the clip is complete. The verifier reads the same markers, so the reading
of a marker and the provenance it has to agree with live here, next to the digest of a file's bytes
that the reports record.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MARKER_NAME = ".complete"


def file_sha256(path: str | Path) -> str:
    """sha256 of a file's bytes, read in blocks: the identity of a manifest, of a downloaded
    archive, of a built clip."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_marker(clip_dir: Path) -> dict | None:
    """The clip's completion marker as a JSON object, or None when there is
    none or it cannot be read."""
    marker_path = clip_dir / MARKER_NAME
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


# What a marker's provenance states, key by key: the manifest fields the builder copies into it
# (`frame_ids` naming the record's `source_frame_ids`) — the builder and the verifier hold a
# marker to exactly these.
PROVENANCE_KEYS = ("dataset", "source_release", "source_sequence", "camera_stream", "object_prompt", "frame_ids")


def provenance_drift(marker: dict, record) -> dict:
    """The provenance keys whose value in the marker differs from the manifest record:
    key -> (value in the marker, value in the record). Empty when they agree."""
    provenance = marker.get("provenance") or {}
    drift = {}
    for key in PROVENANCE_KEYS:
        expected = record.source_frame_ids if key == "frame_ids" else getattr(record, key)
        if provenance.get(key) != expected:
            drift[key] = (provenance.get(key), expected)
    return drift
