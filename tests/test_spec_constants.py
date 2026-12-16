"""The numbers the documents state in words are the numbers the code enforces.

docs/spec.md is what a participant reads, the code is what runs: a change made to one
and not the other is a silent divergence. Each number the SPEC states is read
from its text, so that the test fails on either side moving alone.
"""
from __future__ import annotations

import re
from pathlib import Path

from egohoir_eval.datasets.manifest import FROZEN_MANIFEST_SHA256
from egohoir_eval.eval.case import (
    MAX_FACES, MAX_FRAMES, MAX_VERTICES, NPZ_MAX_DECOMPRESSED_BYTES, NPZ_MAX_FILE_BYTES,
)
from egohoir_eval.eval.scoring import CAPS_M
from egohoir_eval.tools.validate_submission import ZIP_LIMITS

ROOT = Path(__file__).resolve().parents[1]
SPEC = re.sub(r"\s+", " ", (ROOT / "docs/spec.md").read_text(encoding="utf-8"))
GIB = 1024 ** 3


def test_the_manifest_digest_the_index_states_is_the_frozen_one():
    """docs/public-interface.md is the one document that names the frozen manifest's digest."""
    assert FROZEN_MANIFEST_SHA256 in (ROOT / "docs/public-interface.md").read_text(encoding="utf-8")


def test_the_scoring_caps_are_the_ones_the_spec_states():
    stated = {metric: int(mm) for mm, metric in re.findall(r"(\d+) mm for `([A-Za-z_]+)`", SPEC)}
    assert stated, "docs/spec.md states no cap in the form '<n> mm for `<metric>`'"
    assert stated == {metric: round(cap * 1000) for metric, cap in CAPS_M.items()}


def test_the_prediction_file_limits_are_the_ones_the_spec_states():
    match = re.search(r"may not exceed (\d+) GiB compressed or (\d+) GiB decompressed, "
                      r"with at most ([\d,]+) vertices, ([\d,]+) faces and ([\d,]+) frames", SPEC)
    assert match, "docs/spec.md no longer states the prediction file limits"
    compressed, decompressed, vertices, faces, frames = match.groups()
    assert (NPZ_MAX_FILE_BYTES, NPZ_MAX_DECOMPRESSED_BYTES) == (int(compressed) * GIB, int(decompressed) * GIB)
    assert (MAX_VERTICES, MAX_FACES, MAX_FRAMES) == (
        int(vertices.replace(",", "")), int(faces.replace(",", "")), int(frames.replace(",", "")))


def test_the_archive_limits_are_the_ones_the_spec_states():
    match = re.search(r"more than (\d+) files, (\d+) GiB in total, (\d+) GiB per file by default", SPEC)
    assert match, "docs/spec.md no longer states the archive limits"
    files, total, member = (int(value) for value in match.groups())
    assert ZIP_LIMITS == {"max_members": files, "max_total_bytes": total * GIB, "max_member_bytes": member * GIB}
