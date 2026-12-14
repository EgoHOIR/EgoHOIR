"""The registration gate's depth check against a reference that crosses the camera plane.

Five HOT3D clips start with the object held beside the head, out of the camera's view: at
the first frames part of the reference surface lies behind the camera plane (z <= 0). The
depth check is a sanity check on the prediction, so it applies only when the reference is
itself in front of the camera; a prediction that coincides with such a reference must not be
refused for sharing its depth.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.case import load_case
from eval.core.registration import RealGeometryError, _registration_acceptance
from evaluate import evaluate
from example.synthetic.generate_demo import generate_ground_truth

# A directory outside the tree for the synthetic reference. The TemporaryDirectory
# object stays bound to a name: while it lives the directory lives, and it goes
# when the interpreter exits — a plain mkdtemp stayed in the temp dir for good.
_TMP = tempfile.TemporaryDirectory(prefix="egohoir-depth-", ignore_cleanup_errors=True)
_DIR = Path(_TMP.name)


def _write(path: Path, arrays: dict) -> Path:
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def _reference_across_the_camera_plane() -> dict:
    """The synthetic clip with its object moved to where those clips start: its centre 2 cm
    in front of the camera at the anchor frame, while the blob's radius is 5 cm."""
    arrays = generate_ground_truth()
    pose = arrays["object_pose"].copy()
    pose[:, :3, 3] += np.array([0.0, 0.0, 0.02 - pose[0, 2, 3]])
    arrays["object_pose"] = pose
    return arrays


@pytest.fixture(scope="module")
def across() -> Path:
    return _write(_DIR / "across.npz", _reference_across_the_camera_plane())


def test_the_fixture_reference_reaches_behind_the_camera_plane(across):
    case = load_case(across, "ground_truth")
    pose = case.object_pose[0]
    placed = case.object_vertices @ pose[:3, :3].T + pose[:3, 3]
    assert (placed[:, 2] <= 0.0).any() and (placed[:, 2] > 0.0).any()


def test_perfect_prediction_is_scored_when_the_reference_crosses_the_camera_plane(across):
    report = evaluate(str(across), str(across))
    assert report["gate"]["status"] == "PASS"
    assert report["gate"]["failed_checks"] == []
    assert report["anchor_frame"] == 0
    assert report["metrics"]["D_N"]["status"] == "VALID"
    assert report["metrics"]["D_N"]["value"] < 1e-3      # the registration's own sub-millimetre residual


def _cloud(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.05, 0.05, (400, 3)) + np.array([0.0, 0.0, 0.4])


def test_depth_check_applies_while_the_reference_is_in_front():
    reference = _cloud(0)
    identity = np.eye(4)
    assert _registration_acceptance(identity, reference, reference, enforce=False)["checks"]["positive_depth"]
    behind = reference.copy()
    behind[0, 2] = -0.001
    checks = _registration_acceptance(identity, behind, reference, enforce=False)["checks"]
    assert not checks["positive_depth"]
    assert [name for name, passed in checks.items() if not passed] == ["positive_depth"]
    with pytest.raises(RealGeometryError, match="positive_depth"):
        _registration_acceptance(identity, behind, reference)


def test_depth_check_is_not_applied_when_the_reference_crosses_the_camera_plane():
    reference = _cloud(1)
    reference[:, 2] -= 0.42                      # the same surface, now centred 2 cm in front of the camera
    identity = np.eye(4)
    assert (reference[:, 2] <= 0.0).any()
    checks = _registration_acceptance(identity, reference, reference, enforce=False)["checks"]
    assert checks["positive_depth"]
    assert all(checks.values())
