from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAND_KEYS = ("hand_joints", "hand_valid")
OBJECT_KEYS = ("object_vertices", "object_faces", "object_pose", "object_valid")
CASE_KEYS = HAND_KEYS + OBJECT_KEYS

TIER_HAND = "hand"
TIER_OBJECT = "object"
TIER_FULL = "full"

_LEGAL_PRESENCE = {
    frozenset(HAND_KEYS): TIER_HAND,
    frozenset(OBJECT_KEYS): TIER_OBJECT,
    frozenset(CASE_KEYS): TIER_FULL,
}


class EvalCaseError(ValueError):
    """Typed fail-closed EvalCase rejection."""


@dataclass(frozen=True)
class EvalCase:
    role: str
    tier: str
    hand_joints: np.ndarray | None
    hand_valid: np.ndarray | None
    object_vertices: np.ndarray | None
    object_faces: np.ndarray | None
    object_pose: np.ndarray | None
    object_valid: np.ndarray | None
    source: Path

    @property
    def has_hand(self) -> bool:
        return self.tier in (TIER_HAND, TIER_FULL)

    @property
    def has_object(self) -> bool:
        return self.tier in (TIER_OBJECT, TIER_FULL)

    @property
    def frames(self) -> int:
        if self.hand_joints is not None:
            return int(self.hand_joints.shape[0])
        return int(self.object_pose.shape[0])


def _resolve_tier(present: set[str], role: str, name: str) -> str:
    tier = _LEGAL_PRESENCE.get(frozenset(present))
    if tier is None:
        raise EvalCaseError(
            f"{role} file {name}: TIER_INVALID presence set {sorted(present)}; "
            f"legal presence sets are hand-only {list(HAND_KEYS)}, "
            f"object-only {list(OBJECT_KEYS)}, or full {list(CASE_KEYS)}"
        )
    return tier


def _rigid_rows(T: np.ndarray, mask: np.ndarray) -> None:
    usable = T[mask]
    if not len(usable):
        return
    if not np.isfinite(usable).all():
        raise EvalCaseError(f"{T.shape[0]} usable object poses must be finite")
    if not np.allclose(usable[..., 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6, rtol=0.0):
        raise EvalCaseError("object poses must be homogeneous transforms (last row 0001)")
    rotation = usable[..., :3, :3]
    if not (
        np.allclose(np.einsum("...ij,...kj->...ik", rotation, rotation), np.eye(3), atol=1e-5, rtol=0.0)
        and np.allclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0.0)
    ):
        raise EvalCaseError("object pose rotations must be orthonormal with det=1")


def _load_mask(archive, key: str, role: str) -> np.ndarray:
    """Bool mask, or a numeric mask whose values are exactly 0/1 (validated)."""
    raw = np.asarray(archive[key])
    if raw.dtype == np.bool_:
        return raw.astype(bool)
    if np.issubdtype(raw.dtype, np.number) and bool(np.isin(raw, (0, 1)).all()):
        return raw.astype(bool)
    raise EvalCaseError(
        f"{role} {key} must be a bool mask (numeric masks may contain only 0 and 1), "
        f"got dtype {raw.dtype}"
    )


def _load_faces(archive, key: str, role: str) -> np.ndarray:
    """Integer face indices only; float arrays are rejected, never truncated."""
    raw = np.asarray(archive[key])
    if not np.issubdtype(raw.dtype, np.integer):
        raise EvalCaseError(
            f"{role} {key} must be an integer index array, got dtype {raw.dtype}"
        )
    return raw.astype(np.int64)


def _load_float(archive, key: str, role: str) -> np.ndarray:
    """Floating-point arrays only; the raw dtype is checked BEFORE any
    widening, so numeric strings, complex, object, and integer arrays are
    rejected instead of being silently coerced. float32 is widened to
    float64 (value-preserving); computation precision is unchanged."""
    raw = np.asarray(archive[key])
    if not np.issubdtype(raw.dtype, np.floating):
        raise EvalCaseError(
            f"{role} {key} must be a floating-point array, got dtype {raw.dtype}"
        )
    return raw.astype(np.float64)


# Resource ceilings (SPEC.md "Resource limits"): four-plus orders above any
# real clip (<=150 frames, mesh counts in the thousands), sized to stop
# decompression bombs without rejecting legitimate submissions.
NPZ_MAX_FILE_BYTES = 1 << 30
NPZ_MAX_DECOMPRESSED_BYTES = 2 << 30
MAX_VERTICES = 1_000_000
MAX_FACES = 2_000_000
MAX_FRAMES = 100_000


def _check_npz_resources(path: Path) -> None:
    """Bound the archive before any array is materialized: the NPZ is a
    ZIP, so member headers give the uncompressed sizes for free."""
    import zipfile

    size = path.stat().st_size
    if size > NPZ_MAX_FILE_BYTES:
        raise EvalCaseError(f"npz exceeds the file-size limit: {size} > {NPZ_MAX_FILE_BYTES} bytes")
    with zipfile.ZipFile(path) as bundle:
        total = 0
        for info in bundle.infolist():
            total += info.file_size
            if info.file_size > NPZ_MAX_DECOMPRESSED_BYTES:
                raise EvalCaseError(
                    f"npz member {info.filename!r} decompresses to {info.file_size} bytes "
                    f"(limit {NPZ_MAX_DECOMPRESSED_BYTES})"
                )
    if total > NPZ_MAX_DECOMPRESSED_BYTES:
        raise EvalCaseError(
            f"npz decompresses to {total} bytes in total (limit {NPZ_MAX_DECOMPRESSED_BYTES})"
        )


def try_load_case(path: str | Path, role: str) -> tuple[EvalCase | None, str | None]:
    """Fail-closed safe load for validators: any structural failure becomes
    a typed message, never an unhandled traceback. Returns (case, None) or
    (None, reason)."""
    try:
        return load_case(path, role), None
    except EvalCaseError as error:
        return None, str(error)
    except Exception as error:  # noqa: BLE001 - malformed archives raise many types
        return None, f"unreadable NPZ: {type(error).__name__}: {error}"


def load_case(path: str | Path, role: str) -> EvalCase:
    path = Path(path)
    if role not in ("prediction", "ground_truth"):
        raise EvalCaseError(f"unknown role: {role}")
    _check_npz_resources(path)
    with np.load(path, allow_pickle=False) as archive:
        tier = _resolve_tier(set(archive.files), role, path.name)
        hand_joints = (
            _load_float(archive, "hand_joints", role)
            if "hand_joints" in archive.files else None
        )
        hand_valid = (
            _load_mask(archive, "hand_valid", role)
            if "hand_valid" in archive.files else None
        )
        object_vertices = (
            _load_float(archive, "object_vertices", role)
            if "object_vertices" in archive.files else None
        )
        object_faces = (
            _load_faces(archive, "object_faces", role)
            if "object_faces" in archive.files else None
        )
        object_pose = (
            _load_float(archive, "object_pose", role)
            if "object_pose" in archive.files else None
        )
        object_valid = (
            _load_mask(archive, "object_valid", role)
            if "object_valid" in archive.files else None
        )

    T = hand_joints.shape[0] if hand_joints is not None else object_pose.shape[0]
    if T > MAX_FRAMES:
        raise EvalCaseError(f"{role} frame count {T} exceeds the limit {MAX_FRAMES}")
    if hand_joints is not None:
        if hand_joints.ndim != 4 or hand_joints.shape[1:] != (2, 21, 3) or T < 1:
            raise EvalCaseError(f"{role} hand_joints must be (T,2,21,3), got {hand_joints.shape}")
        if hand_valid.shape != (T, 2):
            raise EvalCaseError(f"{role} hand_valid must be (T,2), got {hand_valid.shape}")
    if object_vertices is not None:
        if object_vertices.ndim != 2 or object_vertices.shape[1] != 3 or len(object_vertices) < 3:
            raise EvalCaseError(f"{role} object_vertices must be (V,3) with V>=3")
        if len(object_vertices) > MAX_VERTICES:
            raise EvalCaseError(f"{role} object_vertices count {len(object_vertices)} exceeds the limit {MAX_VERTICES}")
        if object_faces.ndim != 2 or object_faces.shape[1] != 3 or len(object_faces) < 1:
            raise EvalCaseError(f"{role} object_faces must be (F,3) with F>=1")
        if len(object_faces) > MAX_FACES:
            raise EvalCaseError(f"{role} object_faces count {len(object_faces)} exceeds the limit {MAX_FACES}")
        if np.any(object_faces < 0) or np.any(object_faces >= len(object_vertices)):
            raise EvalCaseError(f"{role} object_faces index out of range")
        if object_pose.shape != (T, 4, 4):
            raise EvalCaseError(f"{role} object_pose must be (T,4,4), got {object_pose.shape}")
        if object_valid.shape != (T,):
            raise EvalCaseError(f"{role} object_valid must be (T,), got {object_valid.shape}")
        if not np.isfinite(object_vertices).all():
            raise EvalCaseError(f"{role} object_vertices must be finite")
    if hand_joints is not None and not np.isfinite(hand_joints[hand_valid]).all():
        raise EvalCaseError(f"{role} hand_joints must be finite where hand_valid")
    if object_pose is not None:
        _rigid_rows(object_pose, object_valid)

    return EvalCase(
        role=role,
        tier=tier,
        hand_joints=hand_joints,
        hand_valid=hand_valid,
        object_vertices=object_vertices,
        object_faces=object_faces,
        object_pose=object_pose,
        object_valid=object_valid,
        source=path,
    )


def common_anchor(prediction: EvalCase, ground_truth: EvalCase) -> int:
    """Deterministic evaluator rule: first frame with both object_valid."""
    if prediction.frames != ground_truth.frames:
        raise EvalCaseError(
            f"frame count mismatch: prediction {prediction.frames} vs ground_truth {ground_truth.frames}"
        )
    both = prediction.object_valid & ground_truth.object_valid
    if not both.any():
        raise EvalCaseError("BLOCKED_NO_COMMON_VALID_ANCHOR: no frame with both object_valid")
    return int(np.flatnonzero(both)[0])
