#!/usr/bin/env python3
"""Generate the synthetic demo EvalCase pair.

Everything is procedural (fixed seeds, no benchmark data): canonical
hands, an asymmetric blob mesh, and a rigid pose track. The prediction is
the synthetic ground truth plus fixed perturbations — hand +8 mm along x,
object pose composed with rot_y(0.03 rad) and +4 mm along x — so the test
suite can assert the injected values (mpjpe_cam = 8 mm, mpjpe_rr = 0).

The synthetic reference is NOT benchmark ground truth; it exists so the
package is runnable end to end without any real GT.

Usage:
  python example/synthetic/generate_demo.py --output ./syn

Writes: ground_truth.npz (synthetic reference, NOT benchmark GT),
        prediction.npz (hand–object track), prediction_hand_only.npz (hand-only track),
        demo_manifest.tsv (the demo clip in the Source Manifest's columns),
        reference.jsonl (the demo pair for evaluate_benchmark.py).

Needs numpy only: the default demo is generated without scipy.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

FRAMES = 150
SEED = 20261201
CLIP_ID = "demo"
MANIFEST_COLUMNS = ("slice_id", "dataset", "frame_count", "fps", "resolution",
                    "source_release", "source_sequence", "camera_stream",
                    "source_frame_ids", "object_prompt")
HAND_OFFSET = np.array([0.008, 0.0, 0.0])
OBJECT_ROT_Y = 0.03
OBJECT_DELTA_T = np.array([0.004, 0.0, 0.0])
BLOB_RADIUS = 0.05          # metres; keeps the injected object error ~4-5 mm
WRIST_BASE = np.array([0.0, -0.12, 0.45])

# OpenPose-21 finger chains: wrist; thumb_1..4; index_1..4; middle_1..4;
# ring_1..4; pinky_1..4 (SPEC.md joint order).
_CHAINS = (
    ((0.030, -0.010, 0.020), (0.038, 0.014, 0.012), (0.026, 0.020, 0.008), (0.016, 0.024, 0.004)),
    ((0.040, 0.000, 0.010), (0.034, 0.012, 0.014), (0.024, 0.018, 0.014), (0.015, 0.020, 0.010)),
    ((0.038, 0.000, 0.000), (0.034, 0.014, 0.002), (0.024, 0.020, 0.002), (0.015, 0.022, 0.000)),
    ((0.034, -0.002, -0.010), (0.028, 0.012, -0.012), (0.020, 0.017, -0.013), (0.012, 0.019, -0.013)),
    ((0.028, -0.006, -0.018), (0.020, 0.008, -0.022), (0.014, 0.011, -0.024), (0.009, 0.012, -0.025)),
)


def _canonical_hand() -> np.ndarray:
    joints = np.zeros((21, 3), dtype=np.float64)
    for chain, offsets in enumerate(_CHAINS):
        for link, offset in enumerate(offsets):
            joints[1 + chain * 4 + link] = offset
    return joints


def _hand_track(rng: np.random.Generator) -> np.ndarray:
    canonical = _canonical_hand()
    base = WRIST_BASE + np.array([0.06, 0.0, 0.0])
    track = np.zeros((FRAMES, 2, 21, 3), dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=2)
    for frame in range(FRAMES):
        t = frame / max(FRAMES - 1, 1)
        for hand in range(2):
            sway = 0.02 * np.sin(2.0 * np.pi * 0.3 * t + phase[hand])
            lift = 0.01 * np.sin(2.0 * np.pi * 0.15 * t + phase[hand])
            angle = 0.25 * np.sin(2.0 * np.pi * 0.2 * t + phase[hand])
            wrist = base + np.array([(-1.0 if hand == 0 else 1.0) * 0.07 + sway, lift, 0.0])
            rotation = np.array([
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ])
            track[frame, hand] = wrist + canonical @ rotation.T
    return track


# The convex-hull triangles of the default-seed blob mesh (258 faces, int16
# little-endian, base64), computed once with scipy.spatial.ConvexHull. They
# depend on the seed only, so the default demo is generated in the base
# environment, which does not install scipy; another seed needs scipy.
_DEFAULT_HULL_FACES = (
    "uwC4ALMAuwC4ALoAigBoAFsAigCsAJ8AEQAzABkAPABEAFEAPABJAFEAPABJACcAWQBEAFEADQAaAAAAXgBJAFEAXgBJAGsA"
    "YwBJAFsAYwBJAGsANABJACcABAARAAkABAAUABkABAARABkAmAClALoAmAB7AIsAmAClAHsAqgCvAJUAgQB0AIkAgQB0AGwA"
    "ngCZALMAngCZAIkAhACZAHcAhABvAHcAhACZAIkAhABvAIkAeQCBAGwAmwB5AIYASgB5AGwASgB5AE8ASgB0AGwAUgA9AEUA"
    "UgBKAHQAUgBKAD0AAwANAAAAIABKAD0AvgC6ALwAvgC7ALoAjwB6AIIAjwCpALEAuQCsALEAuQC+ALwAuQC+ALEAlwCKAIIA"
    "lwCKAKwAlwCPAIIAlwCPAKwAFgARAAkALgAzABkALgAzAF0ALgBDAF0AIQAuAEMAIQAUABkAIQAuABkAZQB6AEsAZQBDAEsA"
    "ZQB6AF0AZQBDAF0AbgB7AIsAbgBZAHsATABuAIsATABuAFkATAA3ACoATABZAEQATAA3AEQAFQANABoAIgA3ACoAIgA3ABoA"
    "IgAVACoAIgAVABoALwA3AEQALwA3ABoALwA8AEQALwAaACcALwA8ACcAcwBeAGsAcwCvAJUAcwBeAFEAcABjAGsAcACKAFsA"
    "cABjAFsATgBJAFsATgA0AEkABwAEABQABwAaACcAtACvALwAtAC5ALwAtAC5AKwAtACsAJ8AmgCvAGsAsgClALoAsgClAHsA"
    "sgCqAHsAtwC6ALwAtwCvALwAtwCqAK8AtwCyALoAtwCyAKoAoQCZALMAtgCpALEAtgC+ALEAtgC+ALsAtgC7ALMAtgChALMA"
    "tgChAKkAQAAzAF0AQAAWADMAQAAWADgAQAA4AEUAZwBvAIkAZwBaAG8AZwB0AIkAZwBaAEUAZwBSAEUAZwBSAHQAsAC4ALoA"
    "sACbALoAkwCbAIYAkwCYAIsADgAWAAkAOgAgACoAOgAgAE8AOgBMACoAOgBMAE8AEAAVACoAEAADAA0AEAAVAA0AQgBKAE8A"
    "QgAgAE8AQgAgAEoApACsALEApACPALEApACPAKwAnACPAKkAYACKAGgAYACKAIIAYABoAFsAYAB6AIIAYAB6AEsAHgARADMA"
    "HgAWADMAHgAWABEAPgBDAEsAPgAhAEMAPgBgAEsAPgBgAFsAPgAxADQAfgBMAIsAfgCTAIsAfgCTAIYAgACvAGsAgABzAGsA"
    "gABzAK8AiACqAJUAiABzAJUAiACqAHsAZgBzAFEAZgBZAFEAZgBZAHsAZgCIAHsAZgCIAHMAHAAxADQAHAAHABQAHAAHAA8A"
    "HAA+ADEAAgAaAAAAAgAHABoAAgAEAAAAAgAHAAQAhQCaAGsAhQCaAJ8AhQCKAJ8AhQBwAGsAhQBwAIoApwCaAJ8ApwCaAK8A"
    "pwC0AJ8ApwC0AK8AfwB6AF0AfwChAKkATQBaAG8ATQBvAHcATQBAAHcATQBaAEUATQBAAEUAVQBAAF0AVQBAAHcAowCwALgA"
    "owCwAJsAowC4ALMAowCeALMAowCeAIkAowCBAIkAowB5AIEAowCbAHkAoACTAJgAoACTAJsAoACYALoAoACbALoABgAOAAkA"
    "BgAEAAAABgAEAAkABgADAAAAGwAgAD0AGwA9AEUAGwAOABYAGwA4AEUAGwAWADgAGAAgACoAGAAQACoAGAAQACAACwAQAAMA"
    "CwAQACAACwAGAAMAKQAhABQAKQA+ACEAKQAcABQAKQAcAD4ARgBOAFsARgA+AFsARgBOADQARgA+ADQAcQB+AIYAcQB5AE8A"
    "cQB5AIYAcQB+AEwAHwA0ACcAHwAcADQAHwAcAA8AHwAHACcAHwAHAA8AjAChAJkAjAB/AKEAjACZAHcAjAB/AHcAagB/AF0A"
    "agB/AHcAagBVAF0AagBVAHcAhwB/AHoAhwCPAHoAhwCcAI8AEwAbACAAEwALACAAEwALAAYAEwAGAA4AEwAbAA4AXABMAE8A"
    "XABxAE8AXABxAEwAlAB/AKkAlACHAH8AlACcAKkAlACHAJwA"
)

def _blob_faces(vertices: np.ndarray, seed: int) -> np.ndarray:
    if seed == SEED:
        return np.frombuffer(base64.b64decode(_DEFAULT_HULL_FACES), dtype="<i2").reshape(-1, 3).astype(np.int64)
    from scipy.spatial import ConvexHull       # only a non-default seed needs scipy
    return np.asarray(ConvexHull(vertices).simplices, dtype=np.int64)


def _blob_mesh(rng: np.random.Generator, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Strongly asymmetric ellipsoid with one pronounced bump."""
    count = 192
    z = np.linspace(1.0 - 1.0 / count, 1.0 / count - 1.0, num=count)
    radius = np.sqrt(1.0 - z * z)
    golden = np.pi * (1.0 + 5.0 ** 0.5)
    theta = golden * np.arange(count)
    points = np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1)
    stretch = np.array([1.0, 0.55, 0.75])
    bump_direction = np.array([0.9, 0.3, 0.2])
    bump_direction /= np.linalg.norm(bump_direction)
    alignment = points @ bump_direction
    bump = 1.0 + 0.55 * np.clip((alignment - 0.55) / 0.45, 0.0, 1.0) ** 2
    noise = rng.uniform(0.95, 1.05, size=(count, 1))
    vertices = points * stretch * bump[:, None] * noise * BLOB_RADIUS
    return vertices.astype(np.float64), _blob_faces(vertices, seed)


def _pose_track(rng: np.random.Generator) -> np.ndarray:
    poses = np.zeros((FRAMES, 4, 4), dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    for frame in range(FRAMES):
        t = frame / max(FRAMES - 1, 1)
        yaw = 0.6 * np.sin(2.0 * np.pi * 0.2 * t + phase)
        pitch = 0.2 * np.sin(2.0 * np.pi * 0.13 * t + phase)
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        rotation = np.array([
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ]) @ np.array([
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ])
        poses[frame] = np.eye(4)
        poses[frame, :3, :3] = rotation
        poses[frame, :3, 3] = [0.01 * np.sin(2.0 * np.pi * 0.25 * t), -0.005, 0.5 + 0.01 * np.cos(2.0 * np.pi * 0.1 * t)]
    return poses


def generate_ground_truth(seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    vertices, faces = _blob_mesh(rng, seed)
    return {
        "hand_joints": _hand_track(rng),
        "hand_valid": np.ones((FRAMES, 2), dtype=bool),
        "object_vertices": vertices,
        "object_faces": faces,
        "object_pose": _pose_track(rng),
        "object_valid": np.ones((FRAMES,), dtype=bool),
    }


def perturb(ground_truth: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    delta = np.eye(4)
    cy, sy = np.cos(OBJECT_ROT_Y), np.sin(OBJECT_ROT_Y)
    delta[:3, :3] = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    delta[:3, 3] = OBJECT_DELTA_T
    prediction = {key: value.copy() for key, value in ground_truth.items()}
    prediction["object_pose"] = np.einsum("tij,jk->tik", ground_truth["object_pose"], delta)
    prediction["hand_joints"] = ground_truth["hand_joints"] + HAND_OFFSET
    return prediction


def write(output: Path, seed: int = SEED) -> dict[str, Path]:
    """Write the demo pair, the demo clip manifest and the reference list."""
    output.mkdir(parents=True, exist_ok=True)
    ground_truth = generate_ground_truth(seed)
    prediction = perturb(ground_truth)
    written: dict[str, Path] = {}
    for name, arrays in (
        ("ground_truth.npz", ground_truth),
        ("prediction.npz", prediction),
        ("prediction_hand_only.npz", {k: prediction[k] for k in ("hand_joints", "hand_valid")}),
    ):
        target = output / name
        with target.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        written[name] = target
    manifest = output / "demo_manifest.tsv"
    manifest.write_text(
        "\t".join(MANIFEST_COLUMNS) + "\n"
        + "\t".join((CLIP_ID, "synthetic", str(FRAMES), "30", "1280x720",
                      "egohoir-synthetic-demo", "demo/demo", "color",
                      f"0-based:0..{FRAMES - 1}", "blob")) + "\n", encoding="utf-8")
    written[manifest.name] = manifest
    reference = output / "reference.jsonl"
    reference.write_text(json.dumps({"clip_id": CLIP_ID,
                                     "gt_path": str((output / "ground_truth.npz").resolve()),
                                     "frames": FRAMES}) + "\n", encoding="utf-8")
    written[reference.name] = reference
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic demo EvalCase pair.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    for name, path in write(args.output, args.seed).items():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
