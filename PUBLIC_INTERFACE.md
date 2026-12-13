# PUBLIC_INTERFACE — index for integrators

A short map of the public interfaces, for integrators. It only points;
every definition lives in one authoritative document — `README.md`
(tutorial), `SPEC.md` (prediction format, conventions, scoring summary,
submission format), `PROTOCOL.md` (participation), `datasets/README.md` (data), and
the schema files. If this index and a document disagree, the document
wins.

## Versions

| item | value |
|---|---|
| benchmark | EgoHOIR `v1` — ids `egohoir-v1-native-hand`, `egohoir-v1-native-hoi` |
| evaluator | `v1` — report `egohoir-eval.report.v1`; batch result `egohoir-eval.benchmark-result.v1`, `egohoir-eval.benchmark-metadata.v1` |
| seed set | `public-v1` — `seeds/public-v1.json`, the default of `--seed-set`; every report names the set it ran with |
| submission protocol | `egohoir-eval.submission.v1` — the only one; `schemas/submission.schema.json` |
| prediction / gate reports | `egohoir-eval.predictions.validation.v1`, `egohoir-eval.submission.validation.v1`, `egohoir-eval.submission.pack.v1` |
| data | `v1`, frozen on 2026-12-03 — `datasets/manifests/source_manifest.tsv`, sha256 `1a217cf6a647c978d2797cf474797a77adb5c230ca23db7a4b4280e1caca46b3`, schema `egohoir-eval.datasets.source_manifest.v1` |
| dataset reports | `egohoir-eval.datasets.preparation.v1`, `egohoir-eval.datasets.verification.v1` |

## Dataset — `datasets/README.md`

- 522 clips, 75,391 frames, each at most 150 frames: HOT3D 281, HOI4D 133,
  H2O 60, FPHA 48. Manifest columns: `slice_id`, `dataset`, `frame_count`,
  `fps`, `resolution`, `source_release`, `source_sequence`,
  `camera_stream`, `source_frame_ids`, `object_prompt`.
- Acquisition: HOT3D automatic (public Hugging Face repository, pinned
  revision); HOI4D, H2O, FPHA manual through their official channels — the
  toolkit never registers or accepts a license for the user.
- CLIs: `python datasets/prepare.py --plan | --dataset all --output DIR`
  (`--source-root`, `--sources-json`, `--format video|frames`, `--force`);
  `python datasets/verify.py --root DIR` (`--dataset`, `--skip-decode`).
- Output: `clips/<slice_id>/video.mp4` or `frames/`, `.complete`,
  `native_manifest.jsonl` (one record per built clip; `clip_id`, `frames`,
  …, `video_path` | `frames_path`), the two reports.
- Modes: `video` (default; H.264 CRF 18 re-encode) and `frames` (byte
  copies of the official frames for HOT3D and FPHA) carry the same frames
  in the same order; they differ in pixel-level encoding only.
- Scale: about 170 GB for the complete flow; HOT3D 30.4 GB, 50–80 minutes
  depending on the network.

## Prediction — `SPEC.md` ("Input arrays", "Conventions")

- Tracks: `egohoir-v1-native-hand` → the hand-only track's arrays
  (`hand_joints (T,2,21,3)` float64, `hand_valid (T,2)` bool);
  `egohoir-v1-native-hoi` → the hand–object track's arrays (the two hand
  arrays plus `object_vertices (V,3)`,
  `object_faces (F,3)`, `object_pose (T,4,4)`, `object_valid (T,)`).
  Camera frame, metres, OpenCV upright, OpenPose-21 per hand.
- Slots: axis 1 of `hand_joints` is `[left, right]` and rows pair slot by
  slot. FPHA is a right-hand-only dataset — its hand goes in slot 1; the
  validators warn (`HAND_SLOT_SIDE_MISMATCH`) when it is in slot 0.
- Directory: one `<slice_id>.npz` per clip named exactly as the manifest
  (case-sensitive, leading zeros kept); the files may sit at the top
  level or in sub-folders of any name and depth. A slice found twice is
  rejected (`DUPLICATE_PREDICTION`); an unknown `.npz` rejects the
  directory wherever it sits. The ZIP is always flat.
- One `<slice_id>.npz` per clip with `T` = the manifest's `frame_count`.
  A clip the model cannot recover is omitted (legal missing, scored zero)
  or marked through the validity masks.
- Validator: `python tools/validate_predictions.py --predictions DIR
  --manifest MANIFEST --benchmark ID` — exit 0 = PASS; missing clips are
  listed, invalid files and unknown clip ids are rejected.

## Submission — `SPEC.md` ("Submission packages"), `PROTOCOL.md` §5–6

- Package: `python tools/pack_submission.py --predictions DIR --manifest
  MANIFEST --benchmark ID --method-name NAME --contact CONTACT
  --declaration declaration.json --output submission.zip`
  (`--method-version`, `--paper-url`, `--code-url` optional). It validates
  first and re-verifies the archive; the declaration is the submitter's own
  file (template `schemas/declaration.example.json`, ships unacknowledged).
- ZIP: `manifest.json` + `predictions/<clip_id>.npz`, optional `README`.
- Gate: `python tools/validate_submission.py BUNDLE_DIR_OR_ZIP
  [--manifest MANIFEST] [--output report.json] [--max-zip-members N
  --max-zip-total-bytes N --max-zip-member-bytes N]`. The population is
  the frozen Source Manifest by default. Schema first
  (`schemas/submission.schema.json`), then per-clip checks against the
  manifest. Exit 0 PASS, 1 REJECTED, 2 internal error; a JSON report with
  `findings` in every case. Archive limits: 4096 files, 32 GiB, 2 GiB per
  file by default.
- `manifest.json` carries `source_manifest` (`sha256` of the manifest the
  bundle was built against; `schema` and `dataset_version` when it is the
  frozen one) — optional, so earlier bundles stay valid.

## Release

- Environments: base (`numpy`, `jsonschema`) for the dataset tools, the
  validators and the packager; evaluation (plus `scipy`, `trimesh`,
  `open3d`) for `evaluate.py`, `evaluate_benchmark.py` and the test suite.
  uv makes either from `uv.lock` on Python 3.12 — `uv sync`, `uv sync
  --group eval` — with every package at an exact version (`pyproject.toml`).
  System: `ffmpeg`/`ffprobe` (always for `verify.py`); Linux libraries for
  Open3D in the evaluation environment.
- Evaluator runs: `evaluate.py` and `evaluate_benchmark.py` take
  `--seed-set NAME_OR_FILE` — a set bundled under `seeds/` or a path;
  the report and the run metadata name the set.
- Not in the package: benchmark GT, the reference manifest, official
  scores, a leaderboard, an upload service. Formal scoring is
  organizer-side.
