# EgoHOIR v1 — Prediction and submission specification

What a participant delivers, the conventions it must follow, and how it
is packaged. Participation rules are in `docs/protocol.md`; the tools named
below are in this repository.

## Tracks

| track | benchmark id | provided input | required output |
|---|---|---|---|
| hand-only | `egohoir-v1-native-hand` | egocentric RGB video | the two hand arrays |
| hand–object | `egohoir-v1-native-hoi` | egocentric RGB video + the official object name | the two hand arrays and the four object arrays |

The population is 522 clips, defined by the Source Manifest
`src/egohoir_eval/datasets/manifests/source_manifest.tsv`. Neither track provides
ground-truth geometry, masks, camera intrinsics or depth, and a method may
not use such privileged annotations of the source datasets as additional
inference inputs (`docs/protocol.md` §2).

## Input arrays

One file per clip, `<slice_id>.npz`, named exactly as the manifest's
`slice_id` — case-sensitive, leading zeros kept. The arrays:

| key | shape | meaning |
|---|---|---|
| `hand_joints` | float64 `(T, 2, 21, 3)` | hand joint positions, camera frame, metres |
| `hand_valid` | bool `(T, 2)` | per-frame per-hand validity |
| `object_vertices` | float64 `(V, 3)` | triangle-mesh vertices, object-local frame, metres |
| `object_faces` | int64 `(F, 3)` | triangle vertex indices |
| `object_pose` | float64 `(T, 4, 4)` | rigid object-local to camera pose (orthonormal rotation, det = 1) |
| `object_valid` | bool `(T,)` | per-frame object pose validity |

- **Arrays.** A submission file carries exactly the arrays of its track;
  the validators and the gate reject any other set. float64 is canonical
  (float32 is accepted), validity masks are bool, face indices are
  integers.
- **Frames.** `T` equals the clip's `frame_count` in the manifest; the
  timeline is frames `0..T-1`.
- **Resource limits.** Far above any real clip (at most 150 frames, mesh
  counts in the thousands): a file may not exceed 1 GiB compressed or
  2 GiB decompressed, with at most 1,000,000 vertices, 2,000,000 faces
  and 100,000 frames.
- **A clip the model cannot recover** is left out of the directory (a
  legal missing prediction) or marked through the validity masks. Absence
  is never expressed by zero-filling or interpolation, and valid arrays
  are never fabricated.

**Prediction directory.** `egohoir-validate-predictions` and `egohoir-pack`
read one `<slice_id>.npz` per clip, named exactly as the population
manifest's `slice_id` (case-sensitive, leading zeros kept). The files may
sit at the top level or in sub-directories of any name and depth; directory
names carry no meaning. A slice found more than once is rejected
(`DUPLICATE_PREDICTION`). An `.npz` whose name is not a declared clip id is
an unknown file and rejects the directory wherever it sits; files of other
types are ignored. A clip may be absent (legal missing prediction).
`manifest.json` is written by the packager and never read from this
directory; the bundle it writes is flat (`predictions/<clip_id>.npz`).

## Conventions

- **Coordinate frame**: OpenCV upright camera (x right, y down, z forward).
  Objects placed by `object_pose` must satisfy positive depth (z > 0).
- **Unit**: metres.
- **Joint order** (axis 2 of `hand_joints`, indices 0-20):
  `wrist`; `thumb_1..thumb_tip`; `index_1..index_tip`;
  `middle_1..middle_tip`; `ring_1..ring_tip`; `pinky_1..pinky_tip`.
- **Hand order** (axis 1 of `hand_joints`): `[left, right]` — slot 0 the
  left hand, slot 1 the right. FPHA is recorded with the right hand
  alone, so its hand goes in slot 1; the validator warns
  (`HAND_SLOT_SIDE_MISMATCH`) when the only valid rows of a single-hand
  dataset's clip sit in the other slot. Such a hand is then compared with
  no ground-truth hand: its hand metrics are reported N/A, which scores
  zero.
- **Validity masks**: `*_valid == False` marks a row unusable; unusable
  values are retained unchanged.

Units, coordinate semantics and the privileged-input rule (`docs/protocol.md`
§2) are declared conventions that no static file check can prove; the
training-data declaration (under "Submission packages") covers a method's
training data.

## Official scoring

- Both tracks are scored over the fixed population: a clip that is
  missing, invalid, or not evaluable for reasons of the method's own
  output (a blocked evaluation, a failed registration gate) stays in the
  denominator and contributes zero. A failure on the organizer's side —
  a reference or evaluator error — is not a result of the method: the run
  is reported as not completed (`docs/protocol.md` §8).
- What a clip weighs is the track's own. Hand–object track: every clip
  weighs the same — `S = (1/N) Σ A_i Q_i`, `a = (1/N) Σ A_i`,
  `q = Σ A_i Q_i / Σ A_i`, over the N clips of the population. Hand-only
  track: a clip weighs its annotated hand-frame instances `E_i` (the hand
  metrics' `expected_count`), so a clip with 300 of them weighs twice a
  clip with 150 — `S = Σ E_i A_i Q_i / Σ E_i`, `a = Σ E_i A_i / Σ E_i`,
  `q = Σ E_i A_i Q_i / Σ E_i A_i`; `a` is the share of the population's
  annotated hand-frame instances recovered. A clip without a usable
  prediction has `A_i = 0`, and its instances stay in the denominator.
- An error becomes a bounded accuracy before it is averaged, per clip:
  `acc(e; T) = max(0, 1 - e/T)` — an error at or beyond the cap `T`
  scores zero. Hand-only track: `Q_i` is the mean of the two, with `T`
  300 mm for `mpjpe_cam` and 100 mm for `mpjpe_rr`. Hand–object track:
  `Q_i` is the mean of the five, with `T` 450 mm for `D_N`, 200 mm for
  `D_V`, 50 mm for `D_L`, 400 mm for `D_HO_V` and 350 mm for `D_HO_L`; a
  metric that is N/A on a gate-passing clip (no usable interaction
  output) scores zero and keeps its term. The caps a result was scored
  with are in the result (`scores.caps_m`).
- Mean errors are reported per metric (`metric_means` of the summary)
  and do not enter the score. `mean_m` is the unweighted mean of the
  per-clip errors over the clips where the metric is VALID. On the
  hand-only track the summary also gives `hand_frame_mean_m`, the mean
  over every valid hand-frame instance — each clip's error weighs its
  valid instances (`eligible_count`) — which is the figure the
  leaderboard reports. A clip whose metric is N/A enters neither mean
  and never leaves the population.
- The hand-only track scores hand pose in the camera frame and relative
  to the wrist. The hand–object track scores object surface geometry,
  object motion and hand–object relative geometry; the hands are still
  required in every file, but hand pose is not part of this track's
  score.
- Formal scoring runs organizer-side against the benchmark ground truth,
  with the organizers' seed set — the seed set fixes the evaluator's
  random draws. The evaluator in this repository (the commands `egohoir-evaluate`
  and `egohoir-evaluate-benchmark`) is the implementation; it runs with
  the seed set given by `--seed-set` (default: the bundled `public-v1`)
  and names that set in every report. A result obtained locally is a
  local result, not an official one.

## Submission packages

A submission is one ZIP built by `egohoir-pack`:

```text
submission.zip
├── manifest.json          (schema egohoir-eval.submission.v1)
└── predictions/
    └── <clip_id>.npz
```

```json
{
  "schema": "egohoir-eval.submission.v1",
  "benchmark_id": "egohoir-v1-native-hoi",
  "method_name": "<non-empty string>",
  "method_version": "<optional>",
  "paper_url": "<optional>",
  "code_url": "<optional>",
  "contact": "<working email or handle>",
  "source_manifest": {
    "sha256": "<sha256 of the public clip manifest used>",
    "format": "tsv",
    "schema": "egohoir-eval.datasets.source_manifest.v1",
    "dataset_version": "v1"
  },
  "training_data_declaration": {
    "public_sets_used": [],
    "source_recordings_used": ["none"],
    "evaluated_overlap": "none",
    "license_acknowledged": true,
    "notes": ""
  },
  "files": {
    "<clip_id>": {"path": "predictions/<clip_id>.npz"}
  }
}
```

- `benchmark_id` fixes the track, and with it the array set of every
  file. A clip the model cannot recover is omitted — a legal missing
  prediction, scored zero — or marked through the validity masks.
- `source_manifest` is stamped by the packager and names the population the
  bundle was built for (`schema` and `dataset_version` appear only when that
  is the Source Manifest this toolkit ships). A bundle without it remains
  valid.
- `training_data_declaration` is the submitter's own statement (template
  `src/egohoir_eval/schemas/declaration.example.json`, shipped unacknowledged).
  `evaluated_overlap` must list any overlap with evaluated recordings
  (`none` is the expected value); `license_acknowledged` must be `true`
  once each source dataset's license has been read and accepted.

The packager validates the prediction directory first, builds the ZIP
and independently re-verifies the archive. `egohoir-validate-submission`
is the same check the organizers run on every bundle, and a rejected
bundle is not scored. A bundle is rejected when:

- `manifest.json` does not follow `src/egohoir_eval/schemas/submission.schema.json`;
- the archive is malformed or unsafe — duplicate, absolute or traversing
  member names, encrypted or symlink members, or more than 4096 files,
  32 GiB in total, 2 GiB per file by default;
- a listed clip is not in the population, a file breaks "Input arrays" or
  "Conventions", or its frame count differs from the manifest's;
- `license_acknowledged` is not `true`.

## Versions

Everything in this repository is released together as **EgoHOIR v1**:

| | version | id |
|---|---|---|
| evaluator | `v1` | reports carry `egohoir-eval.report.v1` |
| submission protocol | `v1` | `egohoir-eval.submission.v1` — the only accepted one |
| data | `v1` | `egohoir-eval.datasets.source_manifest.v1` |
| seed set | `public-v1` | `src/egohoir_eval/seeds/public-v1.json` — the default of `--seed-set` |

Every report names the evaluator version, the seed set and the manifest it
consumed.
