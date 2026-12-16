# PROTOCOL — EgoHOIR Native Evaluation Protocol

This is the operative protocol of the public evaluation toolkit
(evaluator v1). Protocol text never overrides the specification
(`docs/spec.md` is normative for the prediction and submission format; the
versioned evaluator, for the scoring).

## 0. Status

Evaluator v1. The public manifest is
`src/egohoir_eval/datasets/manifests/source_manifest.tsv` (522 clips, windows
of at most 150 frames) and is consumed as an input: nothing here re-derives,
re-filters, or de-duplicates it. Benchmark GT is excluded from the public
package; the repository ships a synthetic reference only, and formal
scoring runs organizer-side.

## 1. Scope and roles

- The public repository provides the **evaluation algorithms, the
  prediction specification, validators, the packager, and the scoring
  definitions** — everything a participant needs to produce and check a
  legal submission, and everything a reader needs to verify the science.
- The **benchmark GT never ships with the repository**. Formal scoring
  runs organizer-side against the internal reference manifest. A result
  obtained locally against a participant-supplied or synthetic reference
  is a local result, not an official one; the public evaluator assigns
  no official/certified status to any output.
- **Minimal-package principle.** The public package carries no
  organizer-side bookkeeping. File integrity is delegated to the
  distribution channel; slice identity is the slice id plus the manifest
  version.

## 2. Benchmark tracks

| benchmark id | track | native inputs | arrays a file carries |
|---|---|---|---|
| `egohoir-v1-native-hand` | hand-only | egocentric RGB video | the two hand arrays |
| `egohoir-v1-native-hoi` | hand–object | egocentric RGB video + the official object name | the two hand arrays and the four object arrays |

- No GT geometry, masks, camera intrinsics, depth, or other privileged
  inputs are provided in either track. Nor may a method bring them in
  itself: under the native protocol a method uses only the designated
  benchmark inputs of its track. Ground-truth geometry, masks, camera
  intrinsics, depth, poses and other privileged annotations of the
  source datasets must not be used as additional inference inputs, even
  where they are accessible. What a method estimates from the allowed
  inputs is its own output and is part of the task — depth, camera
  parameters, hand pose, object masks, object geometry, object motion.
- The evaluator additionally accepts object-only files as a
  **diagnostic capability**; they are not an official track.
- Within a track every clip file carries the track's arrays. A model that
  fails to recover a clip expresses that through the validity masks
  (per-frame failure) or by omitting the clip — a legal missing
  prediction, scored zero. It must not mix array sets within a track or
  fabricate valid arrays.
- Which tracks are open for submissions in a given window is announced
  by the organizers with the benchmark; this document defines the
  machine contracts only.

## 3. Data and population

- One evaluation population per benchmark id, defined by the
  authoritative public manifest (EgoHOIR v1: 522 clips — HOT3D 281,
  HOI4D 133, H2O 60, FPHA 48). The manifest is the single roster for
  obtaining the clips and for validation; participants never maintain a
  second roster.
- The manifest carries name-based source identification only; it is
  `src/egohoir_eval/datasets/manifests/source_manifest.tsv`.
- Evaluation iterates the manifest, not the prediction directory:
  missing, invalid, blocked, and gate-failed clips stay in the fixed
  denominator.
- Slice manifests never carry source hashes, digests, internal paths,
  or contributor identifiers.

## 4. Prediction format

`docs/spec.md` is the normative prediction specification (arrays, shapes,
dtypes, coordinate conventions, validity semantics). The static
validator (`egohoir-validate-predictions`) checks the
machine-checkable parts — names, shapes, dtypes, masks, face indices,
rigid-pose structure, frame counts against the manifest, clip-id
bookkeeping, and the array set the track requires. Units,
coordinate semantics, and the privileged-input rule of §2 are declared
conventions that no static file check can prove; the training-data
declaration (§6) covers a method's training data.

## 5. Submission

- The submission container, its manifest schema
  (`egohoir-eval.submission.v1`, with benchmark id and training-data
  declaration), and the packager are specified in `docs/spec.md` ("Submission
  packages") and `src/egohoir_eval/schemas/submission.schema.json`.
- The packager validates before packing (prediction-level check against
  the public manifest, including the track's array set; legal missing
  predictions are listed and packed around) and independently
  re-verifies the finished archive.
- The organizer-side gate `egohoir-validate-submission` re-checks
  every bundle before scoring; its rejection codes are the only
  negotiation basis, and a bundle it rejects is not scored.
- The submission channel (where to send the ZIP) is opened by the
  organizers; no address is claimed here until it exists.
- **Submission privacy.** The contact of a submission is used only to
  manage that submission. It never appears in a public result, and
  public results carry only the fields approved for publication (§8); a
  prediction bundle is not published as an asset by default. Retention,
  access by third parties and withdrawal follow the rules announced with
  the submission channel.

## 6. Training-data declaration

```json
"training_data_declaration": {
  "public_sets_used": ["<dataset name>"],
  "source_recordings_used": ["<dataset-level recording ids>", "none"],
  "evaluated_overlap": "none | declared list",
  "license_acknowledged": true,
  "notes": ""
}
```

`evaluated_overlap` must list any overlap with evaluated recordings;
`none` is the expected value.

## 7. Evaluation dimensions and scoring

Hand pose (global and wrist-relative), object surface geometry, object
motion, hand–object relative geometry, recovery availability, and the
coverage-aware system score, summarized in `docs/spec.md` ("Official
scoring") and implemented by the versioned evaluator (`egohoir_eval.eval.scoring`),
which is normative for the algorithms. The protocol-level rules:

- The score is computed over the fixed population. A clip the method did
  not deliver, delivered in an invalid format, or that could not be
  evaluated for reasons of its own output — a blocked evaluation, a
  failed registration gate — stays in the denominator and scores zero.
  The denominator is the track's own: the clips of the population on the
  hand–object track, and their annotated hand-frame instances on the hand-only
  track, with each clip weighted by its own count (`docs/spec.md`, "Official
  scoring").
  A failure on the organizer's side is not a result of the method (§8).
- Mean errors are reported per metric and do not enter the score. On the
  hand-only track the mean the leaderboard reports is the one over every
  valid hand-frame instance — a clip's error weighs its valid
  instances; the per-clip mean is reported next to it (`docs/spec.md`,
  "Official scoring").
- An object prediction that does not pass evaluation is a legal scored
  outcome: the clip scores zero in the hand–object track (its hand
  measurements are still reported), but it does not disqualify a method or
  cancel a ranking by itself.
- Scoring consumes unrounded per-clip values; aggregates are never
  recomputed from rounded numbers.

## 8. Reporting

- The evaluator's batch output keeps the per-clip records next to the
  aggregates (`per_clip.jsonl` re-aggregates exactly); splits are never
  merged into one number.
- Failure provenance is kept apart. A missing prediction, an invalid
  format, a blocked evaluation and a failed registration gate are
  outcomes of the method and score zero. A reference error (a reference
  file missing or unusable) and an evaluator error are infrastructure
  failures: they set the technical status `evaluation_completed` to
  false and are never counted against a method. A run with
  `evaluation_completed` false is not a finished evaluation; its
  aggregate is not published as a confirmed result.
- A metric that cannot be computed is reported as such — a finding,
  never a silent drop.
- Three audiences, three scopes. **Organizer-side records**: the
  complete per-clip records of a formal run stay with the organizers,
  for reproducibility, auditing and error diagnosis. **Participant
  report**: what a submitter receives back for their own submission is
  set by the organizers with the submission channel. **Public results**:
  aggregate scores and approved evaluation statistics only — method
  name, benchmark and evaluator version, S/a/q, the approved metrics and
  the provenance of the result. Privileged annotations and internal
  diagnostic records are never part of a public result.

## 9. Disqualification

A submission (or method, where noted) is disqualified for any of the following:

- transcoded ground truth (arrays derived from released GT by transformation);
- contaminated training data contrary to the declaration;
- an undeclared shared backend;
- a dishonest declaration;
- attacking the evaluation.

Thresholds and evidence handling are decided case-by-case by the organizers
and published with the rule number, never with raw submission data.

## 10. Versioning

The evaluator is semantically versioned (currently v1). Any change to
evaluation semantics bumps the version and re-scores everything still
being reported. GT is immutable: a correction is a new slice id plus a
manifest version note, never an in-place edit. Every scored report
names the evaluator version, the seed set and the manifest it consumed.
