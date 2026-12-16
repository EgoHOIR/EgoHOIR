# PUBLIC_INTERFACE — index for integrators

This index maps the public interfaces for integrators. Definitions live in
their authoritative documents: `README.md` (tutorial), `docs/spec.md`
(prediction format, conventions, scoring summary, submission format),
`docs/protocol.md` (participation), `docs/datasets.md` (data), and the schema
files. If this index and a document disagree, the document wins.

## Versions

| item | value |
|---|---|
| benchmark | EgoHOIR `v1` — ids `egohoir-v1-native-hand`, `egohoir-v1-native-hoi` |
| evaluator | `v1` — report `egohoir-eval.report.v1`; batch result `egohoir-eval.benchmark-result.v1`, `egohoir-eval.benchmark-metadata.v1` |
| seed set | `public-v1` — `src/egohoir_eval/seeds/public-v1.json`, the default of `--seed-set`; every report names the set it ran with |
| submission protocol | `egohoir-eval.submission.v1` — the only one; `src/egohoir_eval/schemas/submission.schema.json` |
| prediction / gate reports | `egohoir-eval.predictions.validation.v1`, `egohoir-eval.submission.validation.v1`, `egohoir-eval.submission.pack.v1` |
| data | `v1` — `src/egohoir_eval/datasets/manifests/source_manifest.tsv`, sha256 `1a217cf6a647c978d2797cf474797a77adb5c230ca23db7a4b4280e1caca46b3`, schema `egohoir-eval.datasets.source_manifest.v1` |
| dataset reports | `egohoir-eval.datasets.preparation.v1`, `egohoir-eval.datasets.verification.v1` |

## Commands

The toolkit is one package, `egohoir_eval` (`src/egohoir_eval/`), installed
into the environment by `uv sync` with eight commands. Each runs from the
checkout as `uv run <command>`, and `--help` lists its options.

| commands | what they are for | where they are defined |
|---|---|---|
| `egohoir-prepare`, `egohoir-verify` | obtain, build and check the benchmark inputs | `docs/datasets.md` §4–7 |
| `egohoir-validate-predictions`, `egohoir-pack`, `egohoir-validate-submission` | validate predictions, package a submission and run the bundle gate | `docs/spec.md` ("Prediction directory", "Submission packages") |
| `egohoir-evaluate`, `egohoir-evaluate-benchmark` | the evaluator: one pair; a population against a reference manifest | `docs/spec.md` ("Official scoring"), README §6 |
| `egohoir-demo` | the synthetic demo, to run the whole path without data | `docs/synthetic-demo.md` |

- The base environment runs the first two rows. The evaluation commands
  need `--group eval`: `uv run --group eval egohoir-evaluate …`.
- `egohoir-validate-predictions` exits 0 on PASS; missing clips are listed,
  invalid files and unknown clip ids are rejected.
- `egohoir-validate-submission` takes a bundle directory or a `.zip`, checks
  `manifest.json` against the schema first and then every clip against the
  manifest's population (the bundled Source Manifest by default), and may
  override the archive limits (`--max-zip-members N --max-zip-total-bytes N
  --max-zip-member-bytes N`). Exit 0 PASS, 1 REJECTED, 2 internal error; a
  JSON report with `findings` in every case.
- `egohoir-prepare` and `egohoir-verify` take `--relaxed-manifest` to skip
  the 522-population check — for the engineering tests with synthetic
  manifests only.

## Release

- Environments: the base environment (`numpy`, `jsonschema`) supports the
  dataset commands, validators and packager; the evaluation environment adds
  `scipy` and `trimesh` for the two evaluation commands and the test suite.
  Both are created by uv from `uv.lock` on Python 3.12 (`uv sync --locked`,
  `uv sync --locked --group eval`), with every package pinned to an exact
  version in `pyproject.toml`. System requirements: `ffmpeg` and `ffprobe`
  (`egohoir-verify` always requires `ffprobe`).
- Evaluator runs: `egohoir-evaluate` and `egohoir-evaluate-benchmark` accept
  `--seed-set NAME_OR_FILE`, a seed set bundled with the package or a file
  path; reports and run metadata name the set used.
- Not in the package: benchmark GT, the reference manifest, official
  scores, a leaderboard, an upload service. Formal scoring is
  organizer-side.
