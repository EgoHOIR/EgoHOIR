<div align="center">

# ✋ egohoir-eval

**The public toolkit of the EgoHOIR hand–object benchmark**<br>
Official toolkit for **EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video** ([arXiv:2612.20864](https://arxiv.org/abs/2612.20864) · [project homepage](https://egohoir.github.io))<br>
Obtain the benchmark inputs, validate and package your predictions,<br>
and read the complete evaluation and scoring algorithms.

[![License](https://img.shields.io/badge/License-MIT-3da639.svg?style=flat-square)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.20864-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.20864)
[![EgoHOIR](https://img.shields.io/badge/EgoHOIR-v1-8A2BE2?style=flat-square)](SPEC.md#versions)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white&style=flat-square)](#-get-started)
[![Clips](https://img.shields.io/badge/clips-522-ff7f0e?style=flat-square)](#-tracks-and-data)
[![Datasets](https://img.shields.io/badge/datasets-4-ff7f0e?style=flat-square)](#-tracks-and-data)

[![🚀 Quick start](https://img.shields.io/badge/%F0%9F%9A%80-Quick%20start-2ea44f?style=for-the-badge)](#-get-started)
[![📖 SPEC](https://img.shields.io/badge/%F0%9F%93%96-SPEC-2ea44f?style=for-the-badge)](SPEC.md)
[![📜 Protocol](https://img.shields.io/badge/%F0%9F%93%9C-Protocol-2ea44f?style=for-the-badge)](PROTOCOL.md)
[![📦 Data](https://img.shields.io/badge/%F0%9F%93%A6-Data-2ea44f?style=for-the-badge)](docs/datasets.md)
[![🧪 Demo](https://img.shields.io/badge/%F0%9F%A7%AA-Demo-2ea44f?style=for-the-badge)](docs/synthetic-demo.md)
[![🌐 Homepage](https://img.shields.io/badge/%F0%9F%8C%90-Homepage-2ea44f?style=for-the-badge)](https://egohoir.github.io/)
[![中文](https://img.shields.io/badge/lang-%E4%B8%AD%E6%96%87-blue?style=for-the-badge)](README_cn.md)

</div>

<p align="center"><strong>Given an egocentric video of hands manipulating an object,<br>how well does a method recover the 3D motion of the hands and of the object?</strong></p>

## 💡 Why a common benchmark

A hand–object score depends on more than the method: which clips are
scored, which inputs the method was given, and what happens to the clips
on which the method fails. EgoHOIR fixes all of these — the clips, the
inputs, the prediction format and the scoring — so that a difference in
results is a difference in methods.

The repository has three parts:

| module | what it does | entry points |
|:---|:---|:---|
| 📦&nbsp;**Dataset** | obtains and builds the 522 standard input clips | `egohoir-prepare`, `egohoir-verify` — guide: [`docs/datasets.md`](docs/datasets.md) |
| 📤&nbsp;**Submission** | validates predictions and builds a standard submission | `egohoir-validate-predictions`, `egohoir-pack`, `egohoir-validate-submission` |
| 📊&nbsp;**Evaluation** | the public evaluation algorithms and scoring | `egohoir-evaluate`, `egohoir-evaluate-benchmark` |

## 🧭 What it measures

EgoHOIR scores two tracks on the same 522 clips:

- ✋ **Hand-only track** — the 3D pose of the hands in every frame: the
  joints in the camera frame and relative to the wrist.
- ✋🧊 **Hand–object track** — the object together with the hands: the
  object's shape and motion, and the hand–object relative geometry.

In both tracks a clip the method cannot recover scores zero; nothing is
dropped from the average. On the hand-only track a clip counts by its
annotated hand frames (`SPEC.md`, "Official scoring"). In
`results/summary.json`, `metric_means` gives each metric's per-clip mean
(`mean_m`); on the hand-only track it also gives the mean over every valid
hand frame (`hand_frame_mean_m`), the figure the leaderboard reports.

## 🎯 Tracks and data

| track | you receive | you predict |
|:---|:---|:---|
| ✋&nbsp;**Hand-only**<br>`egohoir-v1-native-hand` | egocentric RGB video | hand joints per frame |
| ✋🧊&nbsp;**Hand–object**<br>`egohoir-v1-native-hoi` | egocentric RGB video + the official object name | hands + object mesh + object pose per frame |

**Data.** 522 clips of at most 150 frames (75,391 frames in all) from four
public datasets, listed in the frozen Source Manifest
[`src/egohoir_eval/datasets/manifests/source_manifest.tsv`](src/egohoir_eval/datasets/manifests/source_manifest.tsv)
(the EgoHOIR v1 data, frozen on 2026-12-03). That one file is the roster
for obtaining the clips and for validating predictions. No GT geometry,
masks, intrinsics or depth are provided. Participation rules:
[`PROTOCOL.md`](PROTOCOL.md).

| dataset | clips | stream | resolution | fps | how to get it |
|:---|---:|:---|:---|---:|:---|
| HOT3D | 281 | Aria RGB `214-1` | 1408×1408 | 30 | automatic download |
| HOI4D | 133 | `camera1` | 1920×1080 | 15 | [official site](https://hoi4d.github.io/) |
| H2O | 60 | egocentric `cam4` | 1280×720 | 30 | [registration](https://h2odataset.ethz.ch/) |
| FPHA | 48 | RealSense SR300 color | 1920×1080 | 30 | [request form](https://github.com/guiggh/hand_pose_action) |
| **all** | **522** | | | | details: [`docs/datasets.md`](docs/datasets.md) |

---

## 🚀 Get started

### 1 · Install

Two environments, and uv makes either in the checkout: `uv sync` creates
`.venv` — on Python 3.12 whatever the machine has — with every package at the
version [`uv.lock`](uv.lock) fixes, and installs the toolkit into it with its
commands. For the four packages of the evaluation environment those are the
versions the organizers' published numbers were computed with. uv itself is a
single binary and needs no Python to install:
`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS and Linux,
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows;
with pip, `pip install uv`; with Homebrew, `brew install uv`.

```bash
uv sync --locked              # base: preparing the dataset, validating predictions, building and checking a submission
uv sync --locked --group eval # evaluation: egohoir-evaluate, egohoir-evaluate-benchmark (the base packages included)
```

Nothing is activated. Every command below is `uv run <command>`, run in the
checkout: uv uses the environment it finds there and makes sure the toolkit is
installed in it. The evaluation commands name their group themselves
(`uv run --group eval egohoir-evaluate …`), so they add what they need to
whichever of the two environments was made.

System dependencies, separate from the Python packages: `ffmpeg` and `ffprobe`
on PATH (Debian/Ubuntu `apt-get install ffmpeg`, macOS `brew install ffmpeg`).
Every build step needs them except `--format frames` for HOT3D and FPHA, which
copies the official frames byte for byte; `egohoir-verify` always needs
`ffprobe`.

Test suite: `uv sync --locked --group eval --group test`, then
`uv run pytest -q`. Tests that need `ffmpeg` are skipped when it is absent; set
`EGOHOIR_REQUIRE_FFMPEG=1` to make them fail instead (the CI does).

### 2 · Run the whole path once, without any data

The procedural synthetic demo — fixed seeds, no benchmark data — takes a
prediction from the format check to the submission gate in the base
environment (`numpy` only):

```bash
D=/tmp/egohoir-demo && mkdir -p $D/predictions

# a clip, a prediction for it and its synthetic reference
uv run egohoir-demo --output $D/syn
cp $D/syn/prediction.npz $D/predictions/demo.npz

# format check against the manifest, no GT needed
uv run egohoir-validate-predictions \
    --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv \
    --benchmark egohoir-v1-native-hoi

# your training-data declaration: copy the template and fill it in truthfully
cp src/egohoir_eval/schemas/declaration.example.json $D/declaration.json

# build submission.zip: the packager validates first, then re-verifies the archive
uv run egohoir-pack \
    --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv \
    --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration $D/declaration.json \
    --output $D/submission.zip

# the gate on the finished ZIP — the same check the organizers run
uv run egohoir-validate-submission $D/submission.zip \
    --manifest $D/syn/demo_manifest.tsv
```

The three checks end with `"status": "PASS"`. The declaration ships with
placeholders and `license_acknowledged` false; the packager refuses it
unfilled and never fills anything in for you. The synthetic reference is
not benchmark GT, and nothing run on it is an official result.

### 3 · Get the data

```bash
uv run egohoir-prepare --plan                           # what is needed; fetches and builds nothing
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data               # data integrity of what you built
uv run egohoir-verify --root egohoir-data --dataset fpha # one dataset only
```

HOT3D is downloaded automatically. HOI4D, H2O and FPHA are obtained
through their official channels — registration or a request form, under
your own acceptance of their licenses — and placed under `sources/<name>/`;
the toolkit describes how and never does that step for you. Output modes
(`video`, the default, and `frames`), disk and time, and troubleshooting:
[`docs/datasets.md`](docs/datasets.md). A partial build is a valid
intermediate state; `egohoir-verify` reports `full_dataset_verified` only when
all 522 clips are present.

### 4 · Run your model

Run your method on the clips of your track (hand-only track: RGB only;
hand–object track: RGB + the `object_prompt` column of the manifest) and
write one `<slice_id>.npz` per clip. The arrays are defined in
[`SPEC.md`](SPEC.md): shapes, dtypes, the camera frame in metres, the
joint order and the validity semantics.

| track | arrays |
|:---|:---|
| hand-only | `hand_joints` `(T, 2, 21, 3)`, `hand_valid` `(T, 2)` |
| hand–object | the two hand arrays plus `object_vertices` `(V, 3)`, `object_faces` `(F, 3)`, `object_pose` `(T, 4, 4)`, `object_valid` `(T,)` |

Minimal hand-only example:

```python
import numpy as np
T = 150                                   # the clip's frame_count in the manifest
np.savez_compressed(
    "predictions/001878.npz",
    hand_joints=joints.astype(np.float64),   # (T, 2, 21, 3), metres
    hand_valid=valid.astype(bool),           # (T, 2)
)
```

For the hand–object track, add the four object arrays to the same call.

**Predictions folder.** One file per clip, named exactly as the manifest.
The files may sit at the top level or in sub-folders of any name and
depth — one folder per dataset is fine:

```text
predictions/                                ← what --predictions points to
├── HOT3D/
│   ├── 001878.npz                          one HOT3D clip
│   ├── 001899.npz                          another HOT3D clip
│   └── …                                   (281 HOT3D files in all)
├── HOI4D/
│   ├── hoi4d__H1_C12_N39_S165_s04_T1.npz   one HOI4D clip
│   ├── hoi4d__H1_C12_N49_S169_s01_T1.npz   another HOI4D clip
│   └── …                                   (133 HOI4D files in all)
├── H2O/
│   ├── h2o-s1-h1-2-id01-f000000-f000149.npz   one H2O clip
│   ├── h2o-s1-h1-3-id03-f000000-f000149.npz   another H2O clip
│   └── …                                   (60 H2O files in all)
└── FPHA/
    ├── fpha-s-1-pour-juice-bottle-1.npz    one FPHA clip
    ├── fpha-s-1-pour-juice-bottle-2.npz    another FPHA clip
    └── …                                   (48 FPHA files in all)
```

- **File name** = the manifest's `slice_id` + `.npz`, character for
  character — case-sensitive, leading zeros kept (`001878.npz`, not
  `1878.npz`). Any other `.npz` anywhere under the folder is an unknown
  clip id, and the whole directory is rejected.
- **Each clip once.** A slice that appears twice — say at the top level
  and in a sub-folder — is rejected (`DUPLICATE_PREDICTION`).
- **Frame count.** `T` must equal the clip's `frame_count` in the
  manifest (150 for 478 clips, 33–144 for 44 FPHA clips).
- **Missing is fine, extra is not.** A clip your model cannot recover is
  left out of the package — a legal missing prediction, scored zero — or
  marked through the validity masks. Files of other types (`README.txt`,
  `.DS_Store`) are ignored. Do not put a `manifest.json` here: the
  packager writes it.

The submission ZIP is always flat: whatever folder a file was read from,
the packager copies it to `predictions/<slice_id>.npz`.

Axis 1 of `hand_joints` is `[left, right]` — slot 0 the left hand, slot 1
the right — and hands are compared slot by slot. FPHA is recorded with the
right hand alone: its hand goes in slot 1. A right hand placed in slot 0
finds no hand to be matched with: in the hand-only track the clip then
scores zero; in the hand–object track its two hand–object metrics are
reported N/A (zero credit) while the three object metrics are unaffected.
The validator warns about the misplaced hand (`HAND_SLOT_SIDE_MISMATCH`).

### 5 · Validate and package

The packager runs the prediction validation itself, so on a working setup
one command is enough; the validator is the tool to turn to when a file is
refused.

```bash
# 1. debug a prediction directory: a format check against the manifest, no GT.
#    Missing clips are listed (legal); invalid files and unknown clip ids are rejected.
uv run egohoir-validate-predictions \
    --predictions ./predictions \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv \
    --benchmark egohoir-v1-native-hoi

# 2. your training-data declaration: copy the template and fill it in truthfully.
#    It ships with placeholders and license_acknowledged false; the packager
#    refuses it unfilled and never fills anything in for you.
cp src/egohoir_eval/schemas/declaration.example.json declaration.json

# 3. build submission.zip against the frozen Source Manifest — validates first,
#    then re-verifies the finished archive
uv run egohoir-pack \
    --predictions ./predictions \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv \
    --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration declaration.json \
    --method-version "1.0" --paper-url "https://..." --code-url "https://..." \
    --output submission.zip

# 4. the bundle gate on the finished ZIP — the same check the organizers run;
#    it inspects the archive, validates the manifest against the schema and
#    every clip against the manifest's population
uv run egohoir-validate-submission submission.zip \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv
```

The result is `manifest.json` + `predictions/<slice_id>.npz`, the only
submission protocol being `egohoir-eval.submission.v1`
([`src/egohoir_eval/schemas/submission.schema.json`](src/egohoir_eval/schemas/submission.schema.json)).

The submission channel is opened by the organizers; no address is claimed
here until it exists, and a local result is not an official result.

### 6 · Evaluate locally (optional)

Not a participation step — formal scoring runs organizer-side. The
evaluator runs on a reference you are entitled to use:

```bash
# one prediction against one reference
uv run --group eval egohoir-evaluate prediction.npz reference.npz --output report.json

# a prediction directory over a reference manifest (clip_id, gt_path, frames)
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest reference_manifest.jsonl --predictions ./predictions --output ./results

# or on the synthetic demo of step 2
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
```

`report.json` holds the results of one clip; `results/summary.json`
holds the score over the population. Clips are evaluated one after another;
`--jobs N` evaluates N at a time in worker processes and gives the same
numbers. `--track` is optional: the benchmark id fixes the track, and
naming another one is an error. The evaluator's random draws are
fixed by a seed set (`--seed-set`, default `public-v1`); formal scoring
uses the organizers' set, so local per-clip numbers can differ from
the official ones. A result obtained this way is a local result,
not an official one. The demo walk-through:
[`docs/synthetic-demo.md`](docs/synthetic-demo.md).

## ⚙️ How it works

```text
                      YOUR SIDE                                              ORGANIZER SIDE
──────────────────────────────────────────────────────        ─────────────────────────────────────────────
 ①  Source Manifest — the 522 clips
     src/egohoir_eval/datasets/manifests/source_manifest.tsv
                     │
                     │  egohoir-prepare · egohoir-verify
                     ▼
 ②  clips/<slice_id>/ — RGB, at most 150 frames
                     │
                     │  your model
                     ▼
 ③  predictions/<slice_id>.npz — hands (+ object mesh and pose)
                     │
                     │  egohoir-validate-predictions · egohoir-pack
                     ▼
 ④  submission.zip ──────────────────────────────────▶         ⑤  egohoir-validate-submission
                                                               │  egohoir-evaluate-benchmark
                                                               │  against the benchmark GT
                                                               ▼
                                                                           the official score
```

Your side ends at `submission.zip`. From the gate on, everything runs
against the benchmark ground truth, which never ships. Locally you can run
the same evaluator on a reference you are entitled to use; a result
obtained that way is a local result, not an official one.

## 📚 Documentation

| 📖&nbsp;document | what it defines |
|:---|:---|
| [`SPEC.md`](SPEC.md) | the tracks, the prediction files and their conventions, what each track is scored on, the submission package — what a participant must follow |
| [`PROTOCOL.md`](PROTOCOL.md) | participation: roles, tracks, data, submission, the training-data declaration, reporting, disqualification, versioning |
| [`docs/datasets.md`](docs/datasets.md) | obtaining the four source datasets, output modes, verification, troubleshooting |
| [`docs/synthetic-demo.md`](docs/synthetic-demo.md) | the procedural demo: generate, validate, package, evaluate |
| [`PUBLIC_INTERFACE.md`](PUBLIC_INTERFACE.md) | the interfaces at a glance, for integrators — it only points to the definitions |
| [`src/egohoir_eval/schemas/`](src/egohoir_eval/schemas/) | the submission manifest and result report schemas, with examples |

## 🗂️ Repository layout

```text
.
├── src/egohoir_eval/       the toolkit, one package
│   ├── datasets/           the clip roster (manifests/source_manifest.tsv) and the data toolkit
│   │   └── adapters/       one adapter per source dataset
│   ├── tools/              validate_predictions.py · pack_submission.py · validate_submission.py
│   ├── eval/               the evaluator's numerical core
│   ├── evaluate.py         one prediction against one reference
│   ├── evaluate_benchmark.py  a population against a reference manifest — the scoring entry
│   ├── example/synthetic/  the procedural demo
│   ├── schemas/            the submission manifest and result report schemas
│   └── seeds/              the public seed set
├── docs/                   the dataset guide and the demo walk-through
└── tests/
```

The commands of `uv run` are the `[project.scripts]` of
[`pyproject.toml`](pyproject.toml): one per entry point of the package.

## 📄 License and citation

The MIT license ([`LICENSE`](LICENSE)) covers the code of this toolkit
only. The four source datasets and everything that comes with them remain
subject to their own licenses and terms of use
([`docs/datasets.md`](docs/datasets.md), §2); no third-party dataset
asset is redistributed with this repository. Citation record:
[`CITATION.cff`](CITATION.cff).

The benchmark's paper: [*EgoHOIR: A Benchmark for Hand-Object Interaction
Recovery from Egocentric Video*](https://arxiv.org/abs/2612.20864).

If you use EgoHOIR or egohoir-eval, please cite the paper:

```bibtex
@misc{wu2026egohoir,
  title={EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video},
  author={Wu, Junzhe and Yu, Mingrui and Tan, Tiao and Li, Zheng and Sun, Jiaqi and Chen, Bokui and Zuo, Xingxing and Cui, Hanqing and Jia, Yufei},
  year={2026},
  month={Dec},
  eprint={2612.20864},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.20864},
  howpublished={\url{https://egohoir.github.io}}
}
```

Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff).
