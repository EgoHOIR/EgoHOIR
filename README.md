<h1 align="center">✋ EgoHOIR</h1>

<h3 align="center">egohoir-eval — the official toolkit for the EgoHOIR hand–object benchmark</h3>

<p align="center">English | <a href="README_cn.md">简体中文</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20864"><img src="https://img.shields.io/badge/paper-arXiv%3A2612.20864-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://egohoir.github.io/"><img src="https://img.shields.io/badge/project-page-brightgreen?logo=googlechrome&logoColor=white" alt="Project Page"></a>
</p>

<p align="center">
  <img src="docs/assets/teaser.jpg" alt="EgoHOIR overview: an egocentric RGB video and object name produce a hand–object interaction trajectory, evaluated on 522 clips from HOT3D, HOI4D, H2O and FPHA." width="100%">
</p>

**TL;DR** — we present **EgoHOIR**, a benchmark for 3D hand–object interaction recovery from egocentric video. It fixes the 522-clip population, two tracks and official scoring, and provides a complete toolkit for dataset preparation, prediction validation, submission packaging and evaluation.

## 🧭 Tracks and data

| track | you receive | you predict |
|:---|:---|:---|
| ✋&nbsp;**Hand-only**<br>`egohoir-v1-native-hand` | egocentric RGB video | hand joints per frame |
| ✋🧊&nbsp;**Hand–object**<br>`egohoir-v1-native-hoi` | egocentric RGB video + the official object name | hands + object mesh + object pose per frame |

Both tracks score the same 522 clips; a clip a method cannot recover scores zero. On the hand-only track a clip weighs its annotated hand frames, and `results/summary.json` also reports `hand_frame_mean_m`, the mean over every valid hand frame. Metric definitions: [`docs/spec.md`](docs/spec.md).

**Data.** 522 clips of at most 150 frames (75,391 frames in all) from four public datasets, listed in the Source Manifest
[`src/egohoir_eval/datasets/manifests/source_manifest.tsv`](src/egohoir_eval/datasets/manifests/source_manifest.tsv).
That one file is the roster for obtaining the clips and for validating predictions. No GT geometry, masks, intrinsics or depth are provided. Participation rules: [`docs/protocol.md`](docs/protocol.md).

| dataset | clips | stream | resolution | fps | how to get it |
|:---|---:|:---|:---|---:|:---|
| HOT3D | 281 | Aria RGB `214-1` | 1408×1408 | 30 | automatic download |
| HOI4D | 133 | `camera1` | 1920×1080 | 15 | [official site](https://hoi4d.github.io/) |
| H2O | 60 | egocentric `cam4` | 1280×720 | 30 | [registration](https://h2odataset.ethz.ch/) |
| FPHA | 48 | RealSense SR300 color | 1920×1080 | 30 | [request form](https://github.com/guiggh/hand_pose_action) |
| **all** | **522** | | | | details: [`docs/datasets.md`](docs/datasets.md) |

## 🚀 Get started

### 1 · Install

Two environments, made by uv in the checkout:

```bash
uv sync --locked              # base: preparing the dataset, validating predictions, building and checking a submission
uv sync --locked --group eval # evaluation: egohoir-evaluate, egohoir-evaluate-benchmark (the base packages included)
```

Every command below is `uv run <command>` from the checkout; evaluation commands add `--group eval` themselves. Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux), `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows), `pip install uv`, or `brew install uv`.

System dependencies: `ffmpeg` and `ffprobe` on PATH (`apt-get install ffmpeg`, `brew install ffmpeg`); every build step needs them except `--format frames` for HOT3D and FPHA, and `egohoir-verify` always needs `ffprobe`.

Tests: `uv sync --locked --group eval --group test`, then `uv run pytest -q` (`EGOHOIR_REQUIRE_FFMPEG=1` turns skipped ffmpeg tests into failures).

### 2 · Run the whole path once, without any data

The fixed-seed synthetic demo runs the whole path in the base environment (`numpy` only):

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

All three checks end with `"status": "PASS"`. The declaration template has placeholders and `license_acknowledged` false; the packager refuses it unfilled. The synthetic reference is not benchmark GT, and nothing run on it is an official result.

### 3 · Get the data

```bash
uv run egohoir-prepare --plan                             # what is needed; fetches and builds nothing
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data                 # data integrity of what you built
uv run egohoir-verify --root egohoir-data --dataset fpha  # one dataset only
```

HOT3D downloads automatically; HOI4D, H2O and FPHA come from their official channels (registration or request form) under your own acceptance of their licenses, placed under `sources/<name>/`. Output modes, disk and time, and troubleshooting: [`docs/datasets.md`](docs/datasets.md). `egohoir-verify` reports `full_dataset_verified` only when all 522 clips are present.

### 4 · Run your model

Run your method on the clips of your track (hand-only: RGB only; hand–object: RGB + the `object_prompt` column of the manifest) and write one `<slice_id>.npz` per clip; arrays, shapes, units and validity are defined in [`docs/spec.md`](docs/spec.md).

| track | arrays |
|:---|:---|
| Hand-only | `hand_joints` `(T, 2, 21, 3)`, `hand_valid` `(T, 2)` |
| Hand–object | the two hand arrays plus `object_vertices` `(V, 3)`, `object_faces` `(F, 3)`, `object_pose` `(T, 4, 4)`, `object_valid` `(T,)` |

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

**Predictions folder.** One file per clip, named exactly as the manifest's `slice_id` (case-sensitive, leading zeros kept); files may sit at the top level or in any sub-folder. The submission ZIP is always flat (`predictions/<slice_id>.npz`).

```text
predictions/              ← what --predictions points to
├── 001878.npz            one clip at the top level
└── HOT3D/001899.npz      or in a sub-folder
```

- Extra or duplicate `.npz` files anywhere under the folder are rejected (`DUPLICATE_PREDICTION` for a repeated slice).
- `T` must equal the clip's `frame_count` in the manifest (150 for 478 clips, 33–144 for 44 FPHA clips).
- A clip your model cannot recover may be omitted (legal missing prediction, scored zero) or marked in the validity masks. Other file types are ignored; do not add `manifest.json` — the packager writes it.

Axis 1 of `hand_joints` is `[left, right]`, compared slot by slot; FPHA has the right hand only, so its hand goes in slot 1. A right hand in slot 0 has no match (hand-only: clip scores zero; hand–object: two hand–object metrics N/A, three object metrics unaffected; `HAND_SLOT_SIDE_MISMATCH` warning).

### 5 · Validate and package

The packager runs prediction validation itself; the validator is there when a file is refused.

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

# 3. build submission.zip against the Source Manifest — validates first,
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

The result is `manifest.json` + `predictions/<slice_id>.npz`, with the only submission protocol `egohoir-eval.submission.v1` ([`src/egohoir_eval/schemas/submission.schema.json`](src/egohoir_eval/schemas/submission.schema.json)). The submission channel is opened by the organizers; local results are not official.

### 6 · Evaluate locally (optional)

Formal scoring runs organizer-side; locally the evaluator runs on a reference you are entitled to use:

```bash
# one prediction against one reference
uv run --group eval egohoir-evaluate prediction.npz reference.npz --output report.json

# a prediction directory over a reference manifest (clip_id, gt_path, frames)
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest reference_manifest.jsonl --predictions ./predictions --output ./results

# or on the synthetic demo of step 2
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
```

`report.json` is one clip and `results/summary.json` the population. `--jobs N` runs N evaluations in parallel with the same numbers; `--track` is optional and must agree with the benchmark id. Random draws come from `--seed-set` (default `public-v1`); formal scoring uses the organizers' set, so local numbers can differ. Local results are never official. Walk-through: [`docs/synthetic-demo.md`](docs/synthetic-demo.md).

## ⚙️ How it works

<p align="center">
  <img src="docs/assets/method.jpg" alt="EgoHOIR evaluation pipeline: RGB video and object name produce hand joints, an object mesh and per-frame object poses, followed by registration, a geometric gate and hand, object and interaction scores." width="100%">
</p>

Your side ends at `submission.zip`; from the gate on, everything runs against the benchmark ground truth, which never ships. Locally you can run the same evaluator on a reference you are entitled to use — a local result, never an official one.

## 📚 Documentation

| 📖&nbsp;document | what it defines |
|:---|:---|
| [`docs/spec.md`](docs/spec.md) | tracks, prediction files and conventions, scoring, submission package |
| [`docs/protocol.md`](docs/protocol.md) | participation rules, reporting, versioning |
| [`docs/datasets.md`](docs/datasets.md) | obtaining and verifying the four source datasets |
| [`docs/synthetic-demo.md`](docs/synthetic-demo.md) | procedural demo walk-through |
| [`docs/public-interface.md`](docs/public-interface.md) | the interface index for integrators |
| [`src/egohoir_eval/schemas/`](src/egohoir_eval/schemas/) | submission and result schemas, with examples |

## 🗂️ Repository layout

```text
.
├── src/egohoir_eval/           the toolkit, one package
│   ├── datasets/               the clip roster (manifests/source_manifest.tsv) and the data toolkit
│   │   └── adapters/           one adapter per source dataset
│   ├── tools/                  validate_predictions.py · pack_submission.py · validate_submission.py
│   ├── eval/                   the evaluator's numerical core
│   ├── evaluate.py             one prediction against one reference
│   ├── evaluate_benchmark.py   a population against a reference manifest — the scoring entry
│   ├── example/synthetic/      the procedural demo
│   ├── schemas/                the submission manifest and result report schemas
│   └── seeds/                  the public seed set
├── docs/                       the specification, the protocol, the guides and the demo
│   ├── assets/                 the teaser and evaluation figures
│   ├── spec.md                 prediction and submission specification
│   ├── protocol.md             participation rules and the evaluation protocol
│   ├── public-interface.md     the interface index, for integrators
│   ├── datasets.md             the dataset guide
│   ├── datasets_cn.md          the dataset guide (Chinese)
│   └── synthetic-demo.md       the demo walk-through
└── tests/
```

The commands of `uv run` are the `[project.scripts]` of
[`pyproject.toml`](pyproject.toml): one per entry point of the package.

## 📄 License and citation

MIT ([`LICENSE`](LICENSE)) covers the toolkit code only; the four source datasets remain under their own licenses and terms ([`docs/datasets.md`](docs/datasets.md), §2). No third-party dataset asset is redistributed. Citation: [`CITATION.cff`](CITATION.cff); paper: [*EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video*](https://arxiv.org/abs/2612.20864).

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
