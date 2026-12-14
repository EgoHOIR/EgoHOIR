[![Language: English](https://img.shields.io/badge/lang-English-2ea44f?style=for-the-badge)](datasets.md)
[![语言：中文](https://img.shields.io/badge/lang-中文-blue?style=for-the-badge)](datasets_cn.md)

# EgoHOIR Dataset Toolkit

Prepare the official EgoHOIR v1 benchmark inputs — 522 egocentric RGB
clips (HOT3D 281, HOI4D 133, H2O 60, FPHA 48) — from the four public
source datasets, and hand them straight to your model and the
[evaluation toolkit](../README.md).

```text
frozen Source Manifest  ->  acquire sources (auto or manual)  ->
dataset adapters        ->  exact RGB windows  ->  native dataset  ->
verify  ->  run your model  ->  predictions/<slice_id>.npz
```

## 1. Dataset overview and manifest

Each benchmark clip is a fixed window (`source_frame_ids`) of one camera
stream of one source recording. The frozen manifest
(`src/egohoir_eval/datasets/manifests/source_manifest.tsv`, schema
`egohoir-eval.datasets.source_manifest.v1`) is the single roster for
obtaining clips and for validation — you never maintain a second list.
It is a generated, frozen artifact: never hand-edited, never
re-derived client-side, and directly consumable by
`egohoir-validate-predictions`.

| dataset | clips | stream | resolution | fps | index basis |
|---|---:|---|---|---:|---|
| HOT3D | 281 | Aria RGB `214-1` | 1408x1408 | 30 | 0-based member ordinal of the official clip tar |
| HOI4D | 133 | `camera1` (`align_rgb/image.mp4`) | 1920x1080 | 15 | 0-based frame index into the native video (14 windows start non-zero) |
| H2O | 60 | egocentric `cam4` | 1280x720 | 30 | 0-based index into the native cam4 stream |
| FPHA | 48 | RealSense SR300 color | 1920x1080 | 30 | 0-based index into the take's color frames |

Manifest columns: `slice_id` (identity; also the prediction filename
stem) · `dataset` · `frame_count` (frames in the published window) ·
`fps` · `resolution` · `source_release` · `source_sequence` (native
sequence identity) · `camera_stream` · `source_frame_ids`
(`0-based:<first>..<last>`, contiguous) · `object_prompt` (canonical
official label; runtime convention: `_` → space).

**Dataset version.** The frozen roster is version `v1` (frozen on
2026-12-03) and is identified by the sha256 of the TSV file
(`1a217cf6a647c978d2797cf474797a77adb5c230ca23db7a4b4280e1caca46b3`).
`egohoir-prepare` records it in `preparation_report.json` (`manifest_identity`)
and `egohoir-verify` in `verification_report.json` (`manifest_digest`,
`manifest_schema`, `dataset_version`); with any other manifest file the
digest alone identifies it. A packed submission states the digest it was
built against (`source_manifest` in its `manifest.json`).

Every published window is at most 150 frames; an FPHA window is shorter
only where the take's annotation ends earlier.

**FPHA is a right-hand-only dataset** (natural orientation, not mirrored):
each clip shows the right hand alone, which occupies slot 1 of
`hand_joints` (axis 1 is `[left, right]`; hands are compared slot by
slot). The other three datasets are two-hand recordings. 48 HOT3D slice
pairs share a recording sequence yet are *different* official clips
(each slice id is its own clip tar). The 48 FPHA slices are 48 distinct
takes.

**Stream semantics (no geometric transformation, by protocol).** Every
clip is published exactly as its native stream: no resize, crop,
rotation, or rectification anywhere in preparation. In particular the
HOT3D frames are **raw Aria fisheye images** (`camera-rgb` / stream
`214-1`, projection model FISHEYE624): handling distortion is the
model's responsibility. Each official clip tar also carries per-frame
`cameras.json` calibration; camera parameters are not part of the
model-input contract.

## 2. Dataset sources and licenses

| dataset | official channel | access | license |
|---|---|---|---|
| HOT3D | https://huggingface.co/datasets/bop-benchmark/hot3d (clips) · https://facebookresearch.github.io/hot3d/ | automatic download (public repo) | [HOT3D Dataset License Agreement](https://www.projectaria.com/datasets/hot3d/license/): sequence data (the RGB clips used here) CC BY-SA; hand annotations CC BY-NC-SA; 3D object models CC BY-SA, not for sale |
| HOI4D | https://hoi4d.github.io/ | manual (OneDrive/Baidu archives) | CC BY-NC 4.0 — attribution, non-commercial |
| H2O | https://h2odataset.ethz.ch/ | manual (registration; emailed credentials valid 7 days) | ETH Zurich terms of use — academic purposes only, no commercial use, no transfer to third parties; publications must reference the dataset |
| FPHA | https://github.com/guiggh/hand_pose_action → request form | manual (form) | academic research only, non-commercial; no redistribution and no modification without the authors' expressed permission |

This toolkit redistributes **no** source media. You fetch everything
from the official channels under your own acceptance of each license.
EgoHOIR is therefore not a hidden-test dataset: the inputs are public or
application-accessible; only the evaluation GT stays organizer-side.

**FPHA terms and clip preparation.** The FPHA terms release the dataset
for academic research only and — unless the authors give expressed
permission — rule out redistributing, modifying, or commercial use of the
dataset "in any way or form, either partially or entirely", and ask that
the paper be cited. The toolkit only reads archives you obtained yourself:
`--format frames` copies the official frames byte for byte, the default
`video` mode re-encodes a window of them. The terms do not say whether
preparing such local clips falls under the modification restriction. If
that matters for your use, prefer `--format frames` and ask the dataset
authors.

### Dataset acknowledgments and citations

EgoHOIR is built on four public datasets. If you use the benchmark, cite
the datasets you use and follow each dataset's license and citation
requirements. The entries are the ones the dataset authors publish.

**HOT3D** (CVPR 2025) — project page
<https://facebookresearch.github.io/hot3d/>:

```bibtex
@article{banerjee2025hot3d,
  title={{HOT3D}: Hand and Object Tracking in {3D} from Egocentric Multi-View Videos},
  author={Banerjee, Prithviraj and Shkodrani, Sindi and Moulon, Pierre and Hampali, Shreyas and Han, Shangchen and Zhang, Fan and Zhang, Linguang and Fountain, Jade and Miller, Edward and Basol, Selen and Newcombe, Richard and Wang, Robert and Engel, Jakob Julian and Hodan, Tomas},
  journal={CVPR},
  year={2025}
}
```

**HOI4D** (CVPR 2022) — project page <https://hoi4d.github.io/>:

```bibtex
@InProceedings{Liu_2022_CVPR,
    author    = {Liu, Yunze and Liu, Yun and Jiang, Che and Lyu, Kangbo and Wan, Weikang and Shen, Hao and Liang, Boqiang and Fu, Zhoujie and Wang, He and Yi, Li},
    title     = {HOI4D: A 4D Egocentric Dataset for Category-Level Human-Object Interaction},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {21013-21022}
}
```

**H2O** (ICCV 2021) — project page
<http://www.taeinkwon.com/projects/h2o/>:

```bibtex
@InProceedings{Kwon_2021_ICCV,
author = {Kwon, Taein and Tekin, Bugra and St{\"u}hmer, Jan and Bogo, Federica and Pollefeys, Marc},
title = {H2O: Two Hands Manipulating Objects for First Person Interaction Recognition},
booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
month = {October},
year = {2021},
pages = {10138-10148}
}
```

**FPHA** (CVPR 2018) — dataset and code:
<https://github.com/guiggh/hand_pose_action>:

```bibtex
@inproceedings{FirstPersonAction_CVPR2018,
  title={First-Person Hand Action Benchmark with RGB-D Videos and 3D Hand Pose Annotations},
  author={Garcia-Hernando, Guillermo and Yuan, Shanxin and Baek, Seungryul and Kim, Tae-Kyun},
  booktitle = {Proceedings of Computer Vision and Pattern Recognition ({CVPR})},
  year = {2018}
}
```

## 3. Installation

- Both commands are `uv run <command>` in the checkout, with the base
  environment — `egohoir-prepare` and `egohoir-verify` use only the standard
  library (the root README, Get started: Install)
- `ffmpeg` and `ffprobe` on PATH (clip cutting, encoding, probing). Every
  build step needs them except `--format frames` for HOT3D and FPHA, which
  copies the official frames byte for byte; `egohoir-verify` always needs
  `ffprobe`. Without the binaries `egohoir-prepare` reports `EXTRACTION_FAILED`
  for the clips it cannot build and `egohoir-verify` stops with one line
- the test suite runs in the evaluation environment with its test runner:
  `uv sync --locked --group eval --group test`, then `uv run pytest -q`

## 4. Quick start

```bash
# see exactly what is needed before anything is fetched
uv run egohoir-prepare --plan

# HOT3D downloads automatically from the official Hugging Face channel
uv run egohoir-prepare --dataset hot3d --output ./egohoir-data

# verify what you built
uv run egohoir-verify --root ./egohoir-data --dataset hot3d
```

Partial builds are normal intermediate states: HOI4D/H2O/FPHA report
`ACCESS_REQUIRED` until you provide their sources (§5), and re-running
`egohoir-prepare` skips already-built clips.

## 5. Getting the data

Three steps per manual dataset: **download from the official source →
put it in `sources/<name>/` → run the build command.** HOT3D downloads
itself.

| dataset | download from | what you need | put it at |
|---|---|---|---|
| HOT3D | automatic — [huggingface.co/datasets/bop-benchmark/hot3d](https://huggingface.co/datasets/bop-benchmark/hot3d) | nothing | — |
| HOI4D | [hoi4d.github.io](https://hoi4d.github.io/) → download table → **RGB Video** archive | that one archive | `sources/hoi4d/` |
| H2O | [h2odataset.ethz.ch](https://h2odataset.ethz.ch/) — register, credentials by email (7-day validity) | `subject1` + `subject3` archives only | `sources/h2o/` |
| FPHA | [request form](https://goo.gl/forms/FIsXpYVIUov0j7Wv2) ([repo](https://github.com/guiggh/hand_pose_action)) | `Subject_1/2/4/5/6.zip` (≈4–6 GB each) | `sources/fpha/` |

H2O and FPHA need registration because their terms require you to
accept them personally — that is why there are no direct links here.
Layout inside `sources/`:

```text
sources/
├── hoi4d/                       # the extracted RGB Video archive, as unpacked
│   └── HOI4D_release/ZY20210800001/H1/C12/N39/S165/s04/T1/align_rgb/image.mp4
├── h2o/                         # the extracted subject archives, as-is
│   └── subject1_ego/h1/2/cam4/rgb/000000.png   # official cam4 RGB frames
└── fpha/                        # raw zips and/or the extracted Subject_N/ trees
    ├── Subject_1.zip
    └── Subject_2/pour_milk/1/color/color_0000.jpeg
```

`unzip HOI4D_release.zip` creates one `HOI4D_release/` folder and
`unzip Subject_N.zip` one `Subject_N/` folder — leave them as they are:
extra wrapper levels above the `ZY*/` and `Subject_N/` folders are
accepted (a `Video_files/` parent too).

The official H2O archives hold the egocentric stream as PNG frames under
`cam4/rgb/`, next to `rgb256` thumbnails and the annotation modalities;
pass the directory that contains the extracted `subject{N}_ego/`
folders — only `cam4/rgb` is read. (A `cam4.mp4` video or a `cam4/*.jpg`
frame directory is accepted too.)

Sources placed under `./sources/<dataset>/` are picked up
automatically — no flags needed. Data living elsewhere still works with
explicit roots:

```bash
uv run egohoir-prepare --dataset h2o \
    --source-root /data/H2O --output ./egohoir-data     # one dataset

cat > sources.json <<'EOF'                              # several datasets
{"hot3d": "/data/HOT3D", "hoi4d": "/data/HOI4D",
 "h2o": "/data/H2O", "fpha": "/data/FPHA"}
EOF
uv run egohoir-prepare --dataset all \
    --sources-json sources.json --output ./egohoir-data
```

HOT3D downloads fetch `train_aria/clip-<slice_id>.tar` (the 281 pool
clips, ≈30.4 GB measured) against a pinned hub revision, check each file
they fetch against the hub's published sha256 (a file already in the
cache is recognised by its published size and is not hashed again),
resume interrupted transfers, and cache in `--cache-dir`. If the hub
ever requires authentication, export your own `HF_TOKEN`. It is sent to
huggingface.co only: the redirect to the hub's storage is followed
without it.

**Disk and time.** Expect about 170 GB for the complete flow: HOT3D
cache ≈30 GB, built clips ≈7 GB, extracted HOI4D ≈22 GB, extracted H2O
≈86 GB, FPHA zips ≈22 GB (≈25 GB more if you extract them), plus the
archives you download yourself if they stay on the same disk. The HOT3D
cache is only needed to (re)build clips: delete `dataset-cache/` after a
successful build to reclaim 30 GB (a later rebuild then downloads
again). `egohoir-prepare` prints one line per tar it fetches and a build
progress line every 25 clips; the 281 tars took 50–55 minutes at
≈10 MB/s.

## 6. Output dataset structure

```text
egohoir-data/
├── native_manifest.jsonl      # one record per BUILT clip (see below)
├── clips/
│   └── <slice_id>/
│       ├── video.mp4          # --format video (default)
│       │   or frames/         # --format frames: %06d.<ext>, 0-based,
│       │                      #   byte-exact copies for HOT3D/FPHA
│       └── .complete          # provenance marker written after success
├── preparation_report.json    # per-slice status (VALID / ACCESS_REQUIRED / ...)
└── verification_report.json   # written by egohoir-verify
```

`native_manifest.jsonl` (first-class keys first):

```json
{"clip_id": "001878", "frames": 150, "dataset": "HOT3D", "fps": 30,
 "resolution": "1408x1408", "object_prompt": "bowl",
 "video_path": "clips/001878/video.mp4", "source_frame_ids": "0-based:0..149",
 "...": "source_release / source_sequence / camera_stream"}
```

Naming contract: manifest `slice_id` = native `clip_id` = prediction
filename stem; `frame_count` (TSV) = `frames` (JSONL). Batch builds are
safe — the manifest is regenerated from the roster plus the valid local
artifacts after every run, so building one dataset never drops
another's records and deleted outputs drop out. **`video` and `frames`.** Both modes contain the same frames — the window
named by `source_frame_ids`, selected by frame index (never by time), in
the same order, at the native resolution. They differ only in pixel-level
encoding:

| | `video` (default) | `frames` |
|---|---|---|
| content | `video.mp4`, H.264 (libx264, preset medium, CRF 18, yuv420p), constant frame rate at the dataset's fps | `frames/%06d.<ext>` from `000000` — the official frames byte for byte for HOT3D and FPHA; decoded frames for the video sources HOI4D and H2O |
| pixels | a lossy re-encode of the source window; decoded pixels are not guaranteed to equal the official frames | HOT3D and FPHA: identical to the official frames. HOI4D and H2O: one decode of the official video / the official PNGs |

Which mode to use: `--format frames` is the form closest to the
official sources (byte-exact for HOT3D and FPHA); `video` is a
convenience form of the same frames. If your pipeline is sensitive to
transcoding, use `--format frames`.

## 7. Verify your dataset

```bash
uv run egohoir-verify --root ./egohoir-data              # everything
uv run egohoir-verify --root ./egohoir-data --dataset fpha
uv run egohoir-verify --root ./egohoir-data --skip-decode  # names, counts and probes only
uv run egohoir-verify --root ./egohoir-data --report verify.json
```

The report goes to `<root>/verification_report.json` unless `--report`
says otherwise.

Checks: population and per-dataset counts against the frozen manifest,
existence, decodability (real images, not just file names), decoded
frame counts, resolutions, fps, frame numbering (exactly `0..N-1`, no
missing/duplicate indices), no unexpected clip directories, provenance
markers consistent with the manifest, and the native manifest
cross-checked against disk (no unknown/duplicate ids, no dangling
paths, fields matching the roster). Statuses distinguish `VALID`,
`MISSING`, `FRAME_COUNT_MISMATCH`, `RESOLUTION_MISMATCH`,
`FPS_MISMATCH`, `INVALID_VIDEO`, `INVALID_FRAMES`,
`PROVENANCE_MISMATCH`. The roster itself is named in the report by its
digest and, for the frozen Source Manifest, its dataset version.

What the verifier does **not** establish: that the decoded pixels equal
another copy of the same frames (an earlier download, a differently
encoded video). It checks frame selection, order, count, resolution and
fps against the manifest; the pixel-level encoding of the `video` mode is
lossy by construction. The overall outcome is one of
`full_dataset_verified` / `selected_dataset_verified` /
`partial_dataset` / `invalid_dataset` — a subset passing never claims
the full 522 are ready.

## 8. Run your own model

```python
import json
for line in open("egohoir-data/native_manifest.jsonl"):
    clip = json.loads(line)
    video = f"egohoir-data/{clip['video_path']}"
    prompt = clip["object_prompt"].replace("_", " ")   # wording convention
    prediction = my_model(video, prompt)               # your per-clip output
    save(f"predictions/{clip['clip_id']}.npz", prediction)
```

Prediction arrays, shapes, dtypes, and validity semantics are specified
in [`SPEC.md`](../SPEC.md); the clip timeline is frames `0..frames-1`.

## 9. From clips to a submission

The commands are in the root README, §5 "Validate and package" (the base
environment). The frozen manifest they take
(`src/egohoir_eval/datasets/manifests/source_manifest.tsv`) is the same roster the dataset was
built from — no conversion step, no second list.

## 10. Troubleshooting

| symptom | cause / fix |
|---|---|
| `ACCESS_REQUIRED` for HOI4D/H2O/FPHA | expected until the manual acquisition (§5) is done and the data sits under `sources/<name>/` (or a root is passed) |
| H2O credentials rejected | they expire after 7 days; re-register |
| `image.mp4 not found` (HOI4D) | pass the root containing the `ZY*/` folders, not a deeper subfolder |
| `MISSING_SOURCE` although "the data is there" | the clip's own `<ZY…>/align_rgb/image.mp4`, `subject{N}_ego/<group>/<take>/cam4/rgb/`, or `Subject_N/<action>/<take>` must exist under the root (extra wrapper levels above it are fine); another sequence's or subject's media is never substituted — fix the root or re-extract the missing item |
| `cam4 ... not found` (H2O) | the root must contain the extracted `subject{N}_ego/<group>/<take>/cam4/rgb/` frames (§5); a `cam4.mp4` or `cam4/*.jpg` tree is accepted too |
| `missing color_…` (FPHA) | the take's frames are incomplete — re-extract that subject archive; zip and extracted forms both work |
| `sha256 mismatch` / `corrupt cache quarantined` (HOT3D) | a fetched tar differs from the hub's published sha256 (checked once, when it is fetched), or a cached tar has another size than the hub publishes. The cached one is moved aside as `<name>.tar.corrupt` in `dataset-cache/` and downloaded again automatically; a fresh download that still mismatches is retried, then reported as failed. Just re-run (delete `.corrupt` files to reclaim space) |
| interrupted run | just re-run the same command: downloads resume, built clips are skipped, invalid/partial clip directories are rebuilt |
| `[download] STOPPED … cannot write …`, or `EXTRACTION_FAILED` with `I/O error while writing` | the disk is full, over quota, or not writable. Free space (or fix the permissions) and re-run the same command: finished downloads and clips are kept, the interrupted download resumes |
| verifier reports `INVALID_FRAMES` | frame files are not decodable images or the numbering is not exactly `0..N-1`; rebuild with `--force` |
