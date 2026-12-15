<div align="center">

# ✋ egohoir-eval

**EgoHOIR 手–物基准的公开工具包**<br>
**EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video** 的官方工具包（[arXiv:2612.20864](https://arxiv.org/abs/2612.20864) · [项目主页](https://egohoir.github.io)）<br>
获取基准输入 · 校验并打包你的预测 · 阅读完整的公开评测与评分算法

[![License](https://img.shields.io/badge/License-MIT-3da639.svg?style=flat-square)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.20864-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.20864)
[![EgoHOIR](https://img.shields.io/badge/EgoHOIR-v1-8A2BE2?style=flat-square)](SPEC.md#versions)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white&style=flat-square)](#-快速开始)
[![Clips](https://img.shields.io/badge/clips-522-ff7f0e?style=flat-square)](#-赛道与数据)
[![Datasets](https://img.shields.io/badge/datasets-4-ff7f0e?style=flat-square)](#-赛道与数据)

[![🚀 快速开始](https://img.shields.io/badge/%F0%9F%9A%80-%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-2ea44f?style=for-the-badge)](#-快速开始)
[![📖 SPEC](https://img.shields.io/badge/%F0%9F%93%96-SPEC-2ea44f?style=for-the-badge)](SPEC.md)
[![📜 协议](https://img.shields.io/badge/%F0%9F%93%9C-%E5%8D%8F%E8%AE%AE-2ea44f?style=for-the-badge)](PROTOCOL.md)
[![📦 数据](https://img.shields.io/badge/%F0%9F%93%A6-%E6%95%B0%E6%8D%AE-2ea44f?style=for-the-badge)](docs/datasets_cn.md)
[![🧪 示例](https://img.shields.io/badge/%F0%9F%A7%AA-%E7%A4%BA%E4%BE%8B-2ea44f?style=for-the-badge)](docs/synthetic-demo.md)
[![🌐 主页](https://img.shields.io/badge/%F0%9F%8C%90-%E4%B8%BB%E9%A1%B5-2ea44f?style=for-the-badge)](https://egohoir.github.io/)
[![English](https://img.shields.io/badge/lang-English-2ea44f?style=for-the-badge)](README.md)

</div>

<p align="center"><strong>给定一段手在摆弄物体的第一人称视频，一个方法能把手的 3D 运动和物体的 3D 运动恢复到什么程度？</strong></p>

## 💡 为什么要一个共同的基准

手–物方向的分数不只取决于方法本身：评的是哪些切片、方法拿到了哪些输入、
方法失败的切片怎么记。EgoHOIR 把这些都固定下来——切片、输入、预测格式和
评分——让结果的差异只来自方法。

仓库分三个模块：

| 模块 | 作用 | 入口 |
|:---|:---|:---|
| 📦&nbsp;**Dataset** | 获取并构建 522 个标准输入切片 | `egohoir-prepare`、`egohoir-verify` — 详解：[`docs/datasets_cn.md`](docs/datasets_cn.md) |
| 📤&nbsp;**Submission** | 校验预测并生成标准提交包 | `egohoir-validate-predictions`、`egohoir-pack`、`egohoir-validate-submission` |
| 📊&nbsp;**Evaluation** | 公开评测算法与评分 | `egohoir-evaluate`、`egohoir-evaluate-benchmark` |

## 🧭 测什么

EgoHOIR 在同样的 522 个切片上评两条赛道：

- ✋ **手部赛道**——每一帧双手的 3D 姿态：关节在相机系中的位置，以及相对手腕
  的位置。
- ✋🧊 **手–物赛道**——物体和手一起：物体的形状与运动，以及手–物的相对几何。

两条赛道里，方法没能恢复的切片计零分，不会被移出平均。手部赛道上，每个切片按它
被标注的手帧数计权（见 `SPEC.md` 的 "Official scoring"）。`results/summary.json`
的 `metric_means` 给出每项指标按片平均的误差（`mean_m`）；手部赛道还给出全部有效
手帧上的平均（`hand_frame_mean_m`），即榜单采用的数。

## 🎯 赛道与数据

| 赛道 | 你拿到 | 你预测 |
|:---|:---|:---|
| ✋&nbsp;**手部**<br>`egohoir-v1-native-hand` | 第一人称 RGB 视频 | 每帧的手部关节 |
| ✋🧊&nbsp;**手–物**<br>`egohoir-v1-native-hoi` | 第一人称 RGB 视频 + 官方物体名 | 每帧的双手 + 物体网格 + 物体位姿 |

**数据。** 522 个切片，每个至多 150 帧（共 75,391 帧），来自四个公开数据集，
全部列在冻结名册
[`src/egohoir_eval/datasets/manifests/source_manifest.tsv`](src/egohoir_eval/datasets/manifests/source_manifest.tsv)
（数据 v1，2026-12-03 冻结）里——获取数据和校验预测都用这一个文件，不需要维护第二
份名单。不提供任何真值几何、mask、内参或深度。参与规则见
[`PROTOCOL.md`](PROTOCOL.md)。

| 数据集 | 切片 | 视频流 | 分辨率 | fps | 获取方式 |
|:---|---:|:---|:---|---:|:---|
| HOT3D | 281 | Aria RGB `214-1` | 1408×1408 | 30 | 自动下载 |
| HOI4D | 133 | `camera1` | 1920×1080 | 15 | [官网](https://hoi4d.github.io/) |
| H2O | 60 | 第一人称 `cam4` | 1280×720 | 30 | [注册](https://h2odataset.ethz.ch/) |
| FPHA | 48 | RealSense SR300 彩色 | 1920×1080 | 30 | [申请表](https://github.com/guiggh/hand_pose_action) |
| **合计** | **522** | | | | 详解：[`docs/datasets_cn.md`](docs/datasets_cn.md) |

---

## 🚀 快速开始

### 1 · 安装

两种环境，都由 uv 在仓库目录里建：`uv sync` 生成 `.venv`——无论机器上装的是什么都用
Python 3.12——每个包都是 [`uv.lock`](uv.lock) 里固定的版本，并把工具包连同它的命令装进去。
评测环境的四个包，用的就是组织方已发布数字所用的那一套版本。uv 本身是一个单独的二进制，安装它不需要 Python：
macOS / Linux 用 `curl -LsSf https://astral.sh/uv/install.sh | sh`，Windows 用
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`；已有 pip 用 `pip install uv`，macOS 也可 `brew install uv`。

```bash
uv sync --locked              # 基础：准备数据、校验预测、生成并检查提交包
uv sync --locked --group eval # 评测：egohoir-evaluate、egohoir-evaluate-benchmark（已含基础的包）
```

不需要激活环境。下文的每条命令都是 `uv run <命令>`，在仓库目录里运行：uv 用它找到的那个环境，
并确保工具包已装在里面。评测命令自己带上所在的组（`uv run --group eval egohoir-evaluate …`），
所以无论建的是两种环境里的哪一种，它都会补上自己需要的包。

系统依赖与 Python 包分开：PATH 上需要有 `ffmpeg` 与 `ffprobe`（Debian/Ubuntu
`apt-get install ffmpeg`；macOS `brew install ffmpeg`）。除 HOT3D 与 FPHA 的
`--format frames`（逐字节拷贝官方帧）外，所有构建步骤都需要它；
`egohoir-verify` 始终需要 `ffprobe`。

测试：先 `uv sync --locked --group eval --group test`，再 `uv run pytest -q`。
需要 `ffmpeg` 的测试在它缺失时跳过；设置 `EGOHOIR_REQUIRE_FFMPEG=1` 可改为直接
失败。

### 2 · 不装数据，先把全流程走一遍

程序化生成的合成示例（固定种子，不含任何基准数据）在基础环境（只要 `numpy`）
里就能把一个预测从格式检查带到提交包门：

```bash
D=/tmp/egohoir-demo && mkdir -p $D/predictions

# 一个切片、它的预测和它的合成参考
uv run egohoir-demo --output $D/syn
cp $D/syn/prediction.npz $D/predictions/demo.npz

# 对照清单做格式检查：不需要真值
uv run egohoir-validate-predictions \
    --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv \
    --benchmark egohoir-v1-native-hoi

# 训练数据声明：复制模板并如实填写
cp src/egohoir_eval/schemas/declaration.example.json $D/declaration.json

# 生成 submission.zip：打包器先校验，再对成品压缩包复验
uv run egohoir-pack \
    --predictions $D/predictions \
    --manifest $D/syn/demo_manifest.tsv \
    --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration $D/declaration.json \
    --output $D/submission.zip

# 对成品压缩包再跑一遍提交包校验——与组织方使用的是同一道门
uv run egohoir-validate-submission $D/submission.zip \
    --manifest $D/syn/demo_manifest.tsv
```

三道检查都以 `"status": "PASS"` 结束。训练数据声明模板带占位符，且
`license_acknowledged` 为 false；打包器拒绝未填写的声明，也绝不代填。合成参考不是
基准真值，在它上面跑出的任何结果都不是正式结果。

### 3 · 准备数据

```bash
uv run egohoir-prepare --plan                           # 看需要什么；不下载、不构建
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data               # 校验你构建出来的数据
uv run egohoir-verify --root egohoir-data --dataset fpha # 只查一个数据集
```

HOT3D 自动下载；HOI4D / H2O / FPHA 需你通过官方渠道自行获取（注册或申请表，
并自行接受各自的许可）后放到 `sources/<名字>/`。工具只说明怎么做，绝不替你完成
这一步。输出模式（默认的 `video` 与 `frames`）、磁盘与时间、故障排查见
[`docs/datasets_cn.md`](docs/datasets_cn.md)。部分构建是合法的中间状态；
只有 522 个切片齐全时 `egohoir-verify` 才报 `full_dataset_verified`。

### 4 · 运行你的模型

在你的赛道的切片上运行你的模型（手部赛道：只有 RGB；手–物赛道：RGB + 清单的
`object_prompt` 列），每个切片写一个 `<slice_id>.npz`。数组定义见
[`SPEC.md`](SPEC.md)：形状、dtype、以米为单位的相机系、关节顺序和有效性语义。

| 赛道 | 数组 |
|:---|:---|
| 手部 | `hand_joints` `(T, 2, 21, 3)`、`hand_valid` `(T, 2)` |
| 手–物 | 两个手部数组，加 `object_vertices` `(V, 3)`、`object_faces` `(F, 3)`、`object_pose` `(T, 4, 4)`、`object_valid` `(T,)` |

预测文件夹的放置方式：每个切片一个文件（不是一个数据集一个文件），文件名与
清单里的 `slice_id` 一字不差。文件可以平铺，也可以放进任意子文件夹，比如每个
数据集一个文件夹：

```text
predictions/                                ← --predictions 指向这里
├── HOT3D/
│   ├── 001878.npz                          一个 HOT3D 切片
│   ├── 001899.npz                          另一个 HOT3D 切片
│   └── …                                   （HOT3D 共 281 个文件）
├── HOI4D/
│   ├── hoi4d__H1_C12_N39_S165_s04_T1.npz   一个 HOI4D 切片
│   ├── hoi4d__H1_C12_N49_S169_s01_T1.npz   另一个 HOI4D 切片
│   └── …                                   （HOI4D 共 133 个文件）
├── H2O/
│   ├── h2o-s1-h1-2-id01-f000000-f000149.npz   一个 H2O 切片
│   ├── h2o-s1-h1-3-id03-f000000-f000149.npz   另一个 H2O 切片
│   └── …                                   （H2O 共 60 个文件）
└── FPHA/
    ├── fpha-s-1-pour-juice-bottle-1.npz    一个 FPHA 切片
    ├── fpha-s-1-pour-juice-bottle-2.npz    另一个 FPHA 切片
    └── …                                   （FPHA 共 48 个文件）
```

- 文件名区分大小写，前导零不能丢（`001878.npz`，不是 `1878.npz`）。目录下任何
  名字对不上的 `.npz`，不管在哪一层，都会让整个目录被拒。
- 同一个切片只能出现一次：平铺一份、子文件夹里又一份会被拒
  （`DUPLICATE_PREDICTION`）。
- 每个文件的帧数 `T` 等于清单里该切片的 `frame_count`（478 个切片是 150，
  44 个 FPHA 切片是 33–144）。
- 其他类型的文件会被忽略；`manifest.json` 由打包器生成，不要自己放。你的模型
  无法恢复的切片可以不放进包里（合法的缺失预测，计零分），或通过有效性 mask 标记。

提交包始终是平铺的：不管文件原来在哪个文件夹，打包器都会复制成
`predictions/<slice_id>.npz`。

`hand_joints` 的第 1 维是 `[左, 右]`——下标 0 是左手，下标 1 是右手——评测时逐槽位配对。
FPHA 是纯右手数据集，手必须放在下标 1。把右手放在下标 0，它就没有可配对的手：在手部赛道里
该切片计零分；在手–物赛道里，两项手–物指标记为 N/A（计零），三项物体指标不受影响。
校验器会对放错位置的手给出警告（`HAND_SLOT_SIDE_MISMATCH`）。

### 5 · 校验与打包

```bash
# 1. 调试预测目录：对照清单做格式检查，不需要真值。
#    缺失的切片会被列出（合法）；无效文件和未知切片 id 会被拒。
uv run egohoir-validate-predictions \
    --predictions ./predictions \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv \
    --benchmark egohoir-v1-native-hoi

# 2. 训练数据声明：复制模板并如实填写。
#    模板带占位符，license_acknowledged 为 false；打包器拒绝未填写的声明，也绝不代填。
cp src/egohoir_eval/schemas/declaration.example.json declaration.json

# 3. 对照冻结 Source Manifest 生成 submission.zip——先校验，再对成品压缩包复验
uv run egohoir-pack \
    --predictions ./predictions \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv \
    --benchmark egohoir-v1-native-hoi \
    --method-name "my-method" --contact "me@example.org" \
    --declaration declaration.json \
    --method-version "1.0" --paper-url "https://..." --code-url "https://..." \
    --output submission.zip

# 4. 对成品压缩包再跑一遍提交包校验——与组织方使用的是同一道门
uv run egohoir-validate-submission submission.zip \
    --manifest src/egohoir_eval/datasets/manifests/source_manifest.tsv
```

提交结构为 `manifest.json` + `predictions/<slice_id>.npz`，唯一的提交协议是
`egohoir-eval.submission.v1`
（[`src/egohoir_eval/schemas/submission.schema.json`](src/egohoir_eval/schemas/submission.schema.json)）。提交渠道
由组织方开放——在真实存在之前这里不声称任何地址；本地结果也不是正式结果。

### 6 · 本地评测（可选）

不是参与步骤——正式评分在组织方进行。评测器可以在你有权使用的参考数据上运行：

```bash
# 一个预测对一个参考
uv run --group eval egohoir-evaluate prediction.npz reference.npz --output report.json

# 一个预测目录对一份参考清单（clip_id、gt_path、frames）
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest reference_manifest.jsonl --predictions ./predictions --output ./results

# 或者直接跑第 2 步的合成示例
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
```

`report.json` 是单个切片的结果，`results/summary.json` 是整个总体的分数。
片段默认一个接一个评测；`--jobs N` 用 N 个进程同时评，数字不变。`--track` 可以省略：
赛道由 benchmark id 决定，写成别的赛道会报错。评测器的随机采样由一套 seed 固定（`--seed-set`，默认 `public-v1`）；正式评分用
组织方的那一套，所以本地的逐片数字可能与正式结果有出入。这样得到的是本地结果，
不是正式结果。示例的完整走法见
[`docs/synthetic-demo.md`](docs/synthetic-demo.md)。

## ⚙️ 工作原理

```text
                        你这边                                                   组织方
──────────────────────────────────────────────────────        ─────────────────────────────────────────────
 ①  Source Manifest — 522 个切片
     src/egohoir_eval/datasets/manifests/source_manifest.tsv
                     │
                     │  egohoir-prepare · egohoir-verify
                     ▼
 ②  clips/<slice_id>/ — RGB，至多 150 帧
                     │
                     │  你的模型
                     ▼
 ③  predictions/<slice_id>.npz — 手（+ 物体网格与位姿）
                     │
                     │  egohoir-validate-predictions · egohoir-pack
                     ▼
 ④  submission.zip ──────────────────────────────────▶         ⑤  egohoir-validate-submission
                                                               │  egohoir-evaluate-benchmark
                                                               │  对照基准真值
                                                               ▼
                                                                                正式成绩
```

你这一边到 `submission.zip` 为止。从提交包门开始，一切都对照基准真值进行，而真值
从不随仓库发布。在本地，你可以用自己有权使用的参考数据运行同一个评测器；这样
得到的是本地结果，不是正式结果。

## 📚 文档

本页是中文的快速入口。技术规范以英文文档为准，此处不重复维护：

| 📖&nbsp;文档 | 定义了什么 |
|:---|:---|
| [`SPEC.md`](SPEC.md) | 赛道、预测文件及其约定、两条赛道各评什么、提交包——参与者需要遵守的公约 |
| [`PROTOCOL.md`](PROTOCOL.md) | 参与协议：角色、赛道、数据、提交、训练数据声明、报告、取消资格、版本 |
| [`docs/datasets.md`](docs/datasets.md) · [`docs/datasets_cn.md`](docs/datasets_cn.md) | 四个源数据集的获取、输出模式、校验、故障排查 |
| [`docs/synthetic-demo.md`](docs/synthetic-demo.md) | 程序化合成示例：生成、校验、打包、评测 |
| [`PUBLIC_INTERFACE.md`](PUBLIC_INTERFACE.md) | 接口索引，面向集成者——只指向定义 |
| [`src/egohoir_eval/schemas/`](src/egohoir_eval/schemas/) | 提交清单与结果报告的 schema 及示例 |

## 🗂️ 仓库结构

```text
.
├── src/egohoir_eval/       工具包，一个包
│   ├── datasets/           切片名册（manifests/source_manifest.tsv）与数据工具
│   │   └── adapters/       每个源数据集一个适配器
│   ├── tools/              validate_predictions.py · pack_submission.py · validate_submission.py
│   ├── eval/               评测器的数值核心
│   ├── evaluate.py         一个预测对一个参考
│   ├── evaluate_benchmark.py  一个总体对一份参考清单——评分入口
│   ├── example/synthetic/  程序化合成示例
│   ├── schemas/            提交清单与结果报告的 schema
│   └── seeds/              公开的那一套 seed
├── docs/                   数据指南与合成示例的走法
└── tests/
```

`uv run` 的命令就是 [`pyproject.toml`](pyproject.toml) 里的 `[project.scripts]`，
包的每个入口一条。

## 📄 引用与许可

MIT 许可（[`LICENSE`](LICENSE)）只覆盖本工具包的代码。四个源数据集及其附带的全部内容仍适用
各自的许可与使用条款（见 [`docs/datasets_cn.md`](docs/datasets_cn.md) 第 2 节）；
本仓库不再分发任何第三方数据集资产。引用记录见
[`CITATION.cff`](CITATION.cff)。

基准论文：[*EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from
Egocentric Video*](https://arxiv.org/abs/2612.20864)。

如果你使用 EgoHOIR 或 egohoir-eval，请引用论文：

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

机器可读的引用元数据见 [`CITATION.cff`](CITATION.cff)。
