<h1 align="center">✋ EgoHOIR</h1>

<h3 align="center">egohoir-eval — EgoHOIR 手–物基准的官方工具包</h3>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20864"><img src="https://img.shields.io/badge/paper-arXiv%3A2612.20864-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://egohoir.github.io/"><img src="https://img.shields.io/badge/project-page-brightgreen?logo=googlechrome&logoColor=white" alt="Project Page"></a>
</p>

<p align="center">
  <img src="docs/assets/teaser.jpg" alt="EgoHOIR 总览：第一人称 RGB 视频与物体名称输入，输出手–物交互轨迹，在 HOT3D、HOI4D、H2O、FPHA 的 522 个切片上评测。" width="100%">
</p>

**TL;DR** — 我们提出了 **EgoHOIR**：一个面向第一人称视频三维手–物交互恢复的基准，固定 522 个切片、两条赛道与统一评分，并提供从数据准备、预测校验、提交打包到公开评测的完整工具链。

## 🎯 赛道与数据

| 赛道 | 你拿到 | 你预测 |
|:---|:---|:---|
| ✋&nbsp;**手部**<br>`egohoir-v1-native-hand` | 第一人称 RGB 视频 | 每帧的手部关节 |
| ✋🧊&nbsp;**手–物**<br>`egohoir-v1-native-hoi` | 第一人称 RGB 视频 + 官方物体名 | 每帧的双手 + 物体网格 + 物体位姿 |

两条赛道都在同样的 522 个切片上评分；方法没能恢复的切片计零分。手部赛道上每个切片按被标注的手帧数计权，`results/summary.json` 还给出全部有效手帧上的平均 `hand_frame_mean_m`。指标定义见 [`docs/spec.md`](docs/spec.md)。

**数据。** 522 个切片，每个至多 150 帧（共 75,391 帧），来自四个公开数据集，全部列在名册
[`src/egohoir_eval/datasets/manifests/source_manifest.tsv`](src/egohoir_eval/datasets/manifests/source_manifest.tsv)
里——获取数据和校验预测都用这一个文件。不提供任何真值几何、mask、内参或深度。参与规则见 [`docs/protocol.md`](docs/protocol.md)。

| 数据集 | 切片 | 视频流 | 分辨率 | fps | 获取方式 |
|:---|---:|:---|:---|---:|:---|
| HOT3D | 281 | Aria RGB `214-1` | 1408×1408 | 30 | 自动下载 |
| HOI4D | 133 | `camera1` | 1920×1080 | 15 | [官网](https://hoi4d.github.io/) |
| H2O | 60 | 第一人称 `cam4` | 1280×720 | 30 | [注册](https://h2odataset.ethz.ch/) |
| FPHA | 48 | RealSense SR300 彩色 | 1920×1080 | 30 | [申请表](https://github.com/guiggh/hand_pose_action) |
| **合计** | **522** | | | | 详解：[`docs/datasets_cn.md`](docs/datasets_cn.md) |

## 🚀 快速开始

### 1 · 安装

两种环境都由 uv 在仓库目录里建：

```bash
uv sync --locked              # 基础：准备数据、校验预测、生成并检查提交包
uv sync --locked --group eval # 评测：egohoir-evaluate、egohoir-evaluate-benchmark（已含基础的包）
```

下文的命令都在仓库目录里以 `uv run <命令>` 运行；评测命令自己带 `--group eval`。安装 uv：macOS/Linux 用 `curl -LsSf https://astral.sh/uv/install.sh | sh`，Windows 用 `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`，也可以用 `pip install uv` 或 `brew install uv`。

系统依赖：PATH 上需要 `ffmpeg` 与 `ffprobe`（`apt-get install ffmpeg`；macOS 用 `brew install ffmpeg`）；除 HOT3D 与 FPHA 的 `--format frames`（逐字节拷贝官方帧）外，所有构建步骤都需要它们；`egohoir-verify` 始终需要 `ffprobe`。

测试：先 `uv sync --locked --group eval --group test`，再 `uv run pytest -q`（`EGOHOIR_REQUIRE_FFMPEG=1` 会把缺失 ffmpeg 时的跳过改为失败）。

### 2 · 不装数据，先把全流程走一遍

固定种子的合成示例在基础环境（只要 `numpy`）里走完整流程：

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

三道检查都以 `"status": "PASS"` 结束。训练数据声明模板带占位符且 `license_acknowledged` 为 false，打包器拒绝未填写的声明。合成参考不是基准真值，在它上面跑出的结果不是正式结果。

### 3 · 准备数据

```bash
uv run egohoir-prepare --plan                             # 看需要什么；不下载、不构建
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data                 # 校验你构建出来的数据
uv run egohoir-verify --root egohoir-data --dataset fpha  # 只查一个数据集
```

HOT3D 自动下载；HOI4D、H2O、FPHA 需你通过官方渠道（注册或申请表）自行获取并接受各自的许可，放到 `sources/<名字>/`。输出模式、磁盘与时间、故障排查见 [`docs/datasets_cn.md`](docs/datasets_cn.md)。只有 522 个切片齐全时 `egohoir-verify` 才报 `full_dataset_verified`。

### 4 · 运行你的模型

在你的赛道的切片上运行模型（手部：只有 RGB；手–物：RGB + 清单的 `object_prompt` 列），每个切片写一个 `<slice_id>.npz`；形状、dtype、单位与有效性语义见 [`docs/spec.md`](docs/spec.md)。

| 赛道 | 数组 |
|:---|:---|
| 手部 | `hand_joints` `(T, 2, 21, 3)`、`hand_valid` `(T, 2)` |
| 手–物 | 两个手部数组，加 `object_vertices` `(V, 3)`、`object_faces` `(F, 3)`、`object_pose` `(T, 4, 4)`、`object_valid` `(T,)` |

**预测文件夹。** 每个切片一个文件，文件名与清单里的 `slice_id` 一字不差（区分大小写、保留前导零）；文件可以平铺，也可以放进任意子文件夹。提交包始终平铺为 `predictions/<slice_id>.npz`。

```text
predictions/              ← --predictions 指向这里
├── 001878.npz            顶层的一个切片
└── HOT3D/001899.npz      或放在子文件夹里
```

- 目录下任何多出来的或重复的 `.npz` 都会被拒（重复切片报 `DUPLICATE_PREDICTION`）。
- `T` 必须等于清单里该切片的 `frame_count`（478 个切片是 150，44 个 FPHA 切片是 33–144）。
- 模型无法恢复的切片可以不放进包里（合法的缺失预测，计零分），或通过有效性 mask 标记；其他类型的文件会被忽略，`manifest.json` 由打包器生成，不要自己放。

`hand_joints` 第 1 维是 `[左, 右]`，逐槽位配对；FPHA 只有右手，手必须放在下标 1。右手放在下标 0 会没有可配对的手（手部赛道：该切片计零分；手–物赛道：两项手–物指标记为 N/A 计零，三项物体指标不受影响；校验器给出 `HAND_SLOT_SIDE_MISMATCH` 警告）。

### 5 · 校验与打包

打包器会自己先校验预测；文件被拒时再用校验器单独检查。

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

# 3. 对照 Source Manifest 生成 submission.zip——先校验，再对成品压缩包复验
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

提交结构为 `manifest.json` + `predictions/<slice_id>.npz`，唯一协议是 `egohoir-eval.submission.v1`（[`src/egohoir_eval/schemas/submission.schema.json`](src/egohoir_eval/schemas/submission.schema.json)）。提交渠道由组织方开放；本地结果不是正式结果。

### 6 · 本地评测（可选）

正式评分在组织方进行；本地可以在自己有权使用的参考数据上运行评测器：

```bash
# 一个预测对一个参考
uv run --group eval egohoir-evaluate prediction.npz reference.npz --output report.json

# 一个预测目录对一份参考清单（clip_id、gt_path、frames）
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest reference_manifest.jsonl --predictions ./predictions --output ./results

# 或者直接跑第 2 步的合成示例
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
```

`report.json` 是单个切片的结果，`results/summary.json` 是整个总体的分数。`--jobs N` 用 N 个进程并行（数字不变）；`--track` 可省略，且必须与 benchmark id 一致。随机采样由 `--seed-set`（默认 `public-v1`）固定；正式评分用组织方的那一套，本地逐片数字可能不同。本地结果不是正式结果。完整走法见 [`docs/synthetic-demo.md`](docs/synthetic-demo.md)。

## ⚙️ 工作原理

<p align="center">
  <img src="docs/assets/method.jpg" alt="EgoHOIR 评测流程：RGB 视频与物体名称生成手部关节、物体网格和逐帧物体位姿，经过配准、几何门与手部、物体、交互三项评分。" width="100%">
</p>

你这一边到 `submission.zip` 为止；从提交包门开始，一切对照基准真值进行，而真值从不随仓库发布。本地可以在自己有权使用的参考数据上运行同一个评测器——得到的是本地结果，不是正式结果。

## 📚 文档

本页是中文的快速入口。技术规范以英文文档为准，此处不重复维护：

| 📖&nbsp;文档 | 定义了什么 |
|:---|:---|
| [`docs/spec.md`](docs/spec.md) | 赛道、预测文件与约定、评分、提交包 |
| [`docs/protocol.md`](docs/protocol.md) | 参与规则、报告、版本 |
| [`docs/datasets.md`](docs/datasets.md) · [`docs/datasets_cn.md`](docs/datasets_cn.md) | 四个源数据集的获取与校验 |
| [`docs/synthetic-demo.md`](docs/synthetic-demo.md) | 合成示例走法 |
| [`docs/public-interface.md`](docs/public-interface.md) | 接口索引 |
| [`src/egohoir_eval/schemas/`](src/egohoir_eval/schemas/) | 提交与结果 schema 及示例 |

## 🗂️ 仓库结构

```text
.
├── src/egohoir_eval/           工具包，一个包
│   ├── datasets/               切片名册（manifests/source_manifest.tsv）与数据工具
│   │   └── adapters/           每个源数据集一个适配器
│   ├── tools/                  validate_predictions.py · pack_submission.py · validate_submission.py
│   ├── eval/                   评测器的数值核心
│   ├── evaluate.py             一个预测对一个参考
│   ├── evaluate_benchmark.py   一个总体对一份参考清单——评分入口
│   ├── example/synthetic/      程序化合成示例
│   ├── schemas/                提交清单与结果报告的 schema
│   └── seeds/                  公开的那一套 seed
├── docs/                       规范、协议、数据指南与合成示例
│   ├── assets/                 示意图与评测流程图
│   ├── spec.md                 预测与提交规范
│   ├── protocol.md             参与规则与评测协议
│   ├── public-interface.md     接口索引，面向集成者
│   ├── datasets.md             数据指南
│   ├── datasets_cn.md          数据指南（中文）
│   └── synthetic-demo.md       合成示例的走法
└── tests/
```

`uv run` 的命令就是 [`pyproject.toml`](pyproject.toml) 里的 `[project.scripts]`，包
的每个入口一条。

## 📄 引用与许可

MIT 许可（[`LICENSE`](LICENSE)）只覆盖本工具包的代码；四个源数据集及其附带内容仍适用各自的许可与使用条款（见 [`docs/datasets_cn.md`](docs/datasets_cn.md) 第 2 节）。本仓库不分发任何第三方数据集资产。引用记录见 [`CITATION.cff`](CITATION.cff)；基准论文：[*EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video*](https://arxiv.org/abs/2612.20864)。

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
