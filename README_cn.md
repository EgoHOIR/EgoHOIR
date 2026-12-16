<h1 align="center">✋ EgoHOIR</h1>

<h3 align="center">egohoir-eval — EgoHOIR 手–物基准的官方工具包</h3>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20864"><img src="https://img.shields.io/badge/paper-arXiv%3A2612.20864-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://egohoir.github.io/"><img src="https://img.shields.io/badge/project-page-brightgreen?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://egohoir.github.io/submit.html"><img src="https://img.shields.io/badge/submit-blue?logo=googleforms&logoColor=white" alt="Submit"></a>
</p>

<p align="center">
  <img src="docs/assets/teaser.jpg" alt="EgoHOIR 总览：第一人称 RGB 视频与物体名称输入，输出手–物交互轨迹，在 HOT3D、HOI4D、H2O、FPHA 的 522 个切片上评测。" width="100%">
</p>

**TL;DR** — 我们提出了 **EgoHOIR**：一个面向第一人称视频三维手–物交互恢复的基准，固定 522 个切片、两条赛道与统一评分，并提供从数据准备、预测校验、提交打包到公开评测的完整工具链。

## 🎯 赛道与数据

| 赛道 | 输入 | 预测 |
|:---|:---|:---|
| ✋&nbsp;**手部**<br>`egohoir-v1-native-hand` | 第一人称 RGB 视频 | 每帧的手部关节 |
| ✋🧊&nbsp;**手–物**<br>`egohoir-v1-native-hoi` | 第一人称 RGB 视频 + 官方物体名 | 每帧的双手 + 物体网格 + 物体位姿 |

| 数据集 | 切片 | 视频流 | 分辨率 | fps | 获取方式 |
|:---|---:|:---|:---|---:|:---|
| HOT3D | 281 | Aria RGB `214-1` | 1408×1408 | 30 | 自动下载 |
| HOI4D | 133 | `camera1` | 1920×1080 | 15 | [官网](https://hoi4d.github.io/) |
| H2O | 60 | 第一人称 `cam4` | 1280×720 | 30 | [注册](https://h2odataset.ethz.ch/) |
| FPHA | 48 | RealSense SR300 彩色 | 1920×1080 | 30 | [申请表](https://github.com/guiggh/hand_pose_action) |
| **合计** | **522** | | | | 详解：[`docs/datasets_cn.md`](docs/datasets_cn.md) |

## 🚀 快速开始

### 1 · 安装

两种环境均由 uv 在仓库根目录中创建：

```bash
uv sync --locked              # 基础：准备数据、校验预测、生成并检查提交包
uv sync --locked --group eval # 评测：egohoir-evaluate、egohoir-evaluate-benchmark（已含基础的包）
```

- **安装 uv**：macOS/Linux 用 `curl -LsSf https://astral.sh/uv/install.sh | sh`，Windows 用 `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`，也可以用 `pip install uv` 或 `brew install uv`。
- **运行命令**：下文的命令都在仓库根目录以 `uv run <命令>` 运行；评测命令自带 `--group eval`。
- **系统依赖**：PATH 上需要 `ffmpeg` 与 `ffprobe`（Debian/Ubuntu 用 `apt-get install ffmpeg`；macOS 用 `brew install ffmpeg`）。除 HOT3D 与 FPHA 的 `--format frames`（逐字节拷贝官方帧）外，所有构建步骤都需要这两个程序；`egohoir-verify` 始终需要 `ffprobe`。
- **运行测试**：先执行 `uv sync --locked --group eval --group test`，再执行 `uv run pytest -q`；设置 `EGOHOIR_REQUIRE_FFMPEG=1` 时，缺失 `ffmpeg` 导致的跳过会改为失败。

### 2 · 用合成示例走通完整流程

合成示例使用固定种子、不依赖基准数据，可在基础环境（仅需 `numpy`）中走通完整流程：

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

三道检查均以 `"status": "PASS"` 结束。训练数据声明模板包含占位符，且 `license_acknowledged` 为 false；打包器会拒绝未填写的声明。合成参考不是基准真值，基于该参考得到的结果不是正式结果。

### 3 · 准备数据

```bash
uv run egohoir-prepare --plan                             # 看需要什么；不下载、不构建
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data                 # 校验构建出的数据
uv run egohoir-verify --root egohoir-data --dataset fpha  # 只查一个数据集
```

HOT3D 自动下载。HOI4D、H2O、FPHA 需通过官方渠道（注册或申请表）获取，并在遵守各自许可的前提下放到 `sources/<名字>/`。输出模式、磁盘与时间及故障排查见 [`docs/datasets_cn.md`](docs/datasets_cn.md)。仅当 522 个切片齐全时，`egohoir-verify` 才报告 `full_dataset_verified`。

### 4 · 运行模型

在对应赛道的切片上运行模型（手部：仅 RGB；手–物：RGB 加清单的 `object_prompt` 列），每个切片写一个 `<slice_id>.npz`。数组、形状、单位与有效性语义见 [`docs/spec.md`](docs/spec.md)。

| 赛道 | 数组 |
|:---|:---|
| 手部 | `hand_joints` `(T, 2, 21, 3)`、`hand_valid` `(T, 2)` |
| 手–物 | 两个手部数组，加 `object_vertices` `(V, 3)`、`object_faces` `(F, 3)`、`object_pose` `(T, 4, 4)`、`object_valid` `(T,)` |

**预测文件夹。** 每个切片一个文件，文件名与清单里的 `slice_id` 完全一致（区分大小写，保留前导零）。文件可以放在顶层目录，也可以放入任意子文件夹。提交包中的文件始终平铺为 `predictions/<slice_id>.npz`。

```text
predictions/              ← --predictions 指向这里
├── 001878.npz            顶层的一个切片
└── HOT3D/001899.npz      或放在子文件夹里
```

- 目录下任何多余的或重复的 `.npz` 都会被拒绝；重复切片报告 `DUPLICATE_PREDICTION`。
- `T` 必须等于清单里该切片的 `frame_count`（478 个切片是 150，44 个 FPHA 切片是 33–144）。
- 模型无法恢复的切片可以省略（合法的缺失预测，计零分），或通过有效性 mask 标记；其他类型的文件会被忽略，`manifest.json` 由打包器生成，无需手动添加。

`hand_joints` 第 1 维为 `[左, 右]`，评测时按槽位逐一配对。FPHA 仅含右手，必须放在下标 1。右手放在下标 0 时将没有可配对的手：手部赛道中该切片计零分；手–物赛道中两项手–物指标记为 N/A（计零），三项物体指标不受影响。校验器会给出 `HAND_SLOT_SIDE_MISMATCH` 警告。

### 5 · 校验与打包

打包器会自动校验预测；如需单独检查被拒绝的文件，可使用独立校验器。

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

生成的 ZIP 包含 `manifest.json` 与 `predictions/<slice_id>.npz`，唯一提交协议为 `egohoir-eval.submission.v1`（[`src/egohoir_eval/schemas/submission.schema.json`](src/egohoir_eval/schemas/submission.schema.json)）。本地结果不是正式结果。

### 6 · 本地评测（可选）

正式评分由组织方执行。本地可在参与者有权使用的参考数据上运行评测器：

```bash
# 一个预测对一个参考
uv run --group eval egohoir-evaluate prediction.npz reference.npz --output report.json

# 一个预测目录对一份参考清单（clip_id、gt_path、frames）
uv run --group eval egohoir-evaluate-benchmark --benchmark egohoir-v1-native-hoi \
    --manifest reference_manifest.jsonl --predictions ./predictions --output ./results

# 或者直接跑第 2 步的合成示例
uv run --group eval egohoir-evaluate $D/syn/prediction.npz $D/syn/ground_truth.npz --output $D/report.json
```

## ⚙️ 工作原理

<p align="center">
  <img src="docs/assets/method.jpg" alt="EgoHOIR 评测流程：RGB 视频与物体名称生成手部关节、物体网格和逐帧物体位姿，经过配准、几何门与手部、物体、交互三项评分。" width="100%">
</p>

参与方一侧的工作到 `submission.zip` 为止；自提交包闸门起，评测均对照基准真值进行，基准真值不随本仓库分发。同一评测器可在本地对参与者有权使用的参考数据运行，所得结果为本地结果，不是正式结果。

## 📚 文档

| 📖&nbsp;文档 | 定义了什么 |
|:---|:---|
| [`docs/spec.md`](docs/spec.md) | 预测格式、约定、评分与提交包 |
| [`docs/protocol.md`](docs/protocol.md) | 参与规则、报告与版本说明 |
| [`docs/datasets.md`](docs/datasets.md) · [`docs/datasets_cn.md`](docs/datasets_cn.md) | 四个源数据集的获取与校验 |
| [`docs/synthetic-demo.md`](docs/synthetic-demo.md) | 合成示例流程 |
| [`docs/public-interface.md`](docs/public-interface.md) | 面向集成者的接口索引 |
| [`src/egohoir_eval/schemas/`](src/egohoir_eval/schemas/) | 提交与结果 schema 及示例 |

## 🗂️ 仓库结构

```text
.
├── src/egohoir_eval/           工具包（单一包）
│   ├── datasets/               切片名册（manifests/source_manifest.tsv）与数据工具
│   │   └── adapters/           每个源数据集一个适配器
│   ├── tools/                  validate_predictions.py · pack_submission.py · validate_submission.py
│   ├── eval/                   评测器的数值核心
│   ├── evaluate.py             一个预测对一个参考
│   ├── evaluate_benchmark.py   一个总体对一份参考清单——评分入口
│   ├── example/synthetic/      程序化合成示例
│   ├── schemas/                提交清单与结果报告的 schema
│   └── seeds/                  公开 seed 集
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

## 📄 引用与许可

MIT 许可（[`LICENSE`](LICENSE)）只覆盖本工具包的代码；四个源数据集及其附带内容仍适用各自的许可与使用条款（见 [`docs/datasets_cn.md`](docs/datasets_cn.md) 第 2 节）。本仓库不分发任何第三方数据集资产。

基准论文：[*EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video*](https://arxiv.org/abs/2612.20864)。使用 EgoHOIR 或 egohoir-eval 时，请引用它：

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
