[![Language: English](https://img.shields.io/badge/lang-English-blue?style=for-the-badge)](datasets.md)
[![语言：中文](https://img.shields.io/badge/lang-中文-2ea44f?style=for-the-badge)](datasets_cn.md)

# EgoHOIR 数据集工具包（中文指南）

从四个公开源数据集准备 EgoHOIR v1 的基准输入：522 段自视角 RGB 切片，每段至多
150 帧。本工具包**不再分发**任何源媒体——所有数据都由你从官方渠道获取，并在你
本人接受各自许可的前提下使用；只有评测真值留在组织方。

本页是获取数据的中文速查。完整说明（各种目录布局、全部报错与处理、下载与断点
续传细节）以英文指南 [`docs/datasets.md`](datasets.md) 为准。

## 1. 清单与规模

权威名单是冻结的
[`source_manifest.tsv`](../src/egohoir_eval/datasets/manifests/source_manifest.tsv)（数据 v1，
2026-12-03 冻结，由文件 sha256 标识）。获取切片和校验预测都用它，不需要第二份名单。

| 数据集 | 切片数 | 源流 | 分辨率 · fps | 帧窗口 |
|---|---:|---|---|---|
| HOT3D | 281 | Aria RGB `214-1`（原始鱼眼图像，未做校正） | 1408×1408 · 30 | 官方 clip tar 的成员序号 |
| HOI4D | 133 | `camera1`（`align_rgb/image.mp4`） | 1920×1080 · 15 | 官方视频的帧索引（14 段从非零帧开始） |
| H2O | 60 | 自视角 `cam4` | 1280×720 · 30 | 官方 cam4 帧序列的帧索引 |
| FPHA | 48 | RealSense SR300 彩色流 | 1920×1080 · 30 | take 的彩色帧索引 |

**FPHA 是纯右手数据集**（画面为自然方向，未做镜像）：每个切片只有右手，应放在
`hand_joints` 的下标 1（第 1 维为 `[左, 右]`，评测时逐槽位配对）。其余三个数据集
为双手录制。

合计 522 段 / 75,391 帧。每个切片按其原生流发布：准备过程不做任何 resize、
crop、旋转或校正。

## 2. 来源与许可

| 数据集 | 官方入口 | 获取方式 | 许可 |
|---|---|---|---|
| HOT3D | [huggingface.co/datasets/bop-benchmark/hot3d](https://huggingface.co/datasets/bop-benchmark/hot3d)（clips）· [facebookresearch.github.io/hot3d](https://facebookresearch.github.io/hot3d/) | 工具自动下载（公开仓库） | [HOT3D 数据集许可协议](https://www.projectaria.com/datasets/hot3d/license/)：序列数据（本基准只用其中的 RGB 切片）CC BY-SA；手部标注 CC BY-NC-SA；三维物体模型 CC BY-SA，不得销售 |
| HOI4D | [hoi4d.github.io](https://hoi4d.github.io/) | 人工：下载页的 **RGB Video** 归档 | CC BY-NC 4.0——署名、非商业 |
| H2O | [h2odataset.ethz.ch](https://h2odataset.ethz.ch/) | 人工：注册，凭证邮件发送（7 天有效） | ETH Zurich 使用条款——仅限学术用途，不得商用，不得转交第三方；发表物须引用该数据集 |
| FPHA | [github.com/guiggh/hand_pose_action](https://github.com/guiggh/hand_pose_action) → 申请表 | 人工：填写申请表 | 仅限学术研究、非商业；未经作者明确许可，不得再分发、不得修改 |

H2O 与 FPHA 需要注册，是因为它们的条款要求你本人亲自接受——所以这里没有直接
链接。工具只打印官方入口，绝不代为注册、代为接受许可或代理下载。

**FPHA 条款与切片准备。** FPHA 条款把数据集仅用于学术研究，并且——除非作者明确
许可——禁止"以任何形式、部分或全部地"再分发、修改或作商业用途，同时要求引用论文。
工具只读取你自己取得的归档：`--format frames` 逐字节拷贝官方帧，默认的 `video`
模式则对一段窗口重新编码。条款没有说明在本地准备这样的切片是否属于"修改"。如果
这对你的使用有影响，请优先用 `--format frames`，并向数据集作者确认。

### 数据集致谢与引用

EgoHOIR 建立在四个公开数据集之上。使用本基准时，请引用你用到的数据集，并遵守各
数据集的许可与引用要求。以下条目取自各数据集作者发布的版本。

**HOT3D**（CVPR 2025）——项目主页 <https://facebookresearch.github.io/hot3d/>：

```bibtex
@article{banerjee2025hot3d,
  title={{HOT3D}: Hand and Object Tracking in {3D} from Egocentric Multi-View Videos},
  author={Banerjee, Prithviraj and Shkodrani, Sindi and Moulon, Pierre and Hampali, Shreyas and Han, Shangchen and Zhang, Fan and Zhang, Linguang and Fountain, Jade and Miller, Edward and Basol, Selen and Newcombe, Richard and Wang, Robert and Engel, Jakob Julian and Hodan, Tomas},
  journal={CVPR},
  year={2025}
}
```

**HOI4D**（CVPR 2022）——项目主页 <https://hoi4d.github.io/>：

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

**H2O**（ICCV 2021）——项目主页 <http://www.taeinkwon.com/projects/h2o/>：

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

**FPHA**（CVPR 2018）——数据集与代码 <https://github.com/guiggh/hand_pose_action>：

```bibtex
@inproceedings{FirstPersonAction_CVPR2018,
  title={First-Person Hand Action Benchmark with RGB-D Videos and 3D Hand Pose Annotations},
  author={Garcia-Hernando, Guillermo and Yuan, Shanxin and Baek, Seungryul and Kim, Tae-Kyun},
  booktitle = {Proceedings of Computer Vision and Pattern Recognition ({CVPR})},
  year = {2018}
}
```

## 3. 安装

- `egohoir-prepare` 与 `egohoir-verify` 只用标准库，基础环境即可：第一次 `uv run` 时自动建好
  （见根目录 README 的 "安装"），下面的命令都按这种写法给出。
- PATH 上有 `ffmpeg` 与 `ffprobe`（切窗、编码、探测）。除 HOT3D 与 FPHA 的
  `--format frames`（逐字节拷贝官方帧）外，所有构建步骤都需要它们；
  `egohoir-verify` 始终需要 `ffprobe`。缺少时 `egohoir-prepare` 把建不了的切片记为
  `EXTRACTION_FAILED`，`egohoir-verify` 打印一行说明后退出。

## 4. 快速开始

```bash
uv run egohoir-prepare --plan                       # 先看需要什么；不下载、不构建
uv run egohoir-prepare --dataset all --output egohoir-data
uv run egohoir-verify --root egohoir-data
```

构建是可续跑的：已建好的切片会跳过，中断的下载从断点继续。在三个需人工获取的
数据集到位之前，它们报 `ACCESS_REQUIRED` 属正常；只有 522 段全部就绪并通过
检查时，`egohoir-verify` 才给出 `full_dataset_verified`。

## 5. 获取数据

每个人工数据集三步：**从官方渠道下载 → 放到 `sources/<名字>/` → 运行构建
命令。** HOT3D 由工具自己下载。

| 数据集 | 下载什么 | 放到哪里 |
|---|---|---|
| HOT3D | 无需操作（281 个 clip tar，约 30.4 GB，固定版本，下载时逐文件校验 sha256；之后按官方发布的文件大小识别缓存，不再重算） | — |
| HOI4D | **RGB Video** 归档，解压后原样放置 | `sources/hoi4d/` |
| H2O | 只需 `subject1` 与 `subject3` 两个归档，解压后原样放置 | `sources/h2o/` |
| FPHA | `Subject_1/2/4/5/6.zip`（每个约 4–6 GB），zip 或解压后的 `Subject_N/` 均可 | `sources/fpha/` |

```text
sources/
├── hoi4d/                       # 解压后的 RGB Video 归档，保持原样
│   └── HOI4D_release/ZY20210800001/H1/C12/N39/S165/s04/T1/align_rgb/image.mp4
├── h2o/                         # 解压后的 subject 归档，保持原样
│   └── subject1_ego/h1/2/cam4/rgb/000000.png   # 官方 cam4 RGB 帧
└── fpha/                        # 原始 zip 和/或解压后的 Subject_N/ 目录
    ├── Subject_1.zip
    └── Subject_2/pour_milk/1/color/color_0000.jpeg
```

放在 `./sources/<数据集>/` 下会被自动识别；数据在别处时用 `--source-root`（单个
数据集）或 `--sources-json`（多个数据集，JSON 映射）指定。

**磁盘与时间。** 完整流程约需 170 GB：HOT3D 缓存约 30 GB（构建成功后可删）、
建成的切片约 7 GB、解压后的 HOI4D 约 22 GB、解压后的 H2O 约 86 GB、FPHA zip 约
22 GB（解压再多约 25 GB）。HOT3D 下载在 ≈10 MB/s 下约 50–55 分钟（网络较慢时
约 78 分钟）。

## 6. 输出与两种模式

```text
egohoir-data/
├── clips/<slice_id>/video.mp4      # 默认；或 --format frames 下的 frames/000000.<ext> …
├── clips/<slice_id>/.complete      # 构建标记（prepare 续跑与 verify 都读它）
├── native_manifest.jsonl           # 每个已建成的切片一条记录
├── preparation_report.json
└── verification_report.json
```

| | `video`（默认） | `frames` |
|---|---|---|
| 内容 | `video.mp4`，H.264（libx264、CRF 18、yuv420p），数据集 fps，源分辨率不变 | 从 `000000` 起的 `frames/%06d.<ext>`；HOT3D 与 FPHA 是官方帧的逐字节拷贝，HOI4D 与 H2O 是解码帧 |
| 像素 | 源窗口的有损重编码 | HOT3D 与 FPHA 与官方帧完全相同 |

两种模式的选帧、顺序、分辨率完全一致，只差像素级编码。`--format frames` 最接近
官方源文件（HOT3D 与 FPHA 逐字节相同）；`video` 是同一批帧的便捷形式。对转码
敏感的流程请用 `--format frames`。
`egohoir-verify` 核对存在性、可解码性、帧数、分辨率、fps、命名与清单一致，但**不**
证明像素与其他拷贝完全相同。

## 7. 常见问题

| 现象 | 原因与处理 |
|---|---|
| HOI4D / H2O / FPHA 报 `ACCESS_REQUIRED` | 人工获取尚未完成（§5）；数据放到 `sources/<名字>/` 后重跑 |
| H2O 凭证被拒 | 7 天后过期，重新注册 |
| 数据"明明在"却报 `MISSING_SOURCE` | 根目录层级不对：须包含该切片自己的 `align_rgb/image.mp4`、`cam4/rgb/` 帧目录或 `color_*.jpeg`，详见英文指南 §5 |
| HOT3D 报 `sha256 mismatch` / `corrupt cache quarantined` | 下载到的 tar 与官方 sha256 不符（下载时校验一次），或缓存里的 tar 大小与官方发布的不符。缓存文件被移为 `.corrupt` 并自动重新下载；重新下载后仍不符则重试，再失败就报错。重跑即可（可删除 `.corrupt` 文件腾空间） |
| 运行中断 | 重跑同一条命令即可：下载续传、已建好的切片跳过、残缺目录重建 |
| 磁盘写满 | 一行明确报错并退出；清理空间后重跑同一条命令 |

其余报错与更多布局说明见 [`docs/datasets.md`](datasets.md)。
