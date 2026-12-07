# DAVIS60：FateZero / C-BDIA 8 帧编辑实验包

60 个不同 DAVIS 源视频，每个只有一个目标编辑任务。style、object、attribute、background 各 15 条；共 480 张原始 JPEG 和 60 份 YAML。整理日期：2026-12-06。

这是新整理的 DAVIS 编辑子集，沿用 FateZero 配置格式和注意力编辑机制；不是 FateZero 原论文的官方 60 条测试集，也不是已生成的编辑结果。源/目标提示词经过人工编写和画面核对。默认参数是尚未调优的起点，不保证所有编辑成功。

## 内容与编号

| 类别 | 编号 | 任务含义 | 示例 |
|---|---|---|---|
| style | 001–015 | 全局画风 | 水彩、油画、卡通、铅笔素描 |
| object | 016–030 | 替换物体类别 | 熊→老虎、吉普车→卡车、狗→狼 |
| attribute | 031–045 | 保持类别，修改颜色或外观 | 白衣→蓝衣、蓝婴儿车→红色 |
| background | 046–060 | 修改场景、天空或背景内容 | 森林→沙漠、城市→竹林 |

- `tasks.csv`：可用 Excel 打开的 60 条任务清单，包含源提示、目标提示、中文编辑说明和配置路径。
- `manifest.json`：原视频总帧数、抽帧起点、原始帧号、裁剪参数、每张输入 SHA256。
- `config/<category>/*.yaml`：60 份完整 FateZero 配置。
- `data/<sequence>/00000.jpg … 00007.jpg`：实际输入帧，不是下载占位文件。
- `gallery.html`：解压后用浏览器查看 60 条任务的 8 帧、提示词和 YAML 链接。
- `preview/`：每条视频 8 帧预览和四类总览。
- `scripts/run_suite.py` / `run_one.py`：对接用户 2026-12-06 C-BDIA 代码的运行入口；不下载模型。
- `scripts/install_fatezero.py`：安装数据和 YAML 到现有 FateZero 仓库。
- `scripts/validate.py`：验证数据与配置；`validation_report.json` 为本次通过的检查记录。
- `scripts/rebuild.py`：从官方 DAVIS 压缩包重建相同输入与 YAML。
- `docs/`：数据来源、原始授权说明、上游视频来源、默认参数和代码兼容记录。

## 输入与公平比较协议

1. 使用 DAVIS 2017 TrainVal 480p 官方视频序列。`davis_split` 保留原始 train/val 标记；这里没有训练，不将它们称为学习任务的训练/测试划分。
2. 每条序列总帧数为 N，取起点 `floor((N-8)/2)` 后连续 8 帧；不是整条视频均匀抽样，8 帧也不代表 8 秒。原始帧号记录在 manifest。
3. 包内 JPEG 保留官方原始字节。模型通过标准 FateZero 的 `offset_crop → short_size_scale → center_crop` 得到 **8×3×512×512** 输入。
4. 为尽量保留主体，使用所选 8 帧的 DAVIS 前景标注并集，离线确定同一个固定正方形裁剪窗口。该窗口写入 YAML 的 `offset`。标注不提供给生成模型、不随帧追踪；这属于本集合的预处理，不是 FateZero 官方默认零 offset。预览采用相同几何裁剪和 PIL 缩放，仅供查看；实际模型缩放由 FateZero/PyTorch 完成。
5. 所有方法共享同一帧组、裁剪、源/目标提示、CFG=7.5、seed=0、SD1.4 底座。默认 T=50、BDIA γ=0.5；缓存只用于重建/编辑，反演缓存关闭。反演步数等于指定采样步数。
6. object 类也使用统一 SD1.4，以便比较加速算法；FateZero 原论文部分形状编辑使用逐视频 Tune-A-Video 权重，因此不能声称复现了那部分原论文设置。大形状替换可作为困难样例，失败时也应如实记录。
7. background 类使用目标提示和较低的注意力保留比例，不能保证前景完全不变。若要证明前景保留，应另做前景区域指标。
8. `car-turn` 曾用于你之前的调试，且本集合可查看后调参，因此不能把全部 60 条直接称作从未使用过的盲测集。正式结论应冻结配置，在独立视频上调参，报告完整任务清单、每类均值和按视频统计的波动；同一视频 8 帧不能算 8 个独立视频样本。

## 先验证数据

在解压目录运行，轻量校验仅依赖 Pillow 和 PyYAML：

```bash
python -m pip install Pillow PyYAML
python scripts/validate.py
```

## 用原版 FateZero 运行 YAML

先将数据和配置安装到现有仓库。遇到同名不同内容文件会停止，不覆盖：

```bash
python scripts/install_fatezero.py --repo /workspace/C-BDIA
cd /workspace/C-BDIA
CUDA_VISIBLE_DEVICES=0 python test_fatezero.py --config config/davis60_8f/style/001_style_boxing-fisheye.yaml
```

YAML 的 `pretrained_model_path` 默认为 `./ckpt/stable-diffusion-v1-4`，需要已有本地模型。每份配置包含源提示重建和一个目标提示编辑。`test_pipeline_config.target` 指向 DDIM FateZero 管线；这些 YAML 本身不启用 C-BDIA 缓存。若仓库已修改 `test_fatezero.py`，行为以实际代码为准。要明确选择 DDIM/BDIA/缓存模式，使用下一节入口。

## 用现有 C-BDIA 运行

在解压目录执行；下面 `/workspace/C-BDIA` 和 `/workspace/models/stable-diffusion-v1-4` 替换为真实路径。使用之前已能运行的 C-BDIA 环境（PyTorch、Diffusers、xFormers、Accelerate 等），不要用只有 Pillow 的校验环境启动推理。

只打印完整的 60 条命令，不启动 GPU：

```bash
python scripts/run_suite.py --repo /workspace/C-BDIA --model /workspace/models/stable-diffusion-v1-4 --output /workspace/results_davis60 --method cbdia --steps 50 --cache-threshold 0.14
```

先跑一个已有吉普车任务（本包为中间 8 帧，和之前保存的吉普车输入不保证相同）：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_suite.py --repo /workspace/C-BDIA --model /workspace/models/stable-diffusion-v1-4 --output /workspace/results_davis60 --method cbdia --steps 50 --cache-threshold 0.14 --task car-turn --execute
```

运行全部 60 个任务，串行执行：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_suite.py --repo /workspace/C-BDIA --model /workspace/models/stable-diffusion-v1-4 --output /workspace/results_davis60 --method cbdia --steps 50 --cache-threshold 0.14 --execute
```

只运行某类可加 `--category style`（或 object / attribute / background）。换随机种子可加 `--seed 1`。脚本默认打印计划，只有加 `--execute` 才运行。

| CLI 方法 | 采样器 | 采样缓存 | 例子 |
|---|---|---|---|
| `--method ddim` | DDIM | 关闭 | T=50 无缓存基线 |
| `--method bdia` | BDIA，默认 γ=0.5 | 关闭 | T=50 无缓存 BDIA |
| `--method cddim --cache-threshold 0.14` | DDIM | 开启 | 缓存 DDIM 对照 |
| `--method cbdia --cache-threshold 0.14` | BDIA | 开启 | C-BDIA |

阈值可使用之前的 0.054、0.07、0.14、0.3。默认完整基线加四个 C-BDIA 阈值是 6×60=360 次任务；如果再加入四个缓存 DDIM 对照则为 10×60=600 次任务。每次任务包括反演、重建和编辑，不能把一次编辑延迟直接当作完整耗时。

## 运行记录与当前验证范围

- 单任务生成输入、重建、编辑 GIF/MP4/PNG（由现有仓库导出函数负责）、有效配置、输入/代码哈希、时延、GPU 信息、完整 UNet 调用数和实际缓存命中表。
- 成功任务写入 `result.json`。只有设置和输入哈希一致时可跳过已有结果；半成品目录需自行保留/改名后重试，脚本不删除旧结果。
- 临时反演注意力按任务写盘，完成后清理；单步读缓存降低内存需求。保留逐步 latent 诊断需在 `run_one.py` 命令中加 `--save-diagnostics`。
- 缓存实现沿用你的 Dec-6 `bdia_cache.py`，包含既有输出残差外推，不应直接称为未修改的官方 TeaCache。
- 运行入口检查 Dec-6 scheduler 修正是否存在；不修改仓库。BDIAState 的既有 981 反演边界保留，没有在这里重新推导或修复它。
- **已验证**：60 个唯一源视频、每类 15 条、480 帧可读及哈希、60 YAML 可解析、帧号顺序、正方形裁剪、提示词/注意力词一致性、object replacement 词数一致、Python 编译、批量命令和单任务 dry-run。已查看全部 60 条的 8 帧预览。
- **未验证**：当前机器没有 GPU 推理环境；本包没有运行 60 条生成实验。新 object/background 设置和新的批量入口仍需在你的 GPU 环境做每类一条的冒烟运行。静态检查通过不等于编辑质量或 GPU 兼容性已经通过。
- 本包不包含模型、完整 DAVIS 数据集或 C-BDIA 仓库副本。需要原来的仓库及模型目录。

## 来源与引用

- DAVIS 下载页：https://davischallenge.org/davis2017/code.html
- 官方下载：https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
- FateZero：https://github.com/ChenyangQiQi/FateZero
- FateZero 论文：https://openaccess.thecvf.com/content/ICCV2023/papers/QI_FateZero_Fusing_Attentions_for_Zero-shot_Text-based_Video_Editing_ICCV_2023_paper.pdf
- 用户代码依据：`CBDIA_cache_T50_20261206_results_code.zip` 中 `source-and-inputs.tar.gz` 和 `run_cached_bdia.py`。兼容代码文件哈希见 `docs/compatible_source_sha256.json`。

引用 DAVIS 2016、DAVIS 2017 和 FateZero，保留 `docs/DAVIS_README.md` 与 `docs/DAVIS_SOURCES.md`。原始数据包的授权说明与每个视频来源一并保留；此整理包不替换其原始条款。新提示词、脚本和编排可用于你的研究；不包含模型权重。
