# HGamey experiments

研究步骤的代码：每个目录是一类实验的脚本（和实验版本的层）。HGamey 平台按提交号在节点上运行它们；平台本身在 [HGamey/hgamey](https://github.com/HGamey/hgamey)。

## 目录

- `selfsr/`：自研超分与插帧 A/B（BH3GEI）。`gray/` 是实验版本的灰档层，`repro.sh` 现编现用。报告在 [HGamey/docs](https://github.com/HGamey/docs) 的 `experiments/2026-10-24-selfsr`。
- `dataset/`：超分训练数据采集（方法 C）。`capture_native.sh` 在平台任务里巡航截原神原生帧并记整批元数据；`make_pairs.py` 本机把采集目录做成模拟对（QA、按段划分、清单），数据不进仓库。方案在 HGamey/docs 的 `plans/2026-10-22-agent-platform/DATASET-COLLECTION.md`。平台「数据集」页下载的帧用 `read_frame.py` 读成数组或图片（`--check` 核对 sha256，`--native` 原生自检）。交付时用 `export_compact.py` 无损转成 PNG / OpenEXR（要 `pip install OpenEXR`），每个文件读回逐位核对。
- `imgscale/`：宿主 CPU 放大方法基准（截图缩半再放大，PSNR/SSIM/耗时），纯标准库。
- `gfrc/`：厂商 G-FRC+ 对照 A/B。
- `npu_exp/`：原神 NPU 超分三臂对照（N3，BH3GEI）。层和模型取自作者机器上的 N1 产物，在别处跑要给 `--layer-so` 和 `--model`。报告在 HGamey/docs 的 `experiments/2026-10-20-npu-sr`。
- `o2_dvfs/`、`repro/`：O2 DVFS 扫描与复现打包。`repro/pack_repro.py` 生成的脚本仍假定在 phonefarm 老位置运行。

历史来自 HGamey/hgamey 的 `phonefarm/loop_v1/` 与 `phonefarm/feat/selfsr` 分支，作者和时间保留。

## 依赖

大部分脚本只用标准库。`dataset/` 下的读帧、配对、导出、质检脚本（`read_frame.py`、`make_pairs.py`、`export_compact.py`、`release.py` 等）还需要第三方包，装好之前连 `--help` 都会报 `ModuleNotFoundError: No module named 'numpy'`：

```sh
python3 -m pip install -r dataset/requirements-ci.txt   # numpy、pillow、OpenEXR（导出 EXR 用）、pytest
```

- Python 3.10 或更新。Debian/Ubuntu 上建议先建虚拟环境（`apt install python3-venv`）。
- 在平台节点上跑这些脚本时，依赖要装进节点执行作业用的那个 `python3`（节点只保证标准库）。
- 没有 OpenEXR 时，读写 `.exr` 的功能（`export_compact.py` 的 EXR 输出、`read_frame.py` 读 `.exr`、`mv_dt_qc.py` 读 EXR 通道）和对应测试不可用，其余不受影响。
- 本地验证：`python3 -m pytest -q dataset`，以及 `python3 dataset/ci_cli_help.py`（对每个 CLI 入口跑一次 `--help`）。

## 在平台上跑

```sh
pf-node --experiment main --research <研究ID> --device-access write --resource device:<serial> --detach \
  experiment selfsr/repro.sh <serial> 6 SETS=7 WINDOW=60
```

- 节点把这个提交解到任务输入目录，在那里运行入口脚本：`.py` 用 python3，`.sh` 用 bash。
- 节点给的环境：`PF_ROOT`（节点上的 phonefarm 树：`tools/devlock`、`loop_v1/tools` 等）、`PHONEFARM_BIN`、`GAME_OPT_LOOP_BIN`、`PF_JOB_OUT`（产物写这里）、`PF_JOB_RESEARCH`、`PF_EXPERIMENT_COMMIT`；节点配置了才有 `ANDROID_NDK_HOME`。
- 设备锁由脚本自己拿，标签写成 `${DEVLOCK_LABEL}-<用途>@<serial>`，看板据此把手机占用对到任务和研究。
- 会改设备状态的实验用 `--device-access write --resource device:<serial>`，只预留这一台。显式写了 `--device-access write` 而没有 `--resource`（也没有 `--serial`）时，平台不从脚本参数推断手机，按全局预留，执行期间所有手机都排不进别的写任务。完全不写 `--device-access` 时，参数里恰好是已登记串号/别名的那一项会被推断成对该手机的 write 预留；其他情况为 none。
- 任务终态自动释放预留。结束停在 blocked 或宿主完成未知时，核查产物里的还原记录（如 `restore.json`）后由负责人 `pf-node reset <任务> --note "核查结果"`。
- 任务只传参数不传环境变量：`repro.sh` 头部列出的变量可写成 `KEY=VALUE` 参数。

本地直接跑时设 `PF_ROOT=<phonefarm 目录>`（或 `PHONEFARM_BIN`）。

## 规则

- 只放代码。运行数据、截图、模型和报告不进仓库：数据随任务产物留在平台，报告写在 HGamey/docs。
- 一个提交只做一件事；commit message 写改了什么、为什么、怎么验证的。
