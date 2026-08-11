[English](README.md)

<div align="center">
</p>
<h1>𝓜𝓪𝓷𝓲𝓢𝓸𝓯𝓽: Towards Vision-Language Manipulation for Soft Continuum Robotics</h1>

[Ziyu Wei](https://scholar.google.com/citations?user=cKny1EMAAAAJ&hl=en&oi=ao)\*, [Luting Wang](https://scholar.google.com/citations?user=-TokIr8AAAAJ&hl=en&oi=ao)\*,  [Chen Gao](https://scholar.google.com/citations?user=n5i2mAMAAAAJ&hl=en), [Li Wen](https://scholar.google.com/citations?hl=en&user=u86Pm9UAAAAJ), [Si Liu](https://scholar.google.com/citations?user=-QtVtNEAAAAJ&hl=en&oi=ao)

<a href='https://buaa-colalab.github.io/ManiSoft'><img src='https://img.shields.io/badge/Project-Page-Green'></a>
<a href="https://arxiv.org/abs/2605.18617"><img src="https://img.shields.io/badge/ArXiv-2605.18617-red" alt="ArXiv"></a>
<a href='https://huggingface.co/datasets/JobsWei/ManiSoft'><img src='https://img.shields.io/badge/Dataset-Huggingface-blue'></a> 
<a href='https://modelscope.cn/datasets/JobsWei/ManiSoft'><img src='https://img.shields.io/badge/Dataset-modelscope-purple'></a> 

</div>


ManiSoft 是一个面向软体机械臂操作的仿真平台与 Benchmark，旨在为软体机器人具身智能研究提供标准化环境、高质量数据和统一测评协议。ManiSoft 提供：

- ManiSoftSim，用于软体机械臂与环境交互的仿真器
- $6300$ 条专家演示数据，涵盖 Collection (COLL)、Alignment (ALN)、Arrangement (ARR) 和 Stacking (STK) 四种操作任务，以及 `clean` 和 `randomized` 两种 setting
- 面向软体机械臂视觉语言操作的 Benchmark 与统一的 policy 测评接口
- 四种 baseline policy 的训练与测评流程

<p>
  <img src="figs/fig1.png" alt="wild-data" width="100%" />
</p>

## 📰 News

* **[2026.07.29]** 🚀 [数据生成](doc/data_generation_ch.md) 和 [RL Executor 训练](doc/rl_train_ch.md) 代码现已开源！
* **[2026.05.19]** 📄 Our paper is now available on [arXiv](https://arxiv.org/abs/2501.08282).
* **[2026.05.19]** 🎉 Release our [code](https://github.com/buaa-colalab/ManiSoft) and [benchmark](https://huggingface.co/datasets/JobsWei/ManiSoft).
* **[2026.04.30]** 🎉 Our paper has been accepted by ICML 2026! 

## ⚙️ Installation

环境安装请参考 [`install_ch.md`](doc/install_ch.md)。

从 [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) 下载仿真所需资产库，并解压到项目目录下：

```bash
hf download JobsWei/ManiSoft --local-dir ./ --repo-type dataset --include "assets.tar"
tar -xvf assets.tar
# 解压完可删除
rm assets.tar
```

## 🚀 Quick Start

运行 [`scripts/demo.py`](scripts/demo.py) 开始第一次仿真。该脚本会加载 [`config/demo.yaml`](config/demo.yaml)，对软体机械臂施加恒定力矩控制，并将渲染结果保存到 `work_dirs/demo/`。

```bash
python scripts/demo.py
```

`acmpc-integration` 分支还提供了原生的可微 Koopman LQR 控制层。关于
`A/B/C` 接口、数值保护和训练接入方式，请参阅
[Koopman LQR 指南](doc/koopman_lqr.md)。

## 📦 Dataset

### Download

从 [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) 下载数据集，并解压到本地目录。以下命令会将数据保存到 `work_dirs/Datasets/ManiSoft/`：

```bash
mkdir -p work_dirs/Datasets
cd work_dirs/Datasets

hf download JobsWei/ManiSoft --local-dir ./ManiSoft --repo-type dataset --exclude "assets.tar"
# 参数依次为：待解压目录、并行进程数、是否删除源 tar 文件（0 = 保留，1 = 删除）
bash manisoft/data_extract.sh ./ManiSoft 8 1
```

如果只需要评测数据，可仅下载 `eval` 子目录：

```bash
hf download JobsWei/ManiSoft --local-dir ./ManiSoft --repo-type dataset --include "**/eval/**"
```
### Data Format

数据格式说明见 [`doc/data_format_ch.md`](doc/data_format_ch.md)。[`manisoft/data/dataset.py`](manisoft/data/dataset.py) 中提供了一个 `Dataset` 实现，可从数据集中采样轨迹，用于 policy 的模仿学习。

### Trajectory Replay

运行 [`scripts/replay.py`](scripts/replay.py) 回放轨迹：

```bash
python scripts/replay.py --task-dir work_dirs/Datasets/ManiSoft/ALN/eval/bottle/0
```

可选参数：

- `--output-dir`：输出路径，默认 `work_dirs/replay`
- `--render-interval`：渲染间隔，默认 `50`

## 📊 Benchmark Evaluation

### Task 介绍

ManiSoft 支持四种操作任务：

| Task | Description |
|------|-------------|
| COLL (Collect) | 将物体放入收纳盒中 |
| ALN (Alignment) | 将物体按照指定方向摆放到指定位置 |
| ARR (Arrange) | 将物体按顺序摆放 |
| STK (Stack) | 将物体按照大小堆叠 |

<p>
  <img src="figs/video_demo_compressed.gif" alt="Task demos" width="100%" />
</p>

### Eval 数据下载

按照 [Dataset](#-dataset) 中的方法下载数据。

### Policy 准备

在评测前，需要先将你的策略按当前 policy 接口接入到 [`manisoft/policy/`](manisoft/policy/) 中。可参考 [`manisoft/policy/dummy_policy.py`](manisoft/policy/dummy_policy.py) 中的 `DummyPolicy` 模板。你的策略类需要继承 [`manisoft/policy/base.py`](manisoft/policy/base.py) 中的 `PolicyAgent`，并使用 `@POLICIES.register()` 进行注册。

该类需要实现以下两个方法：

- `prepare_model(self)`
- `predict_actions(self, image, instruction)`

`predict_actions` 需要返回一个由两个 `NDArray` 组成的 tuple：

- `body_action`：机械臂本体动作序列（torque）
- `gripper_action`：夹爪动作序列（open/close）

具体细节请参考函数文档。

### 评测

#### 单个 Case Rollout

```bash
python scripts/policy_eval/rollout.py \
  --policy DummyPolicy \
  --model-dir /path/to/your/model \
  --device cuda:0 \
  --task-dir work_dirs/Datasets/ManiSoft/clean/COLL/eval/bottle/0 \
  --output-dir work_dirs/rollout/dummy_policy/COLL
```

说明：

- `policy` 为已注册的策略类名称，默认使用 `DummyPolicy`
- `task-dir` 需要指向单个评测 case 目录，目录下至少包含 `instructions.txt` 和 `environment.yaml`
- `model-dir` 为你的策略权重目录
- `device` 为推理设备，例如 `cuda:0` 或 `cpu`
- 结果会保存到 `output_dir/<category>/<case_id>/` 下，并生成 `history.pkl`、`metrics.json` 和可视化视频

#### 全量 Eval 数据集多卡并行 Rollout

可直接使用 [`scripts/policy_eval/parallel_rollout.sh`](scripts/policy_eval/parallel_rollout.sh)，并通过命令行传参：

```bash
bash scripts/policy_eval/parallel_rollout.sh \
  --data-path work_dirs/Datasets/ManiSoft/clean/COLL/eval \
  --model-dir /path/to/your/model \
  --output-dir work_dirs/rollout/dummy_policy/COLL \
  --available-gpus 0,1,2,3 \
  --num-processes 8 \
  --mode eval
```

- `data-path` 需要指向某个任务的评测数据根目录，脚本会自动递归查找其中包含 `instructions.txt` 的 case 目录
- `model-dir` 为你的策略权重目录
- `output-dir` 为 rollout 输出目录
- `available-gpus` 为可用 GPU 编号列表，使用英文逗号分隔
- `num-processes` 为并发进程数
- `mode` 支持 `inference` 和 `eval`。`mode=inference` 时，如果对应 case 已存在 `history.pkl`，则会自动跳过；`mode=eval` 时，会重新遍历所有 case，并对已有 `history.pkl` 重新计算指标。

全部 rollout 完成后，可使用 [`scripts/policy_eval/compute_metrics.py`](scripts/policy_eval/compute_metrics.py) 汇总整个评测目录下的指标：

```bash
python scripts/policy_eval/compute_metrics.py \
  --eval-dir /path/to/rollout_outputs
```

- `eval-dir` 需要指向 rollout 输出根目录
- 脚本会遍历 `eval-dir/<category>/<case_id>/metrics.json`
- 每个 `category` 下会生成 `summary_metrics.json`
- 整体汇总结果会写入 `eval-dir/metrics.json`

## 📝 Citation

该仓库的引用元数据见 [`CITATION.cff`](CITATION.cff)。如果你在研究中使用了 ManiSoft，请引用：

```bibtex

```

## ⚖️ License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
