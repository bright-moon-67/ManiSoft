[中文版](README_ch.md)

<div align="center">
</p>
<h1>𝓜𝓪𝓷𝓲𝓢𝓸𝓯𝓽: Towards Vision-Language Manipulation for Soft Continuum Robotics</h1>

[Ziyu Wei](https://scholar.google.com/citations?user=cKny1EMAAAAJ&hl=en&oi=ao)\*, [Luting Wang](https://scholar.google.com/citations?user=-TokIr8AAAAJ&hl=en&oi=ao)\*,  [Chen Gao](https://scholar.google.com/citations?user=n5i2mAMAAAAJ&hl=en), [Li Wen](https://scholar.google.com/citations?hl=en&user=u86Pm9UAAAAJ), [Si Liu](https://scholar.google.com/citations?user=-QtVtNEAAAAJ&hl=en&oi=ao)

<a href='https://buaa-colalab.github.io/ManiSoft'><img src='https://img.shields.io/badge/Project-Page-Green'></a>
<a href="https://arxiv.org/abs/2605.18617"><img src="https://img.shields.io/badge/ArXiv-2605.18617-red" alt="ArXiv"></a>
<a href='https://huggingface.co/datasets/JobsWei/ManiSoft'><img src='https://img.shields.io/badge/Dataset-Huggingface-blue'></a> 
<a href='https://modelscope.cn/datasets/JobsWei/ManiSoft'><img src='https://img.shields.io/badge/Dataset-modelscope-purple'></a> 

</div>


ManiSoft is a simulation platform and benchmark for soft robotic manipulation, designed to provide standardized environments, high-quality data, and unified evaluation protocols for embodied intelligence research in soft robotics. ManiSoft provides:

- ManiSoftSim, a simulator for soft-arm interaction with the environment.
- $6300$ expert demonstrations, including four manipulation tasks: Collection (COLL), Alignment (ALN), Arrangement (ARR), and Stacking (STK), with two settings (`clean` and `randomized`).
- Benchmark for soft arm VL-manipulation and unified policy evaluation interface.
- Training and evaluation pipelines for four baseline policies.

<p>
  <img src="figs/fig1.png" alt="wild-data" width="100%" />
</p>

## 📰 News
* **[2026.07.29]** 🚀 The code for [data generation](doc/data_generation.md) and [RL executor training](doc/rl_train.md) is now open source!
* **[2026.05.19]** 📄 Our paper is now available on [arXiv](https://arxiv.org/abs/2501.08282).
* **[2026.05.19]** 🎉 Release our [code](https://github.com/buaa-colalab/ManiSoft) and [benchmark](https://huggingface.co/datasets/JobsWei/ManiSoft).
* **[2026.04.30]** 🎉 Our paper has been accepted by ICML 2026! 

## ⚙️ Installation

Please refer to [`install.md`](doc/install.md) for environment setup.

Download the assets required by the simulator from [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) and extract them into the project root:

```bash
hf download JobsWei/ManiSoft --local-dir ./ --repo-type dataset --include "assets.tar"
tar -xvf assets.tar
# You may remove the archive after extraction
rm assets.tar
```

## 🚀 Quick Start

Run [`scripts/demo.py`](scripts/demo.py) to start your first simulation. This script loads [`config/demo.yaml`](config/demo.yaml), applies constant torque control to the soft robotic arm, and saves the rendered results to `work_dirs/demo/`.

```bash
python scripts/demo.py
```

The `acmpc-integration` branch also contains a native differentiable Koopman
LQR control layer. See [the Koopman LQR guide](doc/koopman_lqr.md) for the
`A/B/C` interface, numerical safeguards, and training usage.

## 📦 Dataset

### Download

Download the dataset from [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) and extract it locally. The following commands will save the dataset to `work_dirs/Datasets/ManiSoft/`.

```bash
mkdir -p work_dirs/Datasets
cd work_dirs/Datasets

hf download JobsWei/ManiSoft --local-dir ./ManiSoft --repo-type dataset --exclude "assets.tar"
# Arguments: target directory, number of parallel processes, whether to remove source tar files (0 = keep, 1 = remove)
bash manisoft/data_extract.sh ./ManiSoft 8 1
```

If you only need the evaluation split, you can download only the `eval` subdirectory:

```bash
hf download JobsWei/ManiSoft --local-dir ./ManiSoft --repo-type dataset --include "**/eval/**"
```

### Data Format

For dataset format details, see [`doc/data_format.md`](doc/data_format.md). [`manisoft/data/dataset.py`](manisoft/data/dataset.py) provides a `Dataset` implementation that can sample trajectories from the dataset for policy imitation learning.

### Trajectory Replay

Run [`scripts/replay.py`](scripts/replay.py) to replay a trajectory:

```bash
python scripts/replay.py --task-dir work_dirs/Datasets/ManiSoft/ALN/eval/bottle/0
```

Optional arguments:

- `--output-dir`: output directory, default is `work_dirs/replay`
- `--render-interval`: rendering interval, default is `50`

## 📊 Benchmark Evaluation

### Task Overview

ManiSoft supports four manipulation tasks:

| Task | Description |
|------|-------------|
| COLL (Collect) | Place objects into a container |
| ALN (Alignment) | Place objects at a target location with a target orientation |
| ARR (Arrange) | Arrange objects in order |
| STK (Stack) | Stack objects by size |

<p>
  <img src="figs/video_demo_compressed.gif" alt="Task demos" width="100%" />
</p>

### Download Eval Data

Download the data following the instructions in [Dataset](#-dataset).

### Policy Preparation

Before evaluation, you need to integrate your policy into [`manisoft/policy/`](manisoft/policy/). You can refer to the `DummyPolicy` template in [`manisoft/policy/dummy_policy.py`](manisoft/policy/dummy_policy.py). Your policy class should inherit from [`manisoft/policy/base.py`](manisoft/policy/base.py)'s `PolicyAgent` and be registered with `@POLICIES.register()`.

Your policy class must implement the following two methods:

- `prepare_model(self)`
- `predict_actions(self, image, instruction)`

`predict_actions` should return a tuple of two NDArrays:

- `body_action`: the body action sequence (torque).
- `gripper_action`: the gripper action sequence (open/close).

For details, please refer to the function documentation.

### Evaluation

#### Single-Case Rollout

```bash
python scripts/policy_eval/rollout.py \
  --policy DummyPolicy \
  --model-dir /path/to/your/model \
  --device cuda:0 \
  --task-dir work_dirs/Datasets/ManiSoft/clean/COLL/eval/bottle/0 \
  --output-dir work_dirs/rollout/dummy_policy/COLL
```

Where:

- `policy` is the name of a registered policy class; the default is `DummyPolicy`
- `task-dir` should point to a single evaluation case directory, which must contain at least `instructions.txt` and `environment.yaml`
- `model-dir` is the directory containing your policy weights
- `device` is the inference device, such as `cuda:0` or `cpu`
- Results will be saved under `output_dir/<category>/<case_id>/`, including `history.pkl`, `metrics.json`, and a visualization video

#### Multi-GPU Rollout on the Full Eval Set

You can directly use [`scripts/policy_eval/parallel_rollout.sh`](scripts/policy_eval/parallel_rollout.sh) and pass arguments from the command line:

```bash
bash scripts/policy_eval/parallel_rollout.sh \
  --data-path work_dirs/Datasets/ManiSoft/clean/COLL/eval \
  --model-dir /path/to/your/model \
  --output-dir work_dirs/rollout/dummy_policy/COLL \
  --available-gpus 0,1,2,3 \
  --num-processes 8 \
  --mode eval
```

- `data-path` should point to the root directory of the evaluation data for a task; the script will recursively search for case directories containing `instructions.txt`
- `model-dir` is the directory containing your policy weights
- `output-dir` is the rollout output directory
- `available-gpus` is a comma-separated list of available GPU IDs
- `num-processes` is the number of concurrent processes
- `mode` supports `inference` and `eval`. In `mode=inference`, cases with an existing `history.pkl` will be skipped automatically. In `mode=eval`, all cases will be traversed again and metrics will be recomputed from existing `history.pkl` files.

After all rollouts are finished, you can use [`scripts/policy_eval/compute_metrics.py`](scripts/policy_eval/compute_metrics.py) to aggregate metrics for the entire evaluation directory:

```bash
python scripts/policy_eval/compute_metrics.py \
  --eval-dir /path/to/rollout_outputs
```

- `eval-dir` should point to the root directory of rollout outputs
- The script will traverse `eval-dir/<category>/<case_id>/metrics.json`
- A `summary_metrics.json` file will be generated under each `category`
- The overall summary will be written to `eval-dir/metrics.json`

## 📝 Citation

Citation metadata for this repository is available in [`CITATION.cff`](CITATION.cff). If you use ManiSoft in your research, please cite:
```bibtex
@article{wei2026manisoft,
      title={ManiSoft: Towards Vision-Language Manipulation for Soft Continuum Robotics},
      author={Ziyu Wei and Luting Wang and Chen Gao and Li Wen and Si Liu},
      journal={arXiv preprint arXiv:2605.18617},
      year={2026},
}
```

## ⚖️ License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
