[English](install.md)

# Installation

```bash
git clone --branch acmpc-integration --recurse-submodules \
  https://github.com/bright-moon-67/ManiSoft.git
cd ManiSoft
```

本文说明的是与 AC-MPC 配套的 ManiSoft fork。上游
`buaa-colalab/ManiSoft` 默认分支不能直接替代当前集成分支。

## Conda Environment

```bash
conda create -n manisoft python=3.11
conda activate manisoft
pip install -e .

# 安装子模块，不覆盖 ManiSoft 已验证的依赖版本
pip install --no-deps -e third_party/pyelastica -e third_party/liegroups
```

## Rendering Dependencies

为了渲染轨迹视频，需要安装以下依赖：

```bash
sudo apt-get update
sudo apt-get install -y autoconf automake build-essential cmake \
    libboost-all-dev libpng-dev libjpeg-dev libtiff-dev libopenexr-dev \
    libsdl1.2-dev libsm6 libxext6 freeglut3-dev libxrender1 libxkbcommon-x11-0
conda install ffmpeg -y
```

如需渲染，请在入口脚本中添加如下行以初始化渲染器：

```python
import bpy
```

## Verify Installation

```bash
conda activate manisoft
python -c "import manisoft; print('ManiSoft installed successfully!')"
```

## Assets Download
下载仿真所需的资产库从 [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) 并解压到项目目录下
```bash
hf download JobsWei/ManiSoft --local-dir ./ --repo-type dataset --include "assets.tar"
tar -xvf assets.tar
# 解压完可删除
rm assets.tar
```

## PyElastica 兼容补丁说明

当前固定的 PyElastica commit
`4084bdaf0438c85b60d4127c287d24d14e80be11` 已经包含 ManiSoft 所需的两处
兼容修复。**正常递归克隆后不要再执行 `git apply`**，否则会因为补丁已经存在
而报错。

本分支继续保留两份内容完全相同的历史补丁，供审计和恢复旧 submodule commit
使用：

- `patches/pyelastica_local.patch` 是权威归档副本；
- `third_party/pyelastica.patch` 是为兼容旧脚本和旧文档路径保留的镜像副本。

两份文件必须保持逐字节一致，只包含两处兼容修改：

1. 在 JIT 计算前将 mesh face normals 转换为 `float64`；
2. 跳过 PyElastica 的 contact order 合法性检查，以便使用 ManiSoft
   自定义的 rod/mesh contact。

不要另行安装 `elastica` wheel，也不要再做其它手工修改。正常安装后顶层仓库及
submodule 都应保持干净。下列只读检查执行成功，表示固定 submodule 已包含归档
补丁：

```bash
git -C third_party/pyelastica apply --reverse --check \
  ../../patches/pyelastica_local.patch
```
