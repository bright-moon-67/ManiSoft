[English](install.md)

# Installation

```bash
git clone https://github.com/buaa-colalab/ManiSoft.git
cd ManiSoft
git submodule update --init --recursive
```

## Conda Environment

```bash
conda create -n manisoft python=3.11
conda activate manisoft
pip install -e .

# 向固定版本子模块应用权威兼容补丁
git -C third_party/pyelastica apply ../../patches/pyelastica_local.patch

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

本分支有意保留两份内容完全相同的 PyElastica 补丁：

- `patches/pyelastica_local.patch` 是本文安装命令使用的权威副本；
- `third_party/pyelastica.patch` 是为兼容旧脚本和旧文档路径保留的镜像副本。

两份文件必须保持逐字节一致。使用时任选一个路径即可，**不能两份都应用**，
否则等同于重复应用同一补丁。该补丁与 `third_party/pyelastica` 固定子模块
版本配套，只包含两处兼容修改：

1. 在 JIT 计算前将 mesh face normals 转换为 `float64`；
2. 跳过 PyElastica 的 contact order 合法性检查，以便使用 ManiSoft
   自定义的 rod/mesh contact。

不要另行安装 `elastica` wheel，也不要再做其它手工修改。补丁应用后，
顶层 `git status` 显示 `third_party/pyelastica` 含有修改是预期现象。
补丁只能应用一次；不确定时，下列命令执行成功即表示已应用：

```bash
git -C third_party/pyelastica apply --reverse --check \
  ../../patches/pyelastica_local.patch
```
