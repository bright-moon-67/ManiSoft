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

# Install third-party dependencies
cd third_party/pyelastica && git apply ../pyelastica.patch && cd ../..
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

## Notes: Elastica Patch

如果您按照上述说明正确安装 pyelastica，则不需要手动修改。

如果直接使用 pip 安装 elastica，则需要进行以下修改：

### 1. Mesh Surface Adaptation
注释掉 `elastica/modules/contact.py` 第 67-75 行 contact 合法性检验。

### 2. RodMeshSurfaceContact JIT Bug Fix
修改 `elastica/mesh/mesh_initializer.py`:

第 82 行加入：
```python
self.mesh = self.mesh.triangulate()
```

第 92 行修改为：
```python
self.face_normals = self.face_normal_calculation(self.mesh.face_normals.astype(np.float64))
```
