[中文版](install_ch.md)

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

To render trajectory videos, install the following dependencies:

```bash
sudo apt-get update
sudo apt-get install -y autoconf automake build-essential cmake \
    libboost-all-dev libpng-dev libjpeg-dev libtiff-dev libopenexr-dev \
    libsdl1.2-dev libsm6 libxext6 freeglut3-dev libxrender1 libxkbcommon-x11-0
conda install ffmpeg -y
```

If rendering is needed, add the following line to the entry script to initialize the renderer:

```python
import bpy
```

## Verify Installation

```bash
conda activate manisoft
python -c "import manisoft; print('ManiSoft installed successfully!')"
```

## Assets Download

Download the assets required by the simulator from [🤗HuggingFace](https://huggingface.co/datasets/JobsWei/ManiSoft) and extract them into the project root:

```bash
hf download JobsWei/ManiSoft --local-dir ./ --repo-type dataset --include "assets.tar"
tar -xvf assets.tar
# You may remove the archive after extraction
rm assets.tar
```

## Notes: Elastica Patch

If `pyelastica` is installed following the instructions above, no manual modification is required.

If you install `elastica` directly via pip, apply the following changes:

### 1. Mesh Surface Adaptation

Comment out the contact validity check in lines 67-75 of `elastica/modules/contact.py`.

### 2. RodMeshSurfaceContact JIT Bug Fix

Modify `elastica/mesh/mesh_initializer.py`:

Add the following at line 82:

```python
self.mesh = self.mesh.triangulate()
```

Change line 92 to:

```python
self.face_normals = self.face_normal_calculation(self.mesh.face_normals.astype(np.float64))
```
