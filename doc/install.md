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

# Apply the canonical compatibility patch to the pinned submodule.
git -C third_party/pyelastica apply ../../patches/pyelastica_local.patch

# Install third-party dependencies without replacing ManiSoft's tested pins.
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

## Notes: PyElastica Compatibility Patch

This branch intentionally retains two copies of the same PyElastica patch:

- `patches/pyelastica_local.patch` is the canonical copy used by these
  installation instructions;
- `third_party/pyelastica.patch` is a compatibility mirror retained for older
  scripts and references.

The two files must remain byte-for-byte identical. Choose either path, but
apply only one of them; applying both means applying the same patch twice.
The patch is tied to the pinned `third_party/pyelastica` submodule and makes
exactly two compatibility changes:

1. convert mesh face normals to `float64` before the JIT-backed calculation;
2. skip PyElastica's contact-order validity check used by ManiSoft's custom
   rod/mesh contact implementation.

Do not install a separate `elastica` wheel or make additional manual edits.
After applying the patch, top-level `git status` showing modified content in
`third_party/pyelastica` is expected. The patch must be applied only once. If
unsure, the following command succeeds when it is already applied:

```bash
git -C third_party/pyelastica apply --reverse --check \
  ../../patches/pyelastica_local.patch
```
