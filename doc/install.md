[中文版](install_ch.md)

# Installation

```bash
git clone --branch acmpc-integration --recurse-submodules \
  https://github.com/bright-moon-67/ManiSoft.git
cd ManiSoft
```

These instructions describe the AC-MPC-compatible fork. The upstream
`buaa-colalab/ManiSoft` default branch is not a drop-in replacement for this
integration branch.

## Conda Environment

```bash
conda create -n manisoft python=3.11
conda activate manisoft
pip install -e .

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

The pinned PyElastica commit `4084bdaf0438c85b60d4127c287d24d14e80be11`
already contains the two compatibility fixes required by ManiSoft. **Do not
run `git apply` after a normal recursive clone.** Doing so fails because the
patch is already present.

This branch retains two copies of the historical patch for auditing and for
reconstructing an older submodule commit:

- `patches/pyelastica_local.patch` is the canonical archive copy;
- `third_party/pyelastica.patch` is a compatibility mirror retained for older
  scripts and references.

The two files must remain byte-for-byte identical. They make exactly two
compatibility changes:

1. convert mesh face normals to `float64` before the JIT-backed calculation;
2. skip PyElastica's contact-order validity check used by ManiSoft's custom
   rod/mesh contact implementation.

Do not install a separate `elastica` wheel or make additional manual edits.
After a normal installation, the top-level repository and submodules should
remain clean. The following read-only check succeeds when the pinned submodule
already contains the archived patch:

```bash
git -C third_party/pyelastica apply --reverse --check \
  ../../patches/pyelastica_local.patch
```
