# CRISP: Cluster-and-Refine Superpixels

- **CRISP** clusters a block-averaged image with SLIC and then refines the segment boundaries from coarse to full
  resolution, keeping every segment connected. It runs on the CPU (C++, multi-threaded) and on NVIDIA GPUs (CUDA).
- **SoftCRISP** is its differentiable counterpart in PyTorch. It takes feature maps with any number of channels, and
  runs fused CUDA kernels on NVIDIA GPUs.

An arXiv preprint is available at [`https://arxiv.org/abs/2612.42204`](https://arxiv.org/abs/2612.42204).

## Installation

```
pip install -e .
```

This needs Python >= 3.8, NumPy, PyTorch, and Linux or macOS. The kernels are compiled the first time they are used and
kept in `~/.cache/crisp` (`$CRISP_CACHE_DIR`):

| | needs | without it |
| --- | --- | --- |
| `crisp` on the CPU | a C++17 compiler (`c++` or `$CXX`) | error |
| `crisp` on a GPU | `nvcc` (on `PATH`, in `$CUDA_HOME/bin`, or `$NVCC`) | error |
| `SoftCRISP` on a GPU | `nvcc` | the slower PyTorch implementation runs, with a warning |
| `SoftCRISP` on other devices | nothing | |

## Usage

### CRISP

```python
import numpy as np
from crisp import crisp, cell_size

image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)   # RGB, uint8, (height, width, 3); use a real image,
                                                                   # noise gives far fewer superpixels than requested
S = cell_size(480, 640, n_superpixels=1000)                        # the cell size for about 1000 superpixels
labels, n = crisp(image, S, num_threads=4)                         # labels: (height, width), 0, ..., n - 1
labels, n = crisp(image, S, sweeps=(12, 8, 8))                     # more refinement sweeps
```

A `torch.uint8` tensor on a GPU is segmented there, and the labels stay on the GPU:

```python
labels, n = crisp(torch.from_numpy(image).cuda(), S)
```

### SoftCRISP

```python
import torch
from crisp import SoftCRISP, assignment_to_label, cluster_features, pixel_features

x = torch.randn(2, 16, 224, 224, requires_grad=True)   # features, (batch, channels, height, width)
net = SoftCRISP(S=16)                                  # defaults for learned features
q, feats, centers = net(x)                             # q: (batch, 9, height, width), soft assignment to 3 x 3 clusters

labels = assignment_to_label(q, S=16)                  # (batch, height, width), the most likely cluster
pooled = cluster_features(x, q, S=16)                  # any pixel features -> mean per cluster
spread = pixel_features(pooled, q, S=16)               # cluster features -> pixels
(spread - x).square().mean().backward()                # everything is differentiable
```

`SoftCRISP.for_lab(S)` gives settings for CIELAB images (L in [0, 100]). Connectivity is encouraged but not guaranteed:
`assignment_to_label` returns the plain argmax and does not merge small fragments.

See the docstrings of `crisp` and `SoftCRISP` for all parameters.

## Citation

```bibtex
@misc{suzuki2026crisp,
  title  = {CRISP: Cluster-and-Refine Superpixels with a Differentiable Counterpart},
  author = {Suzuki, Teppei},
  year   = {2026},
  eprint={2612.42204},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.42204}, 
}
```
