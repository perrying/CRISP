"""CRISP: SLIC on a block-averaged image, then boundary refinement from coarse to full resolution."""
import ctypes
import functools
from typing import Optional, Tuple, Union

import numpy as np
import torch

from . import _build
from ._grid import reduction_factor

_P, _I, _F, _U = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint32
_FAILED = 0xFFFFFFFF


@functools.lru_cache(maxsize=None)
def _cpu():
    fn = _build.load('crisp.cpp').crisp_cpu
    fn.restype, fn.argtypes = _U, [_P, _I, _I, _I, _I, _F, _I, _F, _F, _I, _I, _I, _U, _I, _P]
    return fn


@functools.lru_cache(maxsize=None)
def _cuda():
    lib = _build.load('crisp.cu')
    lib.crisp_cuda.restype, lib.crisp_cuda.argtypes = _U, [_I, _P, _I, _I, _I, _I, _F, _I, _F, _F, _I, _I, _I, _U, _P]
    lib.crisp_cuda_error.restype = ctypes.c_char_p
    return lib


def crisp(image: Union[np.ndarray, torch.Tensor], S: int = 32, f: Optional[int] = None, m: float = 10., T: int = 2,
          m_ref: float = 0.5, w_b: float = 0., sweeps: Tuple[int, int, int] = (6, 2, 2),
          min_size: Optional[int] = None, num_threads: int = 1) -> Tuple[Union[np.ndarray, torch.Tensor], int]:
    """Segments an RGB image into superpixels. Every superpixel is 4-connected.

    Args:
        image: uint8 RGB image of shape (height, width, 3). A torch tensor on a GPU is processed there by the CUDA
            implementation; numpy arrays and CPU tensors are processed on the CPU.
        S: cell size in pixels; an image gives about height * width / S^2 superpixels (see `cell_size`).
        f: reduction factor of the image that is clustered; must divide S. None: the largest f <= 4 that divides S
            and leaves cells of at least 4 pixels, else 1.
        m: compactness of the clustering.
        T: SLIC iterations.
        m_ref: compactness of the refinement. Larger values give more regular shapes and a lower boundary recall.
        w_b: weight of the boundary length in the refinement, with a similar effect.
        sweeps: refinement sweeps on the reduced image, on each intermediate level, and at full resolution.
            (12, 8, 8) is slower and slightly more accurate.
        min_size: segments of the clustering with fewer pixels are merged into a neighbor. None: S^2 / 4.
        num_threads: CPU threads (unused on a GPU).

    Returns:
        labels: int32 labels 0, ..., n - 1 of shape (height, width), of the same type and on the same device as image.
        n: the number of superpixels.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype not in (np.uint8, torch.uint8):
        raise ValueError(f'image must be uint8 of shape (height, width, 3), but got {image.dtype} {tuple(image.shape)}')
    H, W = image.shape[:2]
    if H == 0 or W == 0 or H * W >= 2 ** 31:
        raise ValueError(f'the image must have between 1 and 2^31 - 1 pixels, but got {H} x {W}')
    f = reduction_factor(S, f)
    if T < 0 or min(sweeps) < 0:
        raise ValueError('T and sweeps must not be negative')
    if min_size is None:
        min_size = S * S // 4
    args = (H, W, S, f, m, T, m_ref, w_b, *sweeps, min_size)

    if isinstance(image, torch.Tensor):
        if image.is_cuda:
            image = image.contiguous()
            labels = torch.empty((H, W), dtype=torch.int32, device=image.device)
            torch.cuda.current_stream(image.device).synchronize()   # the kernels run on the default stream
            n = _cuda().crisp_cuda(image.get_device(), image.data_ptr(), *args, labels.data_ptr())
            if n == _FAILED:
                raise RuntimeError(f'CRISP: CUDA error: {_cuda().crisp_cuda_error().decode()}')
            return labels, n
        if image.device.type != 'cpu':
            raise ValueError(f'image must be on the CPU or on a CUDA device, but it is on {image.device}')
        labels, n = crisp(image.numpy(), S, f, m, T, m_ref, w_b, sweeps, min_size, num_threads)
        return torch.from_numpy(labels), n

    image = np.ascontiguousarray(image)
    labels = np.empty((H, W), np.int32)
    n = _cpu()(image.ctypes.data, *args, max(1, num_threads), labels.ctypes.data)
    return labels, n
