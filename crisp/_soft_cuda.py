"""SoftCRISP on CUDA: calls the fused kernels of csrc/soft_crisp.cu on the memory of torch tensors.

There are two sets of kernels. The "direct" kernels step through the channels one at a time and are the fastest for few
channels. The "GEMM" path computes the products over the channels as batched matrix products with the cuBLAS that torch
has loaded; it needs more launches and pays off for inputs with many channels.
"""
import ctypes
import functools
import glob
import os
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from . import _build
from ._grid import levels

# The GEMM path is used from this many channels and this many elements (batch * channels * height * width) on
GEMM_MIN_CHANNELS = 12
GEMM_MIN_ELEMENTS = 2_000_000

_MAX_LEVELS = 8
_SUFFIX = {torch.float32: 'f32', torch.float64: 'f64'}
_I, _D, _L, _P = ctypes.c_int, ctypes.c_double, ctypes.c_longlong, ctypes.c_void_p


class _Params(ctypes.Structure):   # struct Params of soft_crisp.cu
    _fields_ = [(n, _I) for n in ('B', 'C', 'H', 'W', 'S', 'nlev')] + [('f', _I * 8), ('nk', _I), ('nref', _I * 8)] + \
               [(n, _I) for n in ('normalize', 'nb', 'detach', 'li0', 'tape', 'want_x', 'want_tau', 'device', 'gemm')] + \
               [(n, _D) for n in ('wm', 'wref', 'beta')] + \
               [(n, _L) for n in ('ws_size', 'bws_size', 'tau_off', 'tau_len', 'xf_size', 'sc_size', 'gxf_size', 'gxc_size')] + \
               [(n, _I) for n in ('gh', 'gw', 'hp', 'wp')]


class _Bufs(ctypes.Structure):     # struct Bufs of soft_crisp.cu
    _fields_ = [(n, _P) for n in ('x', 'tau', 'ws', 'xf', 'sc', 'q', 'feats', 'centers', 'gq', 'gf', 'gc', 'bws', 'gxf',
                                  'gxc', 'gx', 'stream', 'blas_ws')] + [('blas_ws_bytes', _L), ('phase', _I)]


@functools.lru_cache(maxsize=None)
def _library():
    lib = _build.load('soft_crisp.cu')
    for name in ('forward', 'backward', 'layout'):
        for suffix in _SUFFIX.values():
            getattr(lib, f'soft_crisp_{name}_{suffix}').argtypes = [ctypes.POINTER(_Params), ctypes.POINTER(_Bufs)]
    lib.soft_crisp_plan.argtypes = [ctypes.POINTER(_Params)]
    lib.soft_crisp_load_blas.argtypes = [ctypes.c_char_p]
    lib.soft_crisp_error.restype = ctypes.c_char_p
    return lib


@functools.lru_cache(maxsize=None)
def _library_error() -> Optional[str]:
    try:
        _library()
    except (RuntimeError, OSError) as e:
        return str(e)
    return None


def unavailable(net, x: torch.Tensor) -> Optional[str]:
    """Why the kernels cannot take this call, or None if they can."""
    if not x.is_cuda:
        return f'the input is on {x.device}'
    if x.dim() != 4 or x.dtype not in _SUFFIX or 0 in x.shape:
        return ('the input must be a non-empty float32 or float64 tensor (batch, channels, height, width), '
                f'but got {x.dtype} {tuple(x.shape)}')
    n_levels = len(levels(net.f))
    if n_levels > _MAX_LEVELS:
        return f'more than {_MAX_LEVELS} levels'
    if (n_levels > 1 and net.sweeps[2] < 1) or (n_levels > 2 and net.sweeps[1] < 1):
        return 'a level without refinement iterations'
    return _library_error()


def _check(status: int) -> None:
    if status:
        raise RuntimeError(f'SoftCRISP: {_library().soft_crisp_error().decode()}')


# ---------------------------------------------------------------- cuBLAS
def _find_cublas() -> Optional[str]:
    """The cuBLAS that this process has loaded, else the one that is installed with torch."""
    with open('/proc/self/maps') as maps:
        for line in maps:
            path = line.split(None, 5)[-1].strip()
            if os.path.basename(path).startswith('libcublas.so'):
                return path
    site = os.path.dirname(os.path.dirname(torch.__file__))
    found = glob.glob(os.path.join(site, 'torch', 'lib', 'libcublas.so*')) + \
        glob.glob(os.path.join(site, 'nvidia', 'cublas', 'lib', 'libcublas.so*'))
    return found[0] if found else None


@functools.lru_cache(maxsize=None)
def _load_cublas() -> bool:
    try:
        a = torch.ones(1, 2, 2, device='cuda')
        torch.bmm(a, a)                          # makes torch load its cuBLAS
        path = _find_cublas()
        return path is not None and _library().soft_crisp_load_blas(os.fsencode(path)) == 0
    except (OSError, RuntimeError):
        return False


@functools.lru_cache(maxsize=None)
def _blas_workspace(device: int, stream: int) -> torch.Tensor:
    """The workspace of cuBLAS for a stream, so that cuBLAS does not allocate memory of its own."""
    return torch.empty(32 << 20, dtype=torch.uint8, device=f'cuda:{device}')


# ---------------------------------------------------------------- calls
def _call(name: str, P: _Params, like: torch.Tensor, phase: int = 0, **tensors) -> None:
    b = _Bufs(**{k: None if t is None else t.data_ptr() for k, t in tensors.items()})
    b.phase = phase
    if like.is_cuda:
        b.stream = torch.cuda.current_stream(like.device).cuda_stream
        if P.gemm:
            w = _blas_workspace(like.get_device(), b.stream or 0)
            b.blas_ws, b.blas_ws_bytes = w.data_ptr(), w.numel()
    _check(getattr(_library(), f'soft_crisp_{name}_{_SUFFIX[like.dtype]}')(ctypes.byref(P), ctypes.byref(b)))


def _run(P: _Params, x: torch.Tensor, tau: torch.Tensor):
    new = lambda *shape: torch.empty(*shape, dtype=x.dtype, device=x.device)
    ws = new(P.ws_size)
    xf, sc = (new(P.xf_size), new(P.sc_size)) if P.gemm else (None, None)
    q, feats, centers = new(P.B, 9, P.hp, P.wp), new(P.B, P.C, P.gh, P.gw), new(P.B, 2, P.gh, P.gw)
    _call('forward', P, x, x=x, tau=tau, ws=ws, xf=xf, sc=sc, q=q, feats=feats, centers=centers)
    return q, feats, centers, ws, xf


class _Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tau, P):
        q, feats, centers, ctx.ws, ctx.xf = _run(P, x, tau)
        ctx.P = P
        ctx.save_for_backward(x, tau, q)
        ctx.set_materialize_grads(False)
        return q, feats, centers

    @staticmethod
    @once_differentiable
    def backward(ctx, gq, gf, gc):
        x, tau, q = ctx.saved_tensors
        want_x, want_tau = ctx.needs_input_grad[:2]
        if gq is None and gf is None and gc is None:
            return None, None, None
        P = _Params.from_buffer_copy(ctx.P)
        P.want_x, P.want_tau = int(want_x), int(want_tau)
        _check(_library().soft_crisp_plan(ctypes.byref(P)))
        gq, gf, gc = (None if g is None else g.to(x.dtype).contiguous() for g in (gq, gf, gc))
        new = lambda n: torch.empty(n, dtype=x.dtype, device=x.device)
        bws = new(P.bws_size)
        common = dict(tau=tau, ws=ctx.ws, q=q, gq=gq, gf=gf, gc=gc, bws=bws)
        if not P.gemm:
            gx = torch.empty_like(x) if want_x else None
            _call('backward', P, x, x=x, gx=gx, **common)
        else:
            # Three phases (see gbackward in soft_crisp.cu), so that the copy of x in the cell layout (xf) and its
            # adjoint (gxf) are freed before the gradient of x and the adjoints of the coarser levels are allocated.
            # For a second backward pass over the same graph, xf is made again
            xf, ctx.xf = ctx.xf, None
            if xf is None:
                xf = new(P.xf_size)
                _call('layout', P, x, x=x, ws=ctx.ws, xf=xf)
            gxf = new(P.gxf_size) if want_x else None
            _call('backward', P, x, phase=1, xf=xf, gxf=gxf, **common)
            del xf
            gx = torch.empty_like(x) if want_x else None
            if want_x:
                _call('backward', P, x, phase=2, gxf=gxf, gx=gx, **common)
            del gxf
            gxc = new(P.gxc_size) if want_x and P.gxc_size else None
            _call('backward', P, x, phase=3, gxc=gxc, gx=gx, **common)
        gtau = bws[P.tau_off:P.tau_off + P.tau_len].sum() if want_tau else None
        return gx, gtau, None


def forward(net, x: torch.Tensor):
    """SoftCRISP.forward with the kernels; net holds the settings."""
    x = x.contiguous()
    tau = net.tau.to(device=x.device, dtype=x.dtype)
    chain = levels(net.f)
    P = _Params()
    P.B, P.C, P.H, P.W = x.shape
    P.S, P.nlev, P.nk = net.S, len(chain), net.T + 1
    for i, f in enumerate(chain):
        P.f[i], P.nref[i] = f, net.sweeps[0 if i == 0 else 2 if f == 1 else 1]
    P.normalize, P.detach = int(net.normalize), int(net.detach_neighbor)
    P.nb = 0 if not net.beta > 0 else 1 if net.neighbor == 'linear' else 2
    P.wm, P.wref, P.beta = (net.m / net.S) ** 2, (net.m_ref / net.S) ** 2, net.beta
    P.li0 = 0 if net.n_grad_levels is None else max(0, len(chain) - net.n_grad_levels)
    P.tape = int(torch.is_grad_enabled() and (x.requires_grad or tau.requires_grad) and P.li0 < len(chain))
    P.device = x.get_device()
    P.gemm = int(x.shape[1] >= GEMM_MIN_CHANNELS and x.numel() >= GEMM_MIN_ELEMENTS and _load_cublas())
    _check(_library().soft_crisp_plan(ctypes.byref(P)))
    if P.tape:
        q, feats, centers = _Function.apply(x, tau, P)
    else:
        with torch.no_grad():
            q, feats, centers = _run(P, x, tau)[:3]
    return q[..., :P.H, :P.W], feats, centers
