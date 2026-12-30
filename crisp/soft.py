"""SoftCRISP: the differentiable counterpart of CRISP.

Every pixel holds a distribution q over the 3 x 3 clusters around its cell of the grid. As in CRISP, the clustering
runs on block means of the features and is refined from coarse to full resolution:

  1. Cluster:  soft k-means on the features reduced by f (compactness m)
  2. Refine:   q_k(p) = softmax_k(-d_k(p) / tau + neighbor term), d_k(p) = |x(p) - mu_k|^2 + (m_ref / S)^2 |pos(p) - x_k|^2,
               followed by the update of the means. The neighbor term rewards the clusters that the pixel and its
               4-neighbors are assigned to. Connectivity is encouraged, not guaranteed.
  3. Upsample: q is copied to the next finer level. 2 and 3 alternate down to the full resolution.

This file holds the PyTorch implementation, which runs on every device. CUDA tensors go to the fused kernels of
csrc/soft_crisp.cu, which compute the same thing faster (see _soft_cuda.py).
"""
import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _soft_cuda
from ._grid import levels, reduction_factor

OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]   # candidate j is the cluster at cell + OFFSETS[j]

def _to_cells(x: torch.Tensor, s: int) -> torch.Tensor:
    """(batch, channels, gh * s, gw * s) -> (batch, gh, gw, channels, s * s)"""
    b, c, h, w = x.shape
    return x.reshape(b, c, h // s, s, w // s, s).permute(0, 2, 4, 1, 3, 5).reshape(b, h // s, w // s, c, s * s)


def _from_cells(x: torch.Tensor, s: int) -> torch.Tensor:
    """(batch, gh, gw, channels, s * s) -> (batch, channels, gh * s, gw * s)"""
    b, gh, gw, c, _ = x.shape
    return x.reshape(b, gh, gw, c, s, s).permute(0, 3, 1, 4, 2, 5).reshape(b, c, gh * s, gw * s)


def _candidates(c: torch.Tensor) -> torch.Tensor:
    """(batch, channels, gh, gw) -> (batch, gh, gw, 9, channels): the clusters around each cell (0 outside)"""
    gh, gw = c.shape[-2:]
    p = F.pad(c, (1, 1, 1, 1))
    return torch.stack([p[:, :, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw] for dy, dx in OFFSETS], 1).permute(0, 3, 4, 1, 2)


def _to_clusters(v: torch.Tensor) -> torch.Tensor:
    """(batch, gh, gw, 9, channels), per cell and candidate -> (batch, channels, gh, gw), summed per cluster"""
    gh, gw = v.shape[1:3]
    p = F.pad(v, (0, 0, 0, 0, 1, 1, 1, 1))
    out = 0
    for j, (dy, dx) in enumerate(OFFSETS):
        out = out + p[:, 1 - dy:1 - dy + gh, 1 - dx:1 - dx + gw, j]
    return out.permute(0, 3, 1, 2)


def _neighbor_sum(q: torch.Tensor, s: int) -> torch.Tensor:
    """q: (batch, gh, gw, 9, s * s), the cell layout. For each pixel and each of its candidate clusters, the sum
    of q of that cluster over the pixel and its 4 neighbors. A neighbor in the next cell indexes the same
    cluster with a shifted offset, so the rows and columns on the cell borders take from the adjacent cells"""
    b, gh, gw = q.shape[:3]
    q6 = q.reshape(b, gh, gw, 3, 3, s, s)
    if not (torch.is_grad_enabled() and q.requires_grad):
        out = q6.clone()
        # inside the cells
        out[..., 1:, :] += q6[..., :-1, :]
        out[..., :-1, :] += q6[..., 1:, :]
        out[..., :, 1:] += q6[..., :, :-1]
        out[..., :, :-1] += q6[..., :, 1:]
        # across the cell borders: from the cell above / below / left / right
        out[:, 1:, :, 0:2, :, 0, :] += q6[:, :-1, :, 1:3, :, s - 1, :]
        out[:, :-1, :, 1:3, :, s - 1, :] += q6[:, 1:, :, 0:2, :, 0, :]
        out[:, :, 1:, :, 0:2, :, 0] += q6[:, :, :-1, :, 1:3, :, s - 1]
        out[:, :, :-1, :, 1:3, :, s - 1] += q6[:, :, 1:, :, 0:2, :, 0]
        return out.reshape(b, gh, gw, 9, s * s)
    # the same without in-place writes, which are slow to differentiate: each shifted copy is the border row
    # (or column) of the adjacent cell followed by the rows of the cell itself
    out = q6
    for axis, gdim, odim in ((5, 1, 3), (6, 2, 4)):
        for step in (1, -1):
            edge = q6.narrow(axis, s - 1 if step == 1 else 0, 1)             # the row facing the next cell
            zg = torch.zeros_like(edge.narrow(gdim, 0, 1))
            edge = torch.cat([zg, edge.narrow(gdim, 0, edge.shape[gdim] - 1)] if step == 1 else
                             [edge.narrow(gdim, 1, edge.shape[gdim] - 1), zg], gdim)
            zo = torch.zeros_like(edge.narrow(odim, 0, 1))
            edge = torch.cat([edge.narrow(odim, 1, 2), zo] if step == 1 else [zo, edge.narrow(odim, 0, 2)], odim)
            body = q6.narrow(axis, 0 if step == 1 else 1, s - 1)
            out = out + torch.cat([edge, body] if step == 1 else [body, edge], axis)
    return out.reshape(b, gh, gw, 9, s * s)


class SoftCRISP(nn.Module):
    """Differentiable superpixels of a feature map.

    The defaults are meant for learned features (the output of a network). `SoftCRISP.for_lab(S)` gives settings for
    CIELAB images.

    Args:
        S: cell size in pixels; an image gives ceil(height / S) * ceil(width / S) clusters (see `cell_size`).
        f: reduction factor of the coarsest level; must divide S. None: the largest f <= 4 that divides S and leaves
            cells of at least 4 pixels, else 1.
        normalize: scale features (block means on the coarse levels) and cluster means to unit length, so that the
            assignment does not depend on the scale of the features.
        tau: temperature, in squared feature units (with normalize, squared distances are in [0, 4]).
        learn_tau: make tau a parameter (stored as its logarithm).
        m: compactness of the clustering, i.e. the feature distance that a distance of S pixels is worth.
        T: iterations of the soft k-means after the initial assignment.
        m_ref: compactness of the refinement.
        neighbor: the neighbor term, with a = mean of q over the pixel and its 4-neighbors:
            'linear': logits += beta * a. Its gradient is bounded by beta.
            'log':    logits += beta * log(5 a + 1e-8), the multiplicative form of the paper. Its gradient is
                      unbounded where a is small, so it is less suited to training.
        beta: weight of the neighbor term (0: none).
        detach_neighbor: treat the neighbor term as a constant in the backward pass.
        sweeps: refinement iterations on the coarsest level, on each intermediate level, and at full resolution.
        n_grad_levels: if given, gradients flow only through this many of the finest levels.
        backend: 'auto' runs the CUDA kernels for float32 and float64 CUDA tensors and PyTorch otherwise (also, with
            a warning, if the kernels cannot be compiled); 'cuda' raises an error instead of falling back; 'torch'
            always runs PyTorch.
    """

    def __init__(self, S: int, f: Optional[int] = None, normalize: bool = True, tau: float = 0.02,
                 learn_tau: bool = False, m: float = 0.4, T: int = 2, m_ref: float = 0.1,
                 neighbor: str = 'linear', beta: float = 4., detach_neighbor: bool = True,
                 sweeps: Tuple[int, int, int] = (3, 2, 2), n_grad_levels: Optional[int] = None,
                 backend: str = 'auto') -> None:
        super().__init__()
        if neighbor not in ('linear', 'log'):
            raise ValueError(f"neighbor must be 'linear' or 'log', but got {neighbor!r}")
        if backend not in ('auto', 'cuda', 'torch'):
            raise ValueError(f"backend must be 'auto', 'cuda' or 'torch', but got {backend!r}")
        if T < 0 or min(sweeps) < 0:
            raise ValueError('T and sweeps must not be negative')
        self.S, self.f, self.normalize, self.m, self.T, self.m_ref = S, reduction_factor(S, f), normalize, m, T, m_ref
        self.neighbor, self.beta, self.detach_neighbor = neighbor, beta, detach_neighbor
        self.sweeps, self.n_grad_levels, self.backend = tuple(sweeps), n_grad_levels, backend
        log_tau = torch.tensor(math.log(tau))
        if learn_tau:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer('log_tau', log_tau, persistent=False)

    @classmethod
    def for_lab(cls, S: int, f: Optional[int] = None, **kwargs) -> 'SoftCRISP':
        """Settings for CIELAB input with L in [0, 100] (squared Euclidean distance, multiplicative neighbor term)."""
        args = dict(normalize=False, tau=10., m=10., m_ref=0.5, neighbor='log', beta=2., detach_neighbor=False)
        args.update(kwargs)
        return cls(S, f, **args)

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: features of shape (batch, channels, height, width).

        Returns:
            q: (batch, 9, height, width), the distribution of each pixel over the 3 x 3 clusters around its cell, in
                raster order. `assignment_to_label`, `cluster_features` and `pixel_features` take it.
            feats: (batch, channels, ceil(height / S), ceil(width / S)), the cluster means (unit length if normalize).
            centers: (batch, 2, ceil(height / S), ceil(width / S)), the cluster centers (y, x) in pixels.
        """
        if self.backend != 'torch' and (x.is_cuda or self.backend == 'cuda'):
            reason = _soft_cuda.unavailable(self, x)
            if reason is None:
                return _soft_cuda.forward(self, x)
            if self.backend == 'cuda':
                raise RuntimeError(f'the CUDA kernels of SoftCRISP cannot run: {reason}')
            warnings.warn(f'SoftCRISP runs its slower PyTorch implementation: {reason}')
        return self._forward_torch(x)

    def _unit(self, v: torch.Tensor, dim: int) -> torch.Tensor:
        return v / v.square().sum(dim, keepdim=True).sqrt().clamp_min(1e-12) if self.normalize else v

    # Implementation notes. Inside a level everything is in the cell layout and positions are relative to
    # the center of the pixel's own cell, so the numbers stay small. The features and the two position
    # channels are one tensor xa = [x; pos], and the distance of a pixel to a candidate is expanded as
    #   |x - c|^2 + w |pos - center|^2 = (terms of the pixel only) - 2 [c, w center] . xa + |c|^2 + w |center|^2
    # The terms of the pixel only do not change the softmax over the candidates and are never computed.

    def _means(self, q, xa, w_cells, ctr, feats, centers):
        """the weighted means of the clusters; a cluster without mass keeps what it had.
        q: (b, gh, gw, 9, s*s), xa: (b, gh, gw, c + 2, s*s), ctr: (1, gh, gw, 1, 2) centers of the cells"""
        qw = q if w_cells is None else q * w_cells
        sums = qw @ xa.transpose(3, 4)                                   # (b, gh, gw, 9, c + 2)
        mass9 = qw.sum(4, keepdim=True)                                  # (b, gh, gw, 9, 1)
        c = sums.shape[-1] - 2
        tot = _to_clusters(torch.cat([sums[..., :c], sums[..., c:] + mass9 * ctr, mass9], 4))   # (b, c + 3, gh, gw)
        mass = tot[:, c + 2:]
        new_feats = self._unit(tot[:, :c] / mass.clamp_min(1e-8), 1)
        new_centers = tot[:, c:c + 2] / mass.clamp_min(1e-8)
        if feats is not None:
            empty = mass < 1e-6
            new_feats, new_centers = torch.where(empty, feats, new_feats), torch.where(empty, centers, new_centers)
        return new_feats, new_centers

    def _step(self, xa, w_cells, ctr, feats, centers, outside, weight, prior):
        """one assignment + update; returns q in the cell layout and the new means"""
        cf = _candidates(feats)                                          # (b, gh, gw, 9, c)
        cc = _candidates(centers) - ctr                                  # (b, gh, gw, 9, 2), relative to the cell
        inv_tau = 1 / self.tau
        bias = (cf.square().sum(4, keepdim=True) + weight * cc.square().sum(4, keepdim=True)) * inv_tau
        bias = bias.masked_fill(outside, torch.inf)
        logits = (torch.cat([cf, weight * cc], 4) * (2 * inv_tau)) @ xa - bias
        if prior is not None:
            if self.detach_neighbor:
                prior = prior.detach()
            logits = logits + (prior * (self.beta / 5) if self.neighbor == 'linear' else self.beta * torch.log(prior + 1e-8))
        q = logits.softmax(3)
        return (q,) + self._means(q, xa, w_cells, ctr, feats, centers)

    def _forward_torch(self, x):
        b, _, H, W = x.shape
        S = self.S
        gh, gw = math.ceil(H / S), math.ceil(W / S)
        Hp, Wp = gh * S, gw * S
        valid = None
        if (Hp, Wp) != (H, W):
            valid = F.pad(x.new_ones(1, 1, H, W), (0, Wp - W, 0, Hp - H))
            x = F.pad(x, (0, Wp - W, 0, Hp - H))
        outside = (_candidates(x.new_ones(1, 1, gh, gw)) == 0).reshape(1, gh, gw, 9, 1)
        # centers of the cells, (y, x) in pixels
        cy = torch.arange(gh, device=x.device, dtype=x.dtype) * S + (S - 1) / 2
        cx = torch.arange(gw, device=x.device, dtype=x.dtype) * S + (S - 1) / 2
        ctr = torch.stack(torch.meshgrid(cy, cx, indexing='ij'), -1).reshape(1, gh, gw, 1, 2)
        chain = levels(self.f)
        q = feats = centers = None
        for li, f in enumerate(chain):
            s = S // f
            grad = torch.is_grad_enabled() and (self.n_grad_levels is None or li >= len(chain) - self.n_grad_levels)
            with torch.set_grad_enabled(grad):
                # block means of the features; the fraction of real pixels in each block if the image is padded
                w_cells = None
                if valid is None:
                    xf = F.avg_pool2d(x, f) if f > 1 else x
                else:
                    wf = F.avg_pool2d(valid, f) if f > 1 else valid
                    xf = F.avg_pool2d(x, f) / wf.clamp_min(1e-8) if f > 1 else x
                    w_cells = _to_cells(wf, s)
                # the positions of the s x s pixels of a cell, relative to its center
                loc = (torch.arange(s, device=x.device, dtype=x.dtype) + 0.5) * f - 0.5 - (S - 1) / 2
                loc = torch.stack(torch.meshgrid(loc, loc, indexing='ij'), 0).reshape(1, 1, 1, 2, s * s)
                xa = torch.cat([_to_cells(self._unit(xf, 1), s), loc.expand(b, gh, gw, -1, -1)], 3)
                if li == 0:
                    # the grid as the initial clusters, then the soft k-means
                    own = xa.new_zeros(1, 1, 1, 9, 1)
                    own[:, :, :, 4] = 1.
                    feats, centers = self._means(own.expand(b, gh, gw, 9, s * s), xa, w_cells, ctr, None, None)
                    for _ in range(self.T + 1):
                        q, feats, centers = self._step(xa, w_cells, ctr, feats, centers, outside, (self.m / S) ** 2, None)
                    n_iter = self.sweeps[0]
                else:
                    # the assignment of the coarser level, and the means it gives on this one
                    r, sp = chain[li - 1] // f, S // chain[li - 1]
                    q = q.reshape(b, gh, gw, 9, sp, sp).repeat_interleave(r, 4).repeat_interleave(r, 5).reshape(b, gh, gw, 9, s * s)
                    feats, centers = self._means(q, xa, w_cells, ctr, feats, centers)
                    n_iter = self.sweeps[2] if f == 1 else self.sweeps[1]
                for _ in range(n_iter):
                    prior = None
                    if self.beta > 0:
                        prior = _neighbor_sum(q.detach() if self.detach_neighbor else q, s)
                    q, feats, centers = self._step(xa, w_cells, ctr, feats, centers, outside, (self.m_ref / S) ** 2, prior)
        return _from_cells(q, S // chain[-1])[..., :H, :W], feats, centers

    def extra_repr(self) -> str:
        return (f'S={self.S}, f={self.f}, normalize={self.normalize}, tau={self.tau.item():.4g}, m={self.m}, T={self.T}, '
                f'm_ref={self.m_ref}, neighbor={self.neighbor!r}, beta={self.beta}, '
                f'detach_neighbor={self.detach_neighbor}, sweeps={self.sweeps}, n_grad_levels={self.n_grad_levels}, '
                f'backend={self.backend!r}')


def assignment_to_label(q: torch.Tensor, S: int) -> torch.Tensor:
    """(batch, 9, height, width) -> (batch, height, width) long: the most likely cluster, numbered on the grid"""
    b, _, H, W = q.shape
    gw = math.ceil(W / S)
    j = q.argmax(1)
    cy = (torch.arange(H, device=q.device) // S).reshape(1, H, 1) + j // 3 - 1
    cx = (torch.arange(W, device=q.device) // S).reshape(1, 1, W) + j % 3 - 1
    return cy * gw + cx


def cluster_features(x: torch.Tensor, q: torch.Tensor, S: int) -> torch.Tensor:
    """mean of x (batch, channels, height, width) over each cluster, weighted by q -> (batch, channels, gh, gw)"""
    H, W = x.shape[-2:]
    Hp, Wp = math.ceil(H / S) * S, math.ceil(W / S) * S
    x, q = F.pad(x, (0, Wp - W, 0, Hp - H)), F.pad(q, (0, Wp - W, 0, Hp - H))
    qc = _to_cells(q, S)
    return _to_clusters(qc @ _to_cells(x, S).transpose(3, 4)) / _to_clusters(qc.sum(4, keepdim=True)).clamp_min(1e-8)


def pixel_features(c: torch.Tensor, q: torch.Tensor, S: int) -> torch.Tensor:
    """the transpose of cluster_features: each pixel gets the mean of c (batch, channels, gh, gw) over its
    candidate clusters, weighted by q -> (batch, channels, height, width)"""
    H, W = q.shape[-2:]
    out = 0
    p = F.pad(c, (1, 1, 1, 1))
    gh, gw = c.shape[-2:]
    for j, (dy, dx) in enumerate(OFFSETS):
        cand = p[:, :, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw].repeat_interleave(S, 2).repeat_interleave(S, 3)
        out = out + cand[..., :H, :W] * q[:, j:j + 1]
    return out
