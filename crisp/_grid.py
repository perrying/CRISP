"""The cell size S and the reduction factors f of the levels, shared by CRISP and SoftCRISP."""
from typing import List, Optional


def cell_size(height: int, width: int, n_superpixels: int) -> int:
    """The cell size S that gives about n_superpixels on an image of height x width pixels.

    S is close to sqrt(height * width / n_superpixels), rounded to a multiple of 4, 3 or 2 where that changes it by
    at most 6%, so that the clustering can run on a reduced image.
    """
    r = (height * width / n_superpixels) ** 0.5
    for f in (4, 3, 2):
        s = int(r / f + 0.5)
        if s >= 4 and abs(s * f - r) <= 0.06 * r:
            return s * f
    return max(1, int(r + 0.5))


def reduction_factor(S: int, f: Optional[int] = None) -> int:
    """f if it is valid for S. For None, the largest f <= 4 that divides S and leaves cells of at least 4 pixels, else 1."""
    if S < 1:
        raise ValueError(f'S must be positive, but got {S}')
    if f is None:
        return next((g for g in (4, 3, 2) if S % g == 0 and S // g >= 4), 1)
    if f < 1 or S % f != 0:
        raise ValueError(f'S={S} must be divisible by f={f}')
    return f


def levels(f: int) -> List[int]:
    """The reduction factors from f down to 1, divided by 2 or 3 from level to level."""
    out = [f]
    while f > 1:
        f = f // 2 if f % 2 == 0 else f // 3 if f % 3 == 0 else 1
        out.append(f)
    return out
