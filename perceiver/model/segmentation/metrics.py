from typing import Sequence

import numpy as np
from scipy import ndimage


def dice_per_class(pred: np.ndarray, target: np.ndarray, num_classes: int, exclude=()) -> np.ndarray:
    """Dice for classes 1..num_classes-1; NaN where excluded or absent in both prediction and target."""
    out = np.full(num_classes - 1, np.nan)
    for c in range(1, num_classes):
        if c in exclude:
            continue
        p, t = pred == c, target == c
        ps, ts = p.sum(), t.sum()
        if ps == 0 and ts == 0:
            continue
        out[c - 1] = 2.0 * np.logical_and(p, t).sum() / (ps + ts)
    return out


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)


def hd95(pred: np.ndarray, target: np.ndarray, spacing_zyx: Sequence[float]) -> float:
    """95th percentile symmetric surface distance in mm (NaN if either mask is empty)."""
    if not pred.any() or not target.any():
        return float("nan")
    union = pred | target
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, t = _surface(pred[sl]), _surface(target[sl])
    dt_t = ndimage.distance_transform_edt(~t, sampling=spacing_zyx)
    dt_p = ndimage.distance_transform_edt(~p, sampling=spacing_zyx)
    d = np.concatenate([dt_t[p], dt_p[t]])
    return float(np.percentile(d, 95))
