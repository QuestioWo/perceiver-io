import itertools
import math
from typing import Callable, Sequence

import torch
import torch.nn.functional as F


def gaussian_importance_map(patch_size: Sequence[int], sigma_scale: float = 0.125, device="cpu") -> torch.Tensor:
    coords = [torch.arange(s, device=device, dtype=torch.float32) - (s - 1) / 2 for s in patch_size]
    g = None
    for c, s in zip(coords, patch_size):
        g1 = torch.exp(-0.5 * (c / (s * sigma_scale)) ** 2)
        g = g1 if g is None else g[..., None] * g1
    g = g / g.max()
    return g.clamp_min(g[g > 0].min())


def window_starts(size: int, patch: int, step: float) -> list:
    if size <= patch:
        return [0]
    n = math.ceil((size - patch) / (patch * step)) + 1
    return [int(round(i * (size - patch) / (n - 1))) for i in range(n)]


@torch.no_grad()
def sliding_window_inference(
    predict: Callable[[torch.Tensor], torch.Tensor],
    image: torch.Tensor,
    patch_size: Sequence[int],
    num_classes: int,
    step: float = 0.5,
    batch_size: int = 2,
    pad_value: float = None,
    accumulate_dtype=torch.float16,
) -> torch.Tensor:
    """Gaussian-weighted sliding window over a (1, C_in, Z, Y, X) image; returns (num_classes, Z, Y, X) averaged
    logits on the image's device. `predict` maps a (B, C_in, *patch) batch to (B, num_classes, *patch) logits."""
    _, _, *shape = image.shape
    pads = [max(0, p - s) for s, p in zip(shape, patch_size)]
    if any(pads):
        pad_value = float(image.min()) if pad_value is None else pad_value
        pad_cfg = []
        for p in reversed(pads):
            pad_cfg += [p // 2, p - p // 2]
        image = F.pad(image, pad_cfg, value=pad_value)
    padded_shape = image.shape[2:]
    weight = gaussian_importance_map(patch_size, device=image.device)
    logits = torch.zeros((num_classes, *padded_shape), device=image.device, dtype=accumulate_dtype)
    norm = torch.zeros(padded_shape, device=image.device, dtype=torch.float32)
    starts = list(itertools.product(*[window_starts(s, p, step) for s, p in zip(padded_shape, patch_size)]))
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        batch = torch.cat(
            [image[(slice(None), slice(None)) + tuple(slice(a, a + p) for a, p in zip(st, patch_size))] for st in chunk]
        )
        out = predict(batch).float() * weight
        for st, o in zip(chunk, out):
            sl = tuple(slice(a, a + p) for a, p in zip(st, patch_size))
            logits[(slice(None),) + sl] += o.to(accumulate_dtype)
            norm[sl] += weight
    for c in range(num_classes):  # per class, to avoid a full-size float32 copy
        logits[c] = (logits[c].float() / norm).to(accumulate_dtype)
    if any(pads):
        sl = tuple(slice(p // 2, p // 2 + s) for p, s in zip(pads, shape))
        logits = logits[(slice(None),) + sl]
    return logits

