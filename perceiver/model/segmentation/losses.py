from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Cross-entropy + soft Dice on softmax probabilities (nnU-Net style: batch Dice, background excluded).

    Unlike the 2023 loss (0.9 CE + 0.1 Dice), both terms have weight 1, so small organs are not drowned out by
    background voxels.
    """

    def __init__(self, ce_weight: float = 1.0, dice_weight: float = 1.0, batch_dice: bool = True, smooth: float = 1e-5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.batch_dice = batch_dice
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        target = target.long()
        ce = F.cross_entropy(logits, target)
        probs = logits.softmax(dim=1)
        onehot = torch.zeros_like(probs).scatter_(1, target[:, None], 1.0)
        axes = (0,) + tuple(range(2, logits.ndim)) if self.batch_dice else tuple(range(2, logits.ndim))
        intersect = (probs * onehot).sum(axes)
        denom = probs.sum(axes) + onehot.sum(axes)
        dice = (2 * intersect + self.smooth) / (denom + self.smooth).clamp_min(1e-8)
        dice = dice[1:] if self.batch_dice else dice[:, 1:]
        return self.ce_weight * ce + self.dice_weight * (1.0 - dice.mean())


class DeepSupervisionLoss(nn.Module):
    """Weighted loss over decoder outputs (full resolution first), weights 1, 1/2, 1/4, ... normalised."""

    def __init__(self, loss: nn.Module):
        super().__init__()
        self.loss = loss

    def forward(self, outputs: Sequence[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        weights = torch.tensor([0.5**i for i in range(len(outputs))])
        weights = weights / weights.sum()
        total = 0.0
        for w, out in zip(weights.tolist(), outputs):
            t = target
            if out.shape[2:] != target.shape[1:]:
                t = F.interpolate(target[:, None].float(), size=out.shape[2:], mode="nearest")[:, 0].long()
            total = total + w * self.loss(out, t)
        return total
