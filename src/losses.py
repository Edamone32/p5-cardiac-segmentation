"""Segmentation losses, and why the compound one is the default.

  cross_entropy    Per-pixel. With 88% background it is dominated by the easy
                   class, and a model that predicts all background reaches a low
                   CE quickly. Well-behaved gradients everywhere, though.

  dice             Optimises the metric directly and is scale-invariant, so the
                   thin myocardium counts as much as the large background.
                   BUT: it is non-convex, and at initialisation the predicted
                   overlap with a small class is ~0, so the gradient is tiny —
                   the classic "Dice loss will not train from scratch" problem.

  dice_ce          Sum of the two. CE provides usable gradients early, Dice
                   takes over once there is overlap to optimise. This is the
                   standard answer to "Dice loss is unstable at initialisation,
                   how did you handle it?" and it is why this is the default.

  focal_tversky    Tversky generalises Dice with separate weights on false
                   positives (alpha) and false negatives (beta). With beta >
                   alpha it penalises MISSED foreground harder than spurious
                   foreground — the right asymmetry for a thin structure that a
                   model is tempted to erode away. The focal exponent gamma then
                   down-weights the classes it has already got right, so late in
                   training the gradient concentrates on the hard class.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def one_hot(y: torch.Tensor, n_classes: int) -> torch.Tensor:
    return F.one_hot(y, n_classes).permute(0, 3, 1, 2).float()


def soft_dice(logits: torch.Tensor, y: torch.Tensor, n_classes: int = 4,
              eps: float = 1e-6, ignore_background: bool = True) -> torch.Tensor:
    """1 - mean Dice over classes.

    ignore_background=True by default: including it lets a model score 0.94
    mean Dice by getting the background right, which flatters the number and
    weakens the gradient on the classes anyone cares about.
    """
    p = F.softmax(logits, dim=1)
    t = one_hot(y, n_classes)
    dims = (0, 2, 3)
    inter = (p * t).sum(dims)
    denom = p.sum(dims) + t.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    if ignore_background:
        dice = dice[1:]
    return 1 - dice.mean()


def tversky(logits, y, n_classes=4, alpha=0.3, beta=0.7, eps=1e-6):
    p = F.softmax(logits, dim=1)
    t = one_hot(y, n_classes)
    dims = (0, 2, 3)
    tp = (p * t).sum(dims)
    fp = (p * (1 - t)).sum(dims)
    fn = ((1 - p) * t).sum(dims)
    return ((tp + eps) / (tp + alpha * fp + beta * fn + eps))[1:]


class Loss(nn.Module):
    def __init__(self, kind: str = "dice_ce", n_classes: int = 4,
                 class_weights: torch.Tensor | None = None):
        super().__init__()
        self.kind = kind
        self.n_classes = n_classes
        self.register_buffer("w", class_weights if class_weights is not None
                             else torch.ones(n_classes))

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.kind == "ce":
            return F.cross_entropy(logits, y, weight=self.w)
        if self.kind == "dice":
            return soft_dice(logits, y, self.n_classes)
        if self.kind == "dice_ce":
            return soft_dice(logits, y, self.n_classes) + \
                F.cross_entropy(logits, y, weight=self.w)
        if self.kind == "focal_tversky":
            gamma = 0.75
            return ((1 - tversky(logits, y, self.n_classes)) ** gamma).mean()
        raise ValueError(self.kind)


LOSSES = ["ce", "dice", "dice_ce", "focal_tversky"]
