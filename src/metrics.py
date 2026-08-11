"""Segmentation metrics: Dice, HD95, ASSD — and never pixel accuracy.

WHY NOT PIXEL ACCURACY
----------------------
88% of pixels are background. "Predict all background" scores 88% pixel
accuracy and has zero clinical value. This is the exact same lesson as the 8%
default rate in P1, in a different modality.

DICE vs HD95 — they measure different failures
----------------------------------------------
Dice is an *overlap* measure. It is dominated by the interior of the region, so
it is insensitive to a boundary that is a pixel or two off — and almost blind to
a small spurious blob far away from the organ, which barely changes the union.

HD95 is a *distance* measure: the 95th percentile of the distances from each
predicted boundary point to the nearest ground-truth boundary point (and back).
It is the metric that notices a stray false-positive island 30 pixels away —
exactly the failure that would make a clinician distrust the output. A model can
have Dice 0.92 and HD95 of 25mm, and that model is not deployable.

**Why the 95th percentile and not the maximum**: plain Hausdorff is the
*maximum* distance, so a single mislabelled voxel sets the score for the whole
volume. It is unusable as a comparison metric because it measures the worst
outlier rather than the boundary. HD95 discards the top 5% and becomes stable.

Empty-prediction convention (this matters and papers differ):
  * GT empty and prediction empty  -> Dice 1.0, HD95 0.0 (correctly found nothing)
  * exactly one of them empty      -> Dice 0.0, HD95 NaN (distance is undefined;
                                      reporting a large finite number here is a
                                      silent choice that changes the mean)
The convention is stated because it changes reported numbers by several points,
and "what did you do with empty slices?" is a fair question.
"""
from __future__ import annotations

import numpy as np


def dice_score(pred: np.ndarray, gt: np.ndarray, n_classes: int = 4) -> np.ndarray:
    """Per-class Dice for one 2-D slice or a whole volume. NaN where undefined."""
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        p, g = pred == c, gt == c
        sp, sg = p.sum(), g.sum()
        if sp == 0 and sg == 0:
            out[c] = 1.0
        elif sp == 0 or sg == 0:
            out[c] = 0.0
        else:
            out[c] = 2.0 * np.logical_and(p, g).sum() / (sp + sg)
    return out


# --------------------------------------------------------------------------- #
def _boundary(mask: np.ndarray) -> np.ndarray:
    """Coordinates of boundary pixels: foreground pixels with a background
    4-neighbour."""
    if not mask.any():
        return np.empty((0, 2))
    p = np.pad(mask, 1, constant_values=False)
    interior = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] &
                p[1:-1, :-2] & p[1:-1, 2:])
    return np.argwhere(mask & ~interior).astype(float)


def _directed_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from every point of a to the nearest point of b.

    Brute-force O(|a||b|). At 96x96 the boundaries are a few hundred points, so
    this is ~1e5 operations — a KD-tree would be slower once you count building
    it. It would not scale to 3-D volumes at full resolution, where scipy's
    distance transform is the right tool.
    """
    if len(a) == 0 or len(b) == 0:
        return np.array([])
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return d.min(axis=1)


def hd95(pred: np.ndarray, gt: np.ndarray, n_classes: int = 4,
         spacing: float = 1.0) -> np.ndarray:
    """95th-percentile symmetric Hausdorff distance, per class, in pixels
    (multiply by `spacing` for mm)."""
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        p, g = pred == c, gt == c
        if not p.any() and not g.any():
            out[c] = 0.0
            continue
        if not p.any() or not g.any():
            out[c] = np.nan          # undefined; see the module docstring
            continue
        bp, bg = _boundary(p), _boundary(g)
        d = np.concatenate([_directed_distances(bp, bg),
                            _directed_distances(bg, bp)])
        out[c] = float(np.percentile(d, 95) * spacing) if len(d) else np.nan
    return out


def assd(pred: np.ndarray, gt: np.ndarray, n_classes: int = 4,
         spacing: float = 1.0) -> np.ndarray:
    """Average symmetric surface distance — the mean counterpart of HD95."""
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        p, g = pred == c, gt == c
        if not p.any() or not g.any():
            out[c] = 0.0 if (not p.any() and not g.any()) else np.nan
            continue
        d = np.concatenate([_directed_distances(_boundary(p), _boundary(g)),
                            _directed_distances(_boundary(g), _boundary(p))])
        out[c] = float(d.mean() * spacing) if len(d) else np.nan
    return out


def evaluate_volume(pred: np.ndarray, gt: np.ndarray, n_classes: int = 4) -> dict:
    """Metrics computed on the WHOLE VOLUME, not averaged over slices.

    This is not a detail. Averaging per-slice Dice gives an apical slice with 12
    foreground pixels the same weight as a mid-ventricular slice with 400, and
    since apical slices are the hardest, per-slice averaging systematically
    under-reports. ACDC scores at volume level; so does this.
    """
    d = dice_score(pred, gt, n_classes)
    h = np.array([hd95(pred[i], gt[i], n_classes) for i in range(len(pred))])
    a = np.array([assd(pred[i], gt[i], n_classes) for i in range(len(pred))])
    with np.errstate(invalid="ignore"):
        return {"dice": d,
                "hd95": np.nanmean(h, axis=0),
                "assd": np.nanmean(a, axis=0)}


def pixel_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    """Computed only so the README can show how misleading it is."""
    return float((pred == gt).mean())
