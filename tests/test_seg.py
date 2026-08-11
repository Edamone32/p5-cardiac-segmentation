"""Tests for the segmentation pipeline. The split test and the metric tests are
the ones that would silently invalidate every reported number."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics as MET                                                # noqa: E402
from data import (LABELS, N_CLASSES, make_phantom, patient_level_split,  # noqa: E402
                  to_slices)
from losses import Loss, soft_dice                                   # noqa: E402
from models import build, n_params                                   # noqa: E402


# ------------------------------------------------------------------ splits --
def test_splits_are_patient_disjoint():
    """THE test. Slice-level splitting puts adjacent slices of the same heart on
    both sides and inflates Dice by several points."""
    vols = make_phantom(n_patients=12, seed=0)
    tr, va, te = patient_level_split(vols, seed=0)
    a = {v.patient_id for v in tr}
    b = {v.patient_id for v in va}
    c = {v.patient_id for v in te}
    assert not (a & b) and not (a & c) and not (b & c)
    assert a and b and c


def test_both_phases_of_a_patient_land_in_the_same_split():
    """ED and ES share anatomy. Splitting them across train/test is leakage even
    though they are different images."""
    vols = make_phantom(n_patients=12, seed=0)
    tr, va, te = patient_level_split(vols, seed=0)
    for group in (tr, va, te):
        for pid in {v.patient_id for v in group}:
            phases = {v.phase for v in group if v.patient_id == pid}
            assert phases == {"ED", "ES"}


# -------------------------------------------------------------------- data --
def test_label_values_are_valid_and_imbalanced():
    vols = make_phantom(n_patients=6, seed=1)
    _, y, _ = to_slices(vols)
    assert set(np.unique(y)) <= set(range(N_CLASSES))
    frac_bg = float(np.mean(y == 0))
    assert frac_bg > 0.80, "background should dominate; that is why Dice is used"
    for c in (1, 2, 3):
        assert 0.01 < np.mean(y == c) < 0.15


def test_images_are_normalised():
    vols = make_phantom(n_patients=3, seed=2)
    x, _, _ = to_slices(vols)
    assert x.min() >= -1e-6 and x.max() <= 1 + 1e-6


# ----------------------------------------------------------------- metrics --
def test_dice_of_a_perfect_prediction_is_one():
    gt = np.zeros((4, 16, 16), dtype=int)
    gt[:, 4:10, 4:10] = 2
    np.testing.assert_allclose(MET.dice_score(gt, gt, N_CLASSES), 1.0)


def test_dice_of_an_empty_prediction_is_zero_when_the_class_exists():
    gt = np.zeros((16, 16), dtype=int)
    gt[4:10, 4:10] = 2
    pred = np.zeros_like(gt)
    d = MET.dice_score(pred, gt, N_CLASSES)
    assert d[2] == 0.0
    assert d[1] == 1.0        # class absent from both -> correctly found nothing


def test_hd95_is_zero_for_identical_masks_and_positive_otherwise():
    gt = np.zeros((32, 32), dtype=int)
    gt[8:20, 8:20] = 3
    assert MET.hd95(gt, gt, N_CLASSES)[3] == pytest.approx(0.0)
    shifted = np.zeros_like(gt)
    shifted[10:22, 8:20] = 3
    assert MET.hd95(shifted, gt, N_CLASSES)[3] > 0


def test_hd95_is_robust_to_a_tiny_outlier_by_design():
    """This is what the 95th percentile BUYS, and the test exists because the
    obvious intuition is wrong.

    A 3x3 stray blob 30 pixels away raises HD95 by only ~1.3 px, because those
    9 boundary points are under 5% of the boundary and are exactly what the
    percentile discards. Plain (max) Hausdorff would jump to ~40 px. That
    robustness is the reason HD95 is the reported metric — a single mislabelled
    voxel should not set the score for a whole volume — and it is also its
    limitation: HD95 will not catch a small false-positive island either."""
    gt = np.zeros((64, 64), dtype=int)
    gt[20:40, 20:40] = 3
    pred = gt.copy()
    pred[0:3, 0:3] = 3                       # 9 stray voxels, 30+ px away
    d_drop = MET.dice_score(gt, gt, N_CLASSES)[3] - MET.dice_score(pred, gt, N_CLASSES)[3]
    h_rise = MET.hd95(pred, gt, N_CLASSES)[3] - MET.hd95(gt, gt, N_CLASSES)[3]
    assert d_drop < 0.02          # Dice barely notices
    assert 0 < h_rise < 5         # nor does HD95, and that is deliberate


def test_hd95_catches_a_systematic_boundary_error_that_dice_tolerates():
    """The complementary case, and the actual reason both metrics are reported.
    A large displaced false-positive region costs a modest amount of Dice and a
    great deal of HD95."""
    gt = np.zeros((64, 64), dtype=int)
    gt[20:40, 20:40] = 3
    pred = gt.copy()
    pred[0:10, 0:10] = 3                     # a 100-voxel region, far away
    d_drop = MET.dice_score(gt, gt, N_CLASSES)[3] - MET.dice_score(pred, gt, N_CLASSES)[3]
    h_rise = MET.hd95(pred, gt, N_CLASSES)[3] - MET.hd95(gt, gt, N_CLASSES)[3]
    assert d_drop < 0.15          # Dice: a small penalty
    assert h_rise > 15            # HD95: a large one


def test_hd95_is_undefined_rather_than_huge_when_one_mask_is_empty():
    gt = np.zeros((16, 16), dtype=int)
    gt[4:8, 4:8] = 1
    assert np.isnan(MET.hd95(np.zeros_like(gt), gt, N_CLASSES)[1])


def test_pixel_accuracy_is_misleading():
    """Encoded as a test so the README's claim is checkable."""
    gt = np.zeros((64, 64), dtype=int)
    gt[28:36, 28:36] = 2
    all_background = np.zeros_like(gt)
    assert MET.pixel_accuracy(all_background, gt) > 0.98
    assert MET.dice_score(all_background, gt, N_CLASSES)[2] == 0.0


# ------------------------------------------------------------------ losses --
def test_dice_loss_is_zero_for_a_perfect_prediction():
    y = torch.zeros(2, 8, 8, dtype=torch.long)
    y[:, 2:5, 2:5] = 1
    logits = torch.full((2, N_CLASSES, 8, 8), -20.0)
    logits.scatter_(1, y.unsqueeze(1), 20.0)
    assert soft_dice(logits, y, N_CLASSES).item() < 0.01


def test_all_losses_produce_finite_gradients_at_initialisation():
    """Dice loss is famous for vanishing gradients at init on a tiny foreground
    class; this asserts every loss in the ablation is at least trainable."""
    m = build("unet", base=4)
    x = torch.rand(2, 1, 32, 32)
    y = torch.zeros(2, 32, 32, dtype=torch.long)
    y[:, 12:18, 12:18] = 2
    for kind in ["ce", "dice", "dice_ce", "focal_tversky"]:
        m.zero_grad()
        loss = Loss(kind, N_CLASSES)(m(x), y)
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        assert torch.isfinite(loss) and torch.isfinite(g).all()
        assert g.abs().sum() > 0, f"{kind} produced zero gradient everywhere"


# ------------------------------------------------------------------ models --
@pytest.mark.parametrize("arch", ["unet", "attention_unet", "unet_no_skips"])
def test_forward_shapes(arch):
    m = build(arch, base=8)
    out = m(torch.rand(2, 1, 96, 96))
    assert out.shape == (2, N_CLASSES, 96, 96)
    assert n_params(m) > 1000


def test_attention_gate_produces_a_map_in_zero_one():
    m = build("attention_unet", base=8)
    _, maps = m(torch.rand(1, 1, 96, 96), return_attention=True)
    assert maps, "attention model returned no attention maps"
    for a in maps:
        assert a.min() >= 0 and a.max() <= 1
        assert a.shape[1] == 1


def test_skip_connections_change_the_parameter_count():
    assert n_params(build("unet", base=8)) > n_params(build("unet_no_skips", base=8))
