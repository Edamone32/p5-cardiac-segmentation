"""Cardiac short-axis MRI data.

TWO SOURCES, ONE INTERFACE
--------------------------
`load_acdc()`     reads the real ACDC challenge data (NIfTI, 100 patients) if it
                  has been downloaded. Registration required; see README.
`make_phantom()`  generates a synthetic short-axis phantom with the same label
                  convention (0 background, 1 RV cavity, 2 myocardium, 3 LV
                  cavity) so the whole pipeline runs today.

Both return the same `(images, masks, patient_ids)` triple, so `train.py` does
not know which it got.

WHAT THE PHANTOM REPRODUCES — and why each one matters
------------------------------------------------------
A phantom of clean circles would give Dice 0.99 and teach nothing. These are the
properties that make the task behave like the real one:

  * **Class imbalance by geometry.** Background is ~86% of pixels, myocardium a
    thin ~4% annulus (measured: run `python src/data.py`). This is why pixel accuracy is meaningless here and why
    myocardium is always the worst class in published ACDC results.
  * **Slice position.** Basal slices show the outflow tract, apical slices are
    tiny and ambiguous. Apex/base slices are genuinely harder — real papers
    report exactly this gradient.
  * **Rician noise**, not Gaussian. MRI magnitude images are the modulus of a
    complex signal, so noise is Rician and does not have zero mean at low SNR.
  * **Bias field.** A smooth multiplicative intensity gradient from coil
    sensitivity. It makes a fixed intensity threshold useless, which is the
    entire reason a learned model is needed.
  * **Partial volume** at boundaries: a voxel spanning myocardium and blood
    takes an intermediate intensity. This is where the Dice loss is actually
    lost, and why boundary-aware losses help.
  * **Papillary muscles** — myocardium-intensity blobs *inside* the LV cavity.
    A real and well-known source of segmentation error, and a nice thing to be
    able to point at in an error analysis.
  * **Inter-patient variation** in contrast, size, and noise level, so a model
    cannot memorise one intensity mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS = {0: "background", 1: "RV", 2: "myocardium", 3: "LV"}
N_CLASSES = 4


@dataclass
class Volume:
    image: np.ndarray       # (n_slices, H, W) float32, roughly [0, 1]
    mask: np.ndarray        # (n_slices, H, W) int64 in {0,1,2,3}
    patient_id: str
    phase: str              # "ED" or "ES"


# --------------------------------------------------------------------------- #
def _disk(yy, xx, cy, cx, r, ry_scale=1.0, angle=0.0):
    y = (yy - cy) / ry_scale
    x = xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    xr, yr = ca * x + sa * y, -sa * x + ca * y
    return (xr ** 2 + yr ** 2) <= r ** 2


def _bias_field(shape, rng, strength=0.35):
    """Smooth multiplicative intensity gradient, as produced by coil
    sensitivity. Built from a few low-frequency cosines rather than a smoothed
    random field, which is cheap and has the right spatial scale."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    f = np.zeros(shape)
    for _ in range(3):
        a, b = rng.uniform(0.5, 2.0, 2)
        ph = rng.uniform(0, 2 * np.pi, 2)
        f += np.cos(2 * np.pi * a * xx + ph[0]) * np.cos(2 * np.pi * b * yy + ph[1])
    f /= 3
    return 1.0 + strength * f


def _rician(clean, sigma, rng):
    """Magnitude of a complex signal with Gaussian noise in each channel."""
    re = clean + rng.normal(0, sigma, clean.shape)
    im = rng.normal(0, sigma, clean.shape)
    return np.sqrt(re ** 2 + im ** 2)


def make_patient(pid: str, rng: np.random.Generator, size: int = 96,
                 n_slices: int = 8, phase: str = "ED") -> Volume:
    imgs = np.zeros((n_slices, size, size), dtype=np.float32)
    masks = np.zeros((n_slices, size, size), dtype=np.int64)

    # ---- per-patient anatomy and acquisition -------------------------------
    base_lv_r = rng.uniform(0.115, 0.165) * size
    wall = rng.uniform(0.030, 0.055) * size          # myocardial thickness
    rv_scale = rng.uniform(1.05, 1.5)
    cy0, cx0 = size * 0.5 + rng.normal(0, 2, 2)
    tilt = rng.uniform(-0.4, 0.4)
    # tissue intensities: blood is bright on cine SSFP, myocardium is mid-grey
    i_bg = 0.10
    i_blood = rng.uniform(0.78, 0.95)
    # ~20% of scans have poor blood-myocardium contrast (bad shim, wrong flip
    # angle, or simply a difficult patient). These are the cases that dominate
    # the low tail of the Dice distribution in real studies, and a phantom
    # without them produces a model that looks better than it is.
    i_myo = (i_blood * rng.uniform(0.72, 0.85) if rng.random() < 0.20
             else rng.uniform(0.38, 0.52))
    sigma = rng.uniform(0.10, 0.22)                  # SNR varies between scans
    if phase == "ES":                                 # end-systole: contracted
        base_lv_r *= 0.68
        wall *= 1.35

    yy, xx = np.mgrid[0:size, 0:size].astype(float)

    for s in range(n_slices):
        # z runs base (0) -> apex (1); the heart tapers towards the apex
        z = s / max(n_slices - 1, 1)
        taper = np.clip(1.15 - 0.85 * z ** 1.6, 0.15, 1.15)
        lv_r = base_lv_r * taper
        w = wall * np.clip(taper, 0.45, 1.0)
        # per-slice jitter: short-axis stacks are acquired over several
        # breath-holds, so slices are not perfectly registered to each other
        cy = cy0 + 1.5 * z + rng.normal(0, 0.9)
        cx = cx0 - 1.0 * z + rng.normal(0, 0.9)

        m = np.zeros((size, size), dtype=np.int64)
        # myocardium = annulus, LV cavity = inner disk
        outer = _disk(yy, xx, cy, cx, lv_r + w, 1.0, tilt)
        inner = _disk(yy, xx, cy, cx, lv_r, 1.0, tilt)
        m[outer] = 2
        m[inner] = 3

        # RV: a larger, flatter crescent to the left, minus the LV+wall
        rv_cx = cx - (lv_r + w) * 0.95
        rv = _disk(yy, xx, cy - 1, rv_cx, (lv_r + w) * rng.uniform(0.80, 1.05),
                   rv_scale, tilt)
        rv &= ~outer
        # the RV cavity thins towards the apex and disappears at the tip
        if z > 0.85:
            rv[:] = False
        m[rv] = 1

        # papillary muscles: myocardium-intensity blobs inside the LV cavity.
        # Deliberately NOT labelled as myocardium — that matches the ACDC
        # convention and is a real source of false positives.
        n_pap = rng.integers(0, 3) if lv_r > 6 else 0
        pap = np.zeros_like(m, dtype=bool)
        for _ in range(n_pap):
            a = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(0.35, 0.7) * lv_r
            pap |= _disk(yy, xx, cy + rr * np.sin(a), cx + rr * np.cos(a),
                         rng.uniform(1.2, 2.6))
        pap &= (m == 3)

        # ---- basal outflow tract: a blood-intensity structure adjacent to the
        # LV that is labelled BACKGROUND. It is the main source of confusion on
        # basal slices in real ACDC, and without it the task is too easy.
        lvot = np.zeros_like(m, dtype=bool)
        if z < 0.25:
            lvot = _disk(yy, xx, cy + (lv_r + w) * 1.05, cx + (lv_r + w) * 0.5,
                         lv_r * rng.uniform(0.45, 0.8), 1.3, tilt)
            lvot &= (m == 0)

        # ---- render intensities --------------------------------------------
        img = np.full((size, size), i_bg)
        # surrounding tissue: lung (dark) on one side, liver/chest wall on the other
        img += 0.06 * np.exp(-((xx - size * 0.15) ** 2 + (yy - size * 0.8) ** 2) / (2 * (size * 0.2) ** 2))
        img[m == 2] = i_myo
        img[m == 1] = i_blood * rng.uniform(0.92, 1.0)
        img[m == 3] = i_blood
        img[pap] = i_myo * rng.uniform(0.95, 1.1)
        img[lvot] = i_blood * rng.uniform(0.85, 1.0)   # looks like a cavity, is not

        # partial volume: a 1-pixel blur across boundaries, so edge voxels take
        # intermediate values exactly as they do in a real acquisition
        img = _blur3(img)

        img = img * _bias_field(img.shape, rng)
        img = _rician(img, sigma, rng)
        img = (img - img.min()) / (np.ptp(img) + 1e-8)

        imgs[s] = img.astype(np.float32)
        masks[s] = m

    return Volume(imgs, masks, pid, phase)


def _blur3(a: np.ndarray) -> np.ndarray:
    """3x3 box blur via cumulative sums — no scipy dependency."""
    p = np.pad(a, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def make_phantom(n_patients: int = 100, size: int = 96, n_slices: int = 8,
                 seed: int = 0) -> list[Volume]:
    rng = np.random.default_rng(seed)
    vols = []
    for i in range(n_patients):
        pid = f"patient{i + 1:03d}"
        # Both cardiac phases per patient, as in ACDC. They share anatomy, which
        # is exactly why the split must be at PATIENT level: ED and ES of the
        # same heart on opposite sides of the split is leakage.
        sub = np.random.default_rng(seed * 10_000 + i)
        vols.append(make_patient(pid, sub, size, n_slices, "ED"))
        sub2 = np.random.default_rng(seed * 10_000 + i)   # same anatomy seed
        vols.append(make_patient(pid, sub2, size, n_slices, "ES"))
    return vols


# --------------------------------------------------------------------------- #
def load_acdc(root: Path, size: int = 96) -> list[Volume]:
    """Real ACDC. Requires nibabel and the downloaded database directory."""
    import nibabel as nib

    vols = []
    for pdir in sorted(Path(root).glob("patient*")):
        for gt in sorted(pdir.glob("*_gt.nii.gz")):
            img_path = Path(str(gt).replace("_gt", ""))
            if not img_path.exists():
                continue
            img = nib.load(str(img_path)).get_fdata()
            msk = nib.load(str(gt)).get_fdata().astype(np.int64)
            # (H, W, S) -> (S, H, W), then centre-crop/resize to `size`
            img = np.transpose(img, (2, 0, 1))
            msk = np.transpose(msk, (2, 0, 1))
            img = np.stack([_resize(s, size) for s in img])
            msk = np.stack([_resize(s, size, nearest=True) for s in msk]).astype(np.int64)
            # per-volume intensity normalisation, computed on THIS volume only —
            # a dataset-wide mean/std would leak test statistics into training
            p1, p99 = np.percentile(img, [1, 99])
            img = np.clip((img - p1) / (p99 - p1 + 1e-8), 0, 1)
            phase = "ED" if "frame01" in img_path.name else "ES"
            vols.append(Volume(img.astype(np.float32), msk, pdir.name, phase))
    return vols


def _resize(a: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    """Nearest-neighbour resize. Masks MUST use nearest — bilinear on a label
    map invents label 1.5, which does not exist."""
    h, w = a.shape
    yi = (np.linspace(0, h - 1, size)).astype(int)
    xi = (np.linspace(0, w - 1, size)).astype(int)
    return a[np.ix_(yi, xi)]


# --------------------------------------------------------------------------- #
def patient_level_split(vols: list[Volume], seed: int = 0,
                        fracs=(0.6, 0.2, 0.2)) -> tuple[list, list, list]:
    """Split by PATIENT, never by slice.

    THE most common bug in medical imaging projects. Adjacent slices of the same
    heart are near-duplicates; a slice-level split puts slice 4 in train and
    slice 5 in test and the model is effectively evaluated on its training data.
    Published Dice jumps by 5-10 points and the model fails completely on a new
    patient. `tests/` asserts no patient id appears in two splits.
    """
    ids = sorted({v.patient_id for v in vols})
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(fracs[0] * n)
    n_va = int(fracs[1] * n)
    groups = {"train": set(ids[:n_tr]), "val": set(ids[n_tr:n_tr + n_va]),
              "test": set(ids[n_tr + n_va:])}
    return ([v for v in vols if v.patient_id in groups["train"]],
            [v for v in vols if v.patient_id in groups["val"]],
            [v for v in vols if v.patient_id in groups["test"]])


def to_slices(vols: list[Volume]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x = np.concatenate([v.image for v in vols])[:, None]      # (N,1,H,W)
    y = np.concatenate([v.mask for v in vols])
    pid = [v.patient_id for v in vols for _ in range(v.image.shape[0])]
    return x, y, pid


if __name__ == "__main__":
    vols = make_phantom(n_patients=6, seed=0)
    x, y, _ = to_slices(vols)
    print(f"{len(vols)} volumes -> {x.shape[0]} slices of {x.shape[2]}x{x.shape[3]}")
    tot = y.size
    for k, name in LABELS.items():
        print(f"  class {k} {name:12s} {np.mean(y == k):7.3%} of pixels")
    print(f"\n'predict all background' pixel accuracy = {np.mean(y == 0):.3%}")
    print("  <- which is why Dice, not accuracy, is the metric")
