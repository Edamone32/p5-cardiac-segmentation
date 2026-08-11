# P5 — Cardiac MRI Segmentation: U-Net vs Attention U-Net

Multi-structure short-axis cardiac segmentation (RV cavity, myocardium, LV cavity)
with patient-level splits, Dice **and** HD95, a four-way loss ablation, a skip-
connection ablation, test-time augmentation, and MC-Dropout uncertainty maps for
clinician review.

```bash
pip install -r requirements.txt
python src/train.py --patients 48 --epochs 20   # ~40 min on 4 CPU threads
pytest tests/ -q                                # 18 tests
```

---

## Results — 11 held-out patients, volume-level, patient-disjoint

| arch | loss | **Dice (fg)** | RV | myocardium | LV | HD95 (px) | +TTA | pixel acc |
|---|---|---|---|---|---|---|---|---|
| **U-Net** | **Dice+CE** | **0.8998** | 0.9022 | 0.8617 | 0.9354 | **3.47** | 0.9050 | 0.9837 |
| U-Net | Dice | 0.8952 | 0.8981 | 0.8553 | 0.9323 | 3.84 | 0.8981 | 0.9828 |
| U-Net | Focal-Tversky | 0.8948 | 0.9048 | 0.8487 | 0.9308 | 3.54 | 0.8972 | 0.9825 |
| U-Net | CE only | 0.8840 | 0.8933 | 0.8357 | 0.9229 | 4.01 | 0.8847 | 0.9819 |
| Attention U-Net | Dice+CE | 0.8820 | 0.8929 | 0.8324 | 0.9205 | 3.87 | 0.8930 | 0.9813 |
| U-Net **without skips** | Dice+CE | 0.8098 | 0.8673 | **0.7066** | 0.8557 | 3.61 | 0.8184 | 0.9729 |

> **These are numbers on a synthetic phantom, not on ACDC.** See
> [Data](#data). The phantom is calibrated to be hard (88.9% background,
> Rician noise, bias field, papillary muscles, an outflow tract labelled as
> background, and 20% low-contrast scans) but it is still geometrically simpler
> than a real heart. Expect several Dice points lower on real ACDC, where
> published SOTA is around 0.92 mean.

---

## Four findings

### 1. Skip connections are worth **+0.090 Dice**, and almost all of it is myocardium

| | with skips | without | Δ |
|---|---|---|---|
| RV | 0.9022 | 0.8673 | −0.035 |
| **myocardium** | **0.8617** | **0.7066** | **−0.155** |
| LV | 0.9354 | 0.8557 | −0.080 |

This is the "what do skip connections do?" answer made quantitative. The
encoder downsamples 4×, so by the bottleneck a 96×96 image is 6×6 — it knows
*what* is in the image and has lost *where* to within ~16 pixels. The
myocardium is a **3-pixel-thick annulus**. It is precisely the structure whose
existence lives in the high-resolution features the skips carry across, and it
is the class that collapses without them.

### 2. Attention U-Net **lost** — 0.8820 vs 0.8998, at 1.6× the training time

The designed-in negative result. The attention gate should help most on small
foreground structures against a large irrelevant background, which is exactly
this problem, and it did not. The honest reading:

- The gates add 33k parameters and, more importantly, a **sigmoid multiplier on
  every skip connection at initialisation**. Early in training α ≈ 0.5
  everywhere, which halves the skip signal — precisely the signal finding 1 shows
  is worth 0.09 Dice. With 20 epochs and 28 training patients there is not enough
  budget to recover.
- Published Attention U-Net gains are typically reported at 100+ epochs on
  hundreds of volumes. Claiming the architecture "does not work" from this run
  would be overreach; the defensible claim is **it did not pay for itself in this
  compute budget**, which is a real engineering finding.

### 3. Compound loss > either component; the ordering is small but consistent

Dice+CE (0.8998) > Dice (0.8952) > Focal-Tversky (0.8948) > CE (0.8840).

The mechanism is the standard one and it is why Dice+CE is the default here:
Dice loss is non-convex and its gradient at initialisation is tiny for a small
class (predicted overlap ≈ 0), while CE has usable gradients everywhere. CE
carries the early epochs, Dice takes over once there is overlap to optimise.
Pure CE ends up worst because with 88.9% background it optimises mostly the easy
class. Note that the *ordering* is stable but the gaps (0.005–0.016) are close to
run-to-run noise at this scale — worth saying rather than over-claiming.

### 4. Pixel accuracy ranges 0.973–0.984 while Dice ranges 0.810–0.900

Same models, same test set. The worst model in the table — the one that loses
half the myocardium — scores 97.3% pixel accuracy. This is the same lesson as
the 8% default rate in P1 and the 2.2% sepsis rate in P7, in a third modality.
`tests/test_seg.py::test_pixel_accuracy_is_misleading` asserts it.

---

## Dice and HD95 measure different failures

Both are reported because neither is sufficient, and the tests encode exactly
where each one is blind:

- A 3×3 stray blob 30 px from the organ: Dice drops < 0.02, **and so does HD95
  (+1.3 px)**. That robustness is what the 95th percentile buys — plain
  Hausdorff would jump to ~40 px on one voxel — and it is also HD95's limitation.
- A 100-voxel displaced region: Dice drops < 0.15, HD95 rises **> 15 px**. This
  is the failure a clinician would reject the output for, and Dice barely sees it.

Empty-mask convention, stated because papers differ and it moves reported numbers
by points: both empty → Dice 1.0, HD95 0.0. Exactly one empty → Dice 0.0, HD95
**NaN** (the distance is undefined; substituting a large finite number is a silent
choice).

Metrics are computed **per volume, not per slice**. Averaging per-slice Dice gives
an apical slice with 12 foreground pixels the same weight as a mid-ventricular
slice with 400, and since apical slices are the hardest, per-slice averaging
systematically under-reports. ACDC scores at volume level; so does this.

## MC-Dropout uncertainty

Twelve stochastic forward passes with dropout left **on** at inference; the map is
the per-pixel predictive entropy of the mean softmax.

| | value |
|---|---|
| corr(volume Dice, mean entropy) | **−0.446** |
| worst-Dice quartile caught by flagging the most-uncertain 25% | **50%** |
| mean Dice: flagged vs rest | 0.866 vs 0.911 |

Read honestly: flagging a quarter of cases for clinician review catches half of
the genuinely poor ones. That is useful triage and it is **not** a safety
guarantee — half the bad cases still pass through unflagged. Which is the answer
to "would you deploy this in a hospital?": no, not autonomously, and the
uncertainty layer is the reason the question is answerable at all rather than a
reason to say yes.

## Method notes

- **Patient-level splits**, and both cardiac phases of a patient stay on the same
  side. ED and ES share anatomy, so splitting them is leakage even though they
  are different images. Asserted in `tests/`.
- **No horizontal-flip augmentation.** Cardiac short-axis anatomy is chiral — the
  RV sits to the patient's left of the LV — so an h-flip produces an image that
  cannot occur and teaches the model that RV-on-the-right is normal. Flips are
  applied in pairs (h+v = 180° rotation), which preserves chirality.
- **Model selection on validation Dice, not validation loss.** They do not rank
  identically once classes are weighted, and Dice is what is reported.
- **TTA** (4 rotations, each inverted before averaging) buys +0.005 Dice for 4×
  inference. Free accuracy when latency does not matter, which for an offline
  clinical read it does not.
- **HD95 is not computed during training.** It is a brute-force
  O(|boundary|²) calculation per class per slice and it cost more than the epoch
  itself; Dice is the selection criterion anyway.

## Data

Default is a **synthetic phantom** (`src/data.py`) with the ACDC label convention
(0 background, 1 RV, 2 myocardium, 3 LV). It reproduces the properties that make
the task behave like the real one: geometric class imbalance, Rician noise (MRI
magnitude images are the modulus of a complex signal), a smooth bias field,
partial-volume boundaries, papillary muscles inside the LV cavity labelled as
cavity, a basal outflow tract that looks like blood but is background, per-slice
breath-hold misregistration, and 20% low-contrast acquisitions.

For real ACDC (registration required at
[acdc.creatis.insa-lyon.fr](https://acdc.creatis.insa-lyon.fr)):
```python
from data import load_acdc
vols = load_acdc(Path("data/ACDC/database/training"))
```
Same `Volume` interface, so `train.py` does not know which it got. Note the
loader uses **nearest-neighbour** resizing for masks — bilinear on a label map
invents label 1.5, which does not exist.

## Known limitations

- Synthetic data. Absolute Dice will not transfer; the ablations should.
- 48 patients / 20 epochs on CPU. The attention result in particular is
  compute-limited, and that is stated rather than presented as a verdict on the
  architecture.
- 2-D slice-wise, so no 3-D context. nnU-Net's 3-D configuration is the obvious
  next arm, along with MedSAM with box prompts — the 2026 comparison this project
  is set up for but does not yet run.
- No inter-observer variability baseline. On real ACDC, expert-vs-expert Dice on
  myocardium is around 0.88, which is the ceiling any model should be measured
  against rather than 1.0.
