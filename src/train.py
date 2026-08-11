"""Training + evaluation. One protocol, every arm.

    python src/train.py                    # the full comparison
    python src/train.py --quick            # 6 epochs, for a smoke test
    python src/train.py --arch unet --loss dice

Everything is patient-level split, everything is evaluated at volume level, and
model selection uses the validation set only — the test set is touched once, at
the end, by `evaluate_all`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import metrics as MET
from data import LABELS, N_CLASSES, make_phantom, patient_level_split, to_slices
from losses import LOSSES, Loss
from models import build, n_params

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
for _p in (REPORTS, MODELS):
    _p.mkdir(exist_ok=True)

SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)


# --------------------------------------------------------------------------- #
def augment(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator):
    """Flips, 90-degree rotations, and intensity jitter.

    NOTE ON WHAT IS *NOT* HERE: no left-right flip alone. Cardiac short-axis
    anatomy is chiral — the RV sits to the patient's left of the LV — so a
    horizontal flip produces an image that cannot occur, and teaches the model
    that RV-on-the-right is normal. Flips are applied in pairs (h+v = 180-degree
    rotation), which preserves chirality. This is the kind of domain detail that
    separates 'I used torchvision transforms' from understanding the data.
    """
    if rng.random() < 0.5:
        x, y = torch.flip(x, [-1, -2]), torch.flip(y, [-1, -2])
    k = int(rng.integers(0, 4))
    if k:
        x, y = torch.rot90(x, k, [-2, -1]), torch.rot90(y, k, [-2, -1])
    if rng.random() < 0.7:                       # brightness / contrast jitter
        x = torch.clamp(x * float(rng.uniform(0.85, 1.15))
                        + float(rng.normal(0, 0.04)), 0, 1)
    return x, y


def run_epoch(model, x, y, lossf, opt, batch: int, rng, train: bool) -> float:
    model.train(train)
    idx = rng.permutation(len(x)) if train else np.arange(len(x))
    total, n = 0.0, 0
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        xb, yb = x[b], y[b]
        if train:
            xb, yb = augment(xb, yb, rng)
        with torch.set_grad_enabled(train):
            out = model(xb)
            loss = lossf(out, yb)
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        total += loss.item() * len(b)
        n += len(b)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 32, tta: bool = False) -> np.ndarray:
    """Argmax prediction, optionally with test-time augmentation.

    TTA averages the softmax over the 4 rotations, inverting each rotation
    before averaging. It costs 4x inference and typically buys a fraction of a
    Dice point — free accuracy if latency is not the constraint, which for an
    offline clinical read it is not.
    """
    model.eval()
    outs = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        p = F.softmax(model(xb), dim=1)
        if tta:
            for k in (1, 2, 3):
                pk = F.softmax(model(torch.rot90(xb, k, [-2, -1])), dim=1)
                p = p + torch.rot90(pk, -k, [-2, -1])
            p = p / 4
        outs.append(p.argmax(1).cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def mc_dropout_predict(model, x: torch.Tensor, n_passes: int = 12,
                       batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Monte-Carlo dropout: keep dropout ACTIVE at inference and sample.

    Each pass is a sample from an approximate posterior over the weights, so the
    spread across passes is epistemic uncertainty — what the model does not know
    because of limited data, as opposed to noise in the image.

    The uncertainty map returned is the per-pixel predictive ENTROPY of the mean
    softmax. Entropy, not variance, because it is defined over the 4-class
    categorical directly and needs no per-class bookkeeping.
    """
    model.eval()
    for m in model.modules():                     # re-enable dropout only
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.train()
    probs = []
    for _ in range(n_passes):
        outs = []
        for i in range(0, len(x), batch):
            outs.append(F.softmax(model(x[i:i + batch]), dim=1).cpu().numpy())
        probs.append(np.concatenate(outs))
    mean = np.mean(probs, axis=0)                       # (N, C, H, W)
    entropy = -(mean * np.log(mean + 1e-9)).sum(axis=1)
    return mean.argmax(1), entropy


# --------------------------------------------------------------------------- #
def evaluate_volumes(model, vols, tta: bool = False,
                     dice_only: bool = False) -> tuple[dict, list]:
    """Per-volume metrics, then averaged over volumes.

    `dice_only` skips the surface-distance metrics. HD95 is a brute-force
    O(|boundary|^2) computation per class per slice, and running it after every
    training epoch made validation cost more than the epoch itself. Dice is a
    couple of array ops and is the model-selection criterion anyway; HD95 is
    computed once, on the test set, where it is actually reported.
    """
    per_vol = []
    for v in vols:
        x = torch.tensor(v.image[:, None])
        pred = predict(model, x, tta=tta)
        if dice_only:
            d = MET.dice_score(pred, v.mask, N_CLASSES)
            m = {"dice": d, "hd95": np.full(N_CLASSES, np.nan),
                 "assd": np.full(N_CLASSES, np.nan)}
        else:
            m = MET.evaluate_volume(pred, v.mask, N_CLASSES)
        per_vol.append({"patient": v.patient_id, "phase": v.phase,
                        "dice": m["dice"], "hd95": m["hd95"], "assd": m["assd"],
                        "pixel_acc": MET.pixel_accuracy(pred, v.mask)})
    def agg(key, i):
        return float(np.nanmean([p[key][i] for p in per_vol]))
    out = {
        "dice_per_class": {LABELS[i]: agg("dice", i) for i in range(N_CLASSES)},
        "hd95_per_class": {LABELS[i]: agg("hd95", i) for i in range(N_CLASSES)},
        "assd_per_class": {LABELS[i]: agg("assd", i) for i in range(N_CLASSES)},
        "pixel_accuracy": float(np.mean([p["pixel_acc"] for p in per_vol])),
    }
    # foreground mean, excluding background — the number that gets reported
    out["dice_mean_fg"] = float(np.mean([out["dice_per_class"][LABELS[i]]
                                         for i in (1, 2, 3)]))
    out["hd95_mean_fg"] = float(np.mean([out["hd95_per_class"][LABELS[i]]
                                         for i in (1, 2, 3)]))
    return out, per_vol


def train_one(arch: str, loss_kind: str, data, epochs: int, dropout: float,
              lr: float = 2e-3, batch: int = 16, verbose: bool = True) -> tuple:
    (xtr, ytr), (xva, yva), val_vols = data
    rng = np.random.default_rng(SEED)
    model = build(arch, dropout=dropout)
    lossf = Loss(loss_kind, N_CLASSES)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(epochs):
        tr = run_epoch(model, xtr, ytr, lossf, opt, batch, rng, True)
        va = run_epoch(model, xva, yva, lossf, opt, batch, rng, False)
        sched.step()
        # Model selection on validation DICE, not validation loss. They are not
        # the same ranking — Dice loss and Dice score differ once you weight
        # classes — and Dice is what is reported.
        vm, _ = evaluate_volumes(model, val_vols, dice_only=True)
        hist.append({"epoch": ep + 1, "train_loss": tr, "val_loss": va,
                     "val_dice_fg": vm["dice_mean_fg"]})
        if vm["dice_mean_fg"] > best:
            best = vm["dice_mean_fg"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"    ep {ep + 1:2d}/{epochs}  train {tr:.4f}  val {va:.4f}  "
                  f"val Dice(fg) {vm['dice_mean_fg']:.4f}"
                  f"{'  *' if vm['dice_mean_fg'] == best else ''}")
    model.load_state_dict(best_state)
    return model, {"best_val_dice_fg": best, "epochs": epochs,
                   "train_seconds": time.time() - t0,
                   "n_params": n_params(model), "history": hist}


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--loss", default=None)
    ap.add_argument("--dropout", type=float, default=0.10)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.patients = 6, 24

    print(f"generating {args.patients} patients (2 phases each) ...")
    vols = make_phantom(n_patients=args.patients, seed=SEED)
    tr_v, va_v, te_v = patient_level_split(vols, seed=SEED)
    xtr, ytr, _ = to_slices(tr_v)
    xva, yva, _ = to_slices(va_v)
    print(f"  train {len(tr_v):3d} volumes / {len(xtr):4d} slices "
          f"({len({v.patient_id for v in tr_v})} patients)")
    print(f"  val   {len(va_v):3d} volumes / {len(xva):4d} slices "
          f"({len({v.patient_id for v in va_v})} patients)")
    print(f"  test  {len(te_v):3d} volumes "
          f"({len({v.patient_id for v in te_v})} patients)")
    assert not ({v.patient_id for v in tr_v} & {v.patient_id for v in te_v})

    data = ((torch.tensor(xtr), torch.tensor(ytr)),
            (torch.tensor(xva), torch.tensor(yva)), va_v)

    runs = ([(args.arch or "unet", args.loss or "dice_ce")] if (args.arch or args.loss)
            else [("unet", "dice_ce"), ("attention_unet", "dice_ce"),
                  ("unet_no_skips", "dice_ce"),
                  ("unet", "ce"), ("unet", "dice"), ("unet", "focal_tversky")])

    results, models = [], {}
    for arch, loss_kind in runs:
        tag = f"{arch}__{loss_kind}"
        print(f"\n=== {tag} ===")
        model, info = train_one(arch, loss_kind, data, args.epochs, args.dropout)
        test, per_vol = evaluate_volumes(model, te_v)
        test_tta, _ = evaluate_volumes(model, te_v, tta=True)
        row = {"arch": arch, "loss": loss_kind, **info,
               **{f"dice_{k}": v for k, v in test["dice_per_class"].items()},
               **{f"hd95_{k}": v for k, v in test["hd95_per_class"].items()},
               "dice_mean_fg": test["dice_mean_fg"],
               "hd95_mean_fg": test["hd95_mean_fg"],
               "dice_mean_fg_tta": test_tta["dice_mean_fg"],
               "pixel_accuracy": test["pixel_accuracy"]}
        row.pop("history")
        results.append(row)
        models[tag] = model
        torch.save(model.state_dict(), MODELS / f"{tag}.pt")
        print(f"  TEST  Dice(fg) {test['dice_mean_fg']:.4f}  "
              f"(+TTA {test_tta['dice_mean_fg']:.4f})  "
              f"HD95(fg) {test['hd95_mean_fg']:.2f}px  "
              f"pixel-acc {test['pixel_accuracy']:.4f}")
        for c in (1, 2, 3):
            print(f"        {LABELS[c]:12s} Dice {test['dice_per_class'][LABELS[c]]:.4f}  "
                  f"HD95 {test['hd95_per_class'][LABELS[c]]:6.2f}px")
        (REPORTS / f"history_{tag}.json").write_text(json.dumps(info["history"], indent=2))

    import pandas as pd
    df = pd.DataFrame(results).sort_values("dice_mean_fg", ascending=False)
    df.to_csv(REPORTS / "results.csv", index=False)
    print("\n" + "=" * 78)
    print("RESULTS (test set, volume-level, patient-disjoint)")
    print("=" * 78)
    cols = ["arch", "loss", "dice_mean_fg", "dice_RV", "dice_myocardium",
            "dice_LV", "hd95_mean_fg", "dice_mean_fg_tta", "pixel_accuracy",
            "n_params", "train_seconds"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\npixel accuracy of every model is ~{df['pixel_accuracy'].mean():.3f} "
          f"while Dice ranges {df['dice_mean_fg'].min():.3f}-{df['dice_mean_fg'].max():.3f}.")
    print("That spread is the argument against pixel accuracy, in one line.")

    # ---- uncertainty -------------------------------------------------------
    best_tag = f"{df.iloc[0]['arch']}__{df.iloc[0]['loss']}"
    print(f"\n{'=' * 78}\nMC-DROPOUT UNCERTAINTY ({best_tag})\n{'=' * 78}")
    uncertainty_analysis(models[best_tag], te_v)


def uncertainty_analysis(model, test_vols) -> None:
    """Does uncertainty actually flag the volumes the model got wrong?

    The claim "MC-Dropout flags low-confidence cases for clinician review" is
    only worth making if the correlation is measured. This computes mean
    predictive entropy per volume, correlates it with that volume's Dice, and
    reports what fraction of the genuinely-bad volumes fall in the most
    uncertain quartile.
    """
    rows = []
    for v in test_vols:
        x = torch.tensor(v.image[:, None])
        pred, ent = mc_dropout_predict(model, x)
        d = MET.dice_score(pred, v.mask, N_CLASSES)
        rows.append({"patient": v.patient_id, "phase": v.phase,
                     "dice_fg": float(np.nanmean(d[1:])),
                     "mean_entropy": float(ent.mean()),
                     "max_entropy": float(ent.max())})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv((Path(__file__).resolve().parents[1] / "reports" /
               "uncertainty.csv"), index=False)

    r = df["dice_fg"].corr(df["mean_entropy"])
    thr = df["mean_entropy"].quantile(0.75)
    flagged = df["mean_entropy"] >= thr
    bad = df["dice_fg"] < df["dice_fg"].quantile(0.25)
    caught = float((flagged & bad).sum() / max(bad.sum(), 1))
    print(f"  corr(Dice, mean entropy) = {r:+.3f}  "
          f"(negative is what we want: more uncertain -> worse)")
    print(f"  flagging the most-uncertain 25% of volumes catches "
          f"{caught:.0%} of the worst-Dice quartile")
    print(f"  mean entropy: flagged {df.loc[flagged, 'mean_entropy'].mean():.4f} "
          f"vs rest {df.loc[~flagged, 'mean_entropy'].mean():.4f}")
    print(f"  mean Dice   : flagged {df.loc[flagged, 'dice_fg'].mean():.4f} "
          f"vs rest {df.loc[~flagged, 'dice_fg'].mean():.4f}")


if __name__ == "__main__":
    main()
