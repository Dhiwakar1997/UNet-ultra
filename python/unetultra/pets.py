"""Side experiment: plain U-Net against U-Net + DINOv2 on a public segmentation dataset.

Uses the Oxford-IIIT Pet dataset (about 7,400 photos of cats and dogs with a pixel mask each).
There is no depth, focus or focal length here, so only the mask head is trained and the meta
input is zero: this isolates one question, whether frozen DINOv2 features help the U-Net
segment. Used by notebooks/06_pets_unet_vs_dino.ipynb.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .masks import pick_device
from .models import build_model
from .session import IGNORE_LABEL
from .train import foreground, mask_loss

# Oxford-IIIT Pet trimap values.
TRIMAP_PET, TRIMAP_BACKGROUND, TRIMAP_BORDER = 1, 2, 3
ARCHITECTURES = {"unet_multi": "U-Net", "unet_embed": "U-Net + DINOv2"}


def load_oxford_pets(root, split):
    """The Oxford-IIIT Pet dataset through torchvision; downloads about 800 MB on first use.
    split is "trainval" (3,680 images) or "test" (3,669 images). Items are (image, trimap)."""
    from torchvision.datasets import OxfordIIITPet

    return OxfordIIITPet(str(root), split=split, target_types="segmentation", download=True)


def trimap_to_labels(trimap):
    """Trimap -> training labels: 1 pet, 0 background, 255 (ignored) for the uncertain border."""
    trimap = np.asarray(trimap)
    labels = np.full(trimap.shape, IGNORE_LABEL, dtype=np.uint8)
    labels[trimap == TRIMAP_PET] = 1
    labels[trimap == TRIMAP_BACKGROUND] = 0
    return labels


class PetSegmentation(Dataset):
    """(image, trimap) pairs resized to a square, as the dicts the models and losses expect.

    `base` is anything indexable that returns (PIL image, PIL trimap). Images are squashed to
    size x size (bilinear); trimaps use nearest neighbour so no label values are invented.

    Decoded photos are kept in `cache`, keyed by (size, index into base). Pass the same dict to
    several datasets over the same base (for example the many training subsets of a sweep) so
    each photo is decoded once; never share one dict between different bases."""

    def __init__(self, base, indices=None, size=256, augment=False, seed=0, cache=None):
        self.base = base
        self.indices = list(range(len(base))) if indices is None else list(indices)
        self.size = size
        self.augment = augment
        self.generator = torch.Generator().manual_seed(seed)
        self._cache = {} if cache is None else cache

    def __len__(self):
        return len(self.indices)

    def _load(self, position):
        image, trimap = self.base[self.indices[position]]
        image = np.asarray(image.convert("RGB").resize((self.size, self.size), Image.BILINEAR))
        labels = trimap_to_labels(trimap.resize((self.size, self.size), Image.NEAREST))
        return image, labels

    def __getitem__(self, position):
        key = (self.size, self.indices[position])
        if key not in self._cache:
            self._cache[key] = self._load(position)
        image, labels = self._cache[key]
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        labels = torch.from_numpy(labels.astype(np.int64))
        if self.augment:
            def rand(lo, hi):
                return float(torch.empty(1).uniform_(lo, hi, generator=self.generator))

            image = image * rand(0.8, 1.2)
            mean = image.mean()
            image = ((image - mean) * rand(0.8, 1.2) + mean).clamp(0, 1)
            if rand(0, 1) < 0.5:
                image, labels = image.flip(-1), labels.flip(-1)
        return {"image": image, "labels": labels, "meta": torch.zeros(2), "index": position}


def split_indices(n, train_limit=None, val_size=300, seed=0):
    """Shuffle 0..n-1 once and cut it into (train, validation) index lists."""
    order = np.random.default_rng(seed).permutation(n).tolist()
    val = order[:val_size]
    train = order[val_size:]
    return (train[:train_limit] if train_limit else train), val


def build(architecture, size, pretrained=True):
    """One of the two models at a given input size. For the DINOv2 model the encoder input is
    chosen so its patch grid equals the U-Net bottleneck grid (size / 16)."""
    if architecture == "unet_embed":
        return build_model(architecture, n_classes=1, pretrained=pretrained, dino_input=size // 16 * 14)
    return build_model(architecture, n_classes=1)


def count_parameters(model):
    """(trainable, total) parameter counts."""
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(p.numel() for p in model.parameters()))


def dice_iou_per_image(pred, labels):
    """Dice and IoU per image over the labelled pixels. pred, labels: [B, H, W]. Returns two lists."""
    keep = labels != IGNORE_LABEL
    pred, true = (pred > 0) & keep, (labels == 1) & keep
    intersection = (pred & true).flatten(1).sum(1).float()
    total = pred.flatten(1).sum(1).float() + true.flatten(1).sum(1).float()
    dice = torch.where(total > 0, 2 * intersection / total.clamp(min=1), torch.ones_like(total))
    union = total - intersection
    iou = torch.where(union > 0, intersection / union.clamp(min=1), torch.ones_like(union))
    return dice.tolist(), iou.tolist()


@torch.no_grad()
def evaluate_segmentation(model, dataset, device=None, batch_size=16):
    """Mean Dice and IoU over a dataset, per-image scores, predictions and latency per image."""
    device = device or pick_device()
    model = model.to(device).eval()
    dice, iou, predictions, seconds, images = [], [], [], 0.0, 0
    for batch in DataLoader(dataset, batch_size=batch_size):
        image, meta = batch["image"].to(device), batch["meta"].to(device)
        started = time.perf_counter()
        logits, _ = model(image, meta)
        pred = foreground(logits, 1).cpu()
        seconds += time.perf_counter() - started
        images += len(image)
        d, i = dice_iou_per_image(pred, batch["labels"])
        dice += d
        iou += i
        predictions += [p.numpy().astype(bool) for p in pred]
    return {"dice": float(np.mean(dice)), "iou": float(np.mean(iou)), "per_image_dice": dice, "per_image_iou": iou,
            "predictions": predictions, "ms_per_image": 1000 * seconds / max(images, 1)}


def fit_segmentation(architecture, train, val, out_dir, epochs=15, batch_size=16, lr=1e-3, device=None, seed=0,
                     pretrained=True, log=print, name=None, eval_every=1):
    """Train one model on masks only and keep the epoch with the best validation Dice.

    Validation runs every `eval_every` epochs and always after the last one; only those epochs
    can be kept. The checkpoint is written to out_dir/pets_<name>.pt (name defaults to the
    architecture). Returns (model with its best weights, history). The depth head exists but is
    not trained."""
    device = device or pick_device()
    torch.manual_seed(seed)
    model = build(architecture, train.size, pretrained).to(device)
    if hasattr(model, "compute_prototype"):
        used = model.compute_prototype(train, device)
        log(f"{architecture}: class prototype from {used} training images")
    optimiser = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs, eta_min=lr * 0.05)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=len(train) > batch_size,
                        generator=torch.Generator().manual_seed(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, best, history = out_dir / f"pets_{name or architecture}.pt", -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        started, losses = time.time(), []
        for batch in loader:
            logits, _ = model(batch["image"].to(device), batch["meta"].to(device))
            loss = mask_loss(logits, batch["labels"].to(device), 1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        scheduler.step()
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": time.time() - started}
        history.append(row)
        if epoch % eval_every and epoch != epochs:
            continue
        scores = evaluate_segmentation(model, val, device, batch_size)
        row.update(val_dice=scores["dice"], val_iou=scores["iou"])
        improved = row["val_dice"] > best
        if improved:
            best = row["val_dice"]
            torch.save(model.state_dict(), path)
        log(f"{architecture:11} epoch {epoch:3d}  loss {row['train_loss']:.4f}  val Dice {row['val_dice']:.4f}  "
            f"IoU {row['val_iou']:.4f}  ({time.time() - started:.0f}s){'  *' if improved else ''}")
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval(), history


def paired_difference(a, b, n_resamples=2000, seed=0):
    """Mean of (b - a) over the same test images, with a 95% bootstrap interval.

    If the interval excludes zero, the difference is unlikely to be chance."""
    difference = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = rng.choice(difference, size=(n_resamples, len(difference)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def plot_curves(histories):
    """Training loss and validation Dice per epoch. `histories` maps a label to its history."""
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    for (label, history), colour in zip(histories.items(), ("#2f6fb5", "#e07b22")):
        left.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], color=colour, label=label)
        scored = [row for row in history if "val_dice" in row]
        right.plot([row["epoch"] for row in scored], [row["val_dice"] for row in scored], color=colour, label=label)
    for axis, title in ((left, "training loss"), (right, "validation Dice")):
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def plot_examples(dataset, results, n=6):
    """Photos where the two models differ most: the photo, the true mask, and each prediction."""
    import matplotlib.pyplot as plt

    labels = list(results)
    gap = np.asarray(results[labels[1]]["per_image_dice"]) - np.asarray(results[labels[0]]["per_image_dice"])
    order = np.argsort(gap)
    chosen = list(order[: n // 2]) + list(order[::-1][: n - n // 2])
    figure, axes = plt.subplots(len(chosen), 4, figsize=(11, 2.7 * len(chosen)), squeeze=False)
    for row, position in zip(axes, chosen):
        item = dataset[int(position)]
        truth = np.where(item["labels"].numpy() == IGNORE_LABEL, 0.5, item["labels"].numpy())
        row[0].imshow(item["image"].permute(1, 2, 0).numpy())
        row[1].imshow(truth, cmap="gray", vmin=0, vmax=1)
        row[0].set_title("photo", fontsize=9)
        row[1].set_title("true mask (grey = ignored border)", fontsize=9)
        for axis, label in zip(row[2:], labels):
            axis.imshow(results[label]["predictions"][int(position)], cmap="gray")
            axis.set_title(f"{label}: Dice {results[label]['per_image_dice'][int(position)]:.3f}", fontsize=9)
        for axis in row:
            axis.set_axis_off()
    figure.tight_layout()
    return figure


# --- Data-scaling sweep ---------------------------------------------------------------------
# One run of each model says little when the training set is small: the gap between them can
# change sign with the photos drawn. The sweep trains both models at several training-set
# sizes, several times each (a different draw of photos and a different initialisation per
# seed), and scores every run on the same test photos.

SWEEP_COLOURS = {"U-Net": "#257de0", "U-Net + DINOv2": "#f47230"}


def train_subset(pool, n, seed):
    """n photos drawn from `pool`, a different draw per seed; the whole pool when n is None."""
    if n is None or n >= len(pool):
        return list(pool)
    return np.random.default_rng(10_000 + seed).permutation(np.asarray(pool))[:n].tolist()


def epochs_for(n, batch_size, steps=1500, min_epochs=15, max_epochs=300):
    """Epochs that give about `steps` weight updates on n photos, within [min_epochs, max_epochs].

    A fixed epoch count would give 50 photos 3 updates per epoch and 3,000 photos 190, so small
    training sets would be judged undertrained rather than small."""
    batches = n // batch_size if n > batch_size else 1
    return int(np.clip(np.ceil(steps / batches), min_epochs, max_epochs))


def run_sweep(trainval, test_set, sizes, seeds, results_path, image_size=256, val_size=300, steps=1500,
              batch_size=16, lr=1e-3, device=None, architectures=tuple(ARCHITECTURES), pretrained=True,
              cache=None, log=print):
    """Train every architecture at every training size with every seed; score each on test_set.

    One row per run is appended to the JSON file at results_path as soon as the run ends, and
    runs already in that file are skipped, so an interrupted sweep resumes where it stopped.
    The validation photos (for choosing the best epoch) are the same for every run; training
    photos are drawn from the rest of `trainval`. `sizes` may contain None for all of them.
    Returns the list of rows."""
    device = device or pick_device()
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(row["architecture"], row["train_size"], row["seed"]) for row in rows}
    cache = {} if cache is None else cache
    pool, val_indices = split_indices(len(trainval), None, val_size)
    val = PetSegmentation(trainval, val_indices, image_size, cache=cache)
    checkpoints = results_path.parent / "sweep_checkpoints"
    for n in sizes:
        for seed in seeds:
            indices = train_subset(pool, n, seed)
            train = PetSegmentation(trainval, indices, image_size, augment=True, seed=seed, cache=cache)
            epochs = epochs_for(len(indices), batch_size, steps)
            for architecture in architectures:
                if (architecture, len(indices), seed) in done:
                    continue
                log(f"--- {ARCHITECTURES[architecture]}: {len(indices)} training photos, seed {seed}, {epochs} epochs")
                started = time.time()
                model, history = fit_segmentation(
                    architecture, train, val, checkpoints, epochs=epochs, batch_size=batch_size, lr=lr,
                    device=device, seed=seed, pretrained=pretrained, name=architecture,
                    eval_every=max(1, epochs // 10), log=lambda *_: None)
                train_seconds = time.time() - started
                scores = evaluate_segmentation(model, test_set, device, batch_size)
                rows.append({
                    "architecture": architecture, "label": ARCHITECTURES[architecture], "train_size": len(indices),
                    "seed": seed, "epochs": epochs, "best_val_dice": max(r["val_dice"] for r in history if "val_dice" in r),
                    "test_dice": scores["dice"], "test_iou": scores["iou"], "per_image_dice": scores["per_image_dice"],
                    "train_seconds": train_seconds, "ms_per_image": scores["ms_per_image"]})
                results_path.write_text(json.dumps(rows))
                log(f"    test Dice {scores['dice']:.4f}  IoU {scores['iou']:.4f}  ({train_seconds / 60:.1f} min)")
                del model
    return rows


def summarise_sweep(rows, plain="unet_multi", embed="unet_embed"):
    """One summary per training size where both models have runs on the same seeds.

    `difference` is DINOv2 minus plain in mean test Dice. Its interval is a 95% bootstrap over
    test photos of each photo's Dice averaged across seeds; `wins` counts seeds where DINOv2
    scored higher. With few seeds the spread across seeds matters as much as the interval."""
    by_key = {(row["architecture"], row["train_size"], row["seed"]): row for row in rows}
    summary = []
    for size in sorted({row["train_size"] for row in rows}):
        seeds = sorted(seed for (a, n, seed) in by_key if a == plain and n == size and (embed, size, seed) in by_key)
        if not seeds:
            continue
        a = [by_key[(plain, size, seed)] for seed in seeds]
        b = [by_key[(embed, size, seed)] for seed in seeds]
        mean, low, high = paired_difference(np.mean([r["per_image_dice"] for r in a], axis=0),
                                            np.mean([r["per_image_dice"] for r in b], axis=0))
        summary.append({
            "train_size": size, "seeds": len(seeds),
            "plain_dice": float(np.mean([r["test_dice"] for r in a])), "plain_std": float(np.std([r["test_dice"] for r in a])),
            "embed_dice": float(np.mean([r["test_dice"] for r in b])), "embed_std": float(np.std([r["test_dice"] for r in b])),
            "difference": mean, "low": low, "high": high,
            "wins": int(sum(rb["test_dice"] > ra["test_dice"] for ra, rb in zip(a, b))),
            "plain_minutes": float(np.mean([r["train_seconds"] for r in a]) / 60),
            "embed_minutes": float(np.mean([r["train_seconds"] for r in b]) / 60)})
    return summary


def print_sweep(summary, log=print):
    """The sweep summary as a text table, with a plain-language reading of each row."""
    log(f"{'photos':>7} {'seeds':>5}  {'U-Net Dice':>14}  {'+ DINOv2 Dice':>14}  {'difference (95% interval)':>27}"
        f"  {'DINOv2 wins':>11}  {'minutes/run':>12}")
    for s in summary:
        if s["low"] > 0:
            verdict = "DINOv2 better"
        elif s["high"] < 0:
            verdict = "U-Net better"
        else:
            verdict = "no clear difference"
        log(f"{s['train_size']:7d} {s['seeds']:5d}  {s['plain_dice']:.4f} ± {s['plain_std']:.3f}  "
            f"{s['embed_dice']:.4f} ± {s['embed_std']:.3f}  {s['difference']:+.4f} ({s['low']:+.4f} to {s['high']:+.4f})"
            f"  {s['wins']:>5d} of {s['seeds']:<3d}  {s['plain_minutes']:5.1f} / {s['embed_minutes']:<5.1f} {verdict}")


def plot_sweep(rows, summary):
    """Left: test Dice against training-set size, each seed a dot, the mean a line.
    Right: the DINOv2 minus plain difference with its 95% interval; above zero means DINOv2 helps."""
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4))
    sizes = [s["train_size"] for s in summary]
    for architecture, key in (("unet_multi", "plain_dice"), ("unet_embed", "embed_dice")):
        label = ARCHITECTURES[architecture]
        colour = SWEEP_COLOURS[label]
        runs = [row for row in rows if row["architecture"] == architecture and row["train_size"] in sizes]
        left.scatter([r["train_size"] for r in runs], [r["test_dice"] for r in runs], s=22, color=colour,
                     alpha=0.45, linewidths=0, zorder=2)
        means = [s[key] for s in summary]
        left.plot(sizes, means, color=colour, linewidth=2, marker="o", markersize=7,
                  markeredgecolor="white", markeredgewidth=2, label=label, zorder=3)
        left.annotate(label, (sizes[-1], means[-1]), xytext=(8, 0), textcoords="offset points",
                      va="center", fontsize=9, color="#333333")
    left.set_ylabel("test Dice (mean over seeds)")
    left.legend(frameon=False, loc="lower right")
    low = [s["difference"] - s["low"] for s in summary]
    high = [s["high"] - s["difference"] for s in summary]
    right.axhline(0, color="#999999", linewidth=1, zorder=1)
    right.errorbar(sizes, [s["difference"] for s in summary], yerr=[low, high], color="#333333", linewidth=2,
                   marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, capsize=4, zorder=3)
    right.set_ylabel("Dice, DINOv2 minus U-Net")
    right.set_title("above the line: DINOv2 helps", fontsize=9, color="#555555", loc="left")
    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_xticks(sizes)
        axis.set_xticklabels([str(n) for n in sizes])
        axis.minorticks_off()
        axis.set_xlabel("training photos (log scale)")
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure
