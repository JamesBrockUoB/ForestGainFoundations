import os
import tempfile
from pathlib import Path

import rasterio
import torch
from datasets import MultiTemporalGainDataset
from lightning_module import GainDetectionTask
from losses import pixel_weights
from metrics import BoundaryAccumulator, summarise
from models import input_preprocessing
from torch.utils.data import DataLoader
from utils import get_device

GT_LABEL_FILE = "gain_manual.tif"


def eval_labels_from_env() -> str:
    """EVAL_LABELS=weak|gt|both (default weak). evaluate_checkpoint(labels=None) and the command line use it;
    train.py scores the validation split with labels="weak" explicitly and the holdout tiles with this.
    """
    v = os.getenv("EVAL_LABELS", "weak").strip().lower()
    if v not in ("weak", "gt", "both"):
        raise SystemExit(f"EVAL_LABELS must be weak, gt or both (got '{v}')")
    return v


def _stage_gt_tiles(tile_dirs, root: Path) -> list[Path]:
    """Mirror each tile under root with symlinks, except that labels/gain_confidence.tif points at the manual
    labels/gain_manual.tif. The dataset then reads the manual label through its normal code path.
    """
    missing = [
        p.name for p in tile_dirs if not (p / "labels" / GT_LABEL_FILE).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} tiles have no labels/{GT_LABEL_FILE} (export them with export-validation): {missing[:10]}"
        )
    staged = []
    for src in tile_dirs:
        dst = root / src.name
        dst.mkdir()
        for entry in src.iterdir():
            if entry.name != "labels":
                (dst / entry.name).symlink_to(entry.resolve())
        (dst / "labels").mkdir()
        for f in (src / "labels").iterdir():
            if f.name == "gain_confidence.tif":
                continue
            name = "gain_confidence.tif" if f.name == GT_LABEL_FILE else f.name
            (dst / "labels" / name).symlink_to(f.resolve())
        staged.append(dst)
    return staged


def _checkpoint_sources(task) -> tuple[str, ...]:
    """Input sources the checkpoint was trained on (old checkpoints = s1+s2)."""
    return tuple(task.hparams.get("sources", ("s1", "s2")))


def _checkpoint_years(task):
    """Frames the checkpoint was trained on (None = all of config.YEARS, as for old checkpoints)."""
    years = task.hparams.get("years")
    return tuple(years) if years else None


def _checkpoint_indices(task) -> tuple[str, ...]:
    """Derived spectral indices the checkpoint was trained with (old checkpoints = none)."""
    return tuple(task.hparams.get("indices") or ())


def _checkpoint_input_preprocessing(task) -> str:
    return input_preprocessing(task.hparams.get("model_type", "sits_scd"))


def _check_channels(task, ds) -> None:
    """Fail early if the rebuilt dataset does not produce the channel count the model was trained with."""
    expected = task.hparams.get("in_channels")
    if expected is not None and expected != ds.num_channels:
        raise ValueError(
            f"Checkpoint expects {expected} input channels but the rebuilt dataset has {ds.num_channels} "
            f"(sources={ds.sources}, indices={ds.indices})."
        )


def evaluate_checkpoint(
    checkpoint_path: str,
    test_dir: str | Path,
    threshold: float = 0.5,
    crop_size: int | None = None,
    batch_size: int = 4,
    num_workers: int = 2,
    min_gain_px: int = 0,
    fill_holes_px: int = 0,
    conf_filter: float | None = None,
    conf_harden: float | None = None,
    tile_dirs=None,
    labels: str | None = None,
):
    """min_gain_px / fill_holes_px / conf_filter / conf_harden clean the evaluated LABELS the same way as in training
    (defaults = raw labels). Keep them fixed across runs if you want comparable numbers.

    tile_dirs: evaluate exactly these tile directories (e.g. the validation split) instead of every tile_* folder of
    test_dir.

    labels: 'weak' scores against labels/gain_confidence.tif; 'gt' against the manual labels/gain_manual.tif
    (every tile must have one). None (default) = the EVAL_LABELS environment variable, weak if unset.

    Sources, years and derived indices are read back from the checkpoint's hyperparameters, so the evaluated input
    matches what the model was trained on. Index scaling comes from the index_stats.json present at eval time.

    If the checkpoint was trained with the soft loss, the main metrics use the gain confidences as pixel weights (see
    metrics.py); the plain binary numbers are returned as well, prefixed bin_ (comparable with hard-loss runs).
    """
    if tile_dirs is not None:
        test_dirs = sorted(Path(p) for p in tile_dirs)
        where = "given tile list"
    else:
        test_dir = Path(test_dir)
        test_dirs = sorted(
            p for p in test_dir.iterdir() if p.is_dir() and p.name.startswith("tile_")
        )
        where = str(test_dir)

    if not test_dirs:
        raise ValueError(f"No tile_* directories found in {where}")

    if labels is None:
        labels = eval_labels_from_env()
    if labels not in ("weak", "gt"):
        raise ValueError(
            f"labels must be 'weak' or 'gt' here (got '{labels}'); loop over both in the caller"
        )
    if labels == "gt":
        with tempfile.TemporaryDirectory(prefix="gt_eval_") as tmp:
            staged = _stage_gt_tiles(test_dirs, Path(tmp))
            print(
                f"labels: MANUAL ground truth (labels/{GT_LABEL_FILE}), {len(staged)} tiles"
            )
            return evaluate_checkpoint(
                checkpoint_path,
                None,
                threshold=threshold,
                crop_size=crop_size,
                batch_size=batch_size,
                num_workers=num_workers,
                min_gain_px=min_gain_px,
                fill_holes_px=fill_holes_px,
                conf_filter=conf_filter,
                conf_harden=conf_harden,
                tile_dirs=staged,
                labels="weak",
            )
    print("labels: weak (labels/gain_confidence.tif)")
    print(f"Evaluating {len(test_dirs)} tiles from {where}")

    device = get_device()

    task = GainDetectionTask.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    task.eval()
    task.freeze()
    task.to(device)

    sources = _checkpoint_sources(task)
    indices = _checkpoint_indices(task)
    print(
        f"sources: {sources} | years: {_checkpoint_years(task) or 'all'} | indices: {indices or None}"
    )

    print(
        f"label cleaning: min_gain_px={min_gain_px} fill_holes_px={fill_holes_px} "
        f"conf_filter={conf_filter} conf_harden={conf_harden}"
    )
    test_ds = MultiTemporalGainDataset(
        test_dirs,
        sources=sources,
        years=_checkpoint_years(task),
        indices=indices,
        input_preprocessing=_checkpoint_input_preprocessing(task),
        crop_size=crop_size,
        min_gain_px=min_gain_px,
        fill_holes_px=fill_holes_px,
        conf_filter=conf_filter,
        conf_harden=conf_harden,
    )
    _check_channels(task, test_ds)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    soft = (
        task.loss_type == "soft"
    )  # set from the checkpoint's loss config (old checkpoints are converted)
    print(
        f"loss_type={'soft' if soft else 'hard'} -> metrics {'weighted by gain confidence' if soft else 'binary'}"
    )

    samples = []  # per tile: (probs, targets, weights) of the valid pixels, on the CPU
    boundary = (
        BoundaryAccumulator()
    )  # boundary metrics need the 2D masks, not the flattened pixels

    with torch.no_grad():
        for batch in test_loader:
            x = batch["pixels"].to(device=device, dtype=torch.float32)
            logits = task(x)
            probs = torch.sigmoid(logits)

            if probs.ndim == 4 and probs.shape[1] == 1:
                probs = probs.squeeze(1)

            valid = batch["gain_valid"] > 0.5
            targets = (batch["gain_mask"] > 0.5).int()
            weights = pixel_weights(
                batch["gain_mask"], batch["gain_weight"], "soft" if soft else "hard"
            )

            for b in range(probs.shape[0]):
                vb = valid[b]
                if vb.any():
                    samples.append((probs[b].cpu()[vb], targets[b][vb], weights[b][vb]))
                    boundary.add(
                        probs[b].cpu().numpy() > threshold,
                        targets[b].cpu().numpy(),
                        vb.cpu().numpy(),
                    )

    results = summarise(samples, threshold, weighted=soft)
    results.update(boundary.result())
    if soft:
        results.update(
            {
                f"bin_{k}": v
                for k, v in summarise(samples, threshold, weighted=False).items()
            }
        )

    print(" | ".join(f"{k}: {v:.3f}" for k, v in results.items()))
    return results


def generate_gain_map(
    checkpoint_path: str,
    tile_dir: Path,
    output_tif: Path,
    crop_size: int | None = None,
):
    """Gain probability GeoTIFF for one tile (center crop if crop_size is set)."""
    device = get_device()
    task = GainDetectionTask.load_from_checkpoint(
        checkpoint_path, map_location=device, weights_only=False
    )
    task.eval()
    task.to(device)

    ds = MultiTemporalGainDataset(
        [tile_dir],
        sources=_checkpoint_sources(task),
        years=_checkpoint_years(task),
        indices=_checkpoint_indices(task),
        input_preprocessing=_checkpoint_input_preprocessing(task),
        crop_size=crop_size,
    )
    _check_channels(task, ds)
    pixels = (
        ds[0]["pixels"]
        .unsqueeze(0)
        .to(
            device=device,
            dtype=torch.float32,
        )
    )

    with torch.no_grad():
        probs = torch.sigmoid(task(pixels)).squeeze().cpu().numpy()  # (H, W)

    ref_tif = tile_dir / "composites" / f"s1s2_{ds.years[0]}.tif"
    with rasterio.open(ref_tif) as src:
        profile = src.profile.copy()
        h, w = probs.shape
        if (h, w) != (src.height, src.width):
            top, left = (src.height - h) // 2, (src.width - w) // 2
            profile.update(
                height=h,
                width=w,
                transform=src.transform * rasterio.Affine.translation(left, top),
            )

    profile.update(count=1, dtype=rasterio.float32)
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(probs, 1)

    print(f"Saved probability gain map to {output_tif}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Evaluate a checkpoint on a tile folder")
    p.add_argument("checkpoint")
    p.add_argument("--test_dir", default="../DataCollection/data/holdout_tiles_leaf_on")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min_gain_px", type=int, default=0)
    p.add_argument("--fill_holes_px", type=int, default=0)
    p.add_argument("--conf_filter", type=float, default=None)
    p.add_argument("--conf_harden", type=float, default=None)
    p.add_argument(
        "--labels",
        choices=["weak", "gt", "both"],
        default=None,
        help="Label set to score against (default: env EVAL_LABELS, else weak). gt/both need labels/gain_manual.tif "
        "in every tile (validation tiles from `main.py export-validation`).",
    )
    a = p.parse_args()
    which = a.labels or eval_labels_from_env()
    for lab in ("weak", "gt") if which == "both" else (which,):
        print(f"===== labels: {lab} =====")
        evaluate_checkpoint(
            a.checkpoint,
            a.test_dir,
            threshold=a.threshold,
            min_gain_px=a.min_gain_px,
            fill_holes_px=a.fill_holes_px,
            conf_filter=a.conf_filter,
            conf_harden=a.conf_harden,
            labels=lab,
        )
