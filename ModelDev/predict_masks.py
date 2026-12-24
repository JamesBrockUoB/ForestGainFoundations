# predict_masks.py
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from config import EMBEDDING_SOURCES, SOURCES
from datasets import MultiTemporalGainDataset
from eval import evaluate_checkpoint, generate_gain_map
from losses import pixel_weights
from metrics import summarise
from models import input_preprocessing


def checkpoint_sources(ckpt) -> tuple[str, ...]:
    """Input sources the checkpoint was trained on (old checkpoints = s1 + s2)."""
    hp = torch.load(ckpt, map_location="cpu", weights_only=False).get(
        "hyper_parameters", {}
    )
    return tuple(hp.get("sources", ("s1", "s2")))


def checkpoint_years(ckpt):
    """Frames the checkpoint was trained on (None = all of config.YEARS, as for old checkpoints)."""
    hp = torch.load(ckpt, map_location="cpu", weights_only=False).get(
        "hyper_parameters", {}
    )
    years = hp.get("years")
    return tuple(years) if years else None


def checkpoint_input_preprocessing(ckpt):
    hp = torch.load(ckpt, map_location="cpu", weights_only=False).get(
        "hyper_parameters", {}
    )
    return input_preprocessing(hp.get("model_type", "sits_scd"))


def source_slice(sources, name):
    """Channel slice of one source inside the concatenated input."""
    start = 0
    for s in sources:
        n = len(SOURCES[s][1])
        if s == name:
            return slice(start, start + n)
        start += n
    raise KeyError(name)


def _stretch(a, lo_hi=None):
    lo, hi = lo_hi if lo_hi is not None else np.percentile(a, [2, 98])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def make_renderer(px, sources, name):
    """Return (render(t) -> HxWx3 image, description) for one trained-on source.
    px: (T, C, H, W) normalised model input."""
    sl = source_slice(sources, name)
    bands = list(SOURCES[name][1])
    x = px[:, sl]  # (T, c, H, W)

    if name == "s2":  # true colour
        idx = [bands.index(b) for b in ("B4", "B3", "B2")]
        return (lambda t: _stretch(x[t][idx].transpose(1, 2, 0))), "RGB"

    if name in EMBEDDING_SOURCES:  # PCA of the embedding, fitted on first+last frame
        T, c, H, W = x.shape
        flat = np.concatenate(
            [x[0].reshape(c, -1), x[-1].reshape(c, -1)], axis=1
        ).T  # (2HW, c)
        mu = flat.mean(0)
        _, _, vt = np.linalg.svd(
            flat[:: max(1, len(flat) // 20000)] - mu, full_matrices=False
        )
        comp = vt[:3]
        proj = {
            t: ((x[t].reshape(c, -1).T - mu) @ comp.T).reshape(H, W, 3)
            for t in (0, T - 1)
        }
        both = np.concatenate([proj[0], proj[T - 1]])
        lo_hi = np.percentile(
            both, [2, 98]
        )  # same stretch both years so colours compare
        return (lambda t: _stretch(proj[0 if t == 0 else T - 1], lo_hi)), "PCA(3)"

    # SAR / anything else: false colour from the first two bands (R=b0, G=b1, B=b0-b1)
    b0, b1 = x[:, 0], x[:, min(1, x.shape[1] - 1)]
    stack = np.stack([b0, b1, b0 - b1], axis=-1)  # (T, H, W, 3)
    lo_hi = np.percentile(stack, [2, 98])
    return (
        lambda t: _stretch(stack[t], lo_hi)
    ), f"{bands[0]}/{bands[min(1, len(bands) - 1)]}"


def select_diagram_indices(
    n_tiles: int, n_rows: int, chosen_ids: list[str] | None, tile_dirs: list[Path]
):
    """Pick n_rows indices evenly spaced across tiles (or matching explicit tile IDs)."""
    if chosen_ids:
        name_to_idx = {p.name: idx for idx, p in enumerate(tile_dirs)}
        missing = [tid for tid in chosen_ids if tid not in name_to_idx]
        if missing:
            raise ValueError(f"Requested tile IDs not found: {missing}")
        return [name_to_idx[tid] for tid in chosen_ids[:n_rows]]

    if n_tiles <= n_rows:
        return list(range(n_tiles))
    return np.linspace(0, n_tiles - 1, n_rows, dtype=int).tolist()


def build_poster_diagram(
    records: list[dict],
    years,
    show: list[str],
    threshold: float,
    out_path: Path,
    title: str = "Forest Gain Predictions Across Time",
    transparent: bool = True,
):
    """Render a multi-row poster diagram:
    [start_year sources] -> [...] -> [end_year sources] -> [Ground Truth | Pred Prob | Pred Mask]
    """
    n_rows = len(records)
    n_src = len(show)

    # Column layout:
    # 0 .. n_src-1               : first year per source
    # n_src                      : "..." ellipsis separator
    # n_src+1 .. 2*n_src         : last year per source
    # 2*n_src+1, 2*n_src+2, +3   : Ground Truth, Pred Prob, Pred Mask
    ellipsis_col = n_src
    end_start_col = n_src + 1
    gt_col = 2 * n_src + 1
    prob_col = 2 * n_src + 2
    pred_col = 2 * n_src + 3
    ncols = pred_col + 1

    width_ratios = (
        [1.0] * n_src
        + [0.28]  # narrow column for "..."
        + [1.0] * n_src
        + [1.0, 1.0, 1.0]
    )

    fig, axes = plt.subplots(
        n_rows,
        ncols,
        figsize=(2.7 * sum(width_ratios), 2.55 * n_rows + 1.15),
        gridspec_kw={"width_ratios": width_ratios, "wspace": 0.08, "hspace": 0.14},
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    first_yr = years[0] if years else "Start"
    last_yr = years[-1] if years else "End"

    prob_im = None
    for r, rec in enumerate(records):
        px = rec["px"]
        probs = rec["probs"]
        gt = rec["gt"]
        pred = rec["pred"]
        valid = rec["valid"]
        tid = rec["tid"]
        m = rec["metrics"]

        renderers = {name: make_renderer(px, rec["sources"], name) for name in show}

        # Start year columns
        for c_idx, name in enumerate(show):
            renderer, desc = renderers[name]
            ax = axes[r, c_idx]
            ax.imshow(renderer(0))
            if r == 0:
                ax.set_title(
                    f"{first_yr} {name.upper()}\n({desc})",
                    fontsize=10,
                    fontweight="bold",
                    pad=6,
                )

        # Ellipsis column ("...")
        ax_dots = axes[r, ellipsis_col]
        ax_dots.text(
            0.5,
            0.5,
            "···",
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="#555555",
            transform=ax_dots.transAxes,
        )
        if r == 0:
            ax_dots.set_title("⋮", fontsize=10, color="#555555", pad=6)

        # End year columns
        for c_idx, name in enumerate(show):
            renderer, desc = renderers[name]
            ax = axes[r, end_start_col + c_idx]
            ax.imshow(renderer(-1))
            if r == 0:
                ax.set_title(
                    f"{last_yr} {name.upper()}\n({desc})",
                    fontsize=10,
                    fontweight="bold",
                    pad=6,
                )

        # Ground Truth mask
        ax_gt = axes[r, gt_col]
        ax_gt.imshow(gt & valid, cmap="gray", vmin=0, vmax=1)
        if r == 0:
            ax_gt.set_title(
                "Ground Truth\n(Gain)", fontsize=10, fontweight="bold", pad=6
            )

        # Predicted probability map
        ax_pb = axes[r, prob_col]
        prob_display = np.where(valid, probs, np.nan)
        prob_im = ax_pb.imshow(prob_display, cmap="viridis", vmin=0.0, vmax=1.0)
        if r == 0:
            ax_pb.set_title(
                "Predicted Prob.\n(0.0 – 1.0)", fontsize=10, fontweight="bold", pad=6
            )

        # Binary predicted mask
        ax_pr = axes[r, pred_col]
        ax_pr.imshow(pred & valid, cmap="gray", vmin=0, vmax=1)
        if r == 0:
            ax_pr.set_title(
                f"Predicted Mask\n(p > {threshold:g})",
                fontsize=10,
                fontweight="bold",
                pad=6,
            )

        # Row label on the left of the first column
        axes[r, 0].text(
            -0.06,
            0.5,
            f"{tid}\nIoU {m['iou']:.2f} | F1 {m['f1']:.2f}",
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            transform=axes[r, 0].transAxes,
        )

        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)

    if prob_im is not None:
        cbar_ax = fig.add_axes([0.92, 0.14, 0.014, 0.70])
        cbar = fig.colorbar(prob_im, cax=cbar_ax)
        cbar.set_label("Gain Probability", fontsize=9.5, fontweight="bold")
        cbar.ax.tick_params(labelsize=8.5)

    plt.savefig(out_path, dpi=300, bbox_inches="tight", transparent=transparent)
    plt.close(fig)
    print(f"Saved poster diagram to {out_path}")


def main(
    ckpt,
    test_root,
    out_dir,
    threshold=0.5,
    max_plots=20,
    crop_size=None,
    show=None,
    poster_diagram=False,
    n_rows=5,
    tiles=None,
    diagram_title="Forest Gain Predictions Across Time",
    transparent=True,
    label_file="gain_manual.tif",
):
    # read by MultiTemporalGainDataset, including the ones built inside eval.py
    os.environ["FG_LABEL_FILE"] = label_file
    print(f"label file: {label_file}")

    out = Path(out_dir)
    (out / "tifs").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    sources = checkpoint_sources(ckpt)
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    soft = checkpoint.get("hyper_parameters", {}).get("loss_type") == "soft"

    show = list(show) if show else ["s2" if "s2" in sources else sources[0]]
    bad = [s for s in show if s not in sources]
    if bad:
        raise ValueError(f"--show {bad}: model was trained on {list(sources)}")
    print(f"model sources: {sources} | showing: {show}")

    print("=== Step 1: Running Evaluation Metrics ===")
    evaluate_checkpoint(
        checkpoint_path=ckpt,
        test_dir=test_root,
        threshold=threshold,
        crop_size=crop_size,
    )

    tile_dirs = sorted(
        p
        for p in Path(test_root).iterdir()
        if p.is_dir() and p.name.startswith("tile_")
    )

    if not tile_dirs:
        raise ValueError(f"No tile_* directories found in {test_root}")

    print(f"\n=== Step 2: Generating Gain Maps and Plots ({len(tile_dirs)} tiles) ===")
    ds = MultiTemporalGainDataset(
        tile_dirs,
        sources=sources,
        crop_size=crop_size,
        years=checkpoint_years(ckpt),
        input_preprocessing=checkpoint_input_preprocessing(ckpt),
    )

    diagram_indices = set(
        select_diagram_indices(len(tile_dirs), n_rows, tiles, tile_dirs)
    )
    diagram_records_by_idx = {}

    for i, tile_dir in enumerate(tile_dirs):
        tid = tile_dir.name
        prob_path = out / "tifs" / f"{tid}_prob.tif"
        mask_path = out / "tifs" / f"{tid}_mask.tif"

        # 1. Generate probability map GeoTIFF via eval.py helper
        generate_gain_map(
            checkpoint_path=ckpt,
            tile_dir=tile_dir,
            output_tif=prob_path,
            crop_size=crop_size,
        )

        # 2. Read back probability array to derive binary mask and plots
        with rasterio.open(prob_path) as src:
            probs = src.read(1)

        s = ds[i]
        pred = probs > threshold
        gt = s["gain_mask"].numpy() > 0.5
        valid = s["gain_valid"].numpy() > 0.5

        p = torch.from_numpy(probs[valid].astype(np.float32))
        t = torch.from_numpy(gt[valid].astype(np.float32))

        if soft:
            w = pixel_weights(
                s["gain_mask"][valid],
                s["gain_weight"][valid],
                "soft",
            )
        else:
            w = torch.ones_like(p)

        tile_metrics = summarise([(p, t, w)], threshold, weighted=soft)

        # 3. Save binary mask TIF matching spatial profile
        ref_tif = tile_dir / "composites" / f"s1s2_{ds.years[0]}.tif"
        with rasterio.open(ref_tif) as src:
            prof = src.profile.copy()
            h, w = probs.shape
            if (h, w) != (src.height, src.width):
                top, left = (src.height - h) // 2, (src.width - w) // 2
                prof.update(
                    height=h,
                    width=w,
                    transform=src.transform * rasterio.Affine.translation(left, top),
                )

        prof.update(count=1, dtype=np.uint8, nodata=None)
        with rasterio.open(mask_path, "w", **prof) as dst:
            dst.write((pred & valid).astype(np.uint8), 1)

        if i in diagram_indices:
            diagram_records_by_idx[i] = {
                "tid": tid,
                "px": s["pixels"].numpy(),
                "probs": probs,
                "sources": sources,
                "gt": gt,
                "pred": pred,
                "valid": valid,
                "metrics": tile_metrics,
            }

        # 4. Diagnostic plots: start/end imagery for each chosen source, then label/prob/pred
        if i < max_plots:
            px = s["pixels"].numpy()
            ncols = 2 * len(show) + 3
            fig, ax = plt.subplots(1, ncols, figsize=(4 * ncols, 4))

            k = 0
            for name in show:
                render, desc = make_renderer(px, sources, name)
                ax[k].imshow(render(0))
                ax[k].set_title(f"{ds.years[0]} {name} {desc}")
                ax[k + 1].imshow(render(-1))
                ax[k + 1].set_title(f"{ds.years[-1]} {name} {desc}")
                k += 2

            ax[k].imshow(gt & valid, cmap="gray")
            ax[k].set_title("label")
            ax[k + 1].imshow(probs, vmin=0, vmax=1, cmap="viridis")
            ax[k + 1].set_title("prob")
            ax[k + 2].imshow(pred & valid, cmap="gray")
            ax[k + 2].set_title(f"pred > {threshold}")

            for a in ax:
                a.axis("off")

            metric_text = (
                f"AP: {tile_metrics['ap']:.3f} | "
                f"IoU: {tile_metrics['iou']:.3f} | "
                f"F1: {tile_metrics['f1']:.3f}\n"
                f"Recall: {tile_metrics['recall']:.3f} | "
                f"Precision: {tile_metrics['precision']:.3f}"
            )

            fig.suptitle(f"{tid}\n{metric_text}")

            plt.tight_layout()
            plt.savefig(out / "plots" / f"{tid}.png", dpi=100)
            plt.close(fig)

    if poster_diagram:
        ordered_records = [
            diagram_records_by_idx[idx]
            for idx in select_diagram_indices(len(tile_dirs), n_rows, tiles, tile_dirs)
            if idx in diagram_records_by_idx
        ]
        build_poster_diagram(
            records=ordered_records,
            years=ds.years,
            show=show,
            threshold=threshold,
            out_path=out / "poster_predictions_5rows.pdf",
            title=diagram_title,
            transparent=transparent,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--ckpt", required=True)
    p.add_argument("--test_root", required=True)
    p.add_argument("--out_dir", default="predictions")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--max_plots", type=int, default=20)
    p.add_argument("--crop_size", type=int, default=None)
    p.add_argument(
        "--show",
        nargs="+",
        default=None,
        help="which of the model's training sources to display next to the results "
        "(e.g. s2, s1, tessera; several allowed). Default: s2 if the model used it, else its first source.",
    )
    p.add_argument(
        "--poster_diagram",
        action="store_true",
        help="Generate a multi-row poster diagram showing start year, '...', end year, and predictions.",
    )
    p.add_argument(
        "--n_rows",
        type=int,
        default=5,
        help="Number of tile rows in the poster diagram (default: 5).",
    )
    p.add_argument(
        "--tiles",
        nargs="+",
        default=None,
        help="Optional explicit tile directory names (e.g. tile_001 tile_010) for the poster diagram.",
    )
    p.add_argument(
        "--diagram_title",
        default="Forest Gain Predictions Across Time",
        help="Title displayed at the top of the poster diagram.",
    )
    p.add_argument(
        "--no_transparent",
        action="store_true",
        help="Use a solid white background instead of transparent for the poster diagram.",
    )

    p.add_argument(
        "--label_file",
        default="gain_manual.tif",
        help="label raster in each tile's labels/ folder to score and plot against",
    )

    a = p.parse_args()

    main(
        ckpt=a.ckpt,
        test_root=a.test_root,
        out_dir=a.out_dir,
        threshold=a.threshold,
        max_plots=a.max_plots,
        crop_size=a.crop_size,
        show=a.show,
        poster_diagram=a.poster_diagram,
        n_rows=a.n_rows,
        tiles=a.tiles,
        diagram_title=a.diagram_title,
        transparent=not a.no_transparent,
        label_file=a.label_file,
    )
