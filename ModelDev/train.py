import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
from compute_index_stats import ensure_norm_stats
from config import DEFAULT_IMAGE_SIZE, SOURCES, YEARS
from datasets import INDEX_NAMES, MultiTemporalGainDataset, load_index_stats
from eval import GT_LABEL_FILE, eval_labels_from_env, evaluate_checkpoint
from experiments.defaults import RADIOMETRIC_AUGMENT
from lightning_module import GainDetectionTask
from losses import LOSS_NAMES, REWEIGHTS, LossConfig, parse_value
from losses.config import HardnessConfig
from models import input_preprocessing, input_size_multiple, required_channels
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from torch.utils.data import DataLoader
from utils import auto_pos_weight, split_tiles

# Architecture settings passed to every model (models ignore the ones they do not use). Override with --model_opt.
DEFAULT_MODEL_OPTS = {
    "base_features": 64,
    "num_heads": 4,
    "patch_size": 16,
    "embed_dim": 128,
    "depth_temporal": 2,
    "depth_spatial": 4,
    "dropout": 0.1,
    "skip_channels": 32,
    "convs_per_block": 2,  # sits_scd / unet_convlstm
    "lstm_kernel": 3,  # unet_convlstm
}


def _pos_weight_arg(value: str):
    if value.lower() == "auto":
        return "auto"
    return float(value)


def parse_model_opts(opts) -> dict:
    """['embed_dim=96', 'dropout=0.2'] -> merged over DEFAULT_MODEL_OPTS."""
    merged = dict(DEFAULT_MODEL_OPTS)
    for opt in opts or ():
        key, eq, raw = opt.partition("=")
        if not eq:
            raise SystemExit(f"--model_opt '{opt}' must look like key=value")
        merged[key] = parse_value(raw)
    return merged


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train Forest Gain Change Detection Model")

    g = p.add_argument_group("model")
    g.add_argument(
        "--model_type",
        default="tsvit",
        choices=["sits_scd", "unet_convlstm", "tsvit", "timo", "anysat", "prithvi_eo2", "presto", "terramind", "skysensepp"],
    )
    g.add_argument(
        "--pretrained_checkpoint",
        "--checkpoint",
        dest="pretrained_checkpoint",
        help=(
            "Local pretrained encoder checkpoint. Pass this for adapters that require downloaded weights; "
            "omit it when the official library loader supplies the weights."
        ),
    )
    g.add_argument(
        "--foundation_train_mode",
        choices=["frozen", "last_stage", "full"],
        default="frozen",
        help="Foundation-model training extent: freeze encoder, train final stage, or fine-tune all stages.",
    )
    g.add_argument(
        "--model_opt",
        nargs="+",
        metavar="KEY=VAL",
        help=f"Architecture settings, e.g. embed_dim=96 depth_spatial=3. Defaults: {DEFAULT_MODEL_OPTS}",
    )

    g = p.add_argument_group("loss")
    g.add_argument(
        "--loss",
        dest="loss_name",
        default="bce_focal",
        choices=list(LOSS_NAMES),
    )
    g.add_argument(
        "--loss_type",
        default="hard",
        choices=["hard", "soft"],
        help="soft: gain pixels count with their confidence weight (loss and validation metrics).",
    )
    g.add_argument(
        "--pos_weight",
        type=_pos_weight_arg,
        default=None,
        help="BCE positive weight: a number, 'auto' (sqrt(neg/pos) from the training labels) or omitted.",
    )
    g.add_argument(
        "--reweight",
        default="none",
        choices=list(REWEIGHTS),
        help="Hard-pixel emphasis on the BCE/focal term: none, ohem (mmseg OHEM) or hardness (learned, arXiv 2305.08462).",
    )
    g.add_argument(
        "--hl_layer",
        help="--reweight hardness: the model's segmentation head (final decoder/classifier module) that the hardness branch mirrors.",
    )
    g.add_argument(
        "--loss_opt",
        nargs="+",
        metavar="KEY=VAL",
        help="Fine-tune loss settings with dotted keys, e.g. tversky.alpha=0.7 focal.gamma=3 ohem.thresh=0.9 hardness.c=0.01.",
    )

    g = p.add_argument_group("optimisation")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--learning_rate", type=float, default=3e-4)
    g.add_argument("--weight_decay", type=float, default=1e-2)
    g.add_argument("--warmup_frac", type=float, default=0.05)
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument(
        "--limit_train_batches",
        type=float,
        default=1.0,
        help="Lightning train batches per epoch; use 1 for a smoke test, or 1.0 for the full loader.",
    )
    g.add_argument(
        "--limit_val_batches",
        type=float,
        default=1.0,
        help="Lightning validation batches per epoch; use 1 for a smoke test, or 1.0 for the full loader.",
    )
    g.add_argument(
        "--patience", type=int, default=20, help="Early stop on val_ap (0 = never)."
    )
    g.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("data")
    g.add_argument(
        "--data_dir",
        nargs="+",
        default=["../DataCollection/data/test_tiles"],
        help="One or more tile directories. Every tile in all of them is used; each directory is split "
        "train/val separately with --val_frac, then the pieces are pooled.",
    )
    g.add_argument(
        "--holdout_dir", default="../DataCollection/data/holdout_tiles_leaf_on"
    )
    g.add_argument("--val_frac", type=float, default=0.2)
    g.add_argument(
        "--split_seed",
        type=int,
        default=0,
        help="Train/val split only; --seed does not change it.",
    )
    g.add_argument(
        "--sources",
        nargs="+",
        default=["s1", "s2"],
        choices=list(SOURCES),
        help="Input products; channels are concatenated (e.g. alphaearth, tessera, s1 s2, s1 s2 alphaearth)",
    )
    g.add_argument(
        "--indices",
        nargs="+",
        default=None,
        choices=list(INDEX_NAMES),
        help="Derived spectral indices appended as extra input channels (idx_<name>). 'di' needs forest_tc in index_stats.json.",
    )
    g.add_argument(
        "--refit_norm_stats",
        action="store_true",
        help="Refit requested band and index p1/p99 stats from TRAINING tiles, even when entries already exist in index_stats.json.",
    )
    g.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=None,
        choices=list(YEARS),
        help="Frames the model sees (default: all). --years 2017 2024 = bi-temporal. Scored pixels do not change.",
    )
    g.add_argument(
        "--crop_size",
        type=int,
        default=0,
        help="TRAINING-only random crop (0 = full tile).",
    )
    g.add_argument(
        "--repeats", type=int, default=1, help="Train samples per tile/epoch"
    )
    g.add_argument(
        "--min_gain_px",
        type=int,
        default=0,
        help="Label cleaning: drop gain patches smaller than this many pixels. Training labels only unless --clean_val.",
    )
    g.add_argument(
        "--fill_holes_px",
        type=int,
        default=0,
        help="Label cleaning: fill holes smaller than this inside gain.",
    )
    g.add_argument(
        "--conf_filter",
        type=float,
        default=None,
        help="Label cleaning: ignore gain pixels with confidence (0-1) below this in the loss (valid=0).",
    )
    g.add_argument(
        "--conf_harden",
        type=float,
        default=None,
        help="Like --conf_filter, and retained gain pixels get weight 1 (binary). Differs from --conf_filter only "
        "with --loss_type soft; label jitter defaults to 0 so the labels stay binary.",
    )
    g.add_argument(
        "--clean_val",
        action="store_true",
        help="Also clean the VALIDATION labels (val_ap, early stopping). Default: raw validation labels, so every "
        "cleaning variant is selected on the same target.",
    )
    g.add_argument(
        "--no_augment", action="store_true", help="Turn ALL augmentation off."
    )
    g.add_argument(
        "--no_geo_aug",
        action="store_true",
        help="Keep spectral/frame/label augmentation but drop rot90 + flip.",
    )
    g.add_argument(
        "--gain_sigma",
        type=float,
        default=RADIOMETRIC_AUGMENT["gain_sigma"],
        help="Per-sample S2 brightness jitter (std).",
    )
    g.add_argument(
        "--frame_sigma",
        type=float,
        default=RADIOMETRIC_AUGMENT["frame_sigma"],
        help="Per-frame S2 brightness jitter (std).",
    )
    g.add_argument(
        "--contrast_sigma",
        type=float,
        default=RADIOMETRIC_AUGMENT["contrast_sigma"],
        help="S2 contrast jitter around each band's mean; one factor for all bands and frames (std).",
    )
    g.add_argument(
        "--s2_noise_sigma",
        type=float,
        default=RADIOMETRIC_AUGMENT["s2_noise_sigma"],
        help="Per-pixel Gaussian noise on S2 reflectance, 0-1 units (std).",
    )
    g.add_argument(
        "--s1_noise_db",
        type=float,
        default=RADIOMETRIC_AUGMENT["s1_noise_db"],
        help="Per-pixel Gaussian noise on S1 VV / VH in dB (std).",
    )
    g.add_argument(
        "--frame_drop_p",
        type=float,
        default=0.0,
        help="Chance each interior frame is replaced by its predecessor.",
    )
    g.add_argument(
        "--label_sigma",
        type=float,
        default=None,
        help="Soft-label jitter (std). Default: 0.1 with --loss_type soft, else 0.",
    )
    g.add_argument(
        "--val_metrics",
        action="store_true",
        help="Always score the best checkpoint on the validation tiles with the full metric set (val_eval_*), not only "
        "AP. Cleaning, maskclean and confirmation runs do this regardless.",
    )
    g.add_argument(
        "--skip_test_eval",
        action="store_true",
        help="Do not evaluate holdout labels after training. Use during tuning/ablation; evaluate selected checkpoints once at the end.",
    )

    g = p.add_argument_group("experiment tracking (Weights & Biases)")
    g.add_argument("--wandb_project", default="Forest-Gain-CD")
    g.add_argument(
        "--wandb_name",
        default=None,
        help="Run display name (default: '<variant>-s<seed>' or the checkpoint run name).",
    )
    g.add_argument(
        "--wandb_group",
        default=None,
        help="Groups runs of one experiment launch, e.g. 'losses_20261030_0900'.",
    )
    g.add_argument("--wandb_tags", nargs="+", default=None)
    g.add_argument(
        "--suite",
        default=None,
        help="Experiment suite (W&B job_type): benchmark, losses, augmentation, ...",
    )
    g.add_argument(
        "--variant",
        default=None,
        help="Seed-independent label of this configuration; use it to group seeds in W&B / reports.",
    )
    return p.parse_args(argv)


def build_loss_config(args, train_dirs) -> LossConfig:
    pos_weight = args.pos_weight
    if pos_weight == "auto":
        pos_weight = auto_pos_weight(train_dirs)
        print(f"pos_weight (auto, sqrt(neg/pos)): {pos_weight:.2f}")

    # Apply overrides to a valid initial config before enabling hardness.
    reweight = args.reweight
    initial_reweight = "none" if reweight == "hardness" else reweight

    cfg = LossConfig(
        name=args.loss_name,
        confidence=args.loss_type,
        pos_weight=pos_weight,
        reweight=initial_reweight,
        hardness=HardnessConfig(layer=args.hl_layer),
    ).with_overrides(args.loss_opt)

    # Set the requested reweight mode after overrides have been parsed.
    return LossConfig(
        name=cfg.name,
        confidence=cfg.confidence,
        pos_weight=cfg.pos_weight,
        reweight=reweight,
        tversky=cfg.tversky,
        focal=cfg.focal,
        ohem=cfg.ohem,
        hardness=cfg.hardness,
    )


MAX_RUN_NAME = (
    200  # one path component must stay under the filesystem limit (255 bytes)
)


def _fit_name(head: str, tail: str) -> str:
    """head + tail, shortened with a hash of the full head if it would be too long (keeps names unique)."""
    name = f"{head}_{tail}"
    if len(name) <= MAX_RUN_NAME:
        return name
    digest = hashlib.sha1(head.encode()).hexdigest()[:8]
    keep = MAX_RUN_NAME - len(tail) - len(digest) - 2
    return f"{head[:keep]}_{digest}_{tail}"


# run-name tag of each radiometric setting; only non-default values appear in the name
RADIOMETRIC_TAGS = {
    "gain_sigma": "gs",
    "frame_sigma": "fs",
    "contrast_sigma": "ct",
    "s2_noise_sigma": "s2n",
    "s1_noise_db": "s1n",
}


def run_name(args, loss_cfg, years) -> str:
    slug = lambda opts: [
        re.sub(r"[^A-Za-z0-9.+-]", "", o.replace("=", "")) for o in opts or ()
    ]
    parts = [
        args.model_type,
        "+".join(args.sources),
        *([f"idx-{'+'.join(args.indices)}"] if args.indices else []),
        loss_cfg.confidence,
        loss_cfg.name,
        *([f"rw-{loss_cfg.reweight}"] if loss_cfg.reweight != "none" else []),
        *slug(args.loss_opt),
        *slug(args.model_opt),
        *([f"y{len(years)}-{years[0]}-{years[-1]}"] if years else []),
        f"crop{args.crop_size or 'full'}",
        f"bs{args.batch_size}",
        f"lr{args.learning_rate:g}",
        f"wd{args.weight_decay:g}",
        f"rep{args.repeats}",
        *(["noaug"] if args.no_augment else []),
        *(["nogeo"] if args.no_geo_aug and not args.no_augment else []),
        *[
            f"{tag}{getattr(args, key):g}"
            for key, tag in RADIOMETRIC_TAGS.items()
            if getattr(args, key) != RADIOMETRIC_AUGMENT[key]
        ],
        *([f"fd{args.frame_drop_p:g}"] if args.frame_drop_p else []),
        *([f"ls{args.label_sigma:g}"] if args.label_sigma is not None else []),
        *([f"mmu{args.min_gain_px}"] if args.min_gain_px else []),
        *([f"fill{args.fill_holes_px}"] if args.fill_holes_px else []),
        *([f"cf{args.conf_filter:g}"] if args.conf_filter is not None else []),
        *([f"ch{args.conf_harden:g}"] if args.conf_harden is not None else []),
        *(["cleanval"] if args.clean_val else []),
        *([f"pw{loss_cfg.pos_weight:g}"] if loss_cfg.pos_weight is not None else []),
    ]
    return _fit_name(
        "_".join(parts), f"seed{args.seed}_{datetime.now().strftime('%m%d-%H%M%S')}"
    )


def train(args):
    if args.conf_filter is not None and args.conf_harden is not None:
        raise SystemExit("--conf_filter and --conf_harden are mutually exclusive")
    test_labels = (
        eval_labels_from_env()
    )  # EVAL_LABELS: which labels the HOLDOUT tiles are scored against
    if test_labels != "weak" and not args.skip_test_eval:
        missing = [
            p.name
            for p in Path(args.holdout_dir).glob("tile_*")
            if not (p / "labels" / GT_LABEL_FILE).is_file()
        ]
        if missing:
            raise SystemExit(
                f"EVAL_LABELS={test_labels} but {len(missing)} holdout tiles have no labels/{GT_LABEL_FILE}: {missing[:5]}"
            )
    pl.seed_everything(args.seed, workers=True)
    sources = tuple(args.sources)
    years = tuple(sorted(args.years)) if args.years else None
    indices = tuple(args.indices) if args.indices else ()
    model_channels = required_channels(args.model_type)
    if model_channels:
        available_channels = tuple(
            band for source in sources for band in SOURCES[source][1]
        ) + tuple(f"idx_{name}" for name in indices)
        missing_channels = [b for b in model_channels if b not in available_channels]
        if missing_channels:
            raise SystemExit(
                f"{args.model_type} requires channels {missing_channels}; "
                f"the selected dataset sources provide {available_channels}."
            )
        size_multiple = input_size_multiple(args.model_type)
        if args.crop_size and args.crop_size % size_multiple:
            raise SystemExit(
                f"--crop_size for {args.model_type} must be divisible by {size_multiple}."
            )
    train_dirs, val_dirs = split_tiles(
        args.data_dir, val_frac=args.val_frac, seed=args.split_seed
    )
    print(f"train tiles: {len(train_dirs)} | val tiles: {len(val_dirs)} ")
    print(
        f"sources: {sources} | years: {years or tuple(YEARS)} | indices: {indices or None}"
    )

    # 'di' uses forest_tc as an input statistic, so fail before attempting to
    # calculate the derived-index stats if that prerequisite is absent.
    if "di" in indices and "forest_tc" not in load_index_stats().get("norm", {}):
        raise SystemExit(
            "The 'di' index requires a 'forest_tc' entry in the 'norm' block of "
            "index_stats.json before it can be fitted. Add forest_tc and rerun."
        )

    # Fit only after splitting, and pass TRAINING tiles only to prevent validation
    # leakage. Existing entries are retained; missing requested entries are added.
    # --refit_norm_stats recomputes the requested entries in place.
    ensure_norm_stats(
        train_dirs,
        sources,
        indices=indices,
        refit=args.refit_norm_stats,
    )

    loss_cfg = build_loss_config(args, train_dirs)
    model_opts = parse_model_opts(args.model_opt)

    name = run_name(args, loss_cfg, years)
    ckpt_dir = Path("checkpoints") / name
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "loss_config": loss_cfg.to_dict(),
        "model_opts": model_opts,
        "run_name": name,
        "checkpoint_dir": str(ckpt_dir),
        "n_train_tiles": len(train_dirs),
        "n_val_tiles": len(val_dirs),
    }
    (ckpt_dir / "args.json").write_text(json.dumps(config, indent=2))

    crop = args.crop_size or None
    img_size = crop or DEFAULT_IMAGE_SIZE
    train_ds = MultiTemporalGainDataset(
        train_dirs,
        sources=sources,
        augment=not args.no_augment,
        crop_size=crop,
        repeats=args.repeats,
        label_sigma=(
            args.label_sigma
            if args.label_sigma is not None
            else (
                0.1
                if loss_cfg.confidence == "soft" and args.conf_harden is None
                else 0.0
            )
        ),
        gain_sigma=args.gain_sigma,
        frame_sigma=args.frame_sigma,
        frame_drop_p=args.frame_drop_p,
        contrast_sigma=args.contrast_sigma,
        s2_noise_sigma=args.s2_noise_sigma,
        s1_noise_db=args.s1_noise_db,
        geo_aug=not args.no_geo_aug,
        min_gain_px=args.min_gain_px,
        fill_holes_px=args.fill_holes_px,
        conf_filter=args.conf_filter,
        conf_harden=args.conf_harden,
        years=years,
        indices=indices,
        input_preprocessing=input_preprocessing(args.model_type),
    )
    val_cleaning = (
        dict(
            min_gain_px=args.min_gain_px,
            fill_holes_px=args.fill_holes_px,
            conf_filter=args.conf_filter,
            conf_harden=args.conf_harden,
        )
        if args.clean_val
        else {}
    )
    val_ds = MultiTemporalGainDataset(
        val_dirs,
        sources=sources,
        crop_size=None,
        years=years,
        indices=indices,
        input_preprocessing=input_preprocessing(args.model_type),
        **val_cleaning,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
        persistent_workers=True,
    )

    task = GainDetectionTask(
        model_type=args.model_type,
        in_channels=train_ds.num_channels,
        img_size=img_size,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_frac=args.warmup_frac,
        loss=loss_cfg.to_dict(),
        years=years,
        sources=sources,
        channel_names=train_ds.band_names,
        pretrained_checkpoint=args.pretrained_checkpoint,
        foundation_train_mode=args.foundation_train_mode,
        **model_opts,
    )

    wandb_name = args.wandb_name or (
        f"{args.variant}-s{args.seed}" if args.variant else name
    )
    logger = pl.loggers.WandbLogger(
        project=args.wandb_project,
        name=wandb_name,
        group=args.wandb_group,
        job_type=args.suite,
        tags=args.wandb_tags,
        config=config,
    )
    logger.experiment.define_metric(
        "val_ap", summary="max"
    )  # run.summary['val_ap'] = best epoch, not last
    config["wandb_run_id"] = logger.experiment.id
    (ckpt_dir / "args.json").write_text(json.dumps(config, indent=2))
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        accelerator="auto",
        precision="32-true",
        gradient_clip_val=1.0,
        logger=logger,
        log_every_n_steps=1,
        callbacks=[
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="{epoch}-{val_ap:.3f}",
                monitor="val_ap",
                mode="max",
                save_top_k=1,
                save_last=True,
            ),
            *(
                [EarlyStopping(monitor="val_ap", mode="max", patience=args.patience)]
                if args.patience > 0
                else []
            ),
        ],
    )
    trainer.fit(task, train_dataloaders=train_loader, val_dataloaders=val_loader)

    cb = trainer.checkpoint_callback
    best = cb.best_model_path
    best_score = (
        float(cb.best_model_score) if cb.best_model_score is not None else float("nan")
    )
    print(f"best checkpoint: {best} | val_ap: {best_score:.3f}")

    cleaning = {
        k: v
        for k, v in dict(
            min_gain_px=args.min_gain_px,
            fill_holes_px=args.fill_holes_px,
            conf_filter=args.conf_filter,
            conf_harden=args.conf_harden,
        ).items()
        if v
    }

    # Validation tiles, best checkpoint, with the same metrics as the holdout: raw labels (val_eval_*), logged for
    # cleaning runs and confirmation runs, next to the cleaned labels of this variant (val_eval_clean_*). val_ap itself (early stopping) uses the labels the validation loader had.
    if best and (
        args.val_metrics
        or cleaning
        or args.suite == "maskclean"
        or not args.skip_test_eval
    ):
        print("--- validation tiles, raw labels ---")
        raw = evaluate_checkpoint(
            best, test_dir=None, tile_dirs=val_dirs, crop_size=None, labels="weak"
        )
        logger.log_metrics({f"val_eval_{k}": v for k, v in raw.items()})
    if best and cleaning:
        print("--- validation tiles, cleaned labels ---")
        clean = evaluate_checkpoint(
            best,
            test_dir=None,
            tile_dirs=val_dirs,
            crop_size=None,
            labels="weak",
            **cleaning,
        )
        logger.log_metrics({f"val_eval_clean_{k}": v for k, v in clean.items()})

    # Holdout is not touched by experiment selection when --skip_test_eval is set.
    if best and not args.skip_test_eval:
        # weak labels keep the old test_* names; manual ground truth logs as test_gt_*
        for lab in ("weak", "gt") if test_labels == "both" else (test_labels,):
            tag = "test" if lab == "weak" else "test_gt"
            print(f"--- test set ({lab} labels) ---")
            results = evaluate_checkpoint(
                best, test_dir=Path(args.holdout_dir), crop_size=None, labels=lab
            )
            logger.log_metrics({f"{tag}_{k}": v for k, v in results.items()})
            if cleaning:
                print(f"--- test set, cleaned labels ({lab}) ---")
                clean = evaluate_checkpoint(
                    best,
                    test_dir=Path(args.holdout_dir),
                    crop_size=None,
                    labels=lab,
                    **cleaning,
                )
                logger.log_metrics({f"{tag}_clean_{k}": v for k, v in clean.items()})
    elif args.skip_test_eval:
        print("Skipping holdout evaluation (--skip_test_eval).")


if __name__ == "__main__":
    train(parse_args())
