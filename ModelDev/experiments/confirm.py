"""Retrain the best configuration of each family of a W&B sweep, with holdout evaluation."""

from __future__ import annotations

from .selection import mean_std, ranked_groups

# ---------------------------------------------------------------------------------------------------------------------
# Confirmation: retrain the best configuration of each family WITH holdout evaluation.
#
# Suites that sweep hyperparameter values (losses, hardness, maskclean, and the Optuna benchmark) select on validation
# AP, so their best configuration is partly the luckiest; they are confirmed by retraining the best of each family and
# scoring it on the holdout (--confirm-from GROUP; benchmark: --confirm --studies ...). Pure comparisons (data-sources,
# temporal, augmentation) do not select anything, so they log the holdout for every run directly (--eval-holdout).
# Holdout numbers are reported next to validation AP and must not be used to choose between configurations.
# ---------------------------------------------------------------------------------------------------------------------

# train.py arguments copied from the sweep's W&B run config into the confirmation command (exactly what the run used).
CONFIRM_TRAIN_KEYS = (
    "model_type", "sources", "years", "epochs", "patience", "batch_size", "data_dir", "holdout_dir", "split_seed",
    "val_frac", "learning_rate", "weight_decay", "warmup_frac", "model_opt", "loss_name", "loss_type", "pos_weight",
    "reweight", "hl_layer", "loss_opt", "crop_size", "repeats", "no_augment", "no_geo_aug", "gain_sigma",
    "frame_sigma", "contrast_sigma", "s2_noise_sigma", "s1_noise_db", "frame_drop_p",
    "label_sigma", "min_gain_px", "fill_holes_px", "conf_filter", "conf_harden",
    "clean_val",
)  # fmt: skip
_ZERO_IS_DEFAULT = {"crop_size", "frame_drop_p", "min_gain_px", "fill_holes_px"}


def _loss_family(cfg: dict) -> tuple:
    return (cfg["loss_name"], cfg.get("reweight") or "none")


def _mask_family(cfg: dict) -> tuple:
    names = (
        ("conf_filter", "conf"),
        ("conf_harden", "harden"),
        ("min_gain_px", "rm"),
        ("fill_holes_px", "fill"),
    )
    return ("+".join(n for k, n in names if cfg.get(k)) or "baseline",)


# suite -> how its sweep runs are grouped into families (the best configuration of each family is confirmed)
CONFIRM_FAMILY = {
    "losses": _loss_family,  # bce, dice, focal_tversky, ..., with / without OHEM
    "hardness": _loss_family,  # bce / bce_focal_tversky x none | ohem | hardness
    "maskclean": _mask_family,  # baseline, rm, fill, conf, harden and their combinations
}


def top_wandb_configs(args, family) -> list[tuple]:
    """Best --confirm-top-k configurations of every family, as (variant, mean, std, n, config).

    Ties are broken by variant name, so the ranking is deterministic.
    """

    def variant_of(run):
        cfg = run.config
        return cfg.get("variant") if cfg.get("loss_name") else None

    families: dict[tuple, list] = {}
    for variant, (vals, cfg) in ranked_groups(
        args, args.confirm_from, variant_of
    ).items():
        mean, std = mean_std(vals)
        families.setdefault(family(cfg), []).append(
            (variant, mean, std, len(vals), cfg)
        )
    selected = []
    print(f"Families in '{args.confirm_from}' (mean validation AP over seeds):")
    for key in sorted(families):
        ranked = sorted(families[key], key=lambda r: (-r[1], r[0]))
        print(f"\n{' / '.join(map(str, key))}  ({len(ranked)} configurations)")
        for i, (variant, mean, std, n, _) in enumerate(ranked):
            mark = "*" if i < args.confirm_top_k else " "
            print(f" {mark} n={n} val_ap={mean:.4f} +/- {std:.4f}  {variant}")
        selected += ranked[: args.confirm_top_k]
    return selected


def wandb_confirm_rows(args) -> list[dict]:
    """Confirmation runs for a W&B-ranked sweep (losses, hardness, maskclean): the best configuration of each family,
    rebuilt from the sweep run's own config, with the holdout evaluated (seeds are added by runs.expand).
    """
    rows = []
    for variant, _mean, _std, _n, cfg in top_wandb_configs(
        args, CONFIRM_FAMILY[args.suite]
    ):
        row = {
            k: cfg[k]
            for k in CONFIRM_TRAIN_KEYS
            if cfg.get(k) is not None
            and cfg.get(k) is not False
            and not (k in _ZERO_IS_DEFAULT and cfg.get(k) == 0)
        }
        rows.append(
            row
            | {
                "suite": args.suite,
                "wandb_group": args.group,
                "wandb_tags": [args.suite, "confirm", row.get("model_type", "")],
                "variant": f"confirm-{variant}",
                "skip_test_eval": False,  # evaluate the best checkpoint on the holdout tiles
                **({"wandb_project": args.wandb_project} if args.wandb_project else {}),
            }
        )
    return rows
