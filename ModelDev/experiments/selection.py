"""Ranking finished Weights & Biases runs. Every confirmation of a W&B sweep goes through here."""

from __future__ import annotations

import statistics


def ranked_groups(args, group: str, key) -> dict:
    """{key(run): (validation APs, first run's config)} over the finished runs of a W&B group.

    Runs without a validation AP, or for which key(run) is None, are ignored. Keys with fewer than
    --confirm-min-seeds finished runs are dropped, so nothing can win on a partial set of seeds.
    """
    import wandb

    api = wandb.Api()
    project = args.wandb_project or "Forest-Gain-CD"
    found: dict = {}
    for run in api.runs(f"{api.default_entity}/{project}", filters={"group": group}):
        if run.state != "finished":
            continue
        summary = dict(run.summary)
        val = summary.get("val_ap.max", summary.get("val_ap"))
        k = key(run)
        if val is None or k is None:
            continue
        found.setdefault(k, ([], dict(run.config)))[0].append(float(val))
    if not found:
        raise SystemExit(f"No finished runs with a validation AP in W&B group '{group}'.")
    min_seeds = args.confirm_min_seeds
    for k in sorted(k for k, (vals, _) in found.items() if len(vals) < min_seeds):
        print(f"Skipped (n={len(found[k][0])} < {min_seeds} finished seeds): {k}")
        del found[k]
    if not found:
        raise SystemExit(f"No configuration in W&B group '{group}' has {min_seeds} finished seeds.")
    return found


def mean_std(vals: list[float]) -> tuple[float, float]:
    return statistics.fmean(vals), statistics.pstdev(vals) if len(vals) > 1 else 0.0
