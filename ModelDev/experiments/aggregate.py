"""Aggregate a confirmation group from Weights & Biases: mean +/- std over seeds of val_ap and every test_* metric,
ranked by mean VALIDATION AP, plus the best configuration of every architecture.

    python -m experiments aggregate --group G [--out reports/G] [--update-confirmed-config]

``--update-confirmed-config`` records the best configuration per model in experiment_manifests/confirmed_configs.json,
which the temporal, losses, maskclean and ``data-sources --from-confirmed`` suites read. The benchmark confirmation
(``benchmark --confirm`` / ``benchmark --submit --then-confirm``) passes it in its report job, so the file is refreshed as
soon as the confirmation runs have finished. Confirmations of other suites (losses, data-sources, ...) never touch it.

The file is MERGED: models that are not part of this group keep their previous entry.
Selection rule: validation AP only. Holdout numbers are reported next to it, never used to choose.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .runs import CONFIRMED_CONFIGS

REQUIRED = ("learning_rate", "weight_decay", "loss_name")


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--group", required=True, help="W&B group of the confirmation runs.")
    p.add_argument("--wandb-project", default="Forest-Gain-CD")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--out", default=None, help="Report path without extension (default: reports/<group>).")
    p.add_argument(
        "--update-confirmed-config",
        action="store_true",
        help=f"Write the best variant per model to {CONFIRMED_CONFIGS} (benchmark confirmation only).",
    )
    p.add_argument("--confirmed-config-path", default=CONFIRMED_CONFIGS, help=argparse.SUPPRESS)


def _fmt(values: list[float]) -> str:
    if not values:
        return "n/a"
    mean = statistics.fmean(values)
    return f"{mean:.4f} ± {statistics.stdev(values):.4f}" if len(values) > 1 else f"{mean:.4f}"


def write_confirmed_configs(best_per_model, by_variant, runs, group, path=CONFIRMED_CONFIGS) -> Path:
    """Save the best confirmed configuration per architecture (selection: mean validation AP across seeds).

    Merges into an existing file, so confirming one model does not erase the others.
    """
    output = Path(path)
    existing: dict = {}
    if output.exists():
        try:
            existing = json.loads(output.read_text()).get("models", {})
        except ValueError:
            print(f"WARNING: {output} is not valid JSON; it will be replaced.")
    models = dict(existing)
    updated = []

    for model, variant in best_per_model.items():
        records = by_variant[variant]
        val_values = [r["val_ap"] for r in records if "val_ap" in r]
        if not model or not val_values:
            continue
        run = next(r for r in runs if (r.config.get("variant") or r.name) == variant)
        cfg = dict(run.config)
        missing = [k for k in REQUIRED if cfg.get(k) is None]
        if missing:
            print(f"WARNING: {variant}: W&B config has no {missing}; {model} keeps its previous configuration.")
            continue
        models[model] = {
            "variant": variant,
            "mean_val_ap": statistics.fmean(val_values),
            "learning_rate": cfg.get("learning_rate"),
            "weight_decay": cfg.get("weight_decay"),
            "loss_name": cfg.get("loss_name"),
            "model_opt": cfg.get("model_opt", []),
            "pretrained_checkpoint": cfg.get("pretrained_checkpoint"),
            "batch_size": cfg.get("batch_size"),  # searched by the benchmark; read back by runs.tuned_config
            "seeds": sorted(r["seed"] for r in records if r.get("seed") is not None),
            "wandb_group": group,
        }
        updated.append(model)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "wandb_group": group,
                "selection_metric": "mean_val_ap",
                "models": models,
            },
            indent=2,
        )
    )
    kept = sorted(set(models) - set(updated))
    print(f"Updated confirmed configurations for {updated or 'no models'} in {output}"
          + (f" (kept previous: {kept})" if kept else ""))
    return output


def aggregate(args: argparse.Namespace) -> None:
    import wandb

    api = wandb.Api()
    entity = args.wandb_entity or api.default_entity
    group = args.group
    runs = [
        r
        for r in api.runs(f"{entity}/{args.wandb_project}", filters={"group": group})
        if r.state == "finished"
    ]
    if not runs:
        raise SystemExit(f"No finished runs in W&B group '{group}'.")

    records = []
    for r in runs:
        summary = dict(r.summary)
        metrics = {
            k: float(v)
            for k, v in summary.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and (k == "val_ap" or k.startswith(("test_", "val_eval_")))
        }
        # train.py logs the best-epoch validation AP as the summary key "val_ap.max".
        if isinstance(summary.get("val_ap.max"), (int, float)):
            metrics["val_ap"] = float(summary["val_ap.max"])
        records.append(
            {
                "variant": r.config.get("variant") or r.name,
                "model": r.config.get("model_type"),
                "seed": r.config.get("seed"),
                "run": r.name,
                "url": r.url,
                "checkpoint_dir": r.config.get("checkpoint_dir"),
                **metrics,
            }
        )
    keys = (
        ["val_ap"]
        + sorted({k for rec in records for k in rec if k.startswith("val_eval_")})
        + sorted({k for rec in records for k in rec if k.startswith("test_")})
    )

    by_variant: dict[str, list[dict]] = {}
    for rec in records:
        by_variant.setdefault(rec["variant"], []).append(rec)

    def mean_of(variant, key):
        vals = [rec[key] for rec in by_variant[variant] if key in rec]
        return statistics.fmean(vals) if vals else float("-inf")

    def cells_of(variant):
        return [_fmt([rec[k] for rec in by_variant[variant] if k in rec]) for k in keys]

    ranked = sorted(by_variant, key=lambda v: mean_of(v, "val_ap"), reverse=True)
    best = ranked[0]
    best_cfg = {
        k: next((r.config.get(k) for r in runs if (r.config.get("variant") or r.name) == best), None)
        for k in ("model_type", "learning_rate", "weight_decay", "batch_size", "model_opt")
    }

    n_max = max(len(v) for v in by_variant.values())
    short = {v: len(rs) for v, rs in by_variant.items() if len(rs) < n_max}
    if short:
        print(f"WARNING: fewer finished seeds than the best-covered variant ({n_max}): {short}")

    # Best configuration of every architecture (first hit in the ranking), for architecture comparison.
    best_per_model: dict[str, str] = {}
    for v in ranked:
        best_per_model.setdefault(by_variant[v][0].get("model") or "", v)

    if args.update_confirmed_config:
        write_confirmed_configs(best_per_model, by_variant, runs, group, args.confirmed_config_path)
    else:
        print("confirmed_configs.json not updated (pass --update-confirmed-config for a benchmark confirmation).")

    out = Path(args.out or f"reports/{group}")
    out.parent.mkdir(parents=True, exist_ok=True)
    all_keys = ["variant", "model", "seed", "run", "url", "checkpoint_dir", *keys]
    with open(f"{out}.runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(records, key=lambda x: (x["variant"], x["seed"] or 0)))

    lines = [
        f"# Confirmation runs: {group}",
        "",
        "Ranked by mean **validation** AP. Holdout (`test_*`) columns are reported for the final model; "
        "do not use them to choose between configurations.",
        "",
        "| variant | model | n | " + " | ".join(keys) + " |",
        "|" + "---|" * (len(keys) + 3),
    ]
    for v in ranked:
        mark = " (selected)" if v == best else ""
        model = by_variant[v][0].get("model") or ""
        lines.append(f"| {v}{mark} | {model} | {len(by_variant[v])} | " + " | ".join(cells_of(v)) + " |")
    lines += [
        "",
        "## Best configuration per architecture (by mean validation AP)",
        "",
        "| model | variant | n | " + " | ".join(keys) + " |",
        "|" + "---|" * (len(keys) + 3),
    ]
    for m, v in best_per_model.items():
        lines.append(f"| {m} | {v} | {len(by_variant[v])} | " + " | ".join(cells_of(v)) + " |")
    lines += ["", f"Selected: **{best}**", "", "```json", json.dumps(best_cfg, indent=2), "```"]
    Path(f"{out}.md").write_text("\n".join(lines) + "\n")
    Path(f"{out}.json").write_text(
        json.dumps(
            {
                "group": group,
                "selected_variant": best,
                "selected_config": best_cfg,
                "selected_runs": by_variant[best],
                "best_per_model": best_per_model,
                "ranking": [
                    {
                        "variant": v,
                        "n": len(by_variant[v]),
                        **{
                            k: {
                                "mean": mean_of(v, k),
                                "values": [r[k] for r in by_variant[v] if k in r],
                            }
                            for k in keys
                        },
                    }
                    for v in ranked
                ],
            },
            indent=2,
        )
    )
    print("\n".join(lines))
    print(f"\nWrote {out}.md, {out}.json and {out}.runs.csv")
