"""Results for finished runs WITHOUT retraining: each run's best checkpoint is scored on the holdout tiles with
eval.evaluate_checkpoint, next to its validation AP and the full validation metrics (val_eval_*) logged to W&B.

Choose configurations by VALIDATION metrics only; holdout (test_*) numbers are for reporting.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

TIMESTAMP = re.compile(r"(\d{4}-\d{6})$")


def add_args(p: argparse.ArgumentParser) -> None:
    by_group = p.add_argument_group(
        "select runs by W&B group (from checkpoints/<run>/args.json)"
    )
    by_group.add_argument("--group", nargs="+", default=None)
    by_name = p.add_argument_group(
        "or by checkpoint directory name (data-source style runs)"
    )
    by_name.add_argument(
        "--model",
        default=None,
        choices=("tsvit", "sits_scd", "unet_convlstm", "timo", "anysat", "prithvi_eo2", "presto", "terramind", "skysensepp"),
    )
    by_name.add_argument("--loss", default="bce_focal_tversky")
    by_name.add_argument(
        "--filter",
        default="",
        help="Directory names must contain this, e.g. lr0.000347795_wd0.00578682",
    )
    by_name.add_argument(
        "--sets", nargs="+", default=None, help="Source labels, e.g. s1+s2 tessera"
    )
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument(
        "--holdout-dir", default="../DataCollection/data/holdout_tiles_leaf_on"
    )
    p.add_argument(
        "--name", default=None, help="Report name (default: from the group or model)."
    )
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb-project", default=None)
    p.add_argument(
        "--no-wandb",
        action="store_true",
        help="Skip the full validation metrics from W&B.",
    )


def read_args_json(run_dir: Path) -> dict:
    try:
        data = json.loads((run_dir / "args.json").read_text())
    except (OSError, ValueError):
        return {}
    return data.get("args", data) if isinstance(data, dict) else {}


def _newest(attempts: dict) -> list[dict]:
    """One run per key: the newest attempt that saved a checkpoint (reruns replace crashed originals)."""
    chosen = []
    for key, found in sorted(attempts.items(), key=lambda kv: str(kv[0])):
        found.sort(key=lambda r: (r["stamp"], r["dir"].name))
        if len(found) > 1:
            print(
                f"{key[0]} seed {key[1]}: {len(found)} attempts with checkpoints, using {found[-1]['dir'].name}"
            )
        chosen.append(found[-1] | {"attempts": len(found)})
    return chosen


def find_by_group(root: Path, groups: list[str]) -> list[dict]:
    attempts: dict = {}
    seen_keys: set[str] = set()
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not any(d.glob("*.ckpt")):
            continue
        cfg = read_args_json(d)
        seen_keys |= set(cfg)
        group = cfg.get("wandb_group")
        if group not in groups:
            continue
        variant, seed = cfg.get("variant") or d.name, cfg.get("seed")
        stamp = TIMESTAMP.search(d.name)
        attempts.setdefault((variant, seed, group), []).append(
            {
                "dir": d,
                "variant": variant,
                "seed": seed,
                "group": group,
                "stamp": stamp.group(1) if stamp else "",
            }
        )
    if not attempts:
        raise SystemExit(
            f"No checkpoint folder in {root} has an args.json with wandb_group in {groups}. "
            f"Keys found in args.json files: {sorted(seen_keys) or 'none'}"
        )
    runs = _newest(attempts)
    if len(groups) > 1:  # the same variant in two groups must stay two rows
        runs = [r | {"variant": f"{r['group']}/{r['variant']}"} for r in runs]
    return runs


def find_by_name(
    root: Path, model: str, loss: str, contains: str, sets: list[str] | None
) -> list[dict]:
    """checkpoints/<model>_<sources>_<hard|soft>_<loss>_<model opts, lr, wd...>_seed<seed>_<MMDD-HHMMSS>"""
    pattern = re.compile(
        rf"^{re.escape(model)}_([^_]+)_(?:hard|soft)_{re.escape(loss)}_(.*)_seed(\d+)_(\d{{4}}-\d{{6}})$"
    )
    attempts: dict = {}
    settings: dict = {}
    for d in sorted(root.iterdir()):
        m = pattern.match(d.name)
        if not (m and d.is_dir() and contains in d.name) or (
            sets and m.group(1) not in sets
        ):
            continue
        if not any(d.glob("*.ckpt")):
            continue
        key = (m.group(1), int(m.group(3)))
        settings.setdefault(key, set()).add(m.group(2))
        cfg = read_args_json(d)
        attempts.setdefault(key, []).append(
            {
                "dir": d,
                "variant": f"{model}_{m.group(1)}_{loss}",
                "sources": m.group(1),
                "seed": key[1],
                "group": cfg.get("wandb_group"),
                "wandb_variant": cfg.get("variant"),
                "stamp": m.group(4),
            }
        )
    mixed = next((s for s in settings.values() if len(s) > 1), None)
    if mixed:
        raise SystemExit(
            "Runs with different settings match the same source set and seed (e.g. benchmark and sweep runs mixed). "
            "Narrow with --filter. Settings found:\n  " + "\n  ".join(sorted(mixed))
        )
    if not attempts:
        raise SystemExit(
            f"No checkpoints in {root} match model={model} loss={loss} filter='{contains}'."
        )
    return _newest(attempts)


def best_checkpoint(run_dir: Path):
    """(best checkpoint, its validation AP): the best-checkpoint record Lightning stored in the newest .ckpt."""
    import torch

    ckpts = sorted(
        run_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    try:
        state = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        for key, cb in state.get("callbacks", {}).items():
            if key.startswith("ModelCheckpoint") and cb.get("best_model_path"):
                cand = run_dir / Path(cb["best_model_path"]).name
                score = cb.get("best_model_score")
                if cand.exists():
                    return cand, (float(score) if score is not None else None)
    except Exception as exc:
        print(
            f"  could not read callback state of {ckpts[0].name}: {exc}",
            file=sys.stderr,
        )
    print(
        f"  WARNING: using newest checkpoint {ckpts[0].name} (best-checkpoint record not found)"
    )
    return ckpts[0], None


def add_validation_metrics(
    records: list[dict], runs: list[dict], project: str | None
) -> None:
    """Merge val_eval_* from the finished W&B run with the same group, variant and seed (best effort)."""
    groups = sorted({r["group"] for r in runs if r.get("group")})
    if not groups:
        print(
            "WARNING: no W&B group known for these runs; only checkpoint val_ap is reported for validation."
        )
        return
    try:
        import wandb

        api = wandb.Api()
        found: dict = {}
        for group in groups:
            path = f"{api.default_entity}/{project or 'Forest-Gain-CD'}"
            for run in api.runs(path, filters={"group": group}):
                if run.state != "finished":
                    continue
                metrics = {
                    k: float(v)
                    for k, v in dict(run.summary).items()
                    if k.startswith("val_eval") and isinstance(v, (int, float))
                }
                found[(group, run.config.get("variant"), run.config.get("seed"))] = (
                    metrics
                )
    except Exception as exc:
        print(
            f"WARNING: could not read validation metrics from W&B: {exc}",
            file=sys.stderr,
        )
        return
    for rec, run in zip(records, runs):
        key = (
            run.get("group"),
            run.get("wandb_variant") or run["variant"].split("/")[-1],
            run["seed"],
        )
        if key in found:
            rec.update(found[key])
        else:
            print(
                f"WARNING: no finished W&B run for {rec['run']}; its val_eval_* columns are empty."
            )


def _fmt(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    m = statistics.fmean(vals)
    return f"{m:.4f} ± {statistics.stdev(vals):.4f}" if len(vals) > 1 else f"{m:.4f}"


def write_report(out: Path, title: str, records: list[dict], failed: list[str]) -> None:
    """<out>.md (variants ranked by mean validation AP), <out>.runs.csv and <out>.json."""
    keys = ["val_ap"] + sorted(
        {k for r in records for k in r if k.startswith(("val_eval", "test_"))}
    )
    by_variant: dict[str, list[dict]] = {}
    for r in records:
        by_variant.setdefault(r["variant"], []).append(r)

    def values(v, k):
        return [r[k] for r in by_variant[v] if k in r]

    def rank(v):
        return (
            statistics.fmean(values(v, "val_ap"))
            if values(v, "val_ap")
            else float("-inf")
        )

    ranked = sorted(by_variant, key=rank, reverse=True)  # by VALIDATION AP
    best = ranked[0] if values(ranked[0], "val_ap") else None
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.runs.csv", "w", newline="") as f:
        cols = [
            "variant",
            "seed",
            "run",
            "attempts",
            "checkpoint_dir",
            "checkpoint",
            *keys,
        ]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(records, key=lambda r: (r["variant"], str(r["seed"]))))
    lines = [
        f"# {title}",
        "",
        "Ranked by mean **validation** AP. Holdout (`test_*`) columns are for reporting; "
        "do not use them to choose between configurations.",
        "",
        "| variant | n | " + " | ".join(keys) + " |",
        "|" + "---|" * (len(keys) + 2),
    ]
    for v in ranked:
        mark = " (selected)" if v == best else ""
        cells = [_fmt(values(v, k)) for k in keys]
        lines.append(
            f"| {v}{mark} | {len(by_variant[v])} | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        f"Selected by validation AP: **{best or 'none (no validation AP found)'}**",
    ]
    if failed:
        lines += ["", f"Skipped or failed runs ({len(failed)}): " + ", ".join(failed)]
    Path(f"{out}.md").write_text("\n".join(lines) + "\n")
    Path(f"{out}.json").write_text(
        json.dumps(
            {
                "selected_variant": best,
                "failed": failed,
                "ranking": [
                    {
                        "variant": v,
                        "n": len(by_variant[v]),
                        **{
                            k: {
                                "mean": (
                                    statistics.fmean(values(v, k))
                                    if values(v, k)
                                    else None
                                ),
                                "values": values(v, k),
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


def report_name(args) -> str:
    return args.name or ("__".join(args.group) if args.group else args.model)


def check_selection(args) -> None:
    if bool(args.group) == bool(args.model):
        raise SystemExit(
            "evaluate needs exactly one of --group (W&B groups) or --model (directory names)."
        )


def evaluate(args) -> None:
    check_selection(args)
    root = Path(args.checkpoint_dir)
    runs = (
        find_by_group(root, args.group)
        if args.group
        else find_by_name(root, args.model, args.loss, args.filter, args.sets)
    )
    print(f"{len(runs)} runs to evaluate on {args.holdout_dir}", flush=True)

    from eval import evaluate_checkpoint

    records, evaluated, failed = [], [], []
    for run in runs:
        d = run["dir"]
        try:
            ckpt, val_ap = best_checkpoint(d)
            print(f"\n=== {d.name} -> {ckpt.name}", flush=True)
            res = evaluate_checkpoint(
                str(ckpt), args.holdout_dir, num_workers=args.num_workers
            )
        except Exception as exc:
            print(f"[fail] {d.name}: {exc}", file=sys.stderr)
            failed.append(d.name)
            continue
        rec = {
            "variant": run["variant"],
            "seed": run["seed"],
            "run": d.name,
            "attempts": run["attempts"],
            "checkpoint_dir": str(d),
            "checkpoint": str(ckpt),
        }
        if val_ap is not None:
            rec["val_ap"] = val_ap
        rec.update(
            {
                f"test_{k}": float(v)
                for k, v in res.items()
                if isinstance(v, (int, float))
            }
        )
        records.append(rec)
        evaluated.append(run)

    if not records:
        raise SystemExit("No runs evaluated.")
    if not args.no_wandb:
        add_validation_metrics(records, evaluated, args.wandb_project)
    name = report_name(args)
    write_report(
        Path("reports") / f"holdout_{name}",
        f"Holdout evaluation of checkpoints: {name}",
        records,
        failed,
    )
