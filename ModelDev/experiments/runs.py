"""Building blocks for run configurations: rows, tuned configs, commands and manifests."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .defaults import RADIOMETRIC_AUGMENT

CONFIRMED_CONFIGS = "experiment_manifests/confirmed_configs.json"
TUNED_KEYS = ("learning_rate", "weight_decay", "loss_name", "model_opt")


def _base(args: argparse.Namespace, model: str, sources: tuple[str, ...]) -> dict:
    row = {
        "model_type": model,
        "sources": list(sources),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "data_dir": args.data_dir,
        "holdout_dir": args.holdout_dir,
        "split_seed": args.split_seed,
        **RADIOMETRIC_AUGMENT,
        # Do not evaluate the final holdout during model/loss/source selection (only confirmation runs do).
        "skip_test_eval": not getattr(args, "eval_holdout", False),
        # Log the full validation metric set (val_eval_*) for every run, not only val_ap.
        "val_metrics": True,
        # Weights & Biases labelling
        "suite": args.suite,
        "wandb_group": args.group,
        "wandb_tags": [args.suite, model],
        **({"wandb_project": args.wandb_project} if args.wandb_project else {}),
        **({"loss_type": args.loss_type} if args.loss_type else {}),
    }
    if model == "timo":
        row.update(
            timo_root=getattr(args, "timo_root", None),
            pretrained_checkpoint=getattr(args, "pretrained_checkpoint", None),
            freeze_encoder=getattr(args, "freeze_encoder", True),
        )
    return row


def _opts(**kv) -> list[str]:
    """{'tversky.alpha': 0.3} -> ['tversky.alpha=0.3'] for train.py's --loss_opt / --model_opt (None values skipped)."""
    return [f"{k}={v}" for k, v in kv.items() if v is not None]


def load_confirmed_configs(path=CONFIRMED_CONFIGS) -> dict:
    """Best confirmed configuration per model; {} if the file does not exist yet."""
    path = Path(path)
    if not path.exists():
        print(
            f"WARNING: {path} not found; falling back to train.py defaults.",
            file=sys.stderr,
        )
        return {}
    return json.loads(path.read_text())["models"]


def tuned_config(model: str, keys: tuple[str, ...] = TUNED_KEYS) -> dict:
    """The model's confirmed configuration (batch_size included if set); {} with a warning if there is none."""
    cfg = load_confirmed_configs().get(model)
    if cfg is None:
        print(
            f"WARNING: no confirmed configuration for {model}; using train.py defaults.",
            file=sys.stderr,
        )
        return {}
    tuned = {k: cfg[k] for k in keys}
    if cfg.get("batch_size"):
        tuned["batch_size"] = cfg["batch_size"]
    return tuned


def single_run(args: argparse.Namespace, **extra) -> dict:
    """One run of the chosen model / sources / lr / wd (and --model-opt, if given), plus the given overrides."""
    return _base(args, args.model, tuple(args.sources)) | {
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        **({"model_opt": args.model_opt} if args.model_opt else {}),
        **extra,
    }


def auto_variant(row: dict) -> str:
    """Seed-independent label for a configuration (used when a suite does not set `variant` itself)."""
    parts = [
        row.get("model_type"),
        "+".join(row.get("sources", [])),
        row.get("loss_name"),
        row.get("reweight") if row.get("reweight") not in (None, "none") else None,
        row.get("hl_layer"),
        *(row.get("loss_opt") or ()),
        f"pw{row['pos_weight']}" if row.get("pos_weight") is not None else None,
        "y" + "-".join(map(str, row["years"])) if row.get("years") else None,
    ]
    return "_".join(p for p in parts if p)


def command(row: dict) -> list[str]:
    cmd = [sys.executable, "train.py"]
    for key, value in row.items():
        flag = "--loss" if key == "loss_name" else "--" + key
        if value is None:
            continue  # unset option / switch off
        if value is False:
            if key == "freeze_encoder":
                cmd.append("--no-freeze_encoder")
            continue
        if value is True:
            cmd.append(flag)  # store_true switch
        elif isinstance(value, (list, tuple)):
            cmd += [flag, *map(str, value)]
        else:
            cmd += [flag, str(value)]
    return cmd


def expand(rows: list[dict], args) -> list[dict]:
    """Label every row, repeat it per seed (seeds are the outer loop) and apply --max-runs."""
    rows = [r | {"variant": r.get("variant") or auto_variant(r)} for r in rows]
    rows = [r | {"seed": seed} for seed in (args.seeds or [args.seed]) for r in rows]
    return rows[: args.max_runs] if args.max_runs else rows


def write_manifest(path: Path, args, rows: list[dict], **extra) -> Path:
    manifest = {
        "suite": args.suite,
        "wandb_group": args.group,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **extra,
        "runs": [{"config": r, "command": command(r)} for r in rows],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    return path
