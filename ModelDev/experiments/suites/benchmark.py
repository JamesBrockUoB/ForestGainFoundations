"""Architecture / optimiser search (Optuna TPE) and confirmation of its best trials."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from ..defaults import BENCHMARK_LOSS, BENCHMARK_MODELS
from ..runs import _base, _opts, command


def benchmark(args: argparse.Namespace) -> list[dict]:
    """Static preview configurations. Actual benchmark execution uses adaptive TPE search."""
    rows = []
    # Representative preview only; --execute uses the Bayesian/TPE objective below.
    for model in args.models or BENCHMARK_MODELS:
        rows.append(
            _base(args, model, ("s1", "s2"))
            | {
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "model_opt": _opts(**_default_structure(model)),
            }
        )
    return rows


def _default_structure(model: str) -> dict:
    if model == "tsvit":
        return dict(
            embed_dim=128,
            num_heads=4,
            depth_temporal=2,
            depth_spatial=4,
            patch_size=16,
            dropout=0.1,
            skip_channels=32,
        )
    if model == "sits_scd":
        return dict(
            base_features=64,
            num_heads=4,
            dropout=0.1,
            depth_temporal=1,
            convs_per_block=2,
        )
    return dict(
        base_features=64,
        dropout=0.1,
        depth_temporal=1,
        lstm_kernel=3,
        convs_per_block=2,
    )


def _suggest_benchmark_trial(trial, model: str) -> dict:
    """Search optimiser and model-specific architectural parameters.

    Every suggested value is consumed by the model.

    Categorical choice lists must stay static per parameter name,
    and embedding/base widths are divisible by all offered head counts.
    """
    lr = trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-5, 5e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.4)

    if model == "tsvit":
        structure = dict(
            embed_dim=trial.suggest_categorical("embed_dim", [96, 128, 160, 192]),
            num_heads=trial.suggest_categorical("num_heads", [2, 4, 8]),
            depth_temporal=trial.suggest_int("depth_temporal", 1, 4),
            depth_spatial=trial.suggest_categorical("depth_spatial", [2, 4, 6]),
            # Patch size 4 creates a very large spatial attention sequence.
            patch_size=trial.suggest_categorical("patch_size", [8, 16, 32]),
            dropout=dropout,
            skip_channels=trial.suggest_categorical("skip_channels", [16, 24, 32, 48]),
        )
        batch_size = trial.suggest_categorical("batch_size", [2, 4, 8])

    elif model == "sits_scd":
        structure = dict(
            base_features=trial.suggest_categorical("base_features", [24, 32, 48, 64]),
            attention_chhannels=trial.suggest_categorical(
                "attention_channels", [32, 64, 128]
            ),
            dropout=dropout,
            convs_per_block=trial.suggest_int("convs_per_block", 1, 2),
        )
        batch_size = trial.suggest_categorical("batch_size", [2, 4, 8])

    elif model == "unet_convlstm":
        structure = dict(
            base_features=trial.suggest_categorical("base_features", [24, 32, 48, 64]),
            dropout=dropout,
            depth_temporal=trial.suggest_int("depth_temporal", 1, 3),
            lstm_kernel=trial.suggest_categorical("lstm_kernel", [3, 5]),
            convs_per_block=trial.suggest_int("convs_per_block", 1, 2),
        )
        batch_size = trial.suggest_categorical("batch_size", [2, 4, 8])

    else:
        raise ValueError(f"Unknown benchmark model: {model}")

    return {
        "learning_rate": lr,
        "weight_decay": wd,
        "batch_size": batch_size,
        "model_opt": _opts(**structure),
    }


def _make_storage(path: str):
    """Journal-file Optuna storage: safe for many concurrent workers on a shared filesystem."""
    import optuna

    try:  # Optuna >= 4
        from optuna.storages.journal import JournalFileBackend

        backend = JournalFileBackend(path)
    except ImportError:  # Optuna 3.x
        from optuna.storages import JournalFileStorage

        backend = JournalFileStorage(path)
    return optuna.storages.JournalStorage(backend)


def run_bayesian_benchmark(args: argparse.Namespace) -> None:
    """Parallel-safe TPE: many workers share one study; each asks for trials until the total budget is claimed.
    Each trial is trained once per seed in --search-seeds and the objective is the mean validation AP.

    Run a single worker (no --storage-path) for the original serial behaviour, or launch several processes with the
    same --study-name / --storage-path and different --worker-id values (e.g. a SLURM array).
    """
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("Bayesian benchmark needs Optuna: pip install optuna") from exc

    # multivariate / constant_liar are flagged experimental by Optuna; the warnings are harmless.
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models or BENCHMARK_MODELS
    if args.storage_path and len(models) != 1:
        raise SystemExit(
            "--storage-path/--study-name is per study: pass exactly one model in --models."
        )

    search_seeds = tuple(args.search_seeds)
    if not search_seeds:
        raise SystemExit("--search-seeds needs at least one seed")

    # Random start-up trials before TPE models the objective: about a third of the budget, between 5 and 24.
    startup = (
        args.startup_trials
        if args.startup_trials is not None
        else min(24, max(5, args.trials // 3))
    )

    all_results = []
    for model in models:
        study_name = (
            args.study_name
            or f"forestgain_{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        study = optuna.create_study(
            direction="maximize",
            study_name=study_name,
            storage=_make_storage(args.storage_path) if args.storage_path else None,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(
                # Different seed per worker, otherwise workers can propose identical startup trials.
                seed=args.seed + args.worker_id,
                n_startup_trials=min(startup, args.trials),
                # Model interactions between parameters (e.g. best lr depends on model size).
                multivariate=True,
                # Treat in-flight trials as bad results so concurrent workers don't pile onto the same region.
                constant_liar=True,
            ),
        )
        model_results = []
        while True:
            # Counts running trials too, so workers stop once the whole budget is claimed.
            if len(study.get_trials(deepcopy=False)) >= args.trials:
                break
            trial = study.ask()
            if trial.number >= args.trials:
                # Another worker claimed the last slot between the check above and ask(): give this one back
                # without training, so the budget is exact.
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                break
            index = trial.number + 1  # global trial number across workers
            row = (
                _base(args, model, ("s1", "s2"))
                | _suggest_benchmark_trial(trial, model)
                | {
                    "seed": args.seed,
                    "loss_name": BENCHMARK_LOSS,
                    "wandb_group": study.study_name,
                    "variant": f"trial{index:02d}",
                }
            )
            # Store the exact training config so confirm_row can replay it.
            trial.set_user_attr("config", row)
            trial.set_user_attr("seeds", list(search_seeds))
            seed_runs, failed = [], None
            for seed in search_seeds:
                seed_row = row | {"seed": seed}
                cmd = command(seed_row)
                print(
                    f"\n[{model} trial {index}/{args.trials} seed {seed} worker {args.worker_id}] {' '.join(cmd)}",
                    flush=True,
                )
                proc = subprocess.run(
                    cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
                )
                print(
                    proc.stdout,
                    end="" if proc.stdout.endswith("\n") else "\n",
                    flush=True,
                )
                match = re.search(
                    r"best checkpoint:.*?val_ap:\s*([0-9]*\.?[0-9]+)", proc.stdout
                )
                seed_runs.append(
                    {
                        "seed": seed,
                        "command": cmd,
                        "returncode": proc.returncode,
                        "val_ap": float(match.group(1)) if match else None,
                    }
                )
                if proc.returncode != 0 or not match:
                    failed = (seed, proc.returncode)
                    break  # a trial needs every seed; do not spend compute on the rest
            aps = [r["val_ap"] for r in seed_runs if r["val_ap"] is not None]
            result = {
                "model": model,
                "trial": index,
                "worker": args.worker_id,
                "config": row,
                "seeds": seed_runs,
                "val_ap": statistics.fmean(aps) if failed is None else None,
                "val_ap_std": (statistics.pstdev(aps) if len(aps) > 1 else 0.0),
            }
            if failed is not None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                result["error"] = (
                    f"Seed {failed[0]} failed (exit {failed[1]}) or its best validation AP could not be parsed "
                    "from train.py output; trial discarded."
                )
                print(
                    f"Trial {index} failed at seed {failed[0]}; continuing.",
                    file=sys.stderr,
                )
            else:
                trial.set_user_attr("val_ap_per_seed", aps)
                study.tell(trial, result["val_ap"])
                print(
                    f"Trial {index} mean val_ap={result['val_ap']:.5f} over seeds {list(search_seeds)} "
                    f"(per seed {aps})",
                    flush=True,
                )
            model_results.append(result)
            (out / f"benchmark_{model}_worker{args.worker_id:02d}.json").write_text(
                json.dumps(
                    {
                        "suite": "benchmark",
                        "model": model,
                        "worker": args.worker_id,
                        "study": study.study_name,
                        "objective": f"mean validation val_ap over seeds {list(search_seeds)} (max)",
                        "search_seeds": list(search_seeds),
                        "sampler": "Optuna TPE (multivariate, constant liar)",
                        "trials_requested": args.trials,
                        "startup_trials": min(startup, args.trials),
                        "results": model_results,
                    },
                    indent=2,
                )
            )
        all_results.extend(model_results)
        done = study.get_trials(
            deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]
        )
        if done:
            print(
                f"\nBEST so far ({model}): trial {study.best_trial.number + 1}, "
                f"mean val_ap={study.best_value:.5f}, params={study.best_trial.params}"
            )
        else:
            print(
                f"\nNo successful trials for {model} yet; inspect the saved manifest and training logs.",
                file=sys.stderr,
            )
    summary = (
        out
        / f"benchmark_summary_worker{args.worker_id:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    summary.write_text(
        json.dumps(
            {
                "suite": "benchmark",
                "trials_per_model": args.trials,
                "worker": args.worker_id,
                "results": all_results,
            },
            indent=2,
        )
    )
    print(f"Wrote benchmark results to {summary}")


# ---- benchmark confirmation (Optuna studies), formerly confirm_top_k.py --------------------------------------------
STRATIFY_ALIASES = {"loss": "loss_name"}


class Cand(NamedTuple):
    model: str
    study: str
    trial: object  # optuna FrozenTrial


def parse_studies(specs) -> list[tuple[str, str, str]]:
    out = []
    for spec in specs:
        parts = spec.split(",", 2)
        if len(parts) != 3 or parts[0] not in BENCHMARK_MODELS:
            raise SystemExit(
                f"--studies entry '{spec}' must look like MODEL,STUDY_NAME,JOURNAL_PATH "
                f"with MODEL in {BENCHMARK_MODELS}"
            )
        out.append((parts[0], parts[1], parts[2]))
    return out


def confirm_group(args) -> str:
    return args.group or "confirm_" + "__".join(
        name for _, name, _ in parse_studies(args.studies)
    )


def candidates(args) -> list[Cand]:
    """All completed trials of all studies, best validation AP first.

    Deterministic (ties by model, study, trial number), so every SLURM array task derives the same selection.
    """
    import optuna

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cands: list[Cand] = []
    for model, name, path in parse_studies(args.studies):
        study = optuna.load_study(study_name=name, storage=_make_storage(path))
        done = [
            t
            for t in study.get_trials(
                deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]
            )
            if t.value is not None
        ]
        print(f"study {name}: {len(done)} completed trials", flush=True)
        cands += [Cand(model, name, t) for t in done]
    cands.sort(key=lambda c: (-c.trial.value, c.model, c.study, c.trial.number))
    return cands


def stratum_of(c: Cand, key: str) -> str:
    """Which pool a trial competes in for top-k selection."""
    if key == "none":
        return "all"
    if key == "model":
        return c.model
    name = STRATIFY_ALIASES.get(key, key)
    cfg = c.trial.user_attrs.get("config") or {}
    if name in cfg:
        return str(cfg[name])
    if name in c.trial.params:
        return str(c.trial.params[name])
    return "unknown"


def select_top(cands: list[Cand], top_k: int, stratify_by: str):
    """Top-k per stratum as [(stratum, Cand)], strata in sorted order, each best first."""
    strata: dict[str, list[Cand]] = {}
    for c in cands:  # cands is sorted best first, so each stratum is too
        strata.setdefault(stratum_of(c, stratify_by), []).append(c)
    top = []
    for s in sorted(strata):
        top += [(s, c) for c in strata[s][:top_k]]
    return top


def variant_label(c: Cand, args) -> str:
    """confirm-<model>-trialNN; uses the study name instead if one model has several studies (e.g. a loss search)."""
    models = [m for m, _, _ in parse_studies(args.studies)]
    key = c.model if len(set(models)) == len(models) else c.study
    return f"confirm-{key}-trial{c.trial.number + 1:02d}"


def confirm_row(c: Cand, args) -> dict:
    """Training config of a stored trial, re-labelled for confirmation and with holdout evaluation switched on."""
    import optuna

    model, trial = c.model, c.trial
    cfg = trial.user_attrs.get("config")
    if cfg is None:
        # Study created before configs were stored: replay the params through the search-space function.
        ns = argparse.Namespace(
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            data_dir=args.data_dir,
            holdout_dir=args.holdout_dir,
            split_seed=args.split_seed,
            suite="confirm",
            group=confirm_group(args),
            wandb_project=args.wandb_project,
            loss_type=None,
        )
        cfg = (
            _base(ns, model, ("s1", "s2"))
            | _suggest_benchmark_trial(optuna.trial.FixedTrial(trial.params), model)
            | {"loss_name": BENCHMARK_LOSS}
        )
    return dict(cfg) | {
        "suite": "confirm",
        "wandb_group": confirm_group(args),
        "wandb_tags": ["confirm", model],
        "variant": variant_label(c, args),
        "skip_test_eval": False,  # evaluate the best checkpoint on the holdout tiles
    }


def benchmark_confirm_plan(args):
    """(top, rows): top-k trials per stratum of the pooled studies and their confirmation rows (seeds added later)."""
    top = select_top(candidates(args), args.top_k, args.stratify_by)
    if not top:
        raise SystemExit("No completed trials in any study yet.")
    print(
        f"\nTop {args.top_k} per stratum (stratify-by '{args.stratify_by}'), mean validation AP over the search seeds:"
    )
    for s, c in top:
        print(
            f"  [{s}] {c.model:<10} trial {c.trial.number + 1:>3}  "
            f"mean val_ap={c.trial.value:.5f}  {c.trial.params}"
        )
    return top, [confirm_row(c, args) for _, c in top]


def benchmark_confirm_rows(args: argparse.Namespace) -> list[dict]:
    return benchmark_confirm_plan(args)[1]


def write_search_plan(args: argparse.Namespace) -> None:
    """A dry run reports the adaptive search plan; later trials depend on earlier val_ap results."""
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = list(args.models or BENCHMARK_MODELS)
    manifest = {
        "suite": "benchmark",
        "sampler": "Optuna TPE Bayesian optimisation (multivariate, constant liar)",
        "objective": f"maximise MEAN validation val_ap over seeds {list(args.search_seeds)}",
        "search_seeds": list(args.search_seeds),
        "trials_per_model": args.trials,
        "training_runs_total": args.trials * len(models) * len(args.search_seeds),
        "confirmation": "best trial per model retrained over seeds with holdout evaluation: "
        "benchmark --confirm --studies ... --top-k 1 --stratify-by model --seeds 0 1 2",
        "startup_trials": (
            args.startup_trials
            if args.startup_trials is not None
            else min(24, max(5, args.trials // 3))
        ),
        "models": models,
        "sources": ["s1", "s2"],
        "loss": BENCHMARK_LOSS,
        "search_spaces": {
            "common": {
                "learning_rate": "log-uniform [3e-5, 1e-3]",
                "weight_decay": "log-uniform [1e-5, 5e-2]",
                "dropout": "uniform [0.0, 0.4]",
            },
            "tsvit": {
                "embed_dim": [96, 128, 160, 192],
                "num_heads": [2, 4, 8],
                "depth_temporal": [1, 4],
                "depth_spatial": [2, 4, 6],
                "patch_size": [8, 16, 32],
                "skip_channels": [16, 24, 32, 48],
                "batch_size": [2, 4, 8],
            },
            "sits_scd": {
                "base_features": [24, 32, 48, 64],
                "attention_channels": [32, 64, 128],
                "convs_per_block": [1, 2],
                "batch_size": [2, 4, 8],
            },
            "unet_convlstm": {
                "base_features": [24, 32, 48, 64],
                "depth_temporal": [1, 3],
                "lstm_kernel": [3, 5],
                "convs_per_block": [1, 2],
                "batch_size": [2, 4, 8],
            },
        },
    }
    path = out / f"benchmark_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Wrote Bayesian benchmark plan ({args.trials} trials/model x {len(args.search_seeds)} seeds; "
        f"{args.trials * len(models) * len(args.search_seeds)} training runs total) to {path}"
    )
    print(
        "python -m experiments benchmark --execute --trials",
        args.trials,
        "--search-seeds",
        *args.search_seeds,
    )
