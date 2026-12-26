"""The only place that talks to SLURM. Every job runs run_fg.sh with different Python arguments.

sweep:   array over a frozen manifest  ->  report
chained: array  ->  planner job (ranks the sweep, submits the confirmation array)  ->  report
search:  one worker array per model    ->  (planner)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from datetime import datetime
from pathlib import Path

from .runs import write_manifest

ROOT = Path(__file__).resolve().parent.parent  # ModelDev: every job runs from here
JOB_SCRIPT = Path(__file__).resolve().parent / "run_fg.sh"
EMBEDDING_SOURCES = {"alphaearth", "tessera"}
LARGE_MODELS = {
    "sits_scd",
    "unet_convlstm",
    "timo",
    "anysat",
    "prithvi_eo2",
    "presto",
    "terramind",
    "skysensepp",
}  # foundation backbones and recurrent models need more host memory; tsvit is fine at 32G


def default_mem(models, embedding: bool, base: str = "32G") -> str:
    """96G for the large models or any embedding source, otherwise `base`."""
    return EMBEDDING_MEM if embedding or LARGE_MODELS & set(models) else base


EMBEDDING_MEM = (
    "96G"  # DataLoader workers were OOM-killed at 32G with embedding sources
)


def sbatch(
    name: str,
    py_args: list[str],
    *,
    time: str,
    mem: str,
    gpu: bool = True,
    array: str | None = None,
    after: list[str] | None = None,
    dry_run: bool = False,
) -> str:
    """Submit `python <py_args>` and return the job id."""
    (ROOT / "logs").mkdir(exist_ok=True)
    cmd = [
        "sbatch",
        "--parsable",
        f"--job-name=fg-{name}",
        f"--chdir={ROOT}",
        f"--output=logs/%x-{'%A_%a' if array else '%j'}.out",
        "--nodes=1",
        f"--time={time}",
        f"--mem={mem}",
    ]
    if gpu:
        cmd.append("--gpus=1")
    if array:
        cmd.append(f"--array={array}")
    if after:
        cmd.append("--dependency=afterany:" + ":".join(after))
    cmd += [str(JOB_SCRIPT), *py_args]
    print(shlex.join(cmd))
    if dry_run:
        return f"<{name}>"
    env = os.environ | {
        "FG_ROOT": str(ROOT)
    }  # jobs inherit it, so they run in this checkout
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    if done.returncode != 0:
        raise SystemExit(f"sbatch failed: {done.stderr.strip()}")
    job_id = done.stdout.strip().split(";")[0]
    print(f"  -> job {job_id}")
    return job_id


def dependencies(args) -> list[str]:
    """Job ids from --after, plus with --after-queue every job of yours that is pending or running now."""
    ids = list(args.after or [])
    if args.after_queue:
        done = subprocess.run(
            ["squeue", "--me", "-h", "-t", "PD,R", "-o", "%F"],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise SystemExit(f"squeue failed: {done.stderr.strip()}")
        own = os.environ.get(
            "SLURM_JOB_ID"
        )  # the launcher job must not wait for itself
        ids += sorted(set(done.stdout.split()) - {own})
    return list(dict.fromkeys(ids))


def submit_evaluation(args, name: str) -> None:
    spec = _save_args(
        _base_dir(args)
        / "evaluations"
        / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        args,
        submit=False,
        after=None,
        after_queue=False,
        dry_run=False,
    )
    sbatch(
        "evaluate",
        ["-m", "experiments", "from-args", spec],
        time=args.time or "01:00:00",
        mem=args.mem or EMBEDDING_MEM,
        after=dependencies(args),
        dry_run=args.dry_run,
    )


def _base_dir(args) -> Path:
    out = Path(args.output_dir)
    out = out if out.is_absolute() else ROOT / out
    return out / "_dryrun" if args.dry_run else out


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def _save_args(path: Path, args: argparse.Namespace, **changes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vars(args) | changes, indent=2))
    return _rel(path)


def _array(n: int, max_parallel: int) -> str:
    return f"0-{n - 1}%{max_parallel}"


def _report(args, group: str, confirming: bool, after: str) -> None:
    """Report job after a sweep (report.py) or a confirmation (`aggregate`).

    The confirmation of the benchmark also refreshes confirmed_configs.json; confirmations of other suites never do.
    """
    if confirming:
        py = [
            "-m",
            "experiments",
            "aggregate",
            "--group",
            group,
            "--out",
            f"reports/{group}",
        ]
        if args.wandb_project:
            py += ["--wandb-project", args.wandb_project]
        if args.suite == "benchmark":
            py.append("--update-confirmed-config")
    else:
        if not (ROOT / "report.py").exists():
            print(f"WARNING: report.py not found in {ROOT}; no report job submitted.")
            return
        py = ["report.py", "--group", group, "--out", f"reports/{group}"]
    sbatch(
        "report",
        py,
        time="00:30:00",
        mem="4G",
        gpu=False,
        after=[after],
        dry_run=args.dry_run,
    )


def _plan_confirmation(
    args, spec_path: Path, group: str, after: list[str], **overrides
) -> None:
    """A small CPU job that runs once the sweep has ended, ranks it and submits the confirmation array."""
    seeds = args.seeds or (
        args.search_seeds if args.suite == "benchmark" else [args.seed]
    )
    spec = _save_args(
        spec_path,
        args,
        **overrides,
        group=group,
        seeds=seeds,
        submit=True,
        execute=False,
        then_confirm=False,
        dry_run=False,
        max_runs=0,
        index=None,
        time=None,
        mem=None,
        eval_holdout=True,
        after=None,
        after_queue=False,
        confirm_min_seeds=args.confirm_min_seeds or len(seeds),
    )
    sbatch(
        "plan-confirm",
        ["-m", "experiments", "from-args", spec],
        time="00:10:00",
        mem="2G",
        gpu=False,
        after=after,
        dry_run=args.dry_run,
    )


def submit_runs(args, suite, rows: list[dict]) -> None:
    """Freeze the plan in a manifest and run it as one array, one training run per task."""
    folder = _base_dir(args) / args.group
    manifest = folder / "manifest.json"
    if manifest.exists() and not args.dry_run:
        raise SystemExit(
            f"{manifest} already exists. Use `resubmit` for failed tasks, or a new --group "
            "(re-using a W&B group would count old runs as extra seeds)."
        )
    embedding = any(EMBEDDING_SOURCES & set(r.get("sources") or ()) for r in rows)
    resources = {
        "time": args.time or suite.time,
        "mem": args.mem
        or default_mem({r.get("model_type") for r in rows}, embedding, suite.mem),
    }
    write_manifest(manifest, args, rows, resources=resources)
    print(f"{len(rows)} runs, group {args.group}, manifest {_rel(manifest)}")
    try:
        job = sbatch(
            args.suite,
            ["-m", "experiments", "exec", _rel(manifest)],
            **resources,
            array=_array(len(rows), args.max_parallel),
            after=dependencies(args),
            dry_run=args.dry_run,
        )
    except BaseException:
        manifest.unlink()  # nothing was queued, so the group stays usable
        raise
    if args.then_confirm:
        group = f"{args.group}_confirm"
        _plan_confirmation(
            args,
            folder / "confirm_args.json",
            group,
            [job],
            **suite.follow_up(args.group),
        )
    elif args.report:
        _report(args, args.group, bool(suite.is_confirm(args)), job)


def submit_search(args) -> None:
    """Benchmark search: parallel TPE workers sharing one Optuna study per model."""
    if args.study_name or args.storage_path or args.worker_id is not None:
        raise SystemExit(
            "--submit names studies itself; use --tag MODEL=TAG to resume one."
        )
    if any("=" not in t for t in args.tag):
        raise SystemExit("--tag entries look like MODEL=TAG")
    models = list(args.models or ("tsvit", "sits_scd", "unet_convlstm"))
    tags = dict(t.split("=", 1) for t in args.tag)
    if set(tags) - set(models):
        raise SystemExit(
            f"--tag given for models that are not being run: {sorted(set(tags) - set(models))}"
        )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jobs, studies = [], []
    after = dependencies(args)  # read once, before this submission adds jobs of its own
    for model in models:
        tag = tags.get(model, stamp)
        folder = _base_dir(args) / f"benchmark_{model}_{tag}"
        study, journal = f"forestgain_{model}_{tag}", folder / "optuna_journal.log"
        if (
            model in tags
            and not (ROOT / args.output_dir / folder.name / journal.name).exists()
        ):
            raise SystemExit(
                f"Cannot resume {study}: no journal in {args.output_dir}/{folder.name}"
            )
        spec = _save_args(
            folder / f"worker_args_{stamp}.json",
            args,
            models=[model],
            study_name=study,
            storage_path=_rel(journal),
            output_dir=_rel(folder),
            execute=True,
            submit=False,
            then_confirm=False,
            dry_run=False,
            worker_id=None,
            time=None,
            mem=None,
        )
        n = min(args.workers, args.trials)
        jobs.append(
            sbatch(
                f"search-{model}",
                ["-m", "experiments", "from-args", spec],
                time=args.time or "24:00:00",
                mem=args.mem or default_mem([model], False),
                array=_array(n, args.max_parallel),
                after=after,
                dry_run=args.dry_run,
            )
        )
        studies.append(f"{model},{study},{_rel(journal)}")
    print("Studies:", " ".join(studies))
    if args.then_confirm:
        _plan_confirmation(
            args,
            _base_dir(args) / f"benchmark_confirm_args_{stamp}.json",
            f"confirm_benchmark_{stamp}",
            jobs,
            confirm=True,
            studies=studies,
        )


def resubmit(args) -> None:
    """Re-run chosen tasks exactly as planned (same configs, same W&B group)."""
    path = Path(args.manifest).resolve()
    manifest = json.loads(path.read_text())
    n = len(manifest["runs"])
    for part in args.array.split(","):
        lo, _, hi = part.partition("-")
        if not (
            lo.isdigit() and (hi or lo).isdigit() and 0 <= int(lo) <= int(hi or lo) < n
        ):
            raise SystemExit(f"--array '{part}' is not within 0-{n - 1}")
    resources = manifest.get("resources", {"time": "24:00:00", "mem": "32G"})
    sbatch(
        manifest["suite"],
        ["-m", "experiments", "exec", _rel(path)],
        time=args.time or resources["time"],
        mem=args.mem or resources["mem"],
        array=f"{args.array}%{args.max_parallel}",
        dry_run=args.dry_run,
    )
