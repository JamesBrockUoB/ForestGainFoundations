"""Command line: shared options, then one sub-command per registered suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from . import aggregate, evaluate, slurm
from .runs import command, expand, write_manifest
from .suites import SUITES
from .suites.benchmark import run_bayesian_benchmark, write_search_plan

USAGE = """
python -m experiments SUITE [options]             plan only: write a manifest and print the commands
python -m experiments SUITE [options] --execute   run them here, one after another
python -m experiments SUITE [options] --submit    run them as a SLURM array (+ report job)
          ... --submit --then-confirm             then confirm the winners with holdout evaluation
python -m experiments confirmed --models M ... --data-dir D --holdout-dir H   confirmed configs on a tile set
python -m experiments evaluate --group G [--submit]   holdout + validation of existing checkpoints
python -m experiments resubmit MANIFEST --array 12-14,24
python -m experiments aggregate --group G [--update-confirmed-config]   rank a confirmation group from W&B

On the cluster: sbatch run_fg.sh <the same arguments>
"""


def _dependency_args(p) -> None:
    p.add_argument(
        "--after", nargs="+", metavar="JOBID", help="Start after these jobs have ended."
    )
    p.add_argument(
        "--after-queue",
        action="store_true",
        help="Start after all your queued and running jobs.",
    )


def _common_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    mode = p.add_argument_group("what to do")
    run = mode.add_mutually_exclusive_group()
    run.add_argument("--execute", action="store_true", help="Run here.")
    run.add_argument("--submit", action="store_true", help="Submit to SLURM.")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="With --submit: print sbatch commands only.",
    )
    mode.add_argument(
        "--then-confirm",
        action="store_true",
        help="With --submit: queue the confirmation too.",
    )
    mode.add_argument(
        "--no-report",
        dest="report",
        action="store_false",
        help="With --submit: no report job.",
    )
    mode.add_argument(
        "--index", type=int, default=None, help="Only the N-th planned run."
    )
    mode.add_argument("--max-runs", type=int, default=0)

    s = p.add_argument_group("SLURM (override the suite defaults)")
    s.add_argument("--time", default=None)
    s.add_argument("--mem", default=None)
    s.add_argument("--max-parallel", type=int, default=20)
    _dependency_args(s)

    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument(
        "--data-dir",
        nargs="+",
        default=["../DataCollection/data/forest_gain_tiles_leaf_on"],
    )
    t.add_argument("--holdout-dir", default="../DataCollection/data/holdout_tiles")
    t.add_argument("--split-seed", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Repeat every run per seed (default: --seed).",
    )
    t.add_argument("--loss-type", choices=("hard", "soft"), default=None)
    t.add_argument("--eval-holdout", action="store_true")
    t.add_argument(
        "--pos-weight",
        type=lambda v: v if v == "auto" else float(v),
        default=None,
        metavar="W|auto",
        help="BCE positive weight for every run (train.py --pos_weight). Suites that vary it themselves "
        "(losses, hardness) keep their own values.",
    )

    o = p.add_argument_group("tracking")
    o.add_argument(
        "--group", default=None, help="W&B group (default: <suite>_<timestamp>)."
    )
    o.add_argument("--wandb-project", default=None)
    o.add_argument("--output-dir", default="experiment_manifests")
    o.add_argument(
        "--confirm-min-seeds",
        type=int,
        default=None,
        help="Ignore swept configurations with fewer finished seeds (default 1; "
        "with --then-confirm, the number of seeds).",
    )
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments",
        description=USAGE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="suite", required=True)
    common = _common_parser()
    for suite in SUITES.values():
        # allow_abbrev=False: a mistyped or removed flag must fail, not silently match another one
        p = sub.add_parser(
            suite.name, help=suite.help, parents=[common], allow_abbrev=False
        )
        suite.add_args(p)

    ex = sub.add_parser(
        "exec", help="Run one entry of a manifest (used by the SLURM job)."
    )
    ex.add_argument("manifest")
    ex.add_argument(
        "--index",
        type=int,
        default=None,
        help="Default: SLURM_ARRAY_TASK_ID, else every run.",
    )

    re_ = sub.add_parser(
        "resubmit", help="Resubmit chosen array tasks of an existing manifest."
    )
    re_.add_argument("manifest")
    re_.add_argument("--array", required=True, help="Task ids, e.g. 12-14,24")
    re_.add_argument("--time", default=None)
    re_.add_argument("--mem", default=None)
    re_.add_argument("--max-parallel", type=int, default=20)
    re_.add_argument("--dry-run", action="store_true")

    ev = sub.add_parser(
        "evaluate",
        help="Holdout + validation results of existing checkpoints (no retraining).",
        allow_abbrev=False,
    )
    evaluate.add_args(ev)
    ev.add_argument(
        "--submit", action="store_true", help="Run as a GPU job instead of here."
    )
    ev.add_argument(
        "--dry-run",
        action="store_true",
        help="With --submit: print the sbatch command only.",
    )
    ev.add_argument("--time", default=None, help="Default 01:00:00.")
    ev.add_argument("--mem", default=None, help="Default 96G.")
    ev.add_argument(
        "--output-dir",
        default="experiment_manifests",
        help="Where submitted settings are saved.",
    )
    _dependency_args(ev)

    ag = sub.add_parser(
        "aggregate",
        help="Rank a confirmation group from W&B; optionally refresh "
        "confirmed_configs.json.",
        allow_abbrev=False,
    )
    aggregate.add_args(ag)

    fa = sub.add_parser(
        "from-args", help="Run a saved set of options (used by the SLURM job)."
    )
    fa.add_argument("file")
    return parser


def exec_manifest(path: str, index: int | None) -> None:
    runs = json.loads(Path(path).read_text())["runs"]
    if index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if index is not None and not 0 <= index < len(runs):
        raise SystemExit(f"index {index} is outside the manifest (0-{len(runs) - 1})")
    selected = runs if index is None else [runs[index]]
    for i, item in enumerate(selected, 1):
        cmd = command(
            item["config"]
        )  # rebuilt so the job's own Python interpreter is used
        print(f"[{i}/{len(selected)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


def run_suite(args: argparse.Namespace) -> None:
    suite = SUITES[args.suite]
    confirming = bool(suite.is_confirm(args))
    # Only confirmation runs (or an explicit --eval-holdout) may touch the holdout.
    args.eval_holdout = bool(args.eval_holdout or confirming)
    args.group = (
        args.group or f"{args.suite}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    search = args.suite == "benchmark" and not confirming

    if args.suite == "benchmark" and confirming and not args.studies:
        raise SystemExit("--confirm needs --studies MODEL,STUDY_NAME,JOURNAL_PATH ...")
    if args.then_confirm:
        if not args.submit:
            raise SystemExit("--then-confirm needs --submit")
        if confirming or not (search or suite.follow_up):
            raise SystemExit(
                "--then-confirm applies to a sweep of benchmark, data-sources, losses, "
                "hardness or maskclean"
            )
        if (
            args.max_runs
            or args.index is not None
            or getattr(args, "source_index", None) is not None
        ):
            raise SystemExit(
                "--then-confirm needs the whole sweep (no --max-runs / --index / --source-index)"
            )
    if args.confirm_min_seeds is None and not args.then_confirm:
        args.confirm_min_seeds = 1

    if search:
        if args.trials < 1:
            raise SystemExit("--trials must be at least 1")
        if args.submit:
            slurm.submit_search(args)
        elif args.execute:
            if args.worker_id is None:
                args.worker_id = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
            run_bayesian_benchmark(args)
        else:
            write_search_plan(args)
        return

    rows = expand(suite.rows(args), args)
    if args.index is not None:
        if not 0 <= args.index < len(rows):
            raise SystemExit(
                f"--index {args.index} is outside the {len(rows)} planned runs"
            )
        rows = [rows[args.index]]
    if not rows:
        raise SystemExit("Nothing to run.")

    if args.submit:
        slurm.submit_runs(args, suite, rows)
        return
    path = (
        Path(args.output_dir)
        / f"{args.suite}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    write_manifest(path, args, rows)
    print(f"Wrote {len(rows)} runs to {path}")
    for row in rows:
        print(" ".join(command(row)))
    if args.execute:
        for i, row in enumerate(rows, 1):
            print(f"[{i}/{len(rows)}] {' '.join(command(row))}", flush=True)
            subprocess.run(command(row), check=True)


def run_evaluate(args: argparse.Namespace) -> None:
    evaluate.check_selection(args)
    if args.submit:
        slurm.submit_evaluation(args, evaluate.report_name(args))
    else:
        evaluate.evaluate(args)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.suite == "exec":
        exec_manifest(args.manifest, args.index)
    elif args.suite == "resubmit":
        slurm.resubmit(args)
    elif args.suite == "from-args":
        saved = argparse.Namespace(**json.loads(Path(args.file).read_text()))
        (run_evaluate if saved.suite == "evaluate" else run_suite)(saved)
    elif args.suite == "evaluate":
        run_evaluate(args)
    elif args.suite == "aggregate":
        aggregate.aggregate(args)
    else:
        run_suite(args)
