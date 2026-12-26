"""Suite registry. To add a suite: write a module with build(args) -> rows and register it here."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

from ..confirm import wandb_confirm_rows
from ..defaults import BENCHMARK_MODELS
from . import (
    augmentation,
    benchmark,
    confirmed,
    data_sources,
    hardness,
    losses,
    maskclean,
    temporal,
)

MODELS = ("tsvit", "sits_scd", "unet_convlstm", "timo", "anysat", "prithvi_eo2", "presto", "terramind", "skysensepp")
SOURCES = ("s1", "s2", "alphaearth", "tessera")


@dataclass(frozen=True)
class Suite:
    name: str
    help: str
    build: Callable[[argparse.Namespace], list[dict]]
    add_args: Callable[[argparse.ArgumentParser], None]
    # Confirmation (retrain the winners with holdout evaluation). All None for pure comparisons.
    is_confirm: Callable[[argparse.Namespace], object] = lambda args: False
    confirm_rows: Callable[[argparse.Namespace], list[dict]] | None = None
    follow_up: Callable[[str], dict] | None = (
        None  # sweep group -> argument overrides for --then-confirm
    )
    # SLURM defaults per training run (memory is raised automatically for embedding sources).
    time: str = "24:00:00"
    mem: str = "32G"

    def rows(self, args: argparse.Namespace) -> list[dict]:
        return self.confirm_rows(args) if self.is_confirm(args) else self.build(args)


def _model_args(p):
    p.add_argument("--model", default="tsvit", choices=MODELS)
    p.add_argument("--sources", nargs="+", default=["s1", "s2"], choices=SOURCES)
    p.add_argument(
        "--pretrained_checkpoint",
        "--checkpoint",
        dest="pretrained_checkpoint",
        default=None,
        help="Local foundation-model checkpoint passed through to each generated train.py command.",
    )
    p.add_argument(
        "--foundation_train_mode",
        choices=["frozen", "last_stage", "full"],
        default="frozen",
    )


def _models_arg(p, choices=MODELS):
    p.add_argument("--models", nargs="+", choices=choices, help="Models to include.")


def _optim_args(p):
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--model-opt",
        nargs="+",
        default=None,
        metavar="KEY=VAL",
        help="Architecture options passed as --model_opt to every run.",
    )


def _family_confirm_args(p):
    p.add_argument(
        "--confirm-from",
        "--top-losses-from",
        dest="confirm_from",
        metavar="WANDB_GROUP",
        help="Retrain the best configuration of every family of a finished sweep, with holdout.",
    )
    p.add_argument(
        "--confirm-top-k", "--losses-top-k", dest="confirm_top_k", type=int, default=1
    )


def _family_suite(name, help_, module, add_args) -> Suite:
    def args_(p):
        add_args(p)
        _family_confirm_args(p)

    return Suite(
        name,
        help_,
        module.build,
        args_,
        is_confirm=lambda a: a.confirm_from,
        confirm_rows=wandb_confirm_rows,
        follow_up=lambda group: {"confirm_from": group},
    )


def _benchmark_args(p):
    _models_arg(p, BENCHMARK_MODELS)
    p.add_argument(
        "--learning-rate", type=float, default=3e-4, help="Preview rows only."
    )
    p.add_argument(
        "--weight-decay", type=float, default=1e-2, help="Preview rows only."
    )
    g = p.add_argument_group("search")
    g.add_argument(
        "--trials",
        type=int,
        default=25,
        help="TOTAL trials per model, shared by all workers.",
    )
    g.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2])
    g.add_argument("--startup-trials", type=int, default=None)
    g.add_argument("--study-name", default=None)
    g.add_argument(
        "--storage-path",
        default=None,
        help="Optuna journal file; enables parallel workers.",
    )
    g.add_argument(
        "--worker-id",
        type=int,
        default=None,
        help="Default: SLURM_ARRAY_TASK_ID, else 0.",
    )
    g.add_argument(
        "--workers",
        type=int,
        default=6,
        help="With --submit: parallel workers per model.",
    )
    g.add_argument(
        "--tag",
        nargs="+",
        default=[],
        metavar="MODEL=TAG",
        help="With --submit: resume the study forestgain_MODEL_TAG (e.g. tsvit=123456).",
    )
    c = p.add_argument_group("confirmation")
    c.add_argument(
        "--confirm",
        action="store_true",
        help="Retrain the best trials of --studies, with holdout.",
    )
    c.add_argument("--studies", nargs="+", metavar="MODEL,STUDY,JOURNAL")
    c.add_argument(
        "--top-k", type=int, default=1, help="Trials per stratum (default 1)."
    )
    c.add_argument(
        "--stratify-by",
        default="model",
        metavar="none|model|KEY",
        help="Default: model.",
    )


def _data_sources_args(p):
    _model_args(p)
    _optim_args(p)
    p.add_argument("--loss", default="bce_focal_tversky")
    p.add_argument(
        "--from-confirmed",
        action="store_true",
        help="Take lr, weight decay, loss, model options and batch size from confirmed_configs.json.",
    )
    p.add_argument(
        "--source-index",
        type=int,
        default=None,
        help="Only the N-th source combination (all seeds).",
    )
    p.add_argument(
        "--top-sources-from",
        metavar="WANDB_GROUP",
        help="Confirm the --top-k best source combinations of a finished sweep, with holdout.",
    )
    p.add_argument("--top-k", type=int, default=3)


def _hardness_args(p):
    _model_args(p)
    _optim_args(p)
    p.add_argument("--hl-layer", default=None)


def _temporal_args(p):
    _model_args(p)
    _models_arg(p)
    p.add_argument(
        "--year-sets", nargs="+", type=lambda s: [int(y) for y in s.split(",")]
    )


def _confirmed_args(p):
    _model_args(p)
    _models_arg(p)
    p.add_argument(
        "--label",
        default="confirmed",
        help="Variant prefix, e.g. leaf_on; runs are named <label>-<model>-s<seed>.",
    )


def _augmentation_args(p):
    _model_args(p)
    _optim_args(p)
    p.add_argument("--match-steps", action=argparse.BooleanOptionalAction, default=True)


def _maskclean_args(p):
    _model_args(p)
    p.add_argument("--mask-stage", choices=("singles", "combos", "all"), default="all")
    p.add_argument("--mask-sizes", type=int, nargs="+", default=[1, 2, 5, 10, 25])
    p.add_argument(
        "--mask-confs",
        type=float,
        nargs="+",
        default=[round(0.5 + 0.05 * i, 2) for i in range(9)],
    )
    p.add_argument("--mask-keep-noop", action="store_true")
    p.add_argument("--mask-clean-val", action="store_true")
    p.add_argument("--mask-label-sigma", type=float, default=0.0)
    p.add_argument("--combo-confs", type=float, nargs="+", default=[0.6, 0.7, 0.8])
    p.add_argument(
        "--combo-morph",
        nargs="+",
        type=lambda s: tuple(int(v) for v in s.split(",")),
        default=[(5, 5), (10, 10)],
        metavar="REMOVE,FILL",
    )


assert set(BENCHMARK_MODELS) <= set(MODELS)

SUITES: dict[str, Suite] = {
    s.name: s
    for s in (
        Suite(
            "benchmark",
            "Optuna architecture / optimiser search",
            benchmark.benchmark,
            _benchmark_args,
            is_confirm=lambda a: a.confirm,
            confirm_rows=benchmark.benchmark_confirm_rows,
        ),
        Suite(
            "data-sources",
            "Input-source combinations",
            data_sources.build,
            _data_sources_args,
            is_confirm=lambda a: a.top_sources_from,
            confirm_rows=data_sources.build,
            follow_up=lambda group: {"top_sources_from": group, "source_index": None},
            time="04:00:00",
        ),
        _family_suite("losses", "Loss grid", losses, _model_args),
        _family_suite("hardness", "Pixel hardness vs OHEM", hardness, _hardness_args),
        Suite(
            "confirmed",
            "Confirmed configurations on a tile set, with holdout",
            confirmed.build,
            _confirmed_args,
            is_confirm=lambda a: True,
            confirm_rows=confirmed.build,
        ),
        Suite("temporal", "Frame subsets", temporal.build, _temporal_args),
        Suite(
            "augmentation",
            "Augmentation and sampling",
            augmentation.build,
            _augmentation_args,
        ),
        _family_suite("maskclean", "Label-mask cleaning", maskclean, _maskclean_args),
    )
}
