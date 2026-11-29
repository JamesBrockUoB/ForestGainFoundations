"""Forest Gain experiment suites. Run from ModelDev: python -m experiments --help

The names below keep `from experiments import ...` working (notebooks).
"""

# ruff: noqa: F401  (re-exports)
from .aggregate import write_confirmed_configs  # not `aggregate`: that name is the submodule
from .confirm import CONFIRM_FAMILY, CONFIRM_TRAIN_KEYS, top_wandb_configs, wandb_confirm_rows
from .defaults import BENCHMARK_LOSS, BENCHMARK_MODELS, SOURCE_SETS
from .runs import _base, _opts, auto_variant, command, load_confirmed_configs
from .suites import SUITES
from .suites.benchmark import (
    STRATIFY_ALIASES,
    Cand,
    _make_storage,
    _suggest_benchmark_trial,
    benchmark_confirm_plan,
    benchmark_confirm_rows,
    candidates,
    confirm_group,
    confirm_row,
    parse_studies,
    run_bayesian_benchmark,
    select_top,
    stratum_of,
    variant_label,
)
