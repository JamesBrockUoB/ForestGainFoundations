"""Frame subsets, compared with each model's confirmed configuration."""

from __future__ import annotations

import argparse

from ..runs import _base, tuned_config


YEAR_SETS = (  # frame subsets for the temporal suite; "all" = the whole sequence (config.YEARS)
    (2017, 2024),
    (2017, 2021, 2024),
    (2017, 2020, 2022, 2024),
    None,
)


def build(args: argparse.Namespace) -> list[dict]:
    """Compare temporal frame subsets, using the confirmed configuration of each model if there is one,
    otherwise train.py's defaults (lr, weight decay, loss and model options are simply not passed).
    """
    year_sets = (
        [tuple(sorted(y)) for y in args.year_sets] if args.year_sets else YEAR_SETS
    )
    rows = []
    for model in args.models or [args.model]:
        tuned = tuned_config(model)
        for years in year_sets:
            rows.append(
                _base(args, model, tuple(args.sources))
                | tuned
                | ({"years": list(years)} if years else {})
            )
    return rows
