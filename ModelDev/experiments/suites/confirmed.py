"""Each model's confirmed configuration on a chosen tile set, with holdout evaluation."""

from __future__ import annotations

import argparse

from ..runs import _base, tuned_config


def build(args: argparse.Namespace) -> list[dict]:
    """One configuration per model (its entry in confirmed_configs.json, else train.py defaults), always scored on
    the holdout. Point --data-dir / --holdout-dir at another tile set (e.g. leaf-on imagery) to compare.
    --pos-weight, when given, is applied last so it overrides the stored config.
    """
    return [
        _base(args, model, tuple(args.sources))
        | tuned_config(model)
        | ({"pos_weight": args.pos_weight} if args.pos_weight is not None else {})
        | {"skip_test_eval": False, "variant": f"{args.label}-{model}"}
        for model in args.models or [args.model]
    ]
