"""Every loss recipe over its own parameter grid."""

from __future__ import annotations

import argparse
import itertools

from ..runs import _base, _opts, tuned_config

DEFAULT_LOSSES = (
    "bce",
    "dice",
    "focal",
    "bce_focal",
    "focal_tversky",
    "bce_focal_tversky",
)
_FOCAL_GRID = {"focal.gamma": [1.0, 2.0, 3.0], "focal.alpha": [None, 0.25, 0.75]}
_TVERSKY_GRID = {
    "tversky.alpha": [0.3, 0.4, 0.5, 0.6, 0.7],
    "tversky.gamma": [0.75, 1.0, 1.33],
}
LOSS_GRIDS = {
    "bce": {"pos_weight": [None, "auto", 2.0, 5.0]},
    "dice": {},
    "focal": _FOCAL_GRID,
    "bce_focal": _FOCAL_GRID,
    "focal_tversky": _TVERSKY_GRID,
    "bce_focal_tversky": _TVERSKY_GRID,
}


def loss_grid(args: argparse.Namespace, tuned: dict) -> list[dict]:
    """Every recipe over its own parameter grid, so no recipe is judged only at its defaults."""
    rows = []
    for loss_name in DEFAULT_LOSSES:
        grid = LOSS_GRIDS[loss_name]
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            point = dict(zip(keys, combo))
            label = (
                "-".join(
                    f"{k.split('.')[-1]}{'unset' if v is None else v}"
                    for k, v in point.items()
                )
                or "default"
            )
            pos_weight = point.pop("pos_weight", None)
            if "tversky.alpha" in point:
                point["tversky.beta"] = round(1 - point["tversky.alpha"], 2)
            loss_opt = _opts(**point)
            rows.append(
                _base(args, args.model, tuple(args.sources))
                | tuned
                | {
                    "loss_name": loss_name,
                    "reweight": "none",
                    "variant": f"grid-{loss_name}-{label}",
                    **(
                        {"pos_weight": pos_weight} if loss_name == "bce" else {}
                    ),  # bce grid varies it; else --pos-weight
                    **({"loss_opt": loss_opt} if loss_opt else {}),
                }
            )
    print(
        f"Loss grid: {len(rows)} configurations, {len(rows) * len(args.seeds or [args.seed])} runs."
    )
    return rows


def build(args: argparse.Namespace) -> list[dict]:
    """Every loss recipe over its own parameter grid (LOSS_GRIDS): 53 configurations with the model's confirmed
    configuration, so no recipe is judged only at its defaults. Select the best point of each recipe with
    --confirm-from (retrained with holdout evaluation)."""
    tuned = tuned_config(args.model, ("learning_rate", "weight_decay", "model_opt"))
    return loss_grid(args, tuned)
