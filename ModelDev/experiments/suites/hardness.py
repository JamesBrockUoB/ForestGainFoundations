"""Learned pixel hardness vs OHEM vs no re-weighting (TSViT only)."""

from __future__ import annotations

import argparse

import itertools

from ..runs import _opts, single_run


HARDNESS_LAYERS = (
    "decoder",
    "decoder.final_head",
)  # TSViT: multi-conv head copy vs lone 1x1 classifier
HARDNESS_C = (0.01, 0.1)
HARDNESS_ALPHAS = (0.01, 0.05)
OHEM_THRESH = (0.5, 0.7, 0.9)
OHEM_MIN_KEPT = (1024, 4096, 16384)


def build(args: argparse.Namespace) -> list[dict]:
    """TSViT only: control vs OHEM vs learned pixel hardness on BCE with pos_weight 5."""
    if args.model != "tsvit":
        raise SystemExit("The hardness suite is TSViT-only.")
    layers = (args.hl_layer,) if args.hl_layer else HARDNESS_LAYERS
    base = dict(loss_name="bce", pos_weight=5.0)
    rows = [single_run(args, **base, reweight="none", variant="hardness-ctrl-bce-pw5")]

    for thresh, min_kept in itertools.product(OHEM_THRESH, OHEM_MIN_KEPT):
        rows.append(
            single_run(
                args,
                **base,
                reweight="ohem",
                variant=f"hardness-ohem-t{thresh}-k{min_kept}",
                loss_opt=_opts(**{"ohem.thresh": thresh, "ohem.min_kept": min_kept}),
            )
        )

    for layer, c, alpha in itertools.product(layers, HARDNESS_C, HARDNESS_ALPHAS):
        rows.append(
            single_run(
                args,
                **base,
                reweight="hardness",
                hl_layer=layer,
                variant=f"hardness-{layer}-c{c}-a{alpha}",
                loss_opt=_opts(**{"hardness.c": c, "hardness.alpha": alpha}),
            )
        )
    return rows
