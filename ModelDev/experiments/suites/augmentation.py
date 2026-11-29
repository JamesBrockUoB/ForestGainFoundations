"""Training-time augmentation and sampling."""

from __future__ import annotations

import argparse

from ..runs import single_run


def build(args: argparse.Namespace) -> list[dict]:
    """Training-time augmentation / sampling. Everything else (model, sources, loss, lr, wd) is fixed.

    repeats multiplies the steps per epoch, so with --match-steps (default) epochs and patience are divided by repeats:
    every repeats value then gets the same number of optimiser steps, and only the *diversity* of samples differs.
    """

    def r(variant, repeats=1, **extra):
        k = repeats if args.match_steps else 1
        return single_run(
            args,
            variant=variant,
            repeats=repeats,
            epochs=max(1, round(args.epochs / k)),
            patience=max(1, round(args.patience / k)) if args.patience else 0,
            **extra,
        )

    rows = [
        r("baseline")
    ]  # train.py defaults: rot90+flip, gain 0.03, frame 0.01, no frame drop, full tile, repeats 1
    # which augmentation family helps
    rows += [
        r("aug-off", no_augment=True),
        r("geo-only", gain_sigma=0.0, frame_sigma=0.0),
        r("spectral-only", no_geo_aug=True),
    ]
    # spectral strength (gain_sigma, frame_sigma)
    rows += [
        r(f"spectral-g{g}-f{f}", gain_sigma=g, frame_sigma=f)
        for g, f in ((0.1, 0.03), (0.2, 0.05))
    ]
    # interior-frame dropout
    rows += [r(f"framedrop{p}", frame_drop_p=p) for p in (0.1, 0.25)]
    # repeats: more augmented samples per tile per epoch (same total steps), plus an un-augmented control
    rows += [r(f"repeats{n}", repeats=n) for n in (2, 4, 8)]
    rows.append(r("repeats4-noaug", repeats=4, no_augment=True))
    # random training crops (val stays full tile); crop must be a multiple of the model's patch size
    rows += [r(f"crop{c}-repeats4", crop_size=c, repeats=4) for c in (128, 192)]
    # soft-label jitter only exists for the soft loss
    if args.loss_type == "soft":
        rows += [r(f"label-sigma{s}", label_sigma=s) for s in (0.0, 0.05, 0.1, 0.2)]
    return rows
