"""Training-time augmentation and sampling."""

from __future__ import annotations

import argparse

from ..defaults import RADIOMETRIC_AUGMENT, RADIOMETRIC_OFF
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

    # baseline: rot90+flip, RADIOMETRIC_AUGMENT, full tile, repeats 1
    rows = [r("baseline")]
    # which augmentation family helps
    rows += [
        r("aug-off", no_augment=True),
        r("geo-only", **RADIOMETRIC_OFF),
        r("radiometric-only", no_geo_aug=True),
    ]
    # stronger brightness (gain_sigma, frame_sigma)
    rows += [
        r(f"spectral-g{g}-f{f}", gain_sigma=g, frame_sigma=f)
        for g, f in ((0.1, 0.03), (0.2, 0.05))
    ]
    # each radiometric setting removed, then doubled, with the others at their defaults
    s2 = [
        ("gain_sigma", "gain"),
        ("frame_sigma", "framegain"),
        ("contrast_sigma", "contrast"),
        ("s2_noise_sigma", "s2noise"),
    ]
    s1 = [("s1_noise_db", "s1noise")]
    settings = (s2 if "s2" in args.sources else []) + (
        s1 if "s1" in args.sources else []
    )
    rows += [
        r(f"{name}{v:g}", **{key: v})
        for key, name in settings
        for v in (0.0, 2 * RADIOMETRIC_AUGMENT[key])
    ]
    if "s2" in args.sources:  # brightness jitter alone, no contrast or noise
        brightness = {k: RADIOMETRIC_AUGMENT[k] for k in ("gain_sigma", "frame_sigma")}
        rows.append(r("brightness-only", **(RADIOMETRIC_OFF | brightness)))
        rows.append(
            r(
                "radiometric-strong",
                **{k: 2 * v for k, v in RADIOMETRIC_AUGMENT.items()},
            )
        )
    # repeats: more augmented samples per tile per epoch (same total steps), plus an un-augmented control
    rows += [r(f"repeats{n}", repeats=n) for n in (2, 4, 8)]
    rows.append(r("repeats4-noaug", repeats=4, no_augment=True))
    # random training crops (val stays full tile); crop must be a multiple of the model's patch size
    rows += [r(f"crop{c}-repeats4", crop_size=c, repeats=4) for c in (128, 192)]
    # soft-label jitter only exists for the soft loss
    if args.loss_type == "soft":
        rows += [r(f"label-sigma{s}", label_sigma=s) for s in (0.0, 0.05, 0.1, 0.2)]
    return rows
