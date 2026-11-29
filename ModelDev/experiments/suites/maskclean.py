"""Training on cleaned labels (see mask_cleaning.py)."""

from __future__ import annotations

import argparse

import sys

from ..runs import _base, tuned_config


def build(args: argparse.Namespace) -> list[dict]:
    """Train on cleaned labels with the model's confirmed configuration (experiment_manifests/confirmed_configs.json,
    as in the temporal suite; train.py defaults if there is none). Model, sources, loss, lr, wd are fixed.

    Cleaning is applied by datasets.py to the TRAINING labels via mask_cleaning.clean_labels (order: confidence
    step, small-component removal, hole filling). Early stopping and ``val_ap`` use the RAW validation masks, so every
    variant is selected on the same target and stays comparable (--mask-clean-val cleans them too). After training,
    train.py scores the best checkpoint on the validation tiles with raw labels (``val_eval_*``) and with the cleaned
    labels of the same variant (``val_eval_clean_*``), and the same for the holdout when it is evaluated
    (``test_*`` / ``test_clean_*``).
    Size-1 morphology is a no-op (identical to the baseline) and is skipped unless --mask-keep-noop is given.
    """
    from mask_cleaning import describe as describe_mask

    tuned = tuned_config(args.model)
    sizes = [n for n in args.mask_sizes if n > 1 or args.mask_keep_noop]
    confs = list(args.mask_confs)
    soft = args.loss_type == "soft"
    if not soft:
        print(
            "WARNING: --loss-type is not 'soft', so hardening equals filtering (the hard loss only uses the binary "
            "mask); harden runs are skipped. Use --loss-type soft to include them.",
            file=sys.stderr,
        )

    def r(conf=None, harden=None, rm=0, fill=0):
        extra = {}
        if conf is not None:
            extra["conf_filter"] = conf
        if harden is not None:
            extra["conf_harden"] = harden
        if rm:
            extra["min_gain_px"] = rm
        if fill:
            extra["fill_holes_px"] = fill
        return (
            _base(args, args.model, tuple(args.sources))
            | tuned
            | {"variant": describe_mask(conf, harden, rm, fill)}
            # same label jitter for every variant (harden needs binary labels), soft loss only
            | ({"label_sigma": args.mask_label_sigma} if soft else {})
            | ({"clean_val": True} if args.mask_clean_val and extra else {})
            | extra
        )

    rows = []
    if args.mask_stage in ("singles", "all"):
        rows.append(r())  # baseline: original masks
        rows += [r(rm=n) for n in sizes]
        rows += [r(fill=n) for n in sizes]
        rows += [r(conf=c) for c in confs]
        rows += [r(harden=c) for c in confs if soft]
    if args.mask_stage in ("combos", "all"):
        pairs = args.combo_morph  # (remove, fill) pairs
        rows += [r(rm=a, fill=b) for a, b in pairs]  # morphology only
        for c in args.combo_confs:  # confidence step + morphology
            for a, b in pairs:
                rows.append(r(conf=c, rm=a, fill=b))
                if soft:
                    rows.append(r(harden=c, rm=a, fill=b))
    return rows
