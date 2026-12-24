"""Every input-source combination with one fixed training configuration."""

from __future__ import annotations

import statistics
import sys

from ..defaults import FOUNDATION_REQUIRED_SOURCES, SOURCE_SETS
from ..runs import _base, tuned_config
from ..selection import ranked_groups


def _run_sources(run, model: str):
    """Source combination of a finished W&B run as a frozenset (from its config, else from its variant label)."""
    s = run.config.get("sources")
    if isinstance(s, (list, tuple)) and s:
        return frozenset(s)
    variant = run.config.get("variant") or run.name
    if variant.startswith(f"{model}_"):
        return frozenset(variant[len(model) + 1 :].split("_")[0].split("+"))
    return None


def top_source_sets(args) -> list[tuple[str, ...]]:
    """Top --top-k source combinations of a FINISHED sweep (--top-sources-from), by mean validation AP.

    Ties are broken by SOURCE_SETS order, so the ranking is deterministic.
    """
    lookup = {frozenset(s): s for s in SOURCE_SETS}
    found = ranked_groups(
        args, args.top_sources_from, lambda run: lookup.get(_run_sources(run, args.model))
    )
    means = {s: statistics.fmean(vals) for s, (vals, _) in found.items()}
    ranked = sorted(means, key=lambda s: (-means[s], SOURCE_SETS.index(s)))
    print(f"Source combinations in '{args.top_sources_from}' (mean validation AP over seeds):")
    for s in ranked:
        print(f"  {'+'.join(s):<34} n={len(found[s][0])}  val_ap={means[s]:.4f}")
    return ranked[: args.top_k]


def build(args) -> list[dict]:
    """Pass the best benchmark configuration of the model (--learning-rate, --weight-decay, --loss, --model-opt),
    or --from-confirmed to read it from confirmed_configs.json.
    """
    tuned = {
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "loss_name": args.loss,
        **({"model_opt": args.model_opt} if args.model_opt else {}),
    }
    if args.from_confirmed:
        confirmed = tuned_config(args.model)
        if not confirmed:
            raise SystemExit("--from-confirmed needs a confirmed configuration for this model.")
        tuned |= confirmed
    elif not args.model_opt:
        print(
            "WARNING: no --model-opt or --from-confirmed: using train.py's default architecture, learning rate "
            f"{args.learning_rate} and weight decay {args.weight_decay}.",
            file=sys.stderr,
        )
    sets = top_source_sets(args) if args.top_sources_from else list(SOURCE_SETS)
    required_sources = FOUNDATION_REQUIRED_SOURCES.get(args.model, ())
    if required_sources:
        sets = [
            sources
            for sources in sets
            if all(required in sources for required in required_sources)
        ]
        if not sets:
            raise SystemExit(
                f"{args.model} needs sources {required_sources} in the selected combinations."
            )
    if args.source_index is not None:
        if not 0 <= args.source_index < len(sets):
            raise SystemExit(f"--source-index must be 0-{len(sets) - 1}")
        sets = [sets[args.source_index]]
    rows = []
    for sources in sets:
        row = _base(args, args.model, sources) | tuned
        if args.top_sources_from:  # confirmation run: seed-independent label
            row["variant"] = f"confirm-{args.model}-{'+'.join(sources)}"
        rows.append(row)
    return rows
