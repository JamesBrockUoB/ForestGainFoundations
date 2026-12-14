"""
Forest-gain tile export pipeline.

Examples
--------
  python main.py plan
  python main.py status
  python main.py filter --stage cheap
  python main.py filter --stage imagery
  python main.py filter --stage cheap --limit 5
  python main.py filter --stage cheap --stratify biome --tile-limit 2000
  python main.py filter --stage cheap --stratify biome --stratify-mode equal --tile-limit 2000
  python main.py run
  python main.py run --limit 500
  python main.py run --biome "Boreal Forests"
  python main.py run --region "Neotropic"
  python main.py run --aoi-id aoi_-73.25_-52.75
  python main.py run --tile-id tile_-363_2324
  python main.py run --status failed
  python main.py run --local-output --limit 10
  python main.py pipeline --limit 500
  python main.py pipeline --limit 100 --local-output
  python main.py pipeline --limit 500 --stratify biome
  python main.py pipeline --limit 200 --stratify biome --stratify-mode equal --local-output
  python main.py retry-tessera
  python main.py retry-tessera --limit 50
  python main.py retry-tessera --tile-id tile_-363_2324
  python main.py relabel --limit 5 --local-output
  python main.py relabel --dest hpc:path/to/tiles --workers 8
  python main.py relabel --tile-id tile_-363_2324 --force
  python main.py export-validation --labels-dir ground_truth_masks --local-output --limit 3
  python main.py export-validation --labels-dir ground_truth_masks --skip-overlapping
  python main.py reset --status failed
  python main.py reset --status failed --to-status valid
  python main.py reset --status rejected --yes
  python main.py reset --clear-history

Run
---
  --aoi-id AOI_ID
  --tile-id TILE_ID
  --biome SUBSTRING
  --region SUBSTRING
  --limit N
  --status valid | failed | rejected
  --stratify biome | region | country
  --stratify-mode prop | equal
  --local-output

Filter
------
  --stage cheap | imagery
  --batch-size-cheap N
  --batch-size-imagery N
  --limit N
  --stratify biome | region | country
  --stratify-mode prop | equal
  --tile-limit N   (required if --stratify is set; total tiles to draw)

Pipeline (cheap filter -> imagery filter -> export, until N tiles are exported)
-------------------------------------------------------------------------------
  --limit N        (required; EXPORTED tiles, i.e. status complete. Alias: --tile-limit)
  --stratify biome | region | country
  --stratify-mode prop | equal
  --local-output
  --batch-size-cheap N
  --batch-size-imagery N
  --initial-yield F   (first-wave guess of tiles surviving both filters; default 0.25)
  --max-wave N        (cap on tiles drawn per filtering wave; default 20000)
  --max-waves N       (safety cap on filtering waves; default 50)

Retry-tessera
-------------
  --tile-id TILE_ID
  --limit N
  --local-output

Relabel (redo gain_confidence.tif + metadata.json for exported tiles)
---------------------------------------------------------------------
  --dest DIR         (tile folders found here are relabeled; default HPC_PATH)
  --tile-id TILE_ID
  --limit N          (tiles relabeled this run; already-current tiles don't count)
  --workers N        (default 4)
  --force
  --local-output

Export-validation
-----------------
  --labels-dir DIR   (required)
  --tile-id TILE_ID
  --limit N
  --out-dir DIR      (default: <HPC_REMOTE>/holdout_tiles_leaf_on)
  --train-dir DIR    (repeatable; default: <HPC_REMOTE>/<DRIVE_FOLDER>)
  --buffer-m M
  --skip-overlapping
  --allow-overlap
  --ignore-ids FILE
  --force
  --local-output

Reset
-----
  --status STATUS
  --to-status STATUS
  --clear-history
  --yes

"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import ee
from config import settings
from end_to_end import run_pipeline
from enums import TileStatus
from export.relabel import run_relabel
from export.tasks import retry_tessera_missing, run_hpc, run_local, run_validation
from filtering.tasks import run_filter_hpc, run_filter_local
from gee.auth import get_ee_credentials
from gee_datasets.registry import Datasets
from registry.store import registry_summary
from tiling.grid import build_grid
from tiling.selection import (
    filter_candidates,
    load_or_compute_strata_ratios,
    log_strata_counts,
    save_strata_ratios,
    stratified_sample,
)


def setup_logging(command: str) -> logging.Logger:
    settings.log_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = settings.log_dir / f"gee_{command}_{ts}.log"

    logger = logging.getLogger("gee")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")

    fh = logging.FileHandler(logfile)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.info(f"Log: {logfile}")
    logger.info(f"({settings.year_start}→{settings.year_end})")
    return logger


def init_ee() -> None:
    ee.Initialize(get_ee_credentials(), project=settings.gee_project)


def cmd_plan(args: argparse.Namespace) -> None:
    """Plan phase: generate tiles and add new ones to registry."""
    logger = setup_logging("plan")
    logger.info(
        f"Imagery stream: {settings.imagery_season} | "
        f"registry: {settings.registry_db_path.name}"
    )

    logger.info(f"Loading valid AOIs from {settings.valid_aois_path}…")
    with open(settings.valid_aois_path) as f:
        valid_aois = json.load(f)
    logger.info(f"  {len(valid_aois):,} valid AOIs")

    # AOIs are expected to already include biome/region/country (set by generate_aois).
    # Do not attempt to assign countries here — that belongs in generate_aois.
    from registry.store import _get_db

    db_tile_count = _get_db().count_tiles()

    if db_tile_count > 0:
        logger.info(
            f"Database already has {db_tile_count:,} tiles. Skipping grid generation."
        )
    else:
        logger.info("No tiles yet. Generating tile grid…")

        logger.info("Streaming tiles to database in batches…")
        from collections import Counter

        from registry.store import save_tiles_batch

        batch = []
        batch_size = 1000000
        new_count = 0
        biome_counts = Counter()
        region_counts = Counter()
        country_counts = Counter()
        total = 0

        for t in build_grid(valid_aois, logger):
            batch.append(t)

            biome_counts[t["biome"]] += 1
            region_counts[t["region"]] += 1
            country_counts[t["country"]] += 1
            total += 1

            if len(batch) >= batch_size:
                new_count += save_tiles_batch(batch, batch_size=batch_size)
                batch = []

        if batch:
            new_count += save_tiles_batch(batch, batch_size=batch_size)

        settings.registry_db_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Registry: {new_count:,} new tiles added → {settings.registry_db_path}"
        )

        # Population-level stratification ratios, computed once here from
        # the full unfiltered tile grid — this is the reference distribution
        # `run` and `filter --stratify` sample toward, never the distribution
        # of whatever subset survives cheap/imagery filtering.
        save_strata_ratios(
            {"biome": biome_counts, "region": region_counts, "country": country_counts},
            total,
        )
        logger.info(
            f"Cached strata ratios ({total:,} tiles) → {settings.strata_ratios_path}"
        )

        sz = settings.tile_size_m
        lines = [
            "",
            "═" * 60,
            "  TILE PLAN SUMMARY",
            "═" * 60,
            f"  Total tiles : {total:>10,}",
            f"  Grid size   : {sz:.0f} m x {sz:.0f} m  "
            f"({settings.tile_pixels}x{settings.tile_pixels} px @ {settings.scale} m/px)",
            f"  CRS         : {settings.crs}",
            "  Min overlap : "
            f"{settings.min_aoi_overlap_frac * 100:.0f}% of tile inside a single AOI",
        ]

        if args.verbose:
            lines += ["", "  By biome:"]
            for b, n in biome_counts.most_common():
                lines.append(
                    f"    {b:<45} {n:>8,}  " f"({100 * n / max(total, 1):5.1f}%)"
                )

            lines += ["", "  By region:"]
            for r, n in region_counts.most_common():
                lines.append(
                    f"    {r:<30} {n:>8,}  " f"({100 * n / max(total, 1):5.1f}%)"
                )

            lines += ["", "  By country:"]
            for c, n in country_counts.most_common():
                lines.append(
                    f"    {c:<30} {n:>8,}  " f"({100 * n / max(total, 1):5.1f}%)"
                )

        lines += ["═" * 60, ""]
        print("\n".join(lines))


def cmd_status(args: argparse.Namespace) -> None:
    """Print registry status summary"""
    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def cmd_filter(args: argparse.Namespace) -> None:
    logger = setup_logging(f"filter_{args.stage}")
    init_ee()

    if args.stratify and args.tile_limit is None:
        logger.error("--stratify requires --tile-limit")
        return

    if args.stratify and args.stratify_mode == "prop":
        # Fail fast on a missing/stale ratio cache before spending any
        # GEE calls.
        load_or_compute_strata_ratios(logger)

    batch_size = (
        args.batch_size_cheap if args.stage == "cheap" else args.batch_size_imagery
    )

    if settings.use_hpc:
        logger.info(
            f"Mode: HPC | stage={args.stage} "
            f"| batch_size={batch_size}"
            + (
                f" | stratify={args.stratify} mode={args.stratify_mode} "
                f"tile_limit={args.tile_limit}"
                if args.stratify
                else ""
            )
            + " | Filtering tiles"
        )
        run_filter_hpc(
            logger,
            stage=args.stage,
            batch_size=batch_size,
            limit_batches=args.limit,
            stratify_field=args.stratify,
            stratify_mode=args.stratify_mode,
            tile_limit=args.tile_limit,
            show_imagery_stats=args.show_imagery_stats,
        )
    else:
        logger.info(
            f"Mode: local | stage={args.stage}"
            f"| batch_size={batch_size}"
            + (
                f" | stratify={args.stratify} mode={args.stratify_mode} "
                f"tile_limit={args.tile_limit}"
                if args.stratify
                else ""
            )
            + " | Filtering tiles"
        )
        run_filter_local(
            logger,
            stage=args.stage,
            batch_size=batch_size,
            limit_batches=args.limit,
            stratify_field=args.stratify,
            stratify_mode=args.stratify_mode,
            tile_limit=args.tile_limit,
            show_imagery_stats=args.show_imagery_stats,
        )

    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def cmd_run(args: argparse.Namespace) -> None:
    """
    Run phase: process valid tiles
    Resumes from saved state - only processes tiles not yet complete/rejected.
    """
    logger = setup_logging("run")

    target_status = args.status or str(TileStatus.VALID)

    if target_status == str(TileStatus.REJECTED):
        logger.warning("Targeting rejected tiles — these failed the filter checks")

    logger.info("Loading candidates from registry for export preparation")
    candidates = filter_candidates(
        status=target_status,
        tile_id=args.tile_id,
        aoi_id=args.aoi_id,
        biome=args.biome,
        region=args.region,
        logger=logger,
    )

    if args.stratify and args.limit:
        ratios = None
        if args.stratify_mode == "prop":
            ratios = load_or_compute_strata_ratios(logger)[args.stratify]

        candidates = stratified_sample(
            candidates, args.stratify, args.limit, args.stratify_mode, ratios=ratios
        )
        log_strata_counts(candidates, args.stratify, logger, args.stratify_mode)
    elif args.limit:
        candidates = candidates[: args.limit]
        logger.info(f"Limited to {args.limit} tiles")

    if not candidates:
        logger.info("No tiles match the given filters.")
        return

    logger.info(f"Processing {len(candidates):,} tiles")

    init_ee()
    ds = Datasets()

    if settings.use_hpc:
        logger.info("Mode: HPC")
        run_hpc(candidates, logger)
    else:
        logger.info("Mode: local")
        run_local(candidates, ds, logger, local_output=args.local_output)

    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Cheap filter -> imagery filter -> export, until --limit tiles are exported."""
    logger = setup_logging("pipeline")
    init_ee()

    run_pipeline(
        logger,
        limit=args.limit,
        stratify_field=args.stratify,
        stratify_mode=args.stratify_mode,
        local_output=args.local_output,
        batch_size_cheap=args.batch_size_cheap,
        batch_size_imagery=args.batch_size_imagery,
        initial_yield=args.initial_yield,
        max_wave=args.max_wave,
        max_waves=args.max_waves,
    )

    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def cmd_retry_tessera(args: argparse.Namespace) -> None:
    """Fetch missing TESSERA years for tiles in tessera_missing status.

    No GEE calls: only TESSERA is fetched, and only for years that are not
    already present at the destination.
    """
    logger = setup_logging("retry_tessera")
    retry_tessera_missing(
        logger,
        limit=args.limit,
        tile_id=args.tile_id,
        local_output=args.local_output,
    )
    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def cmd_relabel(args: argparse.Namespace) -> None:
    """Re-export labels/gain_confidence.tif (and metadata.json) for already exported tiles."""
    logger = setup_logging("relabel")
    init_ee()
    run_relabel(
        logger,
        dest=args.dest,
        limit=args.limit,
        tile_id=args.tile_id,
        local_output=args.local_output,
        force=args.force,
        workers=args.workers,
    )


def cmd_export_validation(args: argparse.Namespace) -> None:
    """Export validation tiles: normal tiles plus labels/gain_manual.tif from the manual masks."""
    logger = setup_logging("export_validation")
    init_ee()
    run_validation(
        Path(args.labels_dir),
        logger,
        local_output=args.local_output,
        tile_id=args.tile_id,
        limit=args.limit,
        force=args.force,
        out_dir=args.out_dir,
        buffer_m=args.buffer_m,
        skip_overlapping=args.skip_overlapping,
        allow_overlap=args.allow_overlap,
        ignore_ids=args.ignore_ids,
        train_dirs=args.train_dirs,
    )


def cmd_reset(args: argparse.Namespace) -> None:
    """Reset tile statuses"""
    logger = setup_logging("reset")

    from registry.store import reset_tiles

    if args.to_status == args.status:
        logger.error(
            f"--to-status ({args.to_status}) is the same as --status "
            f"({args.status}) — nothing would change."
        )
        return

    label = args.status or "ALL"
    history_note = " and clear processing history" if args.clear_history else ""

    if not args.yes:
        confirm = input(
            f"This will reset {label} tiles to "
            f"'{args.to_status}'{history_note}. Type 'yes' to confirm: "
        )
        if confirm.strip().lower() != "yes":
            logger.info("Aborted.")
            return

    n = reset_tiles(
        status=args.status,
        clear_history=args.clear_history,
        to_status=args.to_status,
    )
    logger.info(f"Reset {n:,} tiles to '{args.to_status}'.")
    print(
        registry_summary(
            verbose=args.verbose,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Forest-gain tile export pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show summary breakdowns by biome, region, and country.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("plan", help="Build tile registry from valid AOIs (no GEE calls)")
    sub.add_parser("status", help="Print current registry progress")

    filter_p = sub.add_parser(
        "filter",
        help="Run one stage of the tile filter",
    )
    filter_p.add_argument(
        "--stage",
        required=True,
        choices=["cheap", "imagery"],
        help="cheap: gain/NDVI thresholds (PENDING -> CHEAP_VALID); canopy_mean "
        "is reported but no longer gates. "
        "imagery: per-year Sentinel-1/2 availability"
        "(CHEAP_VALID -> VALID).",
    )
    filter_p.add_argument(
        "--batch-size-cheap",
        default=settings.filter_batch_size_cheap,
        type=int,
        help=f"Tiles per raster fetch (default: {settings.filter_batch_size_cheap})",
    )
    filter_p.add_argument(
        "--batch-size-imagery",
        default=settings.filter_batch_size_imagery,
        type=int,
        help=f"Tiles per raster fetch (default: {settings.filter_batch_size_imagery})",
    )
    filter_p.add_argument(
        "--limit",
        default=None,
        type=int,
        help="Max number of batches to process (for testing on a subset). "
        "Ignored if --stratify is set — use --tile-limit instead.",
    )
    filter_p.add_argument(
        "--stratify",
        default=None,
        choices=["biome", "region", "country"],
        help="Draw tiles across strata instead of plain xi/yi order. "
        "Requires --tile-limit.",
    )
    filter_p.add_argument(
        "--stratify-mode",
        default="prop",
        choices=["prop", "equal"],
        dest="stratify_mode",
        help="prop: allocate by cached population ratios from `plan`. "
        "equal: even split across strata present at this stage — better "
        "for small proto-dataset runs where prop mode would round thin "
        "strata down to zero.",
    )
    filter_p.add_argument(
        "--tile-limit",
        default=None,
        type=int,
        dest="tile_limit",
        help="Total tiles to draw when --stratify is set. Required if "
        "--stratify is used.",
    )
    filter_p.add_argument(
        "--show-imagery-stats",
        action="store_true",
        default=False,
        help="Show per-tile imagery statistics (hidden by default).",
    )

    run_p = sub.add_parser("run", help="Submit and monitor export tasks")
    run_p.add_argument("--aoi-id", default=None)
    run_p.add_argument(
        "--tile-id",
        default=None,
        help="Filter to a single tile (exact match). Bypasses --status filtering "
        "unless --status is also explicitly given.",
    )
    run_p.add_argument("--biome", default=None)
    run_p.add_argument("--region", default=None)
    run_p.add_argument("--limit", default=None, type=int)
    run_p.add_argument(
        "--status",
        default=str(TileStatus.VALID),
        choices=[
            str(s) for s in (TileStatus.VALID, TileStatus.FAILED, TileStatus.REJECTED)
        ],
    )
    run_p.add_argument(
        "--stratify", default=None, choices=["biome", "region", "country"]
    )
    run_p.add_argument(
        "--stratify-mode",
        default="prop",
        choices=["prop", "equal"],
        dest="stratify_mode",
    )

    run_p.add_argument(
        "--local-output",
        action="store_true",
        help="Write exports and embeddings to DataCollection/data/test_tiles instead of HPC.",
    )

    pipe_p = sub.add_parser(
        "pipeline",
        help="End to end: cheap filter -> imagery filter -> export, until the "
        "requested number of tiles has been exported",
    )
    pipe_p.add_argument(
        "--limit",
        "--tile-limit",
        dest="limit",
        required=True,
        type=int,
        help="Number of tiles to EXPORT (status complete). Filtering continues "
        "in waves until this many have been exported.",
    )
    pipe_p.add_argument(
        "--stratify", default=None, choices=["biome", "region", "country"]
    )
    pipe_p.add_argument(
        "--stratify-mode",
        default="prop",
        choices=["prop", "equal"],
        dest="stratify_mode",
    )
    pipe_p.add_argument(
        "--local-output",
        action="store_true",
        help="Write exports and embeddings to DataCollection/data/test_tiles instead of HPC.",
    )
    pipe_p.add_argument(
        "--batch-size-cheap",
        default=settings.filter_batch_size_cheap,
        type=int,
        help=f"Tiles per raster fetch, cheap stage (default: {settings.filter_batch_size_cheap})",
    )
    pipe_p.add_argument(
        "--batch-size-imagery",
        default=settings.filter_batch_size_imagery,
        type=int,
        help=f"Tiles per raster fetch, imagery stage (default: {settings.filter_batch_size_imagery})",
    )
    pipe_p.add_argument(
        "--initial-yield",
        default=0.25,
        type=float,
        dest="initial_yield",
        help="Guess of the fraction of drawn tiles that survive both filter "
        "stages, used to size the first wave; later waves use the observed yield.",
    )
    pipe_p.add_argument(
        "--max-wave",
        default=20000,
        type=int,
        dest="max_wave",
        help="Maximum tiles drawn in one filtering wave.",
    )
    pipe_p.add_argument(
        "--max-waves",
        default=50,
        type=int,
        dest="max_waves",
        help="Safety cap on filtering waves.",
    )

    rt_p = sub.add_parser(
        "retry-tessera",
        help="Fetch missing TESSERA years for tiles in tessera_missing status "
        "(no GEE calls, keeps already-exported data)",
    )
    rt_p.add_argument(
        "--tile-id",
        default=None,
        help="Only retry this tile (exact match).",
    )
    rt_p.add_argument(
        "--limit",
        default=None,
        type=int,
        help="Max number of tiles to retry.",
    )
    rt_p.add_argument(
        "--local-output",
        action="store_true",
        help="Check/write embeddings under DataCollection/data/test_tiles instead of HPC.",
    )

    rl_p = sub.add_parser(
        "relabel",
        help="Redo the weak label (gain_confidence.tif) and metadata.json for every tile "
        "folder in a data dir, using the current gain rule (no other products touched)",
    )
    rl_p.add_argument("--tile-id", default=None, help="Only this tile (exact match).")
    rl_p.add_argument(
        "--dest",
        default=None,
        help="Data dir holding the tile folders to relabel (local path or rclone remote:path). "
        "Default: HPC_PATH, or the local tile root with --local-output. Tiles are taken from the folders "
        "found here, not from the registry.",
    )
    rl_p.add_argument(
        "--limit",
        default=None,
        type=int,
        help="Max tiles to relabel this run (tiles already on the current label spec don't count).",
    )
    rl_p.add_argument(
        "--workers",
        default=4,
        type=int,
        help="Tiles relabeled concurrently (default: 4).",
    )
    rl_p.add_argument(
        "--force",
        action="store_true",
        help="Relabel even tiles whose metadata already records the current label spec.",
    )
    rl_p.add_argument(
        "--local-output",
        action="store_true",
        help="Default --dest to DataCollection/data/test_tiles instead of HPC_PATH.",
    )

    val_p = sub.add_parser(
        "export-validation",
        help="Export validation tiles from manually labelled masks (<labels-dir>/<tile_id>.tif)",
    )
    val_p.add_argument("--labels-dir", required=True)
    val_p.add_argument("--tile-id", default=None)
    val_p.add_argument("--limit", default=None, type=int)
    val_p.add_argument(
        "--out-dir",
        default=None,
        help="Destination for the validation tiles (default: <HPC_REMOTE>/holdout_tiles_leaf_on, i.e. the training --holdout_dir).",
    )
    val_p.add_argument(
        "--train-dir",
        action="append",
        dest="train_dirs",
        default=None,
        help="Training tile directory (local path or rclone remote:path) for the overlap check. "
        "Repeatable. Default: <HPC_REMOTE>/<DRIVE_FOLDER>.",
    )
    val_p.add_argument(
        "--buffer-m",
        type=float,
        default=0.0,
        help="Overlap check margin in metres around each ground-truth tile (0 = same cell/overlap only; "
        "2560 also rejects neighbouring cells).",
    )
    val_p.add_argument(
        "--skip-overlapping",
        action="store_true",
        help="Export the non-overlapping tiles instead of aborting when some overlap training tiles.",
    )
    val_p.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Disable the training-overlap check.",
    )
    val_p.add_argument(
        "--ignore-ids",
        default=None,
        help="Text file of tile ids (one per line) to leave out of the training set for the overlap check.",
    )
    val_p.add_argument(
        "--force",
        action="store_true",
        help="Re-export tiles that already have metadata.json",
    )
    val_p.add_argument(
        "--local-output",
        action="store_true",
        help="Write to <data_dir>/val_tiles instead of --out-dir.",
    )

    _RESETTABLE_STATUSES = [
        str(s)
        for s in (
            TileStatus.PENDING,
            TileStatus.CHEAP_VALID,
            TileStatus.VALID,
            TileStatus.FAILED,
            TileStatus.REJECTED,
            TileStatus.SUBMITTED,
            TileStatus.COMPLETE,
            TileStatus.TESSERA_MISSING,
        )
    ]

    reset_p = sub.add_parser("reset", help="Reset tile statuses")
    reset_p.add_argument(
        "--status",
        default=None,
        choices=_RESETTABLE_STATUSES,
        help="Only reset tiles currently in this status (default: reset all "
        "tiles not already at --to-status)",
    )
    reset_p.add_argument(
        "--to-status",
        default=str(TileStatus.PENDING),
        choices=_RESETTABLE_STATUSES,
        help="Status to reset tiles into (default: pending). E.g. "
        "'cheap_valid' to resume the imagery stage without redoing the cheap stage.",
    )
    reset_p.add_argument(
        "--clear-history",
        action="store_true",
        help="Also clear gee_task_id, submitted_at, completed_at, rejection_reason, error",
    )
    reset_p.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    return parser


if __name__ == "__main__":
    settings.registry_db_path.parent.mkdir(parents=True, exist_ok=True)

    from export.tasks import use_scratch_tmp

    use_scratch_tmp()  # temp files go to data/tmp_scratch and are deleted after every tile

    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "plan": cmd_plan,
        "status": cmd_status,
        "filter": cmd_filter,
        "run": cmd_run,
        "pipeline": cmd_pipeline,
        "retry-tessera": cmd_retry_tessera,
        "relabel": cmd_relabel,
        "export-validation": cmd_export_validation,
        "reset": cmd_reset,
    }
    dispatch[args.command](args)
