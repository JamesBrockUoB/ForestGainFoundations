"""Relabel: redo the weak label (labels/gain_confidence.tif) for tiles that are already exported.

Only the label is re-exported from GEE (composites, static, AEE and TESSERA are untouched). The new label is
masked with the same all-years-valid S2 mask as the original export, copied over the old one, and
metadata.json is recomputed because gain_pct, dt_gain and the DW/ESRI transition stats all depend on the label.

Resumable: metadata.json is written last and records `label_spec` (the gain rule and thresholds in force).
A tile whose recorded spec equals the current one is skipped, so an interrupted run can simply be re-run.
Use --force to redo tiles regardless. Registry status is never changed.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings
from export.composites import s2_all_years_valid
from export.drive import (
    check_hpc_available,
    rclone_all_products,
    rclone_push,
    rclone_read_bytes,
)
from export.labels import submit_label_exports
from export.metadata import write_tile_metadata
from export.tasks import (
    _TILE_KEYS,
    _dest_file_exists,
    _list_tile_ids,
    _local_root,
    _tile_from_id,
    _wait_for_all,
)
from filtering.gain_rule import gain_rule, min_delta
from gee_datasets.registry import Datasets
from labels.gain import build_gain_layer
from registry.store import load_registry_entry
from tiling.grid import crs_transform, tile_geom

RELABELED = "relabeled"
UP_TO_DATE = "up_to_date"
NOT_EXPORTED = "not_exported"
OVER_LIMIT = "over_limit"
FAILED = "failed"


def label_spec() -> dict[str, Any]:
    """Everything build_gain_layer's output depends on that lives in settings. Stored in metadata.json."""
    rule = gain_rule()
    spec: dict[str, Any] = {"gain_rule": rule}
    if rule != "threshold":
        spec["gain_min_delta"] = min_delta()
    spec.update(
        min_tree_threshold_frac=settings.min_tree_threshold_frac,
        non_tree_threshold_frac=settings.non_tree_threshold_frac,
        gain_sustain_dropout_tolerance=settings.gain_sustain_dropout_tolerance,
    )
    return spec


def _read_metadata(dest_root: str, tile_id: str, logger: logging.Logger) -> dict:
    rel = f"{tile_id}/metadata.json"
    if not _dest_file_exists(dest_root, rel):
        return {}
    path = f"{dest_root}/{rel}"
    raw = (
        Path(path).read_bytes()
        if ":" not in dest_root
        else rclone_read_bytes(path, logger)
    )
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def relabel_tile(
    tile: dict[str, Any],
    ds: Datasets,
    logger: logging.Logger,
    spec: dict[str, Any],
    dest_root: str,
    force: bool = False,
    claim_slot: Any = None,
) -> str:
    """dest_root: the data dir holding <tile_id>/ folders (local path or rclone remote:path).
    claim_slot: optional callable, called once a tile is known to need work; False means the limit is reached.
    """
    tile_id = tile["tile_id"]

    tasks: dict[str, Any] = {}
    staging = Path(tempfile.mkdtemp(prefix=f"relabel_{tile_id}_"))
    try:
        if not _dest_file_exists(dest_root, f"{tile_id}/labels/gain_confidence.tif"):
            logger.warning(
                f"{tile_id} | no existing gain_confidence.tif at {dest_root}; skipped"
            )
            return NOT_EXPORTED
        old_meta = _read_metadata(dest_root, tile_id, logger)
        if not force and old_meta.get("label_spec") == spec:
            return UP_TO_DATE
        if claim_slot is not None and not claim_slot():
            return OVER_LIMIT

        # Tile rows derived from the id carry no biome/region/country: take them from the existing metadata.
        if tile.get("biome") in (None, "Unknown"):
            tile = {
                **tile,
                **{
                    k: old_meta[k]
                    for k in ("biome", "region", "country")
                    if old_meta.get(k)
                },
            }

        geom = tile_geom(tile)
        ct = crs_transform(tile)
        _, _, gain_confidence = build_gain_layer(geom, ds)
        full_valid = s2_all_years_valid(geom, settings.years).selfMask().rename("valid")

        tasks = submit_label_exports(geom, ct, full_valid, gain_confidence, tile_id)
        logger.info(f"{tile_id} | relabel: submitted {len(tasks)} export task(s)")
        if not _wait_for_all(tasks, logger, tile_id):
            raise RuntimeError("GEE label export failed")

        # Drive -> local staging (never straight over the old label).
        if not rclone_all_products(
            tile_id, [("labels", "gain_confidence")], str(staging), logger
        ):
            raise RuntimeError(
                "could not fetch the new gain_confidence.tif from Drive "
                "(if the export finished, the new gain layer may be empty everywhere)"
            )
        new_label = staging / tile_id / "labels" / "gain_confidence.tif"
        new_bytes = new_label.read_bytes()
        if not new_bytes:
            raise RuntimeError("new gain_confidence.tif is empty")

        # Metadata is computed from the new label before anything at the destination is touched.
        extra: dict[str, Any] = {
            "relabeled_at": datetime.now(timezone.utc).isoformat(),
            "label_spec": spec,
            "previous_gain_pct": old_meta.get("gain_pct"),
        }
        if old_meta.get("exported_at"):
            extra["exported_at"] = old_meta[
                "exported_at"
            ]  # keep the original export time
        meta_dir = staging / tile_id
        write_tile_metadata(tile, meta_dir, logger, new_bytes, extra=extra)
        new_gain_pct = json.loads((meta_dir / "metadata.json").read_text()).get(
            "gain_pct"
        )

        if not rclone_push(
            str(new_label), f"{dest_root}/{tile_id}/labels/gain_confidence.tif", logger
        ):
            raise RuntimeError("failed to push new gain_confidence.tif")
        # Last, so a tile only counts as relabeled once both files are in place.
        if not rclone_push(
            str(meta_dir / "metadata.json"),
            f"{dest_root}/{tile_id}/metadata.json",
            logger,
        ):
            raise RuntimeError("failed to push metadata.json")

        logger.info(
            f"{tile_id} | relabeled: gain_pct {old_meta.get('gain_pct')} -> {new_gain_pct}"
        )
        return RELABELED

    except Exception as exc:
        logger.error(f"{tile_id} | relabel failed: {type(exc).__name__}: {exc}")
        logger.debug(f"{tile_id} | traceback", exc_info=True)
        for t in tasks.values():
            try:
                t.cancel()
            except Exception:
                pass
        return FAILED
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def run_relabel(
    logger: logging.Logger,
    dest: str | None = None,
    limit: int | None = None,
    tile_id: str | None = None,
    local_output: bool = False,
    force: bool = False,
    workers: int = 4,
) -> None:
    """Relabel every tile folder that exists in the data dir `dest` (local path or rclone remote:path).
    Default dest: the local tile root with --local-output, else HPC_PATH. The registry is not used to pick
    tiles. limit = max tiles actually relabeled this run (up-to-date tiles don't count).
    """
    dest_root = (
        dest or (str(_local_root()) if local_output else settings.hpc_path or "")
    ).rstrip("/")
    if not dest_root:
        raise RuntimeError("no data dir: pass --dest or configure HPC_PATH")
    if ":" in dest_root and not check_hpc_available(dest_root, logger):
        logger.error(f"data dir unreachable: {dest_root}")
        return

    ids = sorted(_list_tile_ids(dest_root))  # raises if it can't be listed
    if tile_id:
        ids = [i for i in ids if i == tile_id]
    logger.info(f"Relabel: {len(ids):,} tile folders found in {dest_root}")

    tiles, unparseable = [], []
    for tid in ids:
        entry = load_registry_entry(tid)  # only for its geometry/attrs; never written
        if not entry or any(k not in entry for k in _TILE_KEYS):
            entry = _tile_from_id(tid)  # exact tile_<xi>_<yi> ids only
        if entry is None:
            unparseable.append(tid)
        else:
            tiles.append(entry)
    if unparseable:
        logger.warning(
            f"{len(unparseable)} folders have an unparseable tile id, skipped: {unparseable[:10]}"
        )
    if not tiles:
        logger.info("Nothing to relabel.")
        return

    spec = label_spec()
    logger.info(
        f"Relabeling up to {len(tiles):,} tiles, {workers} workers, spec={spec}"
    )

    lock = threading.Lock()
    claimed = 0

    def claim_slot() -> bool:
        nonlocal claimed
        with lock:
            if limit is not None and claimed >= limit:
                return False
            claimed += 1
            return True

    ds = Datasets()
    counts: Counter[str] = Counter()
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {
            ex.submit(
                relabel_tile, t, ds, logger, spec, dest_root, force, claim_slot
            ): t["tile_id"]
            for t in tiles
        }
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            counts[status] += 1
            if status == FAILED:
                failed.append(futures[fut])
            if i % 50 == 0:
                logger.info(f"{i}/{len(tiles)} checked: {dict(counts)}")

    logger.info(f"Relabel done: {dict(counts)}")
    if failed:
        logger.warning(f"{len(failed)} failed (re-run to retry): {failed[:20]}")
