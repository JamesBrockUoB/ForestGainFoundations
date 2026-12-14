from __future__ import annotations

import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ee
import numpy as np
from config import settings
from dotenv import load_dotenv
from enums import TileStatus
from export.aee import submit_aee_exports
from export.composites import s2_all_years_valid, submit_composite_exports
from export.drive import (
    check_hpc_available,
    rclone_all_products,
    rclone_push,
    rclone_read_bytes,
)
from export.ground_truth import (
    gt_label_path,
    list_gt_tile_ids,
    read_gt_gain,
    write_gain_manual,
)
from export.labels import submit_label_exports
from export.metadata import write_tile_metadata
from export.static import submit_static_exports
from export.year_chunks import expand_product_keys, is_chunked, split_chunk_file
from gee.cleanup import _cleanup_failed_tile
from gee_datasets.registry import Datasets
from labels.gain import build_gain_layer
from registry.store import _get_db, load_registry_entry
from registry.store import update_tile as _registry_update_tile
from tessera.tessera import (
    TesseraNoDataError,
    TesseraPermanentError,
    download_tessera_until_acquired,
    download_tessera_with_retry,
)
from tiling.grid import crs_transform, footprint_bounds_lonlat, tile_geom

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent.parent / ".env")


# Validation (manual ground-truth) exports must never touch the registry or the training tiles.
_no_registry = threading.local()


def update_tile(*args: Any, **kwargs: Any) -> None:
    if getattr(_no_registry, "on", False):
        return
    _registry_update_tile(*args, **kwargs)


def _val_local_root() -> Path:
    return settings.data_dir / (
        os.getenv("VAL_LOCAL_OUTPUT_DIR", "val_tiles") + settings.stream_suffix
    )


def _val_dest(out_dir: str | None) -> str:
    """Where validation tiles go: --out-dir, else <HPC_REMOTE>/holdout_tiles_leaf_on (the training --holdout_dir default)."""
    p = out_dir or f"{settings.hpc_remote}/holdout_tiles_{settings.stream_suffix}"
    if settings.hpc_path and p.rstrip("/") == str(settings.hpc_path).rstrip("/"):
        raise RuntimeError(
            "validation out-dir must differ from the training tile destination"
        )
    return p


def _default_train_dirs() -> list[str]:
    """<HPC_REMOTE>/<DRIVE_FOLDER>, plus the current stream's training folder if it differs."""
    dirs = [f"{settings.hpc_remote}/{settings.base_drive_folder}"]
    if settings.hpc_path:
        dirs.append(str(settings.hpc_path))
    return list(dict.fromkeys(d.rstrip("/") for d in dirs))


def _local_root(season_suffix: bool = True) -> Path:
    """Root folder for local tile outputs. leaf_on runs get their own sibling folder
    (<LOCAL_OUTPUT_DIR>_leaf_on) so they never mix with full-year tiles."""
    name = os.getenv("LOCAL_OUTPUT_DIR", "test_tiles")
    if season_suffix:
        name += settings.stream_suffix
    return settings.data_dir / name


def get_local_output_dir(tile_id: str) -> Path:
    return _local_root() / tile_id


def _remove_empty_dirs(root: Path) -> None:
    """Delete empty folders under root, then root itself if empty. Files are kept."""
    if not root.is_dir():
        return
    for dirpath, _, _ in os.walk(root, topdown=False):
        try:
            os.rmdir(dirpath)  # only succeeds on an empty folder
        except OSError:
            pass


def get_tessera_scratch_dir() -> Path:
    return settings.data_dir / "tessera_scratch"


def _scratch_tmp_dir() -> Path:
    return settings.data_dir / "tmp_scratch"


def clear_scratch_tmp() -> None:
    """Empty the pipeline's temp folder (Python's tempfile and rclone write here, see use_scratch_tmp)."""
    d = _scratch_tmp_dir()
    if not d.exists():
        return
    for p in d.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def use_scratch_tmp() -> None:
    """Send every temp file this process (and its rclone children) creates to data_dir/tmp_scratch instead of the
    macOS temp folder, which is never cleaned while the Mac stays on and fills 'System Data'. The folder is
    emptied now (leftovers of a killed run) and after every tile. Run one pipeline at a time.
    """
    d = _scratch_tmp_dir()
    d.mkdir(parents=True, exist_ok=True)
    clear_scratch_tmp()
    os.environ["TMPDIR"] = str(d)
    tempfile.tempdir = str(d)


def _wait_for_all(
    tasks: dict[str, ee.batch.Task],
    logger: logging.Logger,
    tile_id: str,
    submitted_times: dict[str, float] | None = None,
    poll_interval: float | None = None,
    cancel_event: threading.Event | None = None,
) -> bool:
    if poll_interval is None:
        poll_interval = settings.poll_interval

    pending = dict(tasks)
    first_running: dict[str, float] = {}
    completed_at: dict[str, float] = {}

    if submitted_times is None:
        submitted_times = {k: time.time() for k in tasks.keys()}

    while pending:
        if cancel_event is not None and cancel_event.is_set():
            logger.warning(
                f"{tile_id} | cancellation requested; cancelling GEE exports"
            )
            for task in pending.values():
                try:
                    task.cancel()
                except Exception:
                    pass
            return False

        for key, task in list(pending.items()):
            try:
                status = task.status()
            except Exception:
                status = {}
            state = status.get("state")

            if state and state not in ("READY", "PENDING") and key not in first_running:
                first_running[key] = time.time()
                qtime = first_running[key] - submitted_times.get(
                    key, first_running[key]
                )
                logger.info(f"{tile_id} | {key} started (queue {qtime:.1f}s)")

            if state == "COMPLETED":
                end = time.time()
                start = first_running.get(key, submitted_times.get(key, end))
                runt = end - start
                qtime = start - submitted_times.get(key, start)
                total = end - submitted_times.get(key, end)
                logger.info(
                    f"{tile_id} | {key} completed (queue {qtime:.1f}s, run {runt:.1f}s, total {total:.1f}s)"
                )
                completed_at[key] = end
                del pending[key]

            elif state in ("FAILED", "CANCELLED", "CANCEL_REQUESTED"):
                err = status.get("error_message", "unknown")
                logger.error(f"{tile_id} | export failed: {key} — {err}")
                for other_key, other_task in pending.items():
                    if other_key != key:
                        try:
                            other_task.cancel()
                        except Exception:
                            pass
                return False

        if pending:
            time.sleep(poll_interval)

    if submitted_times and completed_at:
        first_submit = min(submitted_times.values())
        last_complete = max(completed_at.values())
        logger.info(
            f"{tile_id} | all exports finished (wall {(last_complete - first_submit):.1f}s)"
        )

    return True


def _dest_file_exists(dest_root: str, rel_path: str, retries: int = 4) -> bool:
    """True/False only when rclone gave a real answer. A dropped connection is retried and then raises,
    so it can never be mistaken for 'file missing'."""
    full_path = f"{dest_root}/{rel_path}"

    if ":" not in dest_root:
        return Path(full_path).exists()

    parent, filename = full_path.rsplit("/", 1)
    for attempt in range(retries):
        result = subprocess.run(
            ["rclone", "lsf", parent], capture_output=True, text=True
        )
        if result.returncode == 0:
            return filename in result.stdout.splitlines()
        if result.returncode == 3:  # rclone: directory not found
            return False
        time.sleep(2**attempt)
    raise RuntimeError(f"could not list {parent}: {result.stderr.strip()[:200]}")


def _verify_tile_outputs(
    tile_id: str,
    dest_root: str,
    gee_product_keys: list[str],
    years: list[int] | None = None,
) -> list[str]:
    """Return missing outputs. `years` restricts which TESSERA years are
    required (default: all settings.years)."""
    missing: list[str] = []

    for key in gee_product_keys:
        category, name = key.split("/", 1)
        rel_path = f"{tile_id}/{category}/{name}.tif"
        if not _dest_file_exists(dest_root, rel_path):
            missing.append(key)

    for year in settings.years if years is None else years:
        rel_path = f"{tile_id}/embeddings/tessera_{year}.tif"
        if not _dest_file_exists(dest_root, rel_path):
            missing.append(f"embeddings/tessera_{year}")

    return missing


def _full_year_tile_id(tile: dict[str, Any]) -> str:
    """The legacy tile ID covering the exact same projected grid cell."""
    return f"tile_{tile['xi']}_{tile['yi']}"


def _copy_embedding_file(
    source: str, destination: Path, logger: logging.Logger
) -> bool:
    """Copy one cached embedding to the local staging directory without
    altering the full-year source."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if ":" not in source:
        try:
            shutil.copy2(source, destination)
            return destination.is_file() and destination.stat().st_size > 0
        except OSError as exc:
            logger.warning(f"cached embedding copy failed: {source}: {exc}")
            return False

    result = subprocess.run(
        ["rclone", "copyto", "--size-only", source, str(destination)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning(
            f"cached embedding copy failed: {source}: {result.stderr.strip()[:300]}"
        )
        return False
    return destination.is_file() and destination.stat().st_size > 0


def _reuse_full_year_embeddings(
    tile: dict[str, Any],
    source_root: str,  # root holding the full-year tiles (NOT the leaf_on output root)
    output_dir: Path,
    logger: logging.Logger,
) -> tuple[bool, list[int]]:
    """Stage annual AEE/TESSERA products from the matching full-year tile.

    Public AEE and TESSERA products are annual, so they are identical inputs
    for the full-year and leaf-on Sentinel streams.  Reuse is intentionally
    best-effort: any unavailable source falls back to the normal exporter.
    """
    if settings.imagery_season != "leaf_on" or not settings.reuse_full_year_embeddings:
        return False, []

    source_tile_id = _full_year_tile_id(tile)
    embeddings_dir = output_dir / "embeddings"
    aee_names = [f"aee_{year}.tif" for year in settings.years]
    tessera_names = {year: f"tessera_{year}.tif" for year in settings.years}

    def source_path(name: str) -> str:
        return f"{source_root}/{source_tile_id}/embeddings/{name}"

    try:
        aee_available = all(
            _dest_file_exists(source_root, f"{source_tile_id}/embeddings/{name}")
            for name in aee_names
        )
    except Exception as exc:
        logger.warning(
            f"{tile['tile_id']} | could not check full-year AEE cache: {exc}"
        )
        aee_available = False

    reused_aee = False
    if aee_available:
        copied = [
            _copy_embedding_file(source_path(name), embeddings_dir / name, logger)
            for name in aee_names
        ]
        reused_aee = all(copied)
        if not reused_aee:
            for name in aee_names:
                (embeddings_dir / name).unlink(missing_ok=True)
            logger.warning(
                f"{tile['tile_id']} | full-year AEE copy incomplete; exporting AEE normally"
            )

    reused_tessera_years: list[int] = []
    for year, name in tessera_names.items():
        try:
            available = _dest_file_exists(
                source_root, f"{source_tile_id}/embeddings/{name}"
            )
        except Exception as exc:
            logger.warning(
                f"{tile['tile_id']} | could not check full-year TESSERA {year}: {exc}"
            )
            continue
        if available and _copy_embedding_file(
            source_path(name), embeddings_dir / name, logger
        ):
            reused_tessera_years.append(year)

    if reused_aee or reused_tessera_years:
        logger.info(
            f"{tile['tile_id']} | reused full-year embeddings from {source_tile_id}: "
            f"AEE={'all years' if reused_aee else 'none'}, "
            f"TESSERA={reused_tessera_years or 'none'}"
        )
    return reused_aee, reused_tessera_years


def process_tile(
    tile: dict[str, Any],
    ds: Datasets,
    logger: logging.Logger,
    local_output: bool = False,
    gt_labels_dir: Path | None = None,
    val_dest: str | None = None,
) -> str:
    tile_id = tile["tile_id"]
    geom = tile_geom(tile)
    ct = crs_transform(tile)

    # gt_labels_dir set = validation tile: a normal tile (weak labels/gain_confidence.tif from GEE) plus
    # labels/gain_manual.tif from the manual label; output goes to a separate root; the registry is untouched.
    validation = gt_labels_dir is not None
    gt_gain = None
    meta_extra = None
    if validation:
        gt_file = gt_label_path(gt_labels_dir, tile_id)
        gt_gain = read_gt_gain(gt_file, tile)  # fails before anything is submitted
        meta_extra = {
            "has_manual_label": True,
            "manual_label_file": str(gt_file),
            "manual_gain_pct": float(gt_gain.mean()) * 100,
        }
    _no_registry.on = validation

    tasks: dict[str, ee.batch.Task] = {}
    output_dir: Path | None = None
    cancel_event = threading.Event()
    t_tessera: threading.Thread | None = None
    rclone_completed = False

    try:
        output_dir = (
            _val_local_root() / tile_id if validation else get_local_output_dir(tile_id)
        )
        if local_output:
            dest_root = str(output_dir.parent)
            full_year_root = str(_local_root(season_suffix=False))
        else:
            if not settings.hpc_path:
                raise RuntimeError("HPC_PATH is not configured")
            dest_root = val_dest if validation else settings.hpc_path
            if validation and not val_dest:
                raise RuntimeError("validation export needs val_dest")
            if (
                validation
                and ":" not in dest_root
                and Path(dest_root).resolve() == output_dir.parent.resolve()
            ):
                raise RuntimeError(
                    "staging folder equals the destination; set VAL_LOCAL_OUTPUT_DIR to something else"
                )
            full_year_root = f"{settings.hpc_remote}/{settings.base_drive_folder}"

        reused_aee, reused_tessera_years = _reuse_full_year_embeddings(
            tile, full_year_root, output_dir, logger
        )

        _, _, gain_confidence = build_gain_layer(geom, ds)
        full_valid = s2_all_years_valid(geom, settings.years).selfMask().rename("valid")

        tasks.update(submit_composite_exports(geom, ct, full_valid, tile_id))
        tasks.update(submit_static_exports(geom, ct, full_valid, tile_id))
        tasks.update(
            submit_label_exports(geom, ct, full_valid, gain_confidence, tile_id)
        )
        if not reused_aee:
            tasks.update(submit_aee_exports(geom, ct, tile_id))

        submitted_times = {k: time.time() for k in tasks.keys()}

        update_tile(
            tile_id,
            status=TileStatus.SUBMITTED,
            gee_task_id=",".join(t.id for t in tasks.values()),
            submitted_at=datetime.now(timezone.utc).isoformat(),
        )
        logger.info(f"{tile_id} | submitted {len(tasks)} export tasks")

        tessera_years_to_fetch = [
            year for year in settings.years if year not in reused_tessera_years
        ]
        tessera_scratch = None if local_output else get_tessera_scratch_dir()
        tessera_target_dir = output_dir if local_output else tessera_scratch

        tessera_error: list[BaseException] = []

        def _run_tessera() -> None:
            try:
                if tessera_scratch is not None:
                    if tessera_scratch.exists():
                        shutil.rmtree(tessera_scratch)

                    tessera_scratch.mkdir(parents=True, exist_ok=True)

                try:
                    download_tessera_with_retry(
                        tile,
                        tessera_target_dir,
                        logger,
                        cancel_event,
                        years=tessera_years_to_fetch,
                    )
                except TesseraPermanentError as exc:
                    # Already logged (one line) by the TESSERA layer. The tile can
                    # never complete, so stop the GEE wait immediately instead of
                    # polling exports that will be thrown away.
                    tessera_error.append(exc)
                    cancel_event.set()
                except Exception as exc:
                    tessera_error.append(exc)
                    logger.error(
                        f"{tile_id} | TESSERA fetch failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    logger.debug(f"{tile_id} | TESSERA traceback", exc_info=True)

                if tessera_scratch is not None:
                    scratch_tessera_dir = tessera_scratch / "embeddings"

                    if scratch_tessera_dir.exists():
                        final_tessera_dir = output_dir / "embeddings"
                        final_tessera_dir.mkdir(parents=True, exist_ok=True)

                        for tif in scratch_tessera_dir.glob("tessera_*.tif"):
                            shutil.move(
                                str(tif),
                                str(final_tessera_dir / tif.name),
                            )

            finally:
                # Whatever temp folders the tile's downloads created are no longer needed (only once TESSERA has stopped).
                if t_tessera is None or not t_tessera.is_alive():
                    clear_scratch_tmp()
                    if output_dir is not None:
                        _remove_empty_dirs(output_dir)

        if tessera_years_to_fetch:
            t_tessera = threading.Thread(target=_run_tessera)
            t_tessera.start()

        if not _wait_for_all(
            tasks,
            logger,
            tile_id,
            submitted_times=submitted_times,
            cancel_event=cancel_event,
        ):
            # Surface the real reason if TESSERA is what killed the wait.
            if t_tessera is not None:
                t_tessera.join()
            if tessera_error:
                raise tessera_error[0]
            raise RuntimeError(
                "one or more GEE export tasks failed or processing was cancelled"
            )

        logger.info(f"{tile_id} | all exports complete")

        logger.info(f"{tile_id} | rcloning data")
        products = [tuple(key.split("/", 1)) for key in tasks.keys()]
        bundled = [p for p in products if is_chunked(p[1])]
        direct = [p for p in products if not is_chunked(p[1])]

        rclone_ok = rclone_all_products(tile_id, direct, dest_root, logger)
        if rclone_ok:
            # Bundles land in the local output_dir so they can be split. In
            # local_output mode dest_root already is output_dir.parent.
            rclone_ok = rclone_all_products(
                tile_id, bundled, str(output_dir.parent), logger
            )
        rclone_completed = rclone_ok

        if t_tessera is not None:
            t_tessera.join()

        if tessera_error:
            raise tessera_error[0]

        if not rclone_ok:
            logger.error(
                f"{tile_id} | rclone transfer failed; preserving local outputs for retry"
            )
            update_tile(
                tile_id,
                status=TileStatus.FAILED,
                error="rclone transfer failed; local outputs preserved",
            )
            return str(TileStatus.FAILED)

        # TESSERA is best-effort: work out which years actually exist locally.
        missing_years = [
            y
            for y in settings.years
            if not (output_dir / "embeddings" / f"tessera_{y}.tif").exists()
        ]
        present_years = [y for y in settings.years if y not in missing_years]
        if missing_years:
            logger.warning(
                f"{tile_id} | TESSERA missing years {missing_years}; "
                f"continuing so everything else is preserved"
            )

        split_outputs: list[tuple[str, Path]] = []
        for category, name in bundled:
            split_outputs.extend(
                (category, path)
                for path in split_chunk_file(
                    output_dir / category / f"{name}.tif", logger
                )
            )

        if not local_output:
            for category in sorted({c for c, _ in bundled if c != "embeddings"}):
                if not rclone_push(
                    str(output_dir / category),
                    f"{dest_root}/{tile_id}/{category}",
                    logger,
                ):
                    raise RuntimeError(f"failed to push split {category} files")

            # Push split AEE products and available TESSERA embeddings together.
            # This needs one rclone/SFTP process rather than one connection per
            # AEE year, and avoids accidentally excluding split AEE files.
            if (
                reused_aee
                or present_years
                or any(category == "embeddings" for category, _ in split_outputs)
            ):
                if not rclone_push(
                    str(output_dir / "embeddings"),
                    f"{dest_root}/{tile_id}/embeddings",
                    logger,
                ):
                    raise RuntimeError("failed to push embeddings")

        if validation:
            gt_out = output_dir / "labels" / "gain_manual.tif"
            weak_bytes = (
                (output_dir / "labels" / "gain_confidence.tif").read_bytes()
                if local_output
                else rclone_read_bytes(
                    f"{dest_root}/{tile_id}/labels/gain_confidence.tif", logger
                )
            )
            if weak_bytes is None:
                raise RuntimeError("could not read the weak gain_confidence.tif")
            write_gain_manual(gt_gain, tile, gt_out, weak_bytes)
            if not local_output and not rclone_push(
                str(gt_out), f"{dest_root}/{tile_id}/labels/gain_manual.tif", logger
            ):
                raise RuntimeError("failed to push gain_manual.tif")

        required_product_keys = list(tasks.keys())
        if validation:
            required_product_keys.append("labels/gain_manual")
        if reused_aee:
            required_product_keys.extend(
                f"embeddings/aee_{year}" for year in settings.years
            )
        missing = _verify_tile_outputs(
            tile_id,
            dest_root,
            expand_product_keys(required_product_keys),
            years=present_years,
        )
        if missing:
            raise RuntimeError(f"missing outputs after processing: {missing}")

        logger.info(f"{tile_id} | rcloning complete")

        if local_output:
            write_tile_metadata(tile, output_dir, logger, extra=meta_extra)
        else:
            remote_labels_dir = f"{dest_root}/{tile_id}/labels"
            gain_bytes = rclone_read_bytes(
                f"{remote_labels_dir}/gain_confidence.tif", logger
            )
            if gain_bytes is None:
                raise RuntimeError(
                    f"{tile_id} | could not read gain_confidence.tif from "
                    f"{dest_root} for metadata computation"
                )

            write_tile_metadata(tile, output_dir, logger, gain_bytes, extra=meta_extra)
            if not rclone_push(
                str(output_dir / "metadata.json"),
                f"{dest_root}/{tile_id}/metadata.json",
                logger,
            ):
                raise RuntimeError("failed to push metadata.json to destination")

            try:
                shutil.rmtree(output_dir)
            except OSError as exc:
                logger.warning(
                    f"{tile_id} | failed to remove local output dir {output_dir}: {exc}"
                )

        if missing_years:
            update_tile(
                tile_id,
                status=TileStatus.TESSERA_MISSING,
                error="tessera missing years: " + ",".join(map(str, missing_years)),
            )
            logger.warning(f"{tile_id} | done except TESSERA {missing_years}")
            return str(TileStatus.TESSERA_MISSING)

        update_tile(
            tile_id,
            status=TileStatus.COMPLETE,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        logger.info(f"{tile_id} | complete")
        return str(TileStatus.COMPLETE)

    except TesseraPermanentError as exc:
        if validation:
            return _abort_validation_tile(
                tile_id,
                f"TESSERA unreadable: {exc}",
                logger,
                tasks,
                output_dir,
                t_tessera,
                cancel_event,
            )
        # Bad upstream data: retrying cannot help, so reject and move on.
        return _cleanup_failed_tile(
            tile_id=tile_id,
            reason=f"rejected, TESSERA unreadable: {exc}",
            logger=logger,
            tasks=tasks,
            output_dir=output_dir,
            embeddings_thread=t_tessera,
            cancel_event=cancel_event,
            drive_already_cleared=rclone_completed,
            status=TileStatus.REJECTED,
            rejection_reason="tessera_unreadable",
        )

    except Exception as exc:
        logger.debug(f"{tile_id} | traceback", exc_info=True)
        if validation:
            return _abort_validation_tile(
                tile_id,
                f"{type(exc).__name__}: {exc}",
                logger,
                tasks,
                output_dir,
                t_tessera,
                cancel_event,
            )
        return _cleanup_failed_tile(
            tile_id=tile_id,
            reason=f"processing failed: {type(exc).__name__}: {exc}",
            logger=logger,
            tasks=tasks,
            output_dir=output_dir,
            embeddings_thread=t_tessera,
            cancel_event=cancel_event,
            drive_already_cleared=rclone_completed,
        )

    finally:
        # Whatever temp folders the tile's downloads created are no longer needed (only once TESSERA has stopped).
        if t_tessera is None or not t_tessera.is_alive():
            clear_scratch_tmp()
        _no_registry.on = False


def _abort_validation_tile(
    tile_id: str,
    reason: str,
    logger: logging.Logger,
    tasks: dict[str, ee.batch.Task],
    output_dir: Path | None,
    tessera_thread: threading.Thread | None,
    cancel_event: threading.Event,
) -> str:
    """Failure path for validation tiles: stop work and delete local partials, but leave
    the registry alone (the shared cleanup would flag/reject the training registry entry).
    """
    logger.error(f"{tile_id} | validation export failed: {reason}")
    cancel_event.set()
    for task in tasks.values():
        try:
            task.cancel()
        except Exception:
            pass
    if tessera_thread is not None:
        tessera_thread.join()
    if output_dir is not None:
        shutil.rmtree(output_dir, ignore_errors=True)
    return str(TileStatus.FAILED)


_TILE_KEYS = (
    "tile_id",
    "xi",
    "yi",
    "x_min_m",
    "y_min_m",
    "x_max_m",
    "y_max_m",
    "min_lon",
    "min_lat",
    "max_lon",
    "max_lat",
)


# Matches both tile_<xi>_<yi> and suffixed ids (e.g. other imagery streams).
_TILE_ID_RE = re.compile(r"^tile_(-?\d+)_(-?\d+)")


def _list_tile_ids(root: str) -> set[str]:
    """Tile folder names under a local or rclone directory. Raises if it can't be listed."""
    if ":" in root:
        result = subprocess.run(
            ["rclone", "lsf", "--dirs-only", root], capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"could not list {root}: {result.stderr.strip()[:200]}")
        names = [n.rstrip("/") for n in result.stdout.splitlines()]
    else:
        names = [p.name for p in Path(root).iterdir() if p.is_dir()]
    return {n for n in names if _TILE_ID_RE.match(n)}


def _training_tiles(
    train_dirs: list[str], ignore: set[str], entries: list[dict]
) -> list[dict]:
    """Bounds of every tile folder in train_dirs, derived from the grid index in its name."""
    ids: set[str] = set()
    for root in train_dirs:
        found = _list_tile_ids(root)
        if not found:  # almost certainly the wrong path, so don't pass the check
            raise RuntimeError(f"no tile folders found in {root}")
        ids |= found

    ref = entries[0]
    width = ref["x_max_m"] - ref["x_min_m"]
    height = ref["y_max_m"] - ref["y_min_m"]

    def origin(xi: int, yi: int) -> tuple[float, float]:
        return (
            ref["x_min_m"] + (xi - int(ref["xi"])) * width,
            ref["y_min_m"] + (yi - int(ref["yi"])) * height,
        )

    # Confirm the regular-grid assumption on the rows we do have.
    for e in entries:
        x, y = origin(int(e["xi"]), int(e["yi"]))
        if abs(x - e["x_min_m"]) > 0.01 or abs(y - e["y_min_m"]) > 0.01:
            raise RuntimeError(f"{e['tile_id']} does not fit a regular grid")

    rows = []
    for tid in sorted(ids - ignore):
        x, y = origin(*map(int, _TILE_ID_RE.match(tid).groups()))
        # 1 cm inset so float error can't make touching neighbours "overlap"
        rows.append(
            {
                "tile_id": tid,
                "x_min_m": x + 0.01,
                "y_min_m": y + 0.01,
                "x_max_m": x + width - 0.01,
                "y_max_m": y + height - 0.01,
            }
        )
    return rows


def _tile_from_id(tile_id: str) -> dict | None:
    """Build a tile row from the id alone, exactly as tiling.grid.build_grid would (x_min = xi * tile_size_m).
    Used for ground-truth tiles that are not in the registry, e.g. tiles from AOIs the main pipeline rejected.
    These rows are never written to the registry."""
    m = _TILE_ID_RE.match(tile_id)
    if not m or m.group(0) != tile_id:
        return None
    xi, yi = int(m.group(1)), int(m.group(2))
    sz = settings.tile_size_m
    x0, y0 = float(xi * sz), float(yi * sz)
    min_lon, min_lat, max_lon, max_lat = footprint_bounds_lonlat(
        x0, y0, x0 + sz, y0 + sz
    )
    return {
        "tile_id": tile_id,
        "xi": xi,
        "yi": yi,
        "x_min_m": x0,
        "y_min_m": y0,
        "x_max_m": x0 + sz,
        "y_max_m": y0 + sz,
        "min_lon": min_lon,
        "min_lat": min_lat,
        "max_lon": max_lon,
        "max_lat": max_lat,
        "biome": "Unknown",
        "region": "Unknown",
        "country": "Unknown",
        "aoi_ids": [],
        "status": "validation_only",
        "gee_task_id": None,
        "submitted_at": None,
        "completed_at": None,
        "rejection_reason": None,
        "error": None,
    }


def find_training_overlaps(
    entries: list[dict], train: list[dict], buffer_m: float = 0.0
) -> dict[str, list[str]]:
    """{ground-truth tile id: ids of training tiles whose bounds intersect it, grown by buffer_m on every side}.
    buffer_m=0 flags the same cell or real overlap only; touching edges count only with buffer_m > 0
    (2560 m also catches the 8 neighbouring cells)."""
    if not train:
        return {}
    b = np.array(
        [[r["x_min_m"], r["y_min_m"], r["x_max_m"], r["y_max_m"]] for r in train],
        dtype=float,
    )
    ids = [r["tile_id"] for r in train]
    out: dict[str, list[str]] = {}
    for e in entries:
        hit = (
            (b[:, 0] < e["x_max_m"] + buffer_m)
            & (b[:, 2] > e["x_min_m"] - buffer_m)
            & (b[:, 1] < e["y_max_m"] + buffer_m)
            & (b[:, 3] > e["y_min_m"] - buffer_m)
        )
        if hit.any():
            out[e["tile_id"]] = [ids[i] for i in np.flatnonzero(hit)]
    return out


def run_validation(
    labels_dir: Path,
    logger: logging.Logger,
    local_output: bool = False,
    tile_id: str | None = None,
    limit: int | None = None,
    force: bool = False,
    out_dir: str | None = None,
    buffer_m: float = 0.0,
    skip_overlapping: bool = False,
    allow_overlap: bool = False,
    ignore_ids: str | None = None,
    train_dirs: list[str] | None = None,
) -> None:
    """Export a validation tile for every <tile_id>.tif in labels_dir: a normal tile (weak labels/gain_confidence.tif)
    plus labels/gain_manual.tif holding the manual label."""
    ids = list_gt_tile_ids(labels_dir)
    if tile_id:
        ids = [i for i in ids if i == tile_id]
    if limit:
        ids = ids[:limit]
    if not ids:
        logger.error(f"No label tifs found in {labels_dir}")
        return

    if local_output:
        dest_root = str(_val_local_root())
    else:
        dest_root = _val_dest(out_dir)
        logger.info(f"Validation tiles -> {dest_root}")
        if not check_hpc_available(dest_root, logger):
            logger.error(f"HPC destination unreachable: {dest_root}")
            return

    entries, unknown, from_grid = [], [], []
    for tid in ids:
        entry = load_registry_entry(tid)
        if not entry or any(k not in entry for k in _TILE_KEYS):
            # not in the registry (e.g. its AOI was rejected by the main pipeline): derive it from the grid
            entry = _tile_from_id(tid)
            if entry is not None:
                from_grid.append(tid)
        if entry is None:
            unknown.append(tid)
        else:
            entries.append(entry)
    if from_grid:
        logger.info(
            f"{len(from_grid)} labels are not in the registry; tile rows derived from the tile id "
            f"(registry untouched): {from_grid[:10]}"
        )

    # Leakage guard: manual (holdout) tiles must not overlap tiles in the training directories.
    if not allow_overlap and entries:
        train_dirs = train_dirs or _default_train_dirs()
        if dest_root.rstrip("/") in {d.rstrip("/") for d in train_dirs}:
            raise RuntimeError("validation destination is a training directory")
        logger.info(f"Overlap check against: {', '.join(train_dirs)}")
        ignore = set(Path(ignore_ids).read_text().split()) if ignore_ids else set()
        ignore = {i.rstrip("/") for i in ignore}  # tolerate `rclone lsf` output
        train = _training_tiles(train_dirs, ignore, entries)
        overlaps = find_training_overlaps(entries, train, buffer_m)
        if overlaps:
            for tid, hits in sorted(overlaps.items()):
                logger.error(
                    f"{tid} overlaps training tiles {hits[:5]}{' ...' if len(hits) > 5 else ''}"
                )
            if not skip_overlapping:
                logger.error(
                    f"{len(overlaps)} of {len(entries)} ground-truth tiles overlap exported training tiles "
                    f"(buffer {buffer_m:g} m, {len(train):,} training tiles checked). Nothing exported. "
                    f"--skip-overlapping exports the rest; --allow-overlap disables this check."
                )
                return
            entries = [e for e in entries if e["tile_id"] not in overlaps]
            logger.warning(f"Skipping {len(overlaps)} overlapping tiles")
        else:
            logger.info(
                f"Overlap check passed: {len(entries)} ground-truth tiles clear of "
                f"{len(train):,} training tiles (buffer {buffer_m:g} m)"
            )

    tiles, done, stale = [], [], []
    for entry in entries:
        tid = entry["tile_id"]
        if not force and _dest_file_exists(dest_root, f"{tid}/metadata.json"):
            if _dest_file_exists(dest_root, f"{tid}/labels/gain_manual.tif"):
                done.append(tid)
            else:
                stale.append(tid)
        else:
            tiles.append(entry)
    if unknown:
        logger.warning(
            f"{len(unknown)} labels have an unparseable tile id (expected tile_<xi>_<yi>), skipped: {unknown[:10]}"
        )
    if stale:
        logger.warning(
            f"{len(stale)} tiles already exist at the destination WITHOUT gain_manual.tif (old export?), "
            f"skipped. Delete them or use --force to re-export: {stale[:10]}"
        )
    if done:
        logger.info(
            f"{len(done)} validation tiles already exported, skipped (--force to redo)"
        )
    if not tiles:
        logger.info("Nothing to export.")
        return

    ds = Datasets()
    failed = []
    for i, tile in enumerate(tiles, 1):
        logger.info(f"Validation tile {i}/{len(tiles)}: {tile['tile_id']}")
        try:
            status = process_tile(
                tile,
                ds,
                logger,
                local_output,
                gt_labels_dir=labels_dir,
                val_dest=dest_root,
            )
        except (
            Exception
        ) as exc:  # bad label file etc.: raised before any export started
            logger.error(f"{tile['tile_id']} | skipped: {type(exc).__name__}: {exc}")
            status = str(TileStatus.FAILED)
        if status not in (str(TileStatus.COMPLETE), str(TileStatus.TESSERA_MISSING)):
            failed.append(tile["tile_id"])
        time.sleep(0.2)
    logger.info(
        f"Validation export done: {len(tiles) - len(failed)} ok, {len(failed)} failed {failed}"
    )


def run_local(
    candidates: list[dict],
    ds: Datasets,
    logger: logging.Logger,
    local_output: bool = False,
) -> None:
    if not local_output:
        if not settings.hpc_path:
            raise RuntimeError("HPC_PATH is not configured")
        if not check_hpc_available(settings.hpc_path, logger):
            logger.error(f"HPC destination unreachable: {settings.hpc_path}")
            return

    total = len(candidates)
    for i, tile in enumerate(candidates, 1):
        logger.info(f"Tile {i}/{total}: {tile['tile_id']}")
        process_tile(tile, ds, logger, local_output)
        time.sleep(0.2)


def run_hpc(
    candidates: list[dict],
    logger: logging.Logger,
) -> None:
    if not settings.hpc_path:
        raise RuntimeError("HPC_PATH is not configured")
    if not check_hpc_available(settings.hpc_path, logger):
        logger.error(f"HPC destination unreachable: {settings.hpc_path}")
        return

    ds = Datasets()
    total = len(candidates)
    start = time.time()

    from registry.store import _get_db, load_registry_entry

    db = _get_db()

    for i, tile in enumerate(candidates, 1):
        tile_id = tile["tile_id"]

        for attempt in range(8):
            status = process_tile(tile, ds, logger, local_output=False)
            if status != str(TileStatus.FAILED):
                break

            entry = load_registry_entry(tile_id)
            error = entry.get("error", "") if entry else ""

            if any(
                k in error.lower() for k in ("429", "quota", "concurrent", "memory")
            ):
                wait = 2**attempt + random.uniform(0, 2)
                logger.warning(f"{tile_id} retry {attempt + 1}/8 in {wait:.1f}s")
                time.sleep(wait)
            else:
                break

        if i % 20 == 0:
            elapsed = (time.time() - start) / 60
            rate = i / elapsed if elapsed else 0
            counts = db.status_counts()
            logger.info(
                f"{i}/{total} "
                f"complete={counts.get(str(TileStatus.COMPLETE),0)} "
                f"tessera_missing={counts.get(str(TileStatus.TESSERA_MISSING),0)} "
                f"failed={counts.get(str(TileStatus.FAILED),0)} "
                f"{rate:.1f} tiles/min"
            )

        time.sleep(0.2)


def retry_tessera_missing(
    logger: logging.Logger,
    limit: int | None = None,
    tile_id: str | None = None,
    local_output: bool = False,
) -> None:
    if not local_output:
        if not settings.hpc_path:
            raise RuntimeError("HPC_PATH is not configured")
        if not check_hpc_available(settings.hpc_path, logger):
            logger.error(f"HPC destination unreachable: {settings.hpc_path}")
            return

    tiles = _get_db().list_tiles(status=str(TileStatus.TESSERA_MISSING))
    if tile_id:
        tiles = [t for t in tiles if t["tile_id"] == tile_id]
    if limit:
        tiles = tiles[:limit]
    logger.info(f"Retrying TESSERA for {len(tiles):,} tiles")

    for i, tile in enumerate(tiles, 1):
        tid = tile["tile_id"]
        dest_root = (
            str(get_local_output_dir(tid).parent) if local_output else settings.hpc_path
        )

        def _missing() -> list[int]:
            return [
                y
                for y in settings.years
                if not _dest_file_exists(dest_root, f"{tid}/embeddings/tessera_{y}.tif")
            ]

        missing_years = _missing()
        logger.info(f"Tile {i}/{len(tiles)}: {tid} missing {missing_years}")

        if missing_years:
            scratch = Path(tempfile.mkdtemp(prefix=f"tessera_retry_{tid}_"))
            try:
                target = get_local_output_dir(tid) if local_output else scratch
                download_tessera_until_acquired(
                    tile, target, logger, years=missing_years
                )
                if not local_output:
                    emb = scratch / "embeddings"
                    for y in missing_years:
                        f = emb / f"tessera_{y}.tif"
                        if f.exists() and not rclone_push(
                            str(f), f"{dest_root}/{tid}/embeddings/{f.name}", logger
                        ):
                            logger.error(f"{tid} | push of tessera_{y} failed")
            except TesseraNoDataError as exc:
                logger.error(f"{tid} | no TESSERA coverage, not retrying: {exc}")
            except Exception as exc:
                logger.error(
                    f"{tid} | TESSERA retry crashed: {type(exc).__name__}: {exc}"
                )
                logger.debug(f"{tid} | traceback", exc_info=True)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

            missing_years = _missing()

        if missing_years:
            update_tile(
                tid, error="tessera missing years: " + ",".join(map(str, missing_years))
            )
            logger.warning(f"{tid} | still missing {missing_years}")
        else:
            update_tile(
                tid,
                status=TileStatus.COMPLETE,
                error=None,
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
            logger.info(f"{tid} | complete")

        time.sleep(0.2)
