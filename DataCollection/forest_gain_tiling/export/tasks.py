from __future__ import annotations

import logging
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ee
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
from export.labels import submit_label_exports
from export.metadata import write_tile_metadata
from export.static import submit_static_exports
from export.year_chunks import expand_product_keys, is_chunked, split_chunk_file
from gee.cleanup import _cleanup_failed_tile
from gee_datasets.registry import Datasets
from labels.gain import build_gain_layer
from registry.store import _get_db, update_tile
from tessera.tessera import (
    TesseraNoDataError,
    TesseraPermanentError,
    download_tessera_until_acquired,
    download_tessera_with_retry,
)
from tiling.grid import crs_transform, tile_geom

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent.parent / ".env")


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
) -> str:
    tile_id = tile["tile_id"]
    geom = tile_geom(tile)
    ct = crs_transform(tile)

    tasks: dict[str, ee.batch.Task] = {}
    output_dir: Path | None = None
    cancel_event = threading.Event()
    t_tessera: threading.Thread | None = None
    rclone_completed = False

    try:
        if local_output:
            output_dir = get_local_output_dir(tile_id)
            dest_root = str(output_dir.parent)
            full_year_root = str(_local_root(season_suffix=False))
        else:
            if not settings.hpc_path:
                raise RuntimeError("HPC_PATH is not configured")
            output_dir = get_local_output_dir(tile_id)
            dest_root = settings.hpc_path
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

        required_product_keys = list(tasks.keys())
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
            write_tile_metadata(tile, output_dir, logger)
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

            write_tile_metadata(tile, output_dir, logger, gain_bytes)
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
