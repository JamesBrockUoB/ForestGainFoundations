"""Manually labelled ground-truth masks (from the labelling app) -> labels/gain_manual.tif."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from config import settings
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from tiling.grid import crs_transform


def gt_label_path(labels_dir: Path, tile_id: str) -> Path:
    return Path(labels_dir) / f"{tile_id}.tif"


def list_gt_tile_ids(labels_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(labels_dir).glob("*.tif"))


def read_gt_gain(path: Path, tile: dict[str, Any]) -> np.ndarray:
    """Band 1 of the label tif as a bool array. Refuses to continue unless the
    label sits on exactly the same grid as the exported tile (no resampling)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no ground-truth label for {tile['tile_id']}: {path}")
    n = settings.tile_pixels
    expected = Affine(*crs_transform(tile))
    with rasterio.open(path) as src:
        if src.crs is None or src.crs != CRS.from_user_input(settings.crs):
            raise ValueError(f"{path.name}: CRS {src.crs} != {settings.crs}")
        if (src.height, src.width) != (n, n):
            raise ValueError(
                f"{path.name}: shape {(src.height, src.width)} != {(n, n)}"
            )
        if not np.allclose(
            tuple(src.transform)[:6], tuple(expected)[:6], rtol=0, atol=1e-3
        ):
            raise ValueError(
                f"{path.name}: transform {tuple(src.transform)[:6]} does not match the "
                f"tile grid {tuple(expected)[:6]} (different tile definition?)"
            )
        return src.read(1) > 0


def write_gain_manual(
    gain: np.ndarray, tile: dict[str, Any], dest: Path, weak_bytes: bytes
) -> None:
    """labels/gain_manual.tif: float32, 1.0 = gain, 0 = no gain, NaN wherever the exported weak label
    (labels/gain_confidence.tif) is NaN, so both labels share one validity mask."""
    n = settings.tile_pixels
    with MemoryFile(weak_bytes) as mf, mf.open() as weak_src:
        if (weak_src.height, weak_src.width) != (n, n):
            raise ValueError(
                f"weak label shape {(weak_src.height, weak_src.width)} != {(n, n)}"
            )
        weak_masked = ~np.isfinite(weak_src.read(1))
    out = np.where(weak_masked, np.nan, gain.astype("float32")).astype("float32")

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=1,
        dtype="float32",
        crs=settings.crs,
        transform=Affine(*crs_transform(tile)),
        compress="deflate",
    ) as dst:
        dst.write(out, 1)
        dst.set_band_description(1, "gain_manual")
