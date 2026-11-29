import base64
import io
import json
import os
import queue
import threading
from pathlib import Path

import ee
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
import streamlit as st
from folium.plugins import SideBySideLayers
from paint_canvas import PAINT_RES, decode_paint, paint_canvas, paint_masks
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy import ndimage
from streamlit_folium import st_folium

# Page Setup
st.set_page_config(
    page_title="Woodland Ground Truth Segmentation Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
    [data-testid="stColumn"] [data-testid="stVerticalBlock"] { gap: 0rem; }
    [data-testid="stColumn"] [data-testid="stSlider"] { padding-bottom: 0; }
    </style>""",
    unsafe_allow_html=True,
)

# ==========================================
# CONFIG
# ==========================================
GEOJSON_PATH = "gain_tiles_10m_combined.geojson"
CACHE_DIR = Path("./tile_cache")
LABELS_DIR = Path("./ground_truth_masks")
QUEUE_PATH = Path("./annotation_queue.csv")
REJECTED_PATH = Path("./rejected_tiles.csv")  # tiles skipped via "Regenerate this tile"
DEFAULT_BIN_EDGES = "0, 1, 5, 10, 25, 50, 100"
PREFETCH_AHEAD = 2
LABELS_DIR.mkdir(exist_ok=True, parents=True)
CACHE_DIR.mkdir(exist_ok=True, parents=True)

EE_PROJECT = "symbolic-base-346316"
GAIN_ASSETS = [
    "projects/symbolic-base-346316/assets/hrl_gain_20m_eu",
    "projects/symbolic-base-346316/assets/hrl_gain_20m",
]
WOODLAND_SUPPLEMENT_ASSET = (
    "projects/symbolic-base-346316/assets/woodland_supplement_3035_10m"
)
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CLOUD_SCORE_PLUS_BAND = "cs_cdf"
CLOUD_SCORE_THRESH = 0.6
SCENE_CLOUDY_PCT_MAX = 60
SNOW_NDSI_THRESH, SNOW_NIR_MIN, SNOW_GREEN_MIN = 0.4, 1100, 1000
LEAF_ON = ("05-01", "10-01")
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
YEAR_A, YEAR_B = 2017, 2024

WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
)

PX = 10.0
SIZE = 256
CANVAS = 768
NODATA = -9999.0
S2_COMPOSITE = "medoid"
S2_VMIN, S2_VMAX = (0.0, 3000.0)

PAINT_GREEN = "#00C800"
DW_YELLOW = "#FFD000"

CLASSES = {
    "gain (add)": ((0, 200, 0), PAINT_GREEN),
    "ignore": ((0, 0, 255), "#0000FF"),
}

BASEMAPS = {
    "Satellite (Esri)": dict(
        style="white-bg",
        layers=[
            dict(
                below="traces",
                sourcetype="raster",
                sourceattribution="Esri, Maxar, Earthstar Geographics",
                source=[
                    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                ],
            )
        ],
    ),
    "OpenStreetMap": dict(style="open-street-map", layers=[]),
    "Light": dict(style="carto-positron", layers=[]),
}

S2_A, S2_B = f"S2 {YEAR_A} RGB", f"S2 {YEAR_B} RGB"
DW_A, DW_B = f"DW trees {YEAR_A} (prob)", f"DW trees {YEAR_B} (prob)"
GAIN_RECORDS = "Gain records"
NDVI = f"NDVI Delta ({YEAR_B} - {YEAR_A})"
LAYERS = {
    S2_B: f"s2_{S2_COMPOSITE}_leafon_{YEAR_B}",
    S2_A: f"s2_{S2_COMPOSITE}_leafon_{YEAR_A}",
    DW_B: "dw_2024",
    DW_A: "dw_2017",
    NDVI: "ndvi_delta",
    GAIN_RECORDS: "gain_conf_hrl_woodland",
}
START = "Starting mask"
DW_NT_A = f"DW {YEAR_A} non-tree mask"
DW_T_B = f"DW {YEAR_B} tree mask"
DERIVED = [START, DW_NT_A, DW_T_B]


def dw_name(year):
    return DW_A if year == YEAR_A else DW_B


@st.cache_resource
def init_ee():
    ee.Initialize(project=EE_PROJECT)
    return True


def _snow_mask(img):
    green, nir, swir = img.select("B3"), img.select("B8"), img.select("B11")
    ndsi = green.subtract(swir).divide(green.add(swir))
    return (
        ndsi.gt(SNOW_NDSI_THRESH)
        .And(nir.gt(SNOW_NIR_MIN))
        .And(green.gt(SNOW_GREEN_MIN))
    )


def _mask_clouds(img):
    return img.updateMask(img.select(CLOUD_SCORE_PLUS_BAND).gte(CLOUD_SCORE_THRESH))


def _mask_clouds_and_snow(img):
    clear = (
        img.select(CLOUD_SCORE_PLUS_BAND)
        .gte(CLOUD_SCORE_THRESH)
        .And(_snow_mask(img).Not())
    )
    return img.updateMask(clear)


def _masked_s2(geom, start, end, snow=True):
    ic = (
        ee.ImageCollection(S2_COLLECTION)
        .filterDate(start, end)
        .filterBounds(geom)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", SCENE_CLOUDY_PCT_MAX))
    )
    cs = ee.ImageCollection(CLOUD_SCORE_PLUS).filterDate(start, end).filterBounds(geom)
    return ic.linkCollection(cs, [CLOUD_SCORE_PLUS_BAND]).map(
        _mask_clouds_and_snow if snow else _mask_clouds
    )


def _s2_rgb(geom, year):
    bands = ["B4", "B3", "B2"]
    ic = _masked_s2(
        geom, f"{year}-{LEAF_ON[0]}", f"{year}-{LEAF_ON[1]}", snow=True
    ).select(bands)
    med = ic.median()
    if S2_COMPOSITE == "median":
        return med

    def _with_score(img):
        dist = img.subtract(med).pow(2).reduce(ee.Reducer.sum()).multiply(-1)
        return img.addBands(dist.rename("score"))

    return ic.map(_with_score).qualityMosaic("score").select(bands)


@st.cache_resource(
    ttl=24 * 3600, show_spinner="Loading Esri Wayback imagery releases..."
)
def _wayback_releases():
    response = requests.get(WAYBACK_CONFIG_URL, timeout=25)
    response.raise_for_status()
    payload = response.json()
    import re
    from datetime import date as _date

    found = {}
    date_re = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")
    layer_re = re.compile(r"WB_(20\d{2})_R(\d+)", re.IGNORECASE)
    tile_re = re.compile(r"/tile/(\d+)/(?:\{level\}|\{z\})", re.IGNORECASE)

    def walk(obj):
        if isinstance(obj, dict):
            yield obj
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    yield from walk(value)
        elif isinstance(obj, list):
            for value in obj:
                if isinstance(value, (dict, list)):
                    yield from walk(value)

    for item in walk(payload):
        title = str(
            item.get("itemTitle") or item.get("title") or item.get("name") or ""
        )
        layer_id = str(item.get("layerIdentifier") or item.get("layerId") or "")
        date_value = (
            item.get("releaseDateLabel")
            or item.get("releaseDate")
            or item.get("date")
            or item.get("releaseDateString")
        )
        match = date_re.search(str(date_value or "")) or date_re.search(title)
        layer_match = layer_re.search(layer_id)
        if match:
            release_date = match.group(1)
        elif layer_match:
            release_date = f"{layer_match.group(1)}-07-01"
        else:
            continue

        release_num = (
            item.get("releaseNum") or item.get("releaseNumber") or item.get("release")
        )
        if release_num is None:
            item_url = str(item.get("itemURL") or item.get("url") or "")
            url_match = tile_re.search(item_url)
            if url_match:
                release_num = url_match.group(1)
        if release_num is None:
            for key, value in item.items():
                if (
                    isinstance(value, (str, int))
                    and str(key).isdigit()
                    and int(key) > 0
                ):
                    release_num = key
                    break
        if release_num is None:
            continue
        try:
            release_num = int(release_num)
            _date.fromisoformat(release_date)
        except (TypeError, ValueError):
            continue
        found[(release_date, release_num)] = (release_date, release_num)

    releases = sorted(found.values())
    if not releases:
        content_type = response.headers.get("content-type", "unknown")
        preview = response.text[:180].replace("\n", " ")
        raise RuntimeError(
            f"Esri Wayback config fetched (HTTP {response.status_code}, "
            f"content-type {content_type}) but its schema could not be parsed. "
            f"Response begins: {preview}"
        )
    return releases


@st.cache_resource(ttl=24 * 3600, show_spinner="Preparing Esri historical imagery...")
def map_imagery_url(year):
    releases = _wayback_releases()
    year_releases = [r for r in releases if r[0].startswith(f"{int(year)}-")]
    if not year_releases:
        raise RuntimeError(f"No Esri World Imagery Wayback release found for {year}")
    chosen_date, release_num = min(
        year_releases,
        key=lambda r: abs(int(r[0][5:7]) * 31 + int(r[0][8:10]) - (6 * 31 + 15)),
    )
    url = f"https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{release_num}/{{z}}/{{y}}/{{x}}"
    return url, chosen_date


def _peak_ndvi(geom, year):
    return (
        _masked_s2(geom, f"{year}-{LEAF_ON[0]}", f"{year}-{LEAF_ON[1]}", snow=False)
        .map(
            lambda im: im.addBands(im.normalizedDifference(["B8", "B4"]).rename("NDVI"))
        )
        .select(["NDVI"])
        .median()
    )


def _dw_trees(geom, year):
    return (
        ee.ImageCollection(DW_COLLECTION)
        .filterDate(f"{year}-{LEAF_ON[0]}", f"{year}-{LEAF_ON[1]}")
        .filterBounds(geom)
        .select("trees")
        .mean()
        .rename("p")
    )


def _gain_asset():
    for a in GAIN_ASSETS:
        try:
            ee.data.getAsset(a)
            return ee.Image(a)
        except Exception:
            continue
    raise RuntimeError("gain asset not found: " + ", ".join(GAIN_ASSETS))


def _layer_image(layer, geom):
    if layer == S2_B:
        return _s2_rgb(geom, YEAR_B), ["B4", "B3", "B2"]
    if layer == S2_A:
        return _s2_rgb(geom, YEAR_A), ["B4", "B3", "B2"]
    if layer == DW_B:
        return _dw_trees(geom, YEAR_B), ["p"]
    if layer == DW_A:
        return _dw_trees(geom, YEAR_A), ["p"]
    if layer == NDVI:
        return _peak_ndvi(geom, YEAR_B).subtract(_peak_ndvi(geom, YEAR_A)).rename(
            "dndvi"
        ), ["dndvi"]
    if layer == GAIN_RECORDS:
        hrl = _gain_asset()
        hrl_gain = hrl.select(0).gt(0).unmask(0).toFloat().resample("bilinear").gt(0.5)
        hrl_conf = hrl.select(1).unmask(0).toFloat().max(1)
        woodland = (
            ee.Image(WOODLAND_SUPPLEMENT_ASSET).select(0).gt(0).unmask(0).toFloat()
        )
        combined = hrl_gain.multiply(hrl_conf).max(woodland)
        return combined.rename("gain_conf"), ["gain_conf"]
    raise KeyError(layer)


def generate_layer(layer, x_min, y_min, x_max, y_max):
    geom = ee.Geometry.Rectangle([x_min, y_min, x_max, y_max], "EPSG:3035", False)
    img, bands = _layer_image(layer, geom)
    req = dict(
        expression=img.toFloat().unmask(NODATA),
        fileFormat="NUMPY_NDARRAY",
        grid=dict(
            dimensions=dict(width=SIZE, height=SIZE),
            affineTransform=dict(
                scaleX=PX,
                shearX=0,
                translateX=x_min,
                shearY=0,
                scaleY=-PX,
                translateY=y_max,
            ),
            crsCode="EPSG:3035",
        ),
    )
    arr = ee.data.computePixels(req)
    out = np.stack([np.asarray(arr[b], dtype="float32") for b in bands])
    out[out <= NODATA + 1] = np.nan
    return out


def layer_path(tile_id, layer):
    return CACHE_DIR / tile_id / f"{LAYERS[layer]}.npy"


def fetch_layer(tile_id, layer, x_min, y_min, x_max, y_max):
    p = layer_path(tile_id, layer)
    arr = generate_layer(layer, x_min, y_min, x_max, y_max)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, p)
    return arr


def get_layer(tile_id, layer, x_min, y_min, x_max, y_max):
    p = layer_path(tile_id, layer)
    if p.exists():
        return np.load(p), None
    try:
        with st.spinner(f"Generating {layer} for {tile_id} from Earth Engine..."):
            arr = fetch_layer(tile_id, layer, x_min, y_min, x_max, y_max)
        return arr, None
    except Exception as e:
        return None, f"{layer}: {str(e)[:300]}"


class _Prefetcher:
    LAYERS = (S2_B, S2_A, DW_B, DW_A)

    def __init__(self):
        self.jobs, self.pending, self.lock = queue.Queue(), set(), threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, tile_id, bounds):
        for layer in self.LAYERS:
            key = (tile_id, layer)
            if layer_path(tile_id, layer).exists():
                continue
            with self.lock:
                if key in self.pending:
                    continue
                self.pending.add(key)
            self.jobs.put((key, bounds))

    def _run(self):
        while True:
            (tile_id, layer), bounds = self.jobs.get()
            try:
                if not layer_path(tile_id, layer).exists():
                    fetch_layer(tile_id, layer, *bounds)
            except Exception:
                pass
            finally:
                with self.lock:
                    self.pending.discard((tile_id, layer))


@st.cache_resource
def get_prefetcher():
    return _Prefetcher()


def drop_small(mask, min_px):
    if min_px <= 1 or not mask.any():
        return mask
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return np.isin(lab, np.flatnonzero(sizes >= min_px) + 1)


def fill_small_holes(mask, max_px):
    """Fill fully enclosed background gaps of <= max_px pixels (speckle/pinholes)."""
    if max_px <= 0 or not mask.any():
        return mask
    lab, n = ndimage.label(~mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    small = sizes <= max_px
    small[0] = False
    small[border] = False
    return mask | small[lab]


def saved_path(tile_id):
    return LABELS_DIR / f"{tile_id}_gain.npz"


def write_tile_tif(tile_id, bounds):
    z = np.load(saved_path(tile_id))
    bands = [("gain", z["gain"]), ("ignore", z["ignore"])]
    with rasterio.open(
        LABELS_DIR / f"{tile_id}.tif",
        "w",
        driver="GTiff",
        height=SIZE,
        width=SIZE,
        count=len(bands),
        dtype="uint8",
        crs="EPSG:3035",
        transform=from_origin(bounds[0], bounds[3], PX, PX),
        compress="deflate",
    ) as dst:
        for i, (name, arr) in enumerate(bands, 1):
            dst.write(arr.astype("uint8"), i)
            dst.set_band_description(i, name)
    return int(z["gain"].sum())


@st.cache_data
def load_tile_index(path):
    if not Path(path).exists():
        return None
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:3035")
    gdf["hrl_gain_pct"] = gdf["gain_pct"]
    if "woodland_pct" in gdf.columns:
        gdf["gain_pct"] = np.fmax(
            gdf["gain_pct"].fillna(0).to_numpy(float),
            gdf["woodland_pct"].fillna(0).to_numpy(float),
        )
    gdf["x_center"] = (gdf["x_min_m"] + gdf["x_max_m"]) / 2
    gdf["y_center"] = (gdf["y_min_m"] + gdf["y_max_m"]) / 2
    to_ll = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    gdf["lon"], gdf["lat"] = to_ll.transform(
        gdf["x_center"].to_numpy(), gdf["y_center"].to_numpy()
    )
    return gdf


@st.cache_data(show_spinner=False)
def marker_geojson(path):
    gdf = load_tile_index(path)
    gain = pd.to_numeric(gdf["gain_pct"], errors="coerce").fillna(0).to_numpy(float)
    t = np.clip(gain / 50.0, 0.0, 1.0)
    g, b = (220 * (1 - t)).astype(int), (40 * (1 - t)).astype(int)
    hrl = gdf["hrl_gain_pct"].fillna(0).to_numpy(float)
    wood = (
        gdf["woodland_pct"].to_numpy(float)
        if "woodland_pct" in gdf.columns
        else np.full(len(gdf), np.nan)
    )
    feats = []
    for tid, lon, lat, gv, hv, wv, gi, bi in zip(
        gdf["tile_id"].astype(str), gdf["lon"], gdf["lat"], gain, hrl, wood, g, b
    ):
        tip = f"{tid} · Gain {gv:.1f}%"
        if not np.isnan(wv):
            tip += f" (HRL {hv:.1f}% · woodland {wv:.1f}%)"
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "properties": {
                    "tile_id": tid,
                    "tip": tip,
                    "col": f"#ff{gi:02x}{bi:02x}",
                },
            }
        )
    return {"type": "FeatureCollection", "features": feats}


COUNTRY_CACHE = CACHE_DIR / "tile_countries.json"


@st.cache_data(show_spinner=False)
def lookup_tile_countries(tile_ids, lon_values, lat_values):
    init_ee()
    countries = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
    result = {}
    batch_size = 300

    for offset in range(0, len(tile_ids), batch_size):
        ids = tile_ids[offset : offset + batch_size]
        lons = lon_values[offset : offset + batch_size]
        lats = lat_values[offset : offset + batch_size]
        points = ee.FeatureCollection(
            [
                ee.Feature(
                    ee.Geometry.Point([float(lon), float(lat)]), {"tile_id": str(tid)}
                )
                for tid, lon, lat in zip(ids, lons, lats)
            ]
        )
        joined = ee.FeatureCollection(
            ee.Join.saveFirst("country_feature").apply(
                primary=points,
                secondary=countries,
                condition=ee.Filter.intersects(leftField=".geo", rightField=".geo"),
            )
        )

        def add_country(feature):
            country_feature = feature.get("country_feature")
            country_name = ee.Algorithms.If(
                ee.Algorithms.IsEqual(country_feature, None),
                "Unknown",
                ee.Feature(country_feature).get("country_na"),
            )
            return feature.set("country", country_name)

        rows = (
            joined.map(add_country)
            .select(["tile_id", "country"])
            .getInfo()
            .get("features", [])
        )
        for row in rows:
            props = row.get("properties", {})
            result[str(props.get("tile_id", ""))] = props.get("country") or "Unknown"

        for tid in ids:
            result.setdefault(str(tid), "Unknown")

    return result


def ensure_country_column(gdf):
    for col in ("country", "COUNTRY_NA", "country_na", "Country", "COUNTRY"):
        if col in gdf.columns:
            gdf["country"] = gdf[col].fillna("Unknown").astype(str)
            return gdf
    if COUNTRY_CACHE.exists():
        try:
            country_map = json.loads(COUNTRY_CACHE.read_text())
        except Exception:
            country_map = {}
    else:
        country_map = {}
    gdf["country"] = gdf["tile_id"].astype(str).map(country_map).fillna("Unknown")
    return gdf


def lookup_missing_countries(gdf):
    if any(
        col in gdf.columns for col in ("COUNTRY_NA", "country_na", "Country", "COUNTRY")
    ):
        return gdf
    try:
        country_map = (
            json.loads(COUNTRY_CACHE.read_text()) if COUNTRY_CACHE.exists() else {}
        )
    except Exception:
        country_map = {}
    missing = ~gdf["tile_id"].astype(str).isin(country_map)
    if missing.any():
        with st.spinner(
            f"Looking up countries for {int(missing.sum()):,} tile centroids in GEE LSIB…"
        ):
            looked_up = lookup_tile_countries(
                gdf.loc[missing, "tile_id"].astype(str).tolist(),
                gdf.loc[missing, "lon"].astype(float).tolist(),
                gdf.loc[missing, "lat"].astype(float).tolist(),
            )
            country_map.update(looked_up)
            COUNTRY_CACHE.write_text(json.dumps(country_map, indent=2))
    gdf["country"] = gdf["tile_id"].astype(str).map(country_map).fillna("Unknown")
    return gdf


gdf_projected = load_tile_index(GEOJSON_PATH)
if gdf_projected is None:
    st.error(f"GeoJSON file `{GEOJSON_PATH}` not found.")
    st.stop()

gdf_projected = ensure_country_column(gdf_projected)

if "selected_tile_id" not in st.session_state:
    st.session_state.selected_tile_id = gdf_projected["tile_id"].iloc[0]

for _k, _v in st.session_state.pop("_pending", {}).items():
    st.session_state[_k] = _v

TILE_SET = set(gdf_projected["tile_id"])


def set_queue(tile_ids):
    ids = [t for t in dict.fromkeys(tile_ids) if t in TILE_SET]
    st.session_state["queue_ids"] = ids
    pd.DataFrame({"tile_id": ids}).to_csv(QUEUE_PATH, index=False)


if "queue_ids" not in st.session_state:
    st.session_state["queue_ids"] = []
    if QUEUE_PATH.exists():
        st.session_state["queue_ids"] = [
            t for t in pd.read_csv(QUEUE_PATH)["tile_id"].astype(str) if t in TILE_SET
        ]


SAVED = {p.name[: -len("_gain.npz")] for p in LABELS_DIR.glob("*_gain.npz")}


def tile_status(t):
    return 1 if t in SAVED else 0


def next_unlabelled(current, step=1):
    q = st.session_state["queue_ids"]
    if not q:
        return None
    i = q.index(current) if current in q else (-1 if step > 0 else 0)
    for k in range(1, len(q) + 1):
        t = q[(i + step * k) % len(q)]
        if t != current and tile_status(t) == 0:
            return t
    return None


def go_to(t):
    if t:
        st.session_state.selected_tile_id = t


def go_next():
    go_to(next_unlabelled(st.session_state.selected_tile_id, 1))


def go_prev():
    q = st.session_state["queue_ids"]
    cur = st.session_state.selected_tile_id
    if cur in q and q.index(cur) > 0:
        go_to(q[q.index(cur) - 1])


def on_search():
    text = st.session_state.get("search_id", "")
    if text:
        m = gdf_projected[
            gdf_projected["tile_id"].str.contains(text, case=False, na=False)
        ]
        if not m.empty:
            go_to(m["tile_id"].iloc[0])


def on_select():
    go_to(st.session_state.tile_select)


def load_rejected():
    if REJECTED_PATH.exists():
        try:
            return set(pd.read_csv(REJECTED_PATH)["tile_id"].astype(str))
        except Exception:
            return set()
    return set()


def parse_bin_edges(text):
    edges = sorted({float(x.strip()) for x in text.split(",") if x.strip()})
    if len(edges) < 2:
        raise ValueError("Provide at least two numeric bin edges.")
    return edges


def regen_current_tile():
    """Swap the current tile in the queue for an unused one from the same country and gain band.

    If that band is exhausted, the nearest band in the same country is used. Returns
    (new_tile_id, message); new_tile_id is None when nothing could be swapped.
    """
    cur = st.session_state.selected_tile_id
    queue = list(st.session_state["queue_ids"])
    if cur not in queue:
        return None, "The current tile isn't in the work queue."
    if tile_status(cur) == 1:
        return None, "This tile is already saved, so it can't be regenerated."

    gdf = lookup_missing_countries(gdf_projected)
    try:
        edges = parse_bin_edges(
            st.session_state.get("gain_bins_text", DEFAULT_BIN_EDGES)
        )
    except ValueError as exc:
        return None, str(exc)

    gains = pd.to_numeric(gdf["gain_pct"], errors="coerce")
    band = pd.cut(
        gains.clip(lower=edges[0], upper=edges[-1]),
        bins=edges,
        include_lowest=True,
        right=True,
    )
    codes = band.cat.codes.to_numpy()
    labels = band.astype(str).to_numpy()
    tiles = gdf["tile_id"].astype(str).to_numpy()
    countries = gdf["country"].astype(str).to_numpy()

    hit = np.flatnonzero(tiles == cur)
    if not len(hit):
        return None, "Current tile not found in the tile index."
    i = int(hit[0])
    country, cur_band = countries[i], int(codes[i])
    if country.strip().lower() in ("unknown", "", "nan", "none"):
        return None, "Current tile has no known country."
    if cur_band < 0:
        return None, "Current tile has no gain value, so its band is unknown."

    used = set(queue) | SAVED | load_rejected()
    pool = (countries == country) & (codes >= 0) & ~np.isin(tiles, list(used))
    if not pool.any():
        return (
            None,
            f"No unused tiles left in {country}, so this tile can't be regenerated.",
        )

    # same band first, then the nearest band in the same country
    pick_band = min(set(codes[pool].tolist()), key=lambda b: (abs(b - cur_band), b))
    j = int(np.random.default_rng().choice(np.flatnonzero(pool & (codes == pick_band))))
    new_id = str(tiles[j])
    same_band = pick_band == cur_band

    queue[queue.index(cur)] = new_id
    set_queue(queue)
    pd.DataFrame({"tile_id": sorted(load_rejected() | {cur})}).to_csv(
        REJECTED_PATH, index=False
    )

    # keep the downloadable sample CSV in step with the queue
    prev = st.session_state.get("tile_sample_preview")
    if prev is not None and cur in set(prev["tile_id"]):
        prev = prev.copy()
        m = prev["tile_id"] == cur
        updates = {
            "tile_id": new_id,
            "gain_pct": gdf["gain_pct"].iloc[j],
            "gain_bin": labels[j],
            "stratum": f"{country} | {labels[j]}",
        }
        if not same_band:  # sampling weights no longer apply to a substituted band
            updates.update(stratum_population=np.nan, sample_probability=np.nan)
        for k, v in updates.items():
            if k in prev.columns:
                if pd.isna(v) and prev[k].dtype.kind in "iu":
                    prev[k] = prev[k].astype(float)
                prev.loc[m, k] = v
        prev = prev.sort_values(["country", "gain_pct"])
        st.session_state["tile_sample_preview"] = prev
        st.session_state["tile_sample_csv"] = prev.to_csv(index=False)

    msg = f"Replaced `{cur}` with `{new_id}` ({country}, gain band {labels[j]})."
    if not same_band:
        msg += (
            f" No unused tiles left in band {labels[i]}, so the nearest band was used."
        )
    return new_id, msg


# Sidebar
st.sidebar.title("🌲 Tile Navigation")
st.sidebar.markdown(f"**Total Indexed Tiles:** {len(gdf_projected):,}")
st.sidebar.text_input("Search Tile ID", "", key="search_id", on_change=on_search)

queue_ids = st.session_state["queue_ids"]
if queue_ids:
    n_done = sum(tile_status(t) == 1 for t in queue_ids)
    st.sidebar.progress(
        min(n_done / max(len(queue_ids), 1), 1.0),
        text=f"{n_done} / {len(queue_ids)} done",
    )
    nav_prev, nav_next = st.sidebar.columns(2)
    nav_prev.button("⬅ Previous", on_click=go_prev, use_container_width=True)
    nav_next.button(
        "Next unlabelled ➡",
        on_click=go_next,
        use_container_width=True,
        type="primary",
        disabled=next_unlabelled(st.session_state.selected_tile_id) is None,
    )
    show_all = st.sidebar.checkbox(
        "Show all tiles in the selector", key="show_all_tiles"
    )
    tile_options = gdf_projected["tile_id"].tolist() if show_all else list(queue_ids)
    if st.session_state.selected_tile_id not in tile_options:
        tile_options.insert(0, st.session_state.selected_tile_id)
    icons = {0: "⬜", 1: "✅"}
else:
    tile_options = gdf_projected["tile_id"].tolist()
    icons = None

st.session_state["tile_select"] = st.session_state.selected_tile_id
st.sidebar.selectbox(
    ("Select Tile ID" if not queue_ids else "Tile (work queue: ⬜ to do · ✅ done)"),
    tile_options,
    key="tile_select",
    on_change=on_select,
    format_func=(lambda t: f"{icons[tile_status(t)]} {t}") if icons else str,
)

if queue_ids:
    if st.sidebar.button(
        "🔄 Regenerate this tile",
        use_container_width=True,
        disabled=tile_status(st.session_state.selected_tile_id) == 1,
        help="Swap the current tile for an unused one from the same country and gain band "
        "(nearest band if that one is used up). The skipped tile won't be drawn again.",
    ):
        new_id, regen_msg = regen_current_tile()
        if new_id is None:
            st.sidebar.warning(regen_msg)
        else:
            st.session_state["_pending"] = {
                "selected_tile_id": new_id,
                "_flash": regen_msg,
            }
            st.rerun()

with st.sidebar.expander("🧪 Build a representative annotation sample", expanded=False):
    st.caption("Randomly sample tiles within country x gain-percentage strata.")
    sample_n = st.number_input(
        "Number of tiles",
        min_value=1,
        max_value=max(1, len(gdf_projected)),
        value=min(100, max(1, len(gdf_projected))),
        step=10,
    )
    gain_bins_text = st.text_input(
        "Gain % bin edges", DEFAULT_BIN_EDGES, key="gain_bins_text"
    )
    sample_seed = st.number_input(
        "Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1
    )
    new_queue = False

    if st.button("Generate stratified tile list"):
        try:
            gdf_projected = lookup_missing_countries(gdf_projected)
            edges = sorted(
                set(float(x.strip()) for x in gain_bins_text.split(",") if x.strip())
            )
            if len(edges) < 2:
                raise ValueError("Provide at least two numeric bin edges.")
            gains = pd.to_numeric(gdf_projected["gain_pct"], errors="coerce")
            known = gdf_projected["country"].notna() & ~gdf_projected["country"].astype(
                str
            ).str.strip().str.lower().isin(["unknown", "", "nan", "none"])
            strata = gdf_projected[known].copy()
            if strata.empty:
                raise ValueError("No tiles with a known country.")
            strata["gain_bin"] = pd.cut(
                gains.clip(lower=edges[0], upper=edges[-1]),
                bins=edges,
                include_lowest=True,
                right=True,
            ).astype(str)
            strata["stratum"] = (
                strata["country"].astype(str) + " | " + strata["gain_bin"]
            )
            rng = np.random.default_rng(int(sample_seed))
            strata["_random"] = rng.random(len(strata))
            populations = (
                strata.groupby("stratum", dropna=False)
                .size()
                .rename("stratum_population")
            )
            strata = strata.sort_values("_random")
            counts = populations.to_dict()
            allocation = {s: 0 for s in counts}
            remaining = min(int(sample_n), len(strata))
            if remaining >= len(counts):
                for s in counts:
                    allocation[s] = 1
                remaining -= len(counts)
            while remaining > 0:
                eligible = [s for s, n in counts.items() if allocation[s] < n]
                if not eligible:
                    break
                total = sum(counts[s] for s in eligible)
                weights = np.array([counts[s] / total for s in eligible], dtype=float)
                picks = rng.multinomial(remaining, weights)
                used = 0
                for s, k in zip(eligible, picks):
                    take = min(int(k), counts[s] - allocation[s])
                    allocation[s] += take
                    used += take
                if used == 0:
                    s = max(eligible, key=lambda z: counts[z] - allocation[z])
                    allocation[s] += 1
                    used = 1
                remaining -= used
            parts = []
            for s, n_take in allocation.items():
                if n_take:
                    part = strata[strata["stratum"] == s].head(n_take).copy()
                    part["stratum_population"] = int(counts[s])
                    part["sample_probability"] = n_take / counts[s]
                    parts.append(part)
            sample = (
                pd.concat(parts, ignore_index=True) if parts else strata.head(0).copy()
            )
            cols = [
                c
                for c in [
                    "tile_id",
                    "country",
                    "gain_pct",
                    "gain_bin",
                    "stratum",
                    "stratum_population",
                    "sample_probability",
                ]
                if c in sample.columns
            ]
            st.session_state["tile_sample_csv"] = (
                sample[cols].sort_values(["country", "gain_pct"]).to_csv(index=False)
            )
            st.session_state["tile_sample_preview"] = sample[cols].sort_values(
                ["country", "gain_pct"]
            )
            set_queue(sample.sort_values(["country", "gain_pct"])["tile_id"].tolist())
            new_queue = True
        except Exception as exc:
            st.error(f"Could not generate sample: {exc}")

    if "tile_sample_csv" in st.session_state:
        st.download_button(
            "Download sample CSV",
            st.session_state["tile_sample_csv"],
            "stratified_tile_sample.csv",
            "text/csv",
        )
        st.dataframe(
            st.session_state["tile_sample_preview"],
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Generating a sample makes it your work queue (saved to `annotation_queue.csv`). Or load an existing list with a `tile_id` column:"
    )
    uploaded = st.file_uploader("Load queue CSV", type="csv", key="queue_upload")
    if uploaded is not None and st.session_state.get("_queue_sig") != (
        uploaded.name,
        uploaded.size,
    ):
        st.session_state["_queue_sig"] = (uploaded.name, uploaded.size)
        set_queue(pd.read_csv(uploaded)["tile_id"].astype(str))
        new_queue = True

    if st.session_state["queue_ids"] and st.button("Clear work queue"):
        st.session_state["queue_ids"] = []
        QUEUE_PATH.unlink(missing_ok=True)
        new_queue = True

if new_queue:
    st.rerun()

basemap_name = st.sidebar.selectbox("Map background", list(BASEMAPS), index=0)

# NEW: side-by-side labelling view (2017 read-only on the left, 2024 drawing canvas on the right)
compare_view = st.sidebar.checkbox("Side-by-side 2017 | 2024", key="compare_view")

tile_id = st.session_state.selected_tile_id
tile_row = gdf_projected[gdf_projected["tile_id"] == tile_id].iloc[0]
BOUNDS = tuple(float(tile_row[k]) for k in ("x_min_m", "y_min_m", "x_max_m", "y_max_m"))

tile_lon = float(tile_row["lon"])
tile_lat = float(tile_row["lat"])
esri_wayback_url = (
    "https://livingatlas.arcgis.com/wayback/#mapCenter="
    f"{tile_lon:.5f}%2C{tile_lat:.5f}%2C14"
    "&mode=updates&active=6543&updatesMode=vivid-advanced%7Clast-year%7C"
)
st.markdown(
    f"**Selected tile:** `{tile_id}` · "
    f"Centre: `{tile_lat:.5f}, {tile_lon:.5f}` · "
    f"[Open this tile in Esri Living Atlas Wayback ↗]({esri_wayback_url})"
)

st.sidebar.markdown("---")
st.sidebar.subheader("🏷️ What you are labelling")
st.sidebar.caption(
    f"Forest gain over the whole period {YEAR_A} → {YEAR_B}: pixels that are not tree in {YEAR_A} and tree in {YEAR_B}."
)
is_saved = saved_path(tile_id).exists()
st.sidebar.write("Saved for this tile: " + ("yes" if is_saved else "not yet"))
start_options = ["Dynamic World", "Blank"] + (["Previously saved"] if is_saved else [])
start_mode = st.sidebar.radio("Start from", start_options, horizontal=True)
with st.sidebar.expander("Dynamic World thresholds"):
    DW_THR = st.slider("Tree if probability >", 0.0, 1.0, 0.5, 0.05)
    MIN_PX = st.slider("Smallest Dynamic World gain patch to propose (px)", 1, 50, 8)
    HOLE_PX = st.slider(
        "Fill enclosed pinholes up to (px)",
        0,
        30,
        1,
        help="Fills tiny enclosed gaps in the Dynamic World proposal and in the mask when saving. 0 = off.",
    )


def _blend(base, rgb, alpha):
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 2:
        a = a[..., None]
    return base * (1 - a) + rgb * a


def _tint(mask, colour):
    out = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    out[:] = np.array(colour, dtype=np.float32) / 255.0
    return out, mask.astype(np.float32)


def starting_masks(arrays):
    blank = np.zeros((SIZE, SIZE), bool)
    if start_mode == "Previously saved" and is_saved:
        z = np.load(saved_path(tile_id))
        return z["gain"], z["ignore"]
    if (
        start_mode == "Dynamic World"
        and arrays.get(DW_A) is not None
        and arrays.get(DW_B) is not None
    ):
        a, b = arrays[DW_A][0], arrays[DW_B][0]
        valid = np.isfinite(a) & np.isfinite(b)
        cand = fill_small_holes(
            (np.nan_to_num(a) <= DW_THR) & (np.nan_to_num(b) > DW_THR) & valid, HOLE_PX
        )
        return drop_small(cand, MIN_PX), blank
    return blank, blank


def build_composite_layer(enabled, op):
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    errors, arrays = [], {}

    def load(name):
        if name not in arrays:
            arr, err = get_layer(tile_id, name, *BOUNDS)
            if err:
                errors.append(err)
            arrays[name] = arr
        return arrays[name]

    need = {name for name, on in enabled.items() if on and name in LAYERS}
    if start_mode == "Dynamic World":
        need |= {DW_A, DW_B}
    for name in LAYERS:
        if name in need:
            load(name)

    s2_lo, s2_hi = S2_VMIN, S2_VMAX
    for name in (S2_A, S2_B):
        if enabled.get(name) and arrays.get(name) is not None:
            raw = np.moveaxis(arrays[name], 0, -1).astype(np.float32)
            valid = np.isfinite(raw).all(axis=-1)
            rgb = np.clip(
                (np.nan_to_num(raw, nan=s2_lo) - s2_lo) / (s2_hi - s2_lo), 0, 1
            ).astype(np.float32)
            rgb[~valid] = 0.0
            canvas = _blend(canvas, rgb, op[name])

    if enabled.get(NDVI) and arrays.get(NDVI) is not None:
        d = arrays[NDVI][0]
        colour = plt.get_cmap("RdYlGn")(np.clip(np.nan_to_num(d) + 0.5, 0, 1))[..., :3]
        canvas = _blend(canvas, colour, op[NDVI] * np.isfinite(d))

    for name in (DW_A, DW_B):
        if enabled.get(name) and arrays.get(name) is not None:
            p = arrays[name][0]
            colour = plt.get_cmap("viridis")(np.clip(np.nan_to_num(p), 0, 1))[..., :3]
            canvas = _blend(canvas, colour, op[name] * np.isfinite(p))

    if enabled.get(GAIN_RECORDS) and arrays.get(GAIN_RECORDS) is not None:
        g = np.nan_to_num(arrays[GAIN_RECORDS][0])
        colour = plt.get_cmap("Greens")(0.35 + 0.65 * np.clip(g / 100.0, 0, 1))[..., :3]
        canvas = _blend(canvas, colour, op[GAIN_RECORDS] * (g > 0))

    s_gain, s_ign = starting_masks(arrays)

    img = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    return img.resize((CANVAS, CANVAS), Image.NEAREST), errors, (s_gain, s_ign)


# NEW: plain S2 RGB for the read-only 2017 pane
def build_s2_image(layer):
    """Plain S2 RGB of one year at PAINT_RES. Returns (PIL image or None, error or None)."""
    arr, err = get_layer(tile_id, layer, *BOUNDS)
    if arr is None:
        return None, err
    raw = np.moveaxis(arr, 0, -1).astype(np.float32)
    valid = np.isfinite(raw).all(axis=-1)
    rgb = np.clip(
        (np.nan_to_num(raw, nan=S2_VMIN) - S2_VMIN) / (S2_VMAX - S2_VMIN), 0, 1
    )
    rgb[~valid] = 0.0
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    return img.resize((PAINT_RES, PAINT_RES), Image.NEAREST), err


def _png_from_masks(green_mask, yellow_mask):
    h, w = green_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[green_mask] = [0, 200, 0, 255]
    rgba[yellow_mask] = [255, 208, 0, 255]
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _masks_from_png(data_url):
    if not data_url:
        empty = np.zeros((PAINT_RES, PAINT_RES), dtype=bool)
        return empty, empty.copy()

    rgba = decode_paint(data_url)
    if rgba is None:
        empty = np.zeros((PAINT_RES, PAINT_RES), dtype=bool)
        return empty, empty.copy()

    return paint_masks(rgba)


def _canvas_state(tile_id):
    store = st.session_state.setdefault("_paint_store", {})
    store.setdefault(tile_id, {"paint": None, "dw": None})
    return store[tile_id]


def build_dw_overlay(tile_id):
    state = _canvas_state(tile_id)

    green_mask, _ = _masks_from_png(state.get("paint"))
    fresh = np.zeros((SIZE, SIZE), dtype=bool)

    arrays = {}
    for name in (DW_A, DW_B):
        arr, err = get_layer(tile_id, name, *BOUNDS)
        if err:
            continue
        arrays[name] = arr

    if arrays.get(DW_A) is not None and arrays.get(DW_B) is not None:
        a, b = arrays[DW_A][0], arrays[DW_B][0]
        valid = np.isfinite(a) & np.isfinite(b)
        cand = fill_small_holes(
            (np.nan_to_num(a) <= DW_THR) & (np.nan_to_num(b) > DW_THR) & valid, HOLE_PX
        )
        fresh = drop_small(cand, MIN_PX)

    fresh = np.asarray(
        Image.fromarray(fresh.astype(np.uint8)).resize(
            (PAINT_RES, PAINT_RES), Image.Resampling.NEAREST
        ),
        dtype=bool,
    )
    fresh &= ~green_mask

    state["dw"] = _png_from_masks(np.zeros((PAINT_RES, PAINT_RES), dtype=bool), fresh)
    return state["dw"]


st.title("🗺️ EPSG:3035 Spatial Grid & Segmentation Labelling Suite")

with st.expander("📍 Tile map (swipe 2017 / 2024 imagery)", expanded=True):
    try:
        imagery_2017_url, wayback_2017_release = map_imagery_url(YEAR_A)
        imagery_2024_url, wayback_2024_release = map_imagery_url(YEAR_B)
    except Exception as e:
        imagery_2017_url = imagery_2024_url = None
        wayback_2017_release = wayback_2024_release = "Unknown"
        st.warning(f"Could not prepare Esri Wayback comparison imagery: {str(e)[:200]}")

    if imagery_2017_url and imagery_2024_url:
        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; background-color: #262730; padding: 6px 12px; border-radius: 6px; margin-bottom: 8px; font-size: 13px; color: #ffffff;">
                <span>👈 <b>2017 View:</b> Esri Wayback Release <code>{wayback_2017_release}</code></span>
                <span>👉 <b>2024 View:</b> Esri Wayback Release <code>{wayback_2024_release}</code></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m = folium.Map(
            location=[float(tile_row["lat"]), float(tile_row["lon"])],
            zoom_start=11,
            tiles=(
                "CartoDB positron"
                if basemap_name == "Light"
                else "OpenStreetMap" if basemap_name == "OpenStreetMap" else None
            ),
        )

        if basemap_name == "Satellite (Esri)":
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri, Maxar, Earthstar Geographics",
                name="Esri Satellite",
                control=False,
            ).add_to(m)

        layer_2017 = folium.TileLayer(
            tiles=imagery_2017_url,
            attr="2017 Imagery",
            name="2017",
            overlay=True,
            control=False,
            max_zoom=18,
        )
        layer_2017.add_to(m)

        layer_2024 = folium.TileLayer(
            tiles=imagery_2024_url,
            attr="2024 Imagery",
            name="2024",
            overlay=True,
            control=False,
            max_zoom=18,
        )
        layer_2024.add_to(m)

        SideBySideLayers(layer_left=layer_2017, layer_right=layer_2024).add_to(m)

        folium.GeoJson(
            marker_geojson(GEOJSON_PATH),
            marker=folium.CircleMarker(radius=4, fill=True, fill_opacity=0.9),
            style_function=lambda f: {
                "color": f["properties"]["col"],
                "fillColor": f["properties"]["col"],
                "weight": 1,
            },
            tooltip=folium.GeoJsonTooltip(fields=["tip"], labels=False),
        ).add_to(m)

        folium.CircleMarker(
            location=[float(tile_row["lat"]), float(tile_row["lon"])],
            radius=8,
            color="#ffffff",
            weight=3,
            fill=True,
            fill_color="#ff0000",
            fill_opacity=0.9,
            tooltip=f"{tile_id} (selected)",
        ).add_to(m)

        map_data = st_folium(
            m, width="100%", height=490, returned_objects=["last_active_drawing"]
        )

        if map_data and map_data.get("last_active_drawing"):
            clicked_id = (map_data["last_active_drawing"].get("properties") or {}).get(
                "tile_id"
            )
            if clicked_id and clicked_id in TILE_SET and clicked_id != tile_id:
                st.session_state["_pending"] = {"selected_tile_id": clicked_id}
                st.rerun()

        st.caption(
            "Click any tile marker to open it for labelling. Drag the swipe divider to compare imagery versions."
        )
    else:
        st.info(
            "The comparison map is unavailable until both imagery layers can be prepared."
        )

st.markdown("---")

with st.expander("🎛️ Layer compositor", expanded=False):
    default_on = {S2_B, START}
    default_op = {START: 0.4, GAIN_RECORDS: 0.7}
    enabled_layers, opacities = {}, {}
    layer_cols = st.columns(3)
    for i, layer in enumerate(list(LAYERS) + DERIVED):
        with layer_cols[i % 3]:
            enabled_layers[layer] = st.checkbox(
                layer, value=layer in default_on, key=f"en_{layer}"
            )
            opacities[layer] = st.slider(
                f"{layer} Opacity",
                0.0,
                1.0,
                default_op.get(layer, 1.0),
                key=f"op_{layer}",
            )
    with st.expander("Cached layers for this tile"):
        for layer in LAYERS:
            st.write(("✅ " if layer_path(tile_id, layer).exists() else "⬜ ") + layer)
        if st.button("Delete this tile's cache (regenerate)"):
            for layer in LAYERS:
                layer_path(tile_id, layer).unlink(missing_ok=True)
            st.rerun()

st.subheader("🛠️ Segmentation tools")
st.caption(
    "Tool and brush size are in the canvas toolbar. Shortcuts: B P R F E, [ ] for size, Ctrl+Z."
)
tool_cols = st.columns([1.5, 1, 1])

with tool_cols[0]:
    CANVAS = st.select_slider(
        "Canvas scale (pixels)",
        options=[512, 768, 1024, 1280],
        key="annotation_canvas_size",
    )

state = _canvas_state(tile_id)
empty_mask = np.zeros((PAINT_RES, PAINT_RES), dtype=bool)

with tool_cols[1]:
    if st.button("Refresh DW", key=f"refresh_dw_{tile_id}", use_container_width=True):
        state["dw_original"] = build_dw_overlay(tile_id)
        state["dw"] = state["dw_original"]
        state["canvas_revision"] = state.get("canvas_revision", 0) + 1
        st.rerun()

with tool_cols[2]:
    if st.button("Remove DW", key=f"remove_dw_{tile_id}", use_container_width=True):
        state["dw"] = _png_from_masks(empty_mask, empty_mask)
        state["canvas_revision"] = state.get("canvas_revision", 0) + 1
        st.rerun()

CANVAS = int(CANVAS)


@st.fragment
def canvas_panel():
    st.subheader(f"🎨 Labelling forest gain {YEAR_A} → {YEAR_B}: `{tile_id}`")
    if "_flash" in st.session_state:
        st.success(st.session_state.pop("_flash"))

    try:
        init_ee()
        comp_key = (
            tile_id,
            is_saved,
            tuple(layer_path(tile_id, l).exists() for l in LAYERS),
            json.dumps([enabled_layers, opacities], sort_keys=True),
        )
        memo = st.session_state.get("_comp_memo")
        if memo is not None and memo[0] == comp_key:
            bg_img, errors, _ = memo[1]
        else:
            result = build_composite_layer(enabled_layers, opacities)
            st.session_state["_comp_memo"] = (comp_key, result)
            bg_img, errors, _ = result
    except Exception as e:
        st.error(
            f"Earth Engine could not be started: {e}\n\nRun `earthengine authenticate` once, then restart the app."
        )
        st.stop()

    for err in errors:
        st.warning("Could not generate " + err)

    # NEW: 2017 reference pane for the side-by-side view
    left_img = None
    if compare_view:
        left_img, left_err = build_s2_image(S2_A)
        if left_err:
            st.warning("Could not generate " + left_err)

    state = _canvas_state(tile_id)
    empty = np.zeros((PAINT_RES, PAINT_RES), dtype=bool)

    if state.get("paint") is None:
        state["paint"] = _png_from_masks(empty, empty)
    if state.get("dw") is None:
        state["dw"] = _png_from_masks(empty, empty)

    green, _ = _masks_from_png(state["paint"])
    _, yellow = _masks_from_png(state["dw"])
    initial_canvas = _png_from_masks(green, yellow)

    canvas_token = f"{tile_id}:{CANVAS}:{state.get('canvas_revision', 0)}"

    result = paint_canvas(
        background=bg_img,
        background_left=left_img,  # NEW
        display_px=CANVAS,
        color="#00C800",
        token=canvas_token,
        initial_paint=initial_canvas,
        key=f"paint_{tile_id}",
        layer="paint",
    )

    if result and result.get("token") == canvas_token and result.get("paint"):
        green_mask, yellow_mask = _masks_from_png(result["paint"])
        state["paint"] = _png_from_masks(green_mask, np.zeros_like(green_mask))
        state["dw"] = _png_from_masks(np.zeros_like(yellow_mask), yellow_mask)

    if st.button("💾 Save forest gain mask", type="primary"):
        green_mask, _ = _masks_from_png(state["paint"])
        _, yellow_mask = _masks_from_png(state["dw"])

        visible_gain = green_mask | yellow_mask
        gain_image = Image.fromarray(visible_gain.astype(np.uint8) * 255)
        gain_image = gain_image.resize((SIZE, SIZE), Image.Resampling.BOX)
        # majority vote per 256-px cell (>= 50% coverage); the old >= 64 (25%) over-filled
        gain = np.asarray(gain_image, dtype=np.uint8) >= 128
        gain = fill_small_holes(gain, HOLE_PX)

        # ignore is effectively unused; keep it zeroed to avoid reintroducing stale DW data
        ignore = np.zeros((SIZE, SIZE), dtype=bool)

        np.savez_compressed(saved_path(tile_id), gain=gain, ignore=ignore)
        SAVED.add(tile_id)
        write_tile_tif(tile_id, BOUNDS)

        gain_pct = 100 * gain.mean()
        with open(LABELS_DIR / f"{tile_id}_meta.json", "w") as f:
            json.dump(
                {
                    "tile_id": tile_id,
                    "x_min_m": BOUNDS[0],
                    "y_min_m": BOUNDS[1],
                    "x_max_m": BOUNDS[2],
                    "y_max_m": BOUNDS[3],
                    "hrl_gain_pct": float(
                        tile_row.get("hrl_gain_pct", tile_row["gain_pct"])
                    ),
                    "woodland_pct": (
                        None
                        if pd.isna(tile_row.get("woodland_pct"))
                        else float(tile_row.get("woodland_pct"))
                    ),
                    "gain_pct": float(tile_row["gain_pct"]),
                    "country": str(tile_row.get("country", "Unknown")),
                    "period": [YEAR_A, YEAR_B],
                    "start": start_mode,
                    "dw_thr": DW_THR,
                    "min_px": MIN_PX,
                },
                f,
                indent=2,
            )

        msg = f"Saved: gain {gain_pct:.1f}% of tile ({int(gain.sum())} px)."
        target = next_unlabelled(tile_id)
        if target is None:
            st.success(msg)
        else:
            st.session_state["_pending"] = {
                "selected_tile_id": target,
                "_flash": f"{msg} Next: `{target}`.",
            }
            st.rerun(scope="app")


canvas_panel()

upcoming, _t = [], tile_id
for _ in range(PREFETCH_AHEAD):
    _t = next_unlabelled(_t)
    if _t is None or _t == tile_id or _t in upcoming:
        break
    upcoming.append(_t)
for _t in upcoming:
    _r = gdf_projected[gdf_projected["tile_id"] == _t].iloc[0]
    _b = tuple(float(_r[k]) for k in ("x_min_m", "y_min_m", "x_max_m", "y_max_m"))
    get_prefetcher().submit(_t, _b)
