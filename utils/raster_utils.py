"""
raster_utils.py — AgroSat AI Raster Utility Functions
======================================================
Common geospatial raster operations used across the pipeline:
  - Reprojection / resampling
  - Zonal statistics over field polygons
  - Colour ramp mapping (class → RGB for visualisation)
  - GeoTIFF → PNG thumbnail export
  - Folium layer helper
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.raster_utils")


# ── Reprojection ──────────────────────────────────────────────────────────────

def reproject_raster(src_path: Path, dst_path: Path,
                      dst_crs: str = "EPSG:4326",
                      resampling_method: str = "nearest") -> None:
    """
    Reproject a GeoTIFF to target CRS using rasterio + GDAL warp.

    Parameters
    ----------
    src_path  : Path  — input GeoTIFF
    dst_path  : Path  — output GeoTIFF
    dst_crs   : str   — target coordinate reference system
    resampling_method : str — 'nearest' | 'bilinear' | 'cubic'
    """
    try:
        import rasterio  # type: ignore
        from rasterio.warp import (calculate_default_transform,  # type: ignore
                                    reproject, Resampling)
    except ImportError:
        logger.error("rasterio not installed.")
        return

    method_map = {
        "nearest":  Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic":    Resampling.cubic,
    }
    resampling = method_map.get(resampling_method, Resampling.nearest)

    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({"crs": dst_crs, "transform": transform,
                       "width": width, "height": height})

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dst_path, "w", **kwargs) as dst:
            for band in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band),
                    destination=rasterio.band(dst, band),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                )
    logger.info("Reprojected %s → %s (%s)", src_path.name, dst_path.name, dst_crs)


# ── Zonal Statistics ──────────────────────────────────────────────────────────

def zonal_statistics(raster_path: Path, vector_path: Path,
                      stats: List[str] = None) -> "geopandas.GeoDataFrame":
    """
    Compute zonal statistics of a raster over vector polygon features.

    Parameters
    ----------
    raster_path : Path  — GeoTIFF (single band)
    vector_path : Path  — Shapefile / GeoJSON with field polygons
    stats       : list  — rasterstats stat names (default: mean, std, min, max)

    Returns
    -------
    GeoDataFrame with polygon attributes + raster statistics columns.
    """
    try:
        import geopandas as gpd  # type: ignore
        from rasterstats import zonal_stats  # type: ignore
    except ImportError:
        logger.error("geopandas / rasterstats not installed.")
        return None

    stats = stats or ["mean", "std", "min", "max", "count"]
    gdf   = gpd.read_file(vector_path)
    result= zonal_stats(gdf, str(raster_path), stats=stats, geojson_out=False)

    for stat in stats:
        gdf[f"raster_{stat}"] = [r.get(stat) for r in result]

    logger.info("Zonal stats computed for %d polygons.", len(gdf))
    return gdf


# ── Colour Mapping ────────────────────────────────────────────────────────────

# Crop type palette (class → RGB uint8)
CROP_PALETTE = {
    0: (46, 204, 113),    # Rice   — green
    1: (241, 196, 15),    # Wheat  — yellow
    2: (41, 128, 185),    # Cotton — blue
    3: (149, 165, 166),   # Other  — grey
}

# Stress palette (class → RGB)
STRESS_PALETTE = {
    0: (46, 204, 113),    # No Stress  — green
    1: (241, 196, 15),    # Mild       — yellow
    2: (230, 126, 34),    # Moderate   — orange
    3: (231, 76, 60),     # Severe     — red
}

# Advisory palette (class → RGB)
ADVISORY_PALETTE = {
    0: (39, 174, 96),     # Adequate    — green
    1: (230, 126, 34),    # Monitor     — orange
    2: (192, 57, 43),     # Irrigate Now— red
}


def class_array_to_rgb(class_array: NDArray,
                        palette: dict) -> NDArray:
    """
    Convert integer class map to RGB image using a colour palette.

    Parameters
    ----------
    class_array : NDArray  — (H, W) int class indices
    palette     : dict     — {class_id: (R, G, B)} uint8

    Returns
    -------
    NDArray uint8  — (H, W, 3) RGB image
    """
    H, W = class_array.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id, colour in palette.items():
        mask = (class_array == cls_id)
        rgb[mask] = colour
    return rgb


def save_rgb_preview(class_array: NDArray, palette: dict,
                      out_path: Path, dpi: int = 150) -> None:
    """
    Save a colour-mapped class raster as a PNG preview image.

    Parameters
    ----------
    class_array : NDArray  — (H, W) class array
    palette     : dict     — colour palette
    out_path    : Path     — output PNG path
    dpi         : int      — resolution
    """
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        logger.error("Pillow not installed. pip install Pillow")
        return

    rgb = class_array_to_rgb(class_array, palette)
    img = Image.fromarray(rgb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))
    logger.info("RGB preview saved → %s", out_path)


# ── Folium Raster Overlay Helper ─────────────────────────────────────────────

def add_raster_to_folium(folium_map: "folium.Map",
                           class_array: NDArray,
                           palette: dict,
                           bounds: List[List[float]],
                           layer_name: str = "Layer",
                           opacity: float = 0.7) -> None:
    """
    Overlay a colour-mapped class raster on a Folium map as an ImageOverlay.

    Parameters
    ----------
    folium_map   : folium.Map
    class_array  : NDArray  — (H, W) class map
    palette      : dict     — colour palette
    bounds       : list     — [[south, west], [north, east]]
    layer_name   : str
    opacity      : float    — layer transparency
    """
    try:
        import folium  # type: ignore
        from io import BytesIO
        import base64
        from PIL import Image  # type: ignore
    except ImportError:
        logger.error("folium / Pillow not installed.")
        return

    rgb = class_array_to_rgb(class_array, palette)
    img = Image.fromarray(rgb)
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    data_url = f"data:image/png;base64,{encoded}"

    folium.raster_layers.ImageOverlay(
        image   = data_url,
        bounds  = bounds,
        opacity = opacity,
        name    = layer_name,
    ).add_to(folium_map)
    logger.info("Added %s overlay to Folium map.", layer_name)


# ── Grid Interpolation (point → raster) ──────────────────────────────────────

def points_to_grid(lat: NDArray, lon: NDArray, values: NDArray,
                    resolution: float = 0.01,
                    bbox: dict = None,
                    method: str = "nearest") -> Tuple[NDArray, dict]:
    """
    Interpolate scattered point observations onto a regular grid.

    Parameters
    ----------
    lat, lon  : NDArray  — point coordinates
    values    : NDArray  — observed values at each point
    resolution: float   — grid cell size in degrees (~1km at 0.01°)
    bbox      : dict    — {west, south, east, north}; default auto
    method    : str     — 'nearest' | 'linear' | 'cubic'

    Returns
    -------
    grid   : NDArray  — (H, W) gridded values
    extent : dict     — {west, south, east, north, resolution}
    """
    from scipy.interpolate import griddata  # type: ignore

    if bbox is None:
        bbox = {"west":  lon.min(),  "east":  lon.max(),
                "south": lat.min(),  "north": lat.max()}

    lon_vec = np.arange(bbox["west"],  bbox["east"],  resolution)
    lat_vec = np.arange(bbox["north"], bbox["south"], -resolution)  # N→S
    lon_g, lat_g = np.meshgrid(lon_vec, lat_vec)

    grid = griddata(
        points=(lon, lat),
        values=values.astype(np.float64),
        xi=(lon_g, lat_g),
        method=method,
    ).astype(np.float32)

    extent = {**bbox, "resolution": resolution}
    return grid, extent


# ── Raster Statistics ─────────────────────────────────────────────────────────

def compute_raster_stats(array: NDArray,
                          mask: Optional[NDArray] = None) -> dict:
    """
    Compute descriptive statistics for a raster array.

    Parameters
    ----------
    array : NDArray  — 2D or 1D array of values
    mask  : NDArray  — boolean mask (True = valid pixels)

    Returns
    -------
    dict with keys: mean, std, min, max, median, p5, p95, valid_count
    """
    data = array.ravel()
    if mask is not None:
        data = data[mask.ravel()]
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return {k: None for k in ["mean", "std", "min", "max",
                                   "median", "p5", "p95", "valid_count"]}
    return {
        "mean":        float(np.mean(data)),
        "std":         float(np.std(data)),
        "min":         float(np.min(data)),
        "max":         float(np.max(data)),
        "median":      float(np.median(data)),
        "p5":          float(np.percentile(data, 5)),
        "p95":         float(np.percentile(data, 95)),
        "valid_count": int(len(data)),
    }
