"""
ingest.py — AgroSat AI Data Ingestion Module
============================================
Handles satellite data retrieval from:
  - Google Earth Engine (Sentinel-2, Sentinel-1, MODIS, Landsat)
  - ISRO Bhuvan / Bhoonidhi (LISS-III, AWiFS, EOS-04 SAR)

BAH 2026 | PS-06 | Pilot Area: Krishna–Godavari basin canal command area
"""

from __future__ import annotations

import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import requests
import numpy as np

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("agrosat.ingest")

# ── Constants ─────────────────────────────────────────────────────────────────
# Pilot: Krishna–Godavari canal command area (rough bounding box)
PILOT_BBOX = {
    "west":  78.5,
    "south": 15.5,
    "east":  82.0,
    "north": 18.5,
}

# GEE Collection IDs
GEE_COLLECTIONS = {
    "sentinel2_sr":   "COPERNICUS/S2_SR_HARMONIZED",
    "sentinel1_grd":  "COPERNICUS/S1_GRD",
    "modis_ndvi":     "MODIS/006/MOD13Q1",
    "modis_et":       "MODIS/006/MOD16A2",
    "landsat8_sr":    "LANDSAT/LC08/C02/T1_L2",
    "imd_rainfall":   "UCSB-CHG/CHIRPS/DAILY",   # proxy for IMD (GEE accessible)
}

# ── GEE Authentication & Init ────────────────────────────────────────────────

def init_gee(service_account: Optional[str] = None,
             key_file: Optional[str] = None) -> None:
    """
    Initialise the Google Earth Engine Python API.

    For headless/colab environments supply a service account + JSON key.
    Falls back to interactive browser-based authentication.

    Parameters
    ----------
    service_account : str, optional
        GEE service account email.
    key_file : str, optional
        Path to the service-account JSON key file.
    """
    try:
        import ee  # type: ignore
    except ImportError:
        raise ImportError("Install earthengine-api: pip install earthengine-api")

    try:
        if service_account and key_file:
            credentials = ee.ServiceAccountCredentials(service_account, key_file)
            ee.Initialize(credentials)
            logger.info("GEE initialised via service account: %s", service_account)
        else:
            ee.Initialize()
            logger.info("GEE initialised via stored credentials / browser auth.")
    except Exception as exc:
        logger.warning("GEE init failed (%s). Running in DEMO mode.", exc)


# ── Geometry Helpers ─────────────────────────────────────────────────────────

def bbox_to_ee_geometry(bbox: dict) -> "ee.Geometry.Rectangle":
    """Convert a lat/lon bounding-box dict to a GEE Geometry."""
    import ee  # type: ignore
    return ee.Geometry.Rectangle(
        [bbox["west"], bbox["south"], bbox["east"], bbox["north"]]
    )


# ── Sentinel-2 (Optical) ─────────────────────────────────────────────────────

class Sentinel2Ingestor:
    """
    Fetches Sentinel-2 Surface Reflectance imagery from GEE.

    Applies:
      - Date range filtering
      - Cloud cover threshold (< max_cloud_cover %)
      - Spatial clipping to AOI
      - Band selection (B2–B12 + SCL cloud mask)
    """

    BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "SCL"]
    BAND_NAMES = ["Blue", "Green", "Red", "RE1", "RE2", "RE3",
                  "NIR", "NIR8A", "SWIR1", "SWIR2", "SCL"]

    def __init__(self, aoi_bbox: dict = PILOT_BBOX, max_cloud_cover: float = 20.0):
        self.aoi_bbox = aoi_bbox
        self.max_cloud_cover = max_cloud_cover
        try:
            import ee  # type: ignore
            self.ee = ee
            self.aoi = bbox_to_ee_geometry(aoi_bbox)
        except Exception:
            self.ee = None
            self.aoi = None
            logger.warning("GEE not available — Sentinel2Ingestor in demo mode.")

    def fetch(self, start_date: str, end_date: str) -> Optional["ee.ImageCollection"]:
        """
        Retrieve a Sentinel-2 SR image collection for given date range.

        Parameters
        ----------
        start_date : str  — "YYYY-MM-DD"
        end_date   : str  — "YYYY-MM-DD"

        Returns
        -------
        ee.ImageCollection filtered by date, cloud cover, and AOI.
        """
        if self.ee is None:
            logger.warning("GEE unavailable — returning None.")
            return None

        ee = self.ee
        logger.info("Fetching Sentinel-2 SR: %s → %s (cloud ≤ %s%%)",
                    start_date, end_date, self.max_cloud_cover)

        collection = (
            ee.ImageCollection(GEE_COLLECTIONS["sentinel2_sr"])
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", self.max_cloud_cover))
            .select(self.BANDS, self.BAND_NAMES)
        )

        count = collection.size().getInfo()
        logger.info("Retrieved %d Sentinel-2 scenes.", count)
        return collection

    def cloud_mask(self, image: "ee.Image") -> "ee.Image":
        """
        Apply Sentinel-2 SCL-based cloud / shadow mask.
        SCL classes kept: 4 (vegetation), 5 (bare soil), 6 (water),
        11 (snow — kept for completeness).
        """
        scl = image.select("SCL")
        # Valid pixels: vegetation(4), not_vegetated(5), water(6)
        valid_mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
        return image.updateMask(valid_mask)

    def export_to_drive(self, image: "ee.Image", filename: str,
                        folder: str = "AgroSat_S2") -> None:
        """Export a GEE image to Google Drive as GeoTIFF (EPSG:4326)."""
        import ee  # type: ignore
        task = ee.batch.Export.image.toDrive(
            image=image.clip(self.aoi),
            description=filename,
            folder=folder,
            fileNamePrefix=filename,
            region=self.aoi,
            scale=10,
            crs="EPSG:4326",
            maxPixels=1e10,
            fileFormat="GeoTIFF",
        )
        task.start()
        logger.info("GEE export task started: %s → Drive/%s", filename, folder)


# ── Sentinel-1 (SAR) ─────────────────────────────────────────────────────────

class Sentinel1Ingestor:
    """
    Fetches Sentinel-1 GRD C-band SAR data from GEE.

    Parameters
    ----------
    polarisation : list  — ["VV", "VH"] (default dual-pol)
    pass_direction : str — "ASCENDING" | "DESCENDING"
    """

    def __init__(self, aoi_bbox: dict = PILOT_BBOX,
                 polarisation: list = None,
                 pass_direction: str = "DESCENDING"):
        self.aoi_bbox = aoi_bbox
        self.polarisation = polarisation or ["VV", "VH"]
        self.pass_direction = pass_direction
        try:
            import ee  # type: ignore
            self.ee = ee
            self.aoi = bbox_to_ee_geometry(aoi_bbox)
        except Exception:
            self.ee = None
            self.aoi = None

    def fetch(self, start_date: str, end_date: str) -> Optional["ee.ImageCollection"]:
        """
        Retrieve Sentinel-1 GRD IW imagery.

        Returns
        -------
        Collection with VV, VH backscatter (dB scale after log transform).
        """
        if self.ee is None:
            return None

        ee = self.ee
        logger.info("Fetching Sentinel-1 GRD: %s → %s (%s)",
                    start_date, end_date, self.pass_direction)

        collection = (
            ee.ImageCollection(GEE_COLLECTIONS["sentinel1_grd"])
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.eq("orbitProperties_pass", self.pass_direction))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(self.polarisation)
        )

        count = collection.size().getInfo()
        logger.info("Retrieved %d Sentinel-1 scenes.", count)
        return collection

    def export_to_drive(self, image: "ee.Image", filename: str,
                        folder: str = "AgroSat_S1") -> None:
        """Export SAR image to Google Drive (30m resolution)."""
        import ee  # type: ignore
        task = ee.batch.Export.image.toDrive(
            image=image.clip(self.aoi),
            description=filename,
            folder=folder,
            fileNamePrefix=filename,
            region=self.aoi,
            scale=10,
            crs="EPSG:4326",
            maxPixels=1e10,
        )
        task.start()
        logger.info("SAR export task started: %s", filename)


# ── MODIS NDVI (16-day) ───────────────────────────────────────────────────────

class MODISIngestor:
    """Fetches MODIS MOD13Q1 (16-day NDVI/EVI) and MOD16A2 (8-day ET)."""

    def __init__(self, aoi_bbox: dict = PILOT_BBOX):
        self.aoi_bbox = aoi_bbox
        try:
            import ee  # type: ignore
            self.ee = ee
            self.aoi = bbox_to_ee_geometry(aoi_bbox)
        except Exception:
            self.ee = None
            self.aoi = None

    def fetch_ndvi(self, start_date: str, end_date: str) -> Optional["ee.ImageCollection"]:
        """MOD13Q1 — 250m 16-day NDVI + EVI composite."""
        if self.ee is None:
            return None
        ee = self.ee
        logger.info("Fetching MODIS MOD13Q1 NDVI: %s → %s", start_date, end_date)
        return (
            ee.ImageCollection(GEE_COLLECTIONS["modis_ndvi"])
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .select(["NDVI", "EVI"])
            .map(lambda img: img.multiply(0.0001))  # scale factor
        )

    def fetch_actual_et(self, start_date: str, end_date: str) -> Optional["ee.ImageCollection"]:
        """MOD16A2 — 8-day actual evapotranspiration (mm/8-day)."""
        if self.ee is None:
            return None
        ee = self.ee
        logger.info("Fetching MODIS MOD16A2 ET: %s → %s", start_date, end_date)
        return (
            ee.ImageCollection(GEE_COLLECTIONS["modis_et"])
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .select(["ET"])
            .map(lambda img: img.multiply(0.1))   # scale factor → mm/8-day
        )


# ── IMD Rainfall (CHIRPS proxy) ───────────────────────────────────────────────

class RainfallIngestor:
    """
    Fetches daily rainfall from CHIRPS (proxy for IMD grid in GEE).
    For production, swap with IMD gridded rainfall via Bhuvan API.
    """

    def __init__(self, aoi_bbox: dict = PILOT_BBOX):
        self.aoi_bbox = aoi_bbox
        try:
            import ee  # type: ignore
            self.ee = ee
            self.aoi = bbox_to_ee_geometry(aoi_bbox)
        except Exception:
            self.ee = None
            self.aoi = None

    def fetch_8day_accumulation(self, start_date: str) -> Optional["ee.Image"]:
        """
        Sum daily rainfall over an 8-day window starting at start_date.

        Returns
        -------
        ee.Image  — single-band cumulative rainfall (mm)
        """
        if self.ee is None:
            return None
        ee = self.ee
        end_dt = (datetime.strptime(start_date, "%Y-%m-%d") +
                  timedelta(days=8)).strftime("%Y-%m-%d")
        logger.info("Fetching CHIRPS rainfall: %s → %s", start_date, end_dt)
        return (
            ee.ImageCollection(GEE_COLLECTIONS["imd_rainfall"])
            .filterBounds(self.aoi)
            .filterDate(start_date, end_dt)
            .select(["precipitation"])
            .sum()
            .rename("rainfall_mm")
        )


# ── EOS-04 / Bhuvan Stub ──────────────────────────────────────────────────────

class BhuvanIngestor:
    """
    Placeholder ingestor for ISRO Bhuvan / Bhoonidhi products.

    Supported sensors (via Bhuvan WMS/WCS API):
      - LISS-III (23.5m, multi-spectral)
      - AWiFS (56m, wide-swath)
      - EOS-04 SAR (C-band, 25m)

    API docs: https://bhuvan.nrsc.gov.in/api
    Replace BHUVAN_API_KEY with your registered key from NRSC.
    """

    BHUVAN_BASE_URL = "https://bhuvan-app1.nrsc.gov.in/api/v1"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("BHUVAN_API_KEY", "DEMO_KEY")
        logger.info("BhuvanIngestor initialised (API key: %s...)", self.api_key[:8])

    def list_scenes(self, sensor: str, bbox: dict,
                    start_date: str, end_date: str) -> list:
        """
        Query Bhuvan catalogue for available scenes.

        Parameters
        ----------
        sensor : str — "LISSIII" | "AWiFS" | "EOS04_SAR"

        Returns
        -------
        list of scene metadata dicts.
        """
        params = {
            "sensor": sensor,
            "west":  bbox["west"],
            "south": bbox["south"],
            "east":  bbox["east"],
            "north": bbox["north"],
            "startDate": start_date,
            "endDate":   end_date,
            "apiKey":    self.api_key,
        }
        try:
            resp = requests.get(f"{self.BHUVAN_BASE_URL}/catalogue", params=params,
                                timeout=30)
            resp.raise_for_status()
            scenes = resp.json().get("scenes", [])
            logger.info("Bhuvan catalogue: %d %s scenes found.", len(scenes), sensor)
            return scenes
        except requests.RequestException as exc:
            logger.warning("Bhuvan API error: %s. Returning empty list.", exc)
            return []

    def download_scene(self, scene_id: str, out_dir: Path) -> Optional[Path]:
        """Download a scene GeoTIFF by scene_id to out_dir."""
        out_dir.mkdir(parents=True, exist_ok=True)
        url = f"{self.BHUVAN_BASE_URL}/download/{scene_id}"
        params = {"apiKey": self.api_key}
        try:
            resp = requests.get(url, params=params, stream=True, timeout=120)
            resp.raise_for_status()
            out_path = out_dir / f"{scene_id}.tif"
            with open(out_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=8192):
                    fh.write(chunk)
            logger.info("Downloaded scene %s → %s", scene_id, out_path)
            return out_path
        except requests.RequestException as exc:
            logger.error("Scene download failed: %s", exc)
            return None


# ── Demo Data Generator (no GEE required) ────────────────────────────────────

def generate_demo_data(out_dir: Path, n_pixels: int = 5000,
                       n_timesteps: int = 12) -> dict:
    """
    Generate synthetic demo arrays that mimic real satellite products.
    Used for local testing without GEE credentials.

    Returns
    -------
    dict with keys: ndvi_ts, sar_vv_ts, sar_vh_ts, rainfall, et_actual,
                    lat, lon, labels
    """
    rng = np.random.default_rng(42)
    logger.info("Generating demo data: %d pixels × %d timesteps", n_pixels, n_timesteps)

    # Lat/lon grid within pilot area
    lat = rng.uniform(PILOT_BBOX["south"], PILOT_BBOX["north"], n_pixels)
    lon = rng.uniform(PILOT_BBOX["west"],  PILOT_BBOX["east"],  n_pixels)

    # Simulate seasonal NDVI trajectories per crop class
    # Classes: 0=Rice, 1=Wheat, 2=Cotton, 3=Other
    labels = rng.integers(0, 4, n_pixels)
    ndvi_ts = np.zeros((n_pixels, n_timesteps))
    for i, cls in enumerate(labels):
        t = np.linspace(0, 2 * np.pi, n_timesteps)
        if cls == 0:   # Rice — peaks mid-Kharif
            base = 0.55 + 0.25 * np.sin(t + 0.5)
        elif cls == 1: # Wheat — peaks mid-Rabi
            base = 0.50 + 0.22 * np.sin(t + np.pi)
        elif cls == 2: # Cotton — dual peak
            base = 0.45 + 0.18 * np.sin(t) + 0.10 * np.sin(2 * t)
        else:          # Other — low NDVI
            base = 0.25 + 0.10 * np.sin(t)
        ndvi_ts[i] = np.clip(base + rng.normal(0, 0.03, n_timesteps), 0.0, 1.0)

    # SAR backscatter (dB) correlated with NDVI
    sar_vv_ts = -15 + 3 * ndvi_ts + rng.normal(0, 1.5, (n_pixels, n_timesteps))
    sar_vh_ts = -22 + 4 * ndvi_ts + rng.normal(0, 1.5, (n_pixels, n_timesteps))

    # 8-day rainfall (mm) — monsoon seasonality
    t8 = np.linspace(0, 2 * np.pi, n_pixels)
    rainfall = np.clip(30 * np.sin(t8 / 2) + rng.normal(0, 5, n_pixels), 0, 120)

    # Actual ET (mm/8-day)
    et_actual = np.clip(25 + 10 * ndvi_ts[:, -1] + rng.normal(0, 3, n_pixels), 5, 60)

    demo = {
        "ndvi_ts":    ndvi_ts.astype(np.float32),
        "sar_vv_ts":  sar_vv_ts.astype(np.float32),
        "sar_vh_ts":  sar_vh_ts.astype(np.float32),
        "rainfall":   rainfall.astype(np.float32),
        "et_actual":  et_actual.astype(np.float32),
        "lat":        lat.astype(np.float32),
        "lon":        lon.astype(np.float32),
        "labels":     labels.astype(np.int32),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "demo_data.npy", demo)
    logger.info("Demo data saved to %s/demo_data.npy", out_dir)
    return demo


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AgroSat AI — Data Ingestor")
    parser.add_argument("--mode",   choices=["gee", "bhuvan", "demo"], default="demo")
    parser.add_argument("--start",  default="2023-07-01")
    parser.add_argument("--end",    default="2023-12-31")
    parser.add_argument("--outdir", default="data/raw")
    args = parser.parse_args()

    out = Path(args.outdir)

    if args.mode == "gee":
        init_gee()
        s2 = Sentinel2Ingestor()
        col = s2.fetch(args.start, args.end)
        logger.info("Sentinel-2 collection: %s", col)

    elif args.mode == "bhuvan":
        bhuvan = BhuvanIngestor()
        scenes = bhuvan.list_scenes("LISSIII", PILOT_BBOX, args.start, args.end)
        logger.info("Available LISS-III scenes: %d", len(scenes))

    else:  # demo
        generate_demo_data(out)
        logger.info("Demo data generated in %s", out)
