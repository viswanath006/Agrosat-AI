"""
preprocess.py — AgroSat AI Pre-Processing Module
=================================================
Handles:
  - Optical: Atmospheric correction hints, cloud masking, band math
  - SAR: Refined Lee speckle filter, radiometric calibration,
          GLCM texture features (VV, VH, VV/VH)
  - Temporal: 16-day NDVI compositing, phenological metrics
              (SOS, Peak NDVI, LGP)

All outputs are written as GeoTIFFs (EPSG:4326) into data/processed/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.preprocess")


# ═══════════════════════════════════════════════════════════════════════════════
# ── OPTICAL PREPROCESSING ──────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class OpticalPreprocessor:
    """
    Atmospheric correction + cloud masking + spectral index computation.

    For GEE-exported Surface Reflectance products (S2 SR), atmospheric
    correction is already applied (Sen2Cor on the ESA side).
    This class handles:
      1. Rescaling to [0, 1] reflectance
      2. Cloud masking using the QA band or SCL
      3. Computing NDVI, EVI, NDWI, LAI
    """

    # Sentinel-2 SR scale factor
    S2_SCALE = 1e-4

    def rescale(self, band_array: NDArray, scale: float = None) -> NDArray:
        """
        Rescale integer DN values to physical reflectance.

        Parameters
        ----------
        band_array : NDArray  — raw integer reflectance (0–10000 for S2)
        scale      : float    — scale factor (default 1e-4 for S2 SR)

        Returns
        -------
        NDArray  — float32 reflectance in [0, 1]
        """
        sf = scale if scale is not None else self.S2_SCALE
        return np.clip(band_array.astype(np.float32) * sf, 0.0, 1.0)

    def cloud_mask_from_scl(self, scl: NDArray) -> NDArray:
        """
        Generate a boolean cloud mask from Sentinel-2 SCL band.

        SCL values considered valid (True = clear pixel):
          4  — Vegetation
          5  — Not vegetated
          6  — Water
          7  — Unclassified (kept to avoid data loss)

        Parameters
        ----------
        scl : NDArray  — SCL class array (uint8)

        Returns
        -------
        NDArray bool  — True where pixel is clear
        """
        valid_classes = {4, 5, 6, 7}
        mask = np.zeros_like(scl, dtype=bool)
        for cls in valid_classes:
            mask |= (scl == cls)
        cloud_fraction = 1 - mask.mean()
        logger.debug("Cloud fraction: %.1f%%", cloud_fraction * 100)
        return mask

    # ── Spectral Indices ────────────────────────────────────────────────────

    @staticmethod
    def compute_ndvi(nir: NDArray, red: NDArray,
                     eps: float = 1e-6) -> NDArray:
        """
        Normalised Difference Vegetation Index.
        NDVI = (NIR − RED) / (NIR + RED)
        Range: [−1, 1], healthy vegetation typically 0.4–0.9
        """
        ndvi = (nir - red) / (nir + red + eps)
        return np.clip(ndvi, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def compute_evi(nir: NDArray, red: NDArray, blue: NDArray,
                    G: float = 2.5, C1: float = 6.0,
                    C2: float = 7.5, L: float = 1.0) -> NDArray:
        """
        Enhanced Vegetation Index (less sensitive to canopy background).
        EVI = G × (NIR−RED) / (NIR + C1×RED − C2×BLUE + L)
        """
        denom = nir + C1 * red - C2 * blue + L + 1e-6
        evi = G * (nir - red) / denom
        return np.clip(evi, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def compute_ndwi(green: NDArray, nir: NDArray,
                     eps: float = 1e-6) -> NDArray:
        """
        Normalised Difference Water Index (Gao 1996).
        NDWI = (GREEN − NIR) / (GREEN + NIR)
        Positive values → open water / high moisture
        """
        ndwi = (green - nir) / (green + nir + eps)
        return np.clip(ndwi, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def compute_lai(ndvi: NDArray) -> NDArray:
        """
        Leaf Area Index approximation from NDVI (Baret & Guyot 1991).
        LAI = −(1/0.5) × ln((0.69 − NDVI) / 0.59)
        Clipped to [0, 8] m²/m²
        """
        ratio = np.clip((0.69 - ndvi) / 0.59, 1e-6, None)
        lai = -(1.0 / 0.5) * np.log(ratio)
        return np.clip(lai, 0.0, 8.0).astype(np.float32)

    def process_scene(self, bands: dict) -> dict:
        """
        Full optical pre-processing pipeline for one scene.

        Parameters
        ----------
        bands : dict with keys 'blue', 'green', 'red', 'nir',
                'swir1', 'swir2', 'scl'  — all raw DN arrays

        Returns
        -------
        dict with keys: ndvi, evi, ndwi, lai, cloud_mask
        """
        # Rescale all bands
        blue  = self.rescale(bands["blue"])
        green = self.rescale(bands["green"])
        red   = self.rescale(bands["red"])
        nir   = self.rescale(bands["nir"])

        # Cloud mask
        cloud_mask = self.cloud_mask_from_scl(bands["scl"])

        # Apply mask
        def mask_band(b):
            out = b.copy()
            out[~cloud_mask] = np.nan
            return out

        nir_m, red_m, green_m, blue_m = (mask_band(b)
                                          for b in [nir, red, green, blue])

        ndvi = self.compute_ndvi(nir_m, red_m)
        evi  = self.compute_evi(nir_m, red_m, blue_m)
        ndwi = self.compute_ndwi(green_m, nir_m)
        lai  = self.compute_lai(ndvi)

        logger.info("Scene processed. NDVI mean=%.3f (cloud-free pixels: %.1f%%)",
                    np.nanmean(ndvi), cloud_mask.mean() * 100)
        return dict(ndvi=ndvi, evi=evi, ndwi=ndwi, lai=lai, cloud_mask=cloud_mask)


# ═══════════════════════════════════════════════════════════════════════════════
# ── SAR PREPROCESSING ─────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class SARPreprocessor:
    """
    SAR Pre-Processing Pipeline for Sentinel-1 / EOS-04.

    Steps:
      1. Convert linear power to dB: σ°_dB = 10×log10(σ°)
      2. Apply Refined Lee speckle filter (5×5 window)
      3. Compute VV/VH cross-polarisation ratio
      4. Extract GLCM texture features (contrast, dissimilarity,
         homogeneity, energy, correlation)
    """

    # ── Radiometric Calibration ─────────────────────────────────────────────

    @staticmethod
    def linear_to_db(linear: NDArray, clip_min: float = 1e-6) -> NDArray:
        """
        Convert linear backscatter power to decibels.
        σ°_dB = 10 × log₁₀(σ°_linear)

        Parameters
        ----------
        linear   : NDArray  — linear power values (GEE S1 GRD in dB already)
        clip_min : float    — minimum value to avoid log(0)

        Returns
        -------
        NDArray float32  — backscatter in dB
        """
        return (10.0 * np.log10(np.clip(linear, clip_min, None))).astype(np.float32)

    @staticmethod
    def db_to_linear(db: NDArray) -> NDArray:
        """Convert dB backscatter back to linear power."""
        return np.power(10.0, db / 10.0).astype(np.float32)

    # ── Refined Lee Speckle Filter ──────────────────────────────────────────

    @staticmethod
    def refined_lee_filter(image: NDArray, window_size: int = 5) -> NDArray:
        """
        Refined Lee adaptive speckle filter for SAR images.

        Algorithm (simplified):
          - Compute local mean and variance in a sliding window
          - Estimate noise variance from ENL (Equivalent Number of Looks)
          - Adaptive weight W = 1 − Var_noise / Var_local
          - Filtered = Mean + W × (original − Mean)

        Parameters
        ----------
        image       : NDArray  — 2D SAR backscatter image (linear scale)
        window_size : int      — filter kernel size (odd, default 5)

        Returns
        -------
        NDArray float32  — speckle-filtered image
        """
        try:
            from scipy.ndimage import uniform_filter  # type: ignore
        except ImportError:
            logger.warning("scipy not available — skipping speckle filter.")
            return image.astype(np.float32)

        img = image.astype(np.float64)
        pad = window_size // 2

        # Local mean and variance
        local_mean = uniform_filter(img, size=window_size)
        local_sq_mean = uniform_filter(img ** 2, size=window_size)
        local_var = local_sq_mean - local_mean ** 2

        # Global noise variance estimate (ENL = 1 for GRD → speckle_var = 1)
        enl = 1.0  # Equivalent Number of Looks for Sentinel-1 GRD IW
        noise_var = (local_mean ** 2) / enl

        # Adaptive weight
        weight = np.where(local_var > 0,
                          1.0 - noise_var / np.maximum(local_var, 1e-10),
                          0.0)
        weight = np.clip(weight, 0.0, 1.0)

        filtered = local_mean + weight * (img - local_mean)
        logger.debug("Lee filter applied (window=%d).", window_size)
        return filtered.astype(np.float32)

    # ── Cross-pol Ratio ─────────────────────────────────────────────────────

    @staticmethod
    def vv_vh_ratio(vv_db: NDArray, vh_db: NDArray) -> NDArray:
        """
        VV/VH cross-polarisation ratio in dB.
        Ratio_dB = VV_dB − VH_dB
        Sensitive to crop structure and volume scattering.
        """
        return (vv_db - vh_db).astype(np.float32)

    # ── GLCM Texture Features ───────────────────────────────────────────────

    @staticmethod
    def compute_glcm_features(image: NDArray, levels: int = 64,
                              window: int = 5) -> dict:
        """
        Compute Grey-Level Co-occurrence Matrix (GLCM) texture features.

        Features computed (per pixel via sliding window):
          - Contrast    : local intensity variation
          - Dissimilarity: similar to contrast but linear
          - Homogeneity : inverse difference moment
          - Energy      : uniformity (ASM)
          - Correlation : linear dependency between pixels

        Parameters
        ----------
        image  : NDArray  — 2D normalised image [0, levels-1]
        levels : int      — number of grey levels (64 for efficiency)
        window : int      — sliding window size

        Returns
        -------
        dict  — keys: contrast, dissimilarity, homogeneity, energy, correlation
        """
        try:
            from skimage.feature import graycomatrix, graycoprops  # type: ignore
            from scipy.ndimage import generic_filter  # type: ignore
        except ImportError:
            logger.warning("scikit-image/scipy not found — returning zero textures.")
            return {k: np.zeros_like(image, dtype=np.float32)
                    for k in ["contrast", "dissimilarity",
                               "homogeneity", "energy", "correlation"]}

        # Quantise to [0, levels-1]
        mn, mx = image.min(), image.max()
        if mx > mn:
            img_q = ((image - mn) / (mx - mn) * (levels - 1)).astype(np.uint8)
        else:
            img_q = np.zeros_like(image, dtype=np.uint8)

        rows, cols = img_q.shape
        half = window // 2
        props = {p: np.zeros((rows, cols), dtype=np.float32)
                 for p in ["contrast", "dissimilarity",
                            "homogeneity", "energy", "correlation"]}

        # Slide window (sub-sample for speed in production)
        for r in range(half, rows - half):
            for c in range(half, cols - half):
                patch = img_q[r - half:r + half + 1, c - half:c + half + 1]
                glcm = graycomatrix(patch, distances=[1],
                                    angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                    levels=levels, symmetric=True, normed=True)
                for prop in props:
                    props[prop][r, c] = graycoprops(glcm, prop).mean()

        logger.debug("GLCM features computed for %dx%d image.", rows, cols)
        return props

    def process_sar_scene(self, vv_linear: NDArray,
                           vh_linear: NDArray) -> dict:
        """
        Full SAR pre-processing pipeline.

        Parameters
        ----------
        vv_linear : NDArray  — VV backscatter in linear power scale
        vh_linear : NDArray  — VH backscatter in linear power scale

        Returns
        -------
        dict with keys: vv_db, vh_db, ratio, glcm_vv (5 texture bands)
        """
        # Speckle filter (in linear domain)
        vv_filt = self.refined_lee_filter(vv_linear)
        vh_filt = self.refined_lee_filter(vh_linear)

        # Convert to dB
        vv_db = self.linear_to_db(vv_filt)
        vh_db = self.linear_to_db(vh_filt)

        # Cross-pol ratio
        ratio = self.vv_vh_ratio(vv_db, vh_db)

        # GLCM on VV only (computationally intensive — do on sub-tile)
        glcm = self.compute_glcm_features(vv_db)

        logger.info("SAR scene processed. VV mean=%.2f dB, VH mean=%.2f dB",
                    np.nanmean(vv_db), np.nanmean(vh_db))
        return dict(vv_db=vv_db, vh_db=vh_db, ratio=ratio, glcm=glcm)


# ═══════════════════════════════════════════════════════════════════════════════
# ── TEMPORAL COMPOSITING & PHENOLOGY ──────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class TemporalProcessor:
    """
    Temporal compositing and phenological metric extraction.

    Methods:
      - 16-day NDVI max-value composite (MVC) — suppresses residual cloud
      - SOS  — Start of Season (date of rapid NDVI rise)
      - Peak NDVI — maximum greenness date
      - LGP  — Length of Growing Period (days)
    """

    @staticmethod
    def max_value_composite(ndvi_stack: NDArray,
                            nodata: float = np.nan) -> NDArray:
        """
        16-day Maximum Value Composite (MVC) to reduce cloud effects.

        Parameters
        ----------
        ndvi_stack : NDArray  — shape (T, H, W) — time × height × width
        nodata     : float    — NaN values are ignored

        Returns
        -------
        NDArray  — shape (H, W) — composite NDVI
        """
        return np.nanmax(ndvi_stack, axis=0).astype(np.float32)

    @staticmethod
    def extract_phenology(ndvi_ts: NDArray,
                          doy_labels: list) -> dict:
        """
        Extract phenological metrics from an NDVI time-series.

        Parameters
        ----------
        ndvi_ts   : NDArray  — shape (T,) — single-pixel NDVI time-series
        doy_labels: list     — Day-of-Year values corresponding to each step

        Returns
        -------
        dict with keys: sos_doy, peak_ndvi, peak_doy, lgp_days, eos_doy
        """
        if len(ndvi_ts) < 3:
            return dict(sos_doy=None, peak_ndvi=None,
                        peak_doy=None, lgp_days=None, eos_doy=None)

        ts = np.where(np.isnan(ndvi_ts), 0.0, ndvi_ts)
        peak_idx = int(np.argmax(ts))
        peak_ndvi = float(ts[peak_idx])
        peak_doy  = doy_labels[peak_idx]

        # SOS: first timestep where NDVI exceeds 20% of peak (ascending)
        threshold = 0.20 * peak_ndvi
        sos_idx = 0
        for i in range(peak_idx):
            if ts[i] >= threshold:
                sos_idx = i
                break
        sos_doy = doy_labels[sos_idx]

        # EOS: last timestep after peak where NDVI drops below 20% of peak
        eos_idx = peak_idx
        for i in range(peak_idx, len(ts)):
            if ts[i] >= threshold:
                eos_idx = i
        eos_doy = doy_labels[min(eos_idx, len(doy_labels) - 1)]

        lgp_days = eos_doy - sos_doy if eos_doy > sos_doy else 0

        return dict(sos_doy=sos_doy, peak_ndvi=peak_ndvi,
                    peak_doy=peak_doy, lgp_days=lgp_days, eos_doy=eos_doy)

    def build_phenology_map(self, ndvi_stack: NDArray,
                            doy_labels: list) -> dict:
        """
        Apply phenology extraction to every pixel in a 3D NDVI stack.

        Parameters
        ----------
        ndvi_stack : NDArray  — shape (T, N_pixels)
        doy_labels : list     — DOY per timestep

        Returns
        -------
        dict with keys: sos, peak_ndvi, peak_doy, lgp, eos
                        each shape (N_pixels,)
        """
        T, N = ndvi_stack.shape
        results = {k: np.zeros(N, dtype=np.float32)
                   for k in ["sos", "peak_ndvi", "peak_doy", "lgp", "eos"]}

        for i in range(N):
            p = self.extract_phenology(ndvi_stack[:, i], doy_labels)
            results["sos"][i]       = p["sos_doy"] or 0
            results["peak_ndvi"][i] = p["peak_ndvi"] or 0
            results["peak_doy"][i]  = p["peak_doy"] or 0
            results["lgp"][i]       = p["lgp_days"] or 0
            results["eos"][i]       = p["eos_doy"] or 0

        logger.info("Phenology map built. Mean LGP=%.1f days, "
                    "mean Peak NDVI=%.3f",
                    results["lgp"].mean(), results["peak_ndvi"].mean())
        return results


# ── GeoTIFF I/O Helpers ────────────────────────────────────────────────────────

def save_geotiff(array: NDArray, out_path: Path,
                 lat_range: Tuple[float, float],
                 lon_range: Tuple[float, float],
                 nodata: float = -9999.0,
                 band_names: Optional[list] = None) -> None:
    """
    Save a 2D or 3D NumPy array as a georeferenced GeoTIFF (EPSG:4326).

    Parameters
    ----------
    array    : NDArray  — (H, W) or (bands, H, W)
    out_path : Path     — output file path
    lat_range: tuple    — (south, north) degrees
    lon_range: tuple    — (west, east) degrees
    nodata   : float    — NoData fill value
    band_names: list    — optional band descriptions
    """
    try:
        import rasterio  # type: ignore
        from rasterio.transform import from_bounds  # type: ignore
    except ImportError:
        logger.error("rasterio not installed. Cannot save GeoTIFF.")
        return

    if array.ndim == 2:
        array = array[np.newaxis, ...]  # (1, H, W)

    n_bands, height, width = array.shape
    transform = from_bounds(
        west=lon_range[0], south=lat_range[0],
        east=lon_range[1], north=lat_range[1],
        width=width, height=height,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        out_path,
        mode="w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_bands,
        dtype=rasterio.float32,
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata,
        compress="lzw",
    ) as dst:
        array_filled = np.where(np.isnan(array), nodata, array).astype(np.float32)
        dst.write(array_filled)
        if band_names:
            for i, name in enumerate(band_names, 1):
                dst.update_tags(i, name=name)

    logger.info("Saved GeoTIFF: %s  shape=%s", out_path, array.shape)


def load_geotiff(tif_path: Path) -> Tuple[NDArray, dict]:
    """
    Load a GeoTIFF into a NumPy array with metadata.

    Returns
    -------
    array : NDArray  — (bands, H, W) float32
    meta  : dict     — rasterio metadata including CRS, transform
    """
    try:
        import rasterio  # type: ignore
    except ImportError:
        raise ImportError("Install rasterio: pip install rasterio")

    with rasterio.open(tif_path) as src:
        array = src.read().astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            array[array == nodata] = np.nan
        meta = src.meta
        logger.info("Loaded GeoTIFF: %s  shape=%s  CRS=%s",
                    tif_path.name, array.shape, src.crs)
    return array, meta


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    # Test optical
    opt = OpticalPreprocessor()
    dummy_bands = {
        "blue":  np.random.randint(200, 1000, (100, 100), dtype=np.int16),
        "green": np.random.randint(300, 1200, (100, 100), dtype=np.int16),
        "red":   np.random.randint(300, 1500, (100, 100), dtype=np.int16),
        "nir":   np.random.randint(2000, 6000, (100, 100), dtype=np.int16),
        "scl":   np.full((100, 100), 4, dtype=np.uint8),  # all vegetation
    }
    result = opt.process_scene(dummy_bands)
    print("NDVI range:", result["ndvi"].min(), "–", result["ndvi"].max())

    # Test SAR
    sar = SARPreprocessor()
    vv = np.random.uniform(0.001, 0.5, (50, 50)).astype(np.float32)
    vh = np.random.uniform(0.001, 0.2, (50, 50)).astype(np.float32)
    sar_out = sar.process_sar_scene(vv, vh)
    print("VV dB range:", sar_out["vv_db"].min(), "–", sar_out["vv_db"].max())

    # Test phenology
    tp = TemporalProcessor()
    doys = list(range(1, 365, 30))
    ndvi_ts = np.array([0.2, 0.35, 0.55, 0.72, 0.80, 0.78, 0.65, 0.50,
                        0.38, 0.28, 0.22, 0.18])
    pheno = tp.extract_phenology(ndvi_ts, doys)
    print("Phenology:", pheno)
