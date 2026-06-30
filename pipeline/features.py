"""
features.py — AgroSat AI Feature Engineering Module
====================================================
Computes all spectral, SAR, and derived features used by the ML models:
  - VCI  (Vegetation Condition Index)  — moisture stress indicator
  - SMI  (Soil Moisture Index)         — derived from SAR backscatter
  - Phenological metrics               — SOS, Peak NDVI, LGP
  - Crop growth stage classifier       — rule-based stage assignment
  - Multi-temporal feature matrix      — 200+ features per pixel

BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.features")


# ═══════════════════════════════════════════════════════════════════════════════
# ── VEGETATION CONDITION INDEX (VCI) ──────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def compute_vci(ndvi_current: NDArray,
                ndvi_min: NDArray,
                ndvi_max: NDArray,
                eps: float = 1e-6) -> NDArray:
    """
    Vegetation Condition Index (Kogan 1995).

    VCI = (NDVI_current − NDVI_min) / (NDVI_max − NDVI_min) × 100

    Interpretation:
      VCI < 10  : Extreme stress
      10–35     : Moderate stress
      35–50     : Mild stress
      > 50      : No stress / adequate

    Parameters
    ----------
    ndvi_current : NDArray  — current 16-day NDVI composite
    ndvi_min     : NDArray  — historical minimum NDVI (multi-year)
    ndvi_max     : NDArray  — historical maximum NDVI (multi-year)

    Returns
    -------
    NDArray float32  — VCI in [0, 100]
    """
    denom = np.where((ndvi_max - ndvi_min) > eps,
                     ndvi_max - ndvi_min, eps)
    vci = (ndvi_current - ndvi_min) / denom * 100.0
    return np.clip(vci, 0.0, 100.0).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# ── SOIL MOISTURE INDEX (SMI) ─────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def compute_smi(vv_db: NDArray,
                vv_db_min: NDArray,
                vv_db_max: NDArray,
                eps: float = 1e-6) -> NDArray:
    """
    Soil Moisture Index from SAR VV backscatter.

    SMI = (σ°VV_current − σ°VV_min) / (σ°VV_max − σ°VV_min) × 100

    Higher VV backscatter → wetter soil surface → higher SMI.

    Works independently during cloudy/monsoon conditions (SAR is all-weather).

    Parameters
    ----------
    vv_db     : NDArray  — current VV backscatter (dB)
    vv_db_min : NDArray  — historical minimum VV (dB), dry reference
    vv_db_max : NDArray  — historical maximum VV (dB), wet reference

    Returns
    -------
    NDArray float32  — SMI in [0, 100]
    """
    denom = np.where((vv_db_max - vv_db_min) > eps,
                     vv_db_max - vv_db_min, eps)
    smi = (vv_db - vv_db_min) / denom * 100.0
    return np.clip(smi, 0.0, 100.0).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# ── CROP GROWTH STAGE CLASSIFIER ─────────────────────════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════

class GrowthStageClassifier:
    """
    Rule-based growth stage classifier using phenological metrics.

    Stages (0-indexed):
      0 — Sowing       : DOY in [SOS, SOS + 0.15×LGP]
      1 — Vegetative   : DOY in (above, SOS + 0.50×LGP]
      2 — Flowering    : DOY in (above, SOS + 0.75×LGP]
      3 — Maturity     : DOY in (above, EOS]

    These thresholds are crop-generic; can be overridden per crop.
    """

    STAGE_NAMES = ["Sowing", "Vegetative", "Flowering", "Maturity"]

    # Crop-specific KC (basal crop coefficient) for FAO-56
    KC_TABLE = {
        # crop       : (Kc_ini, Kc_mid, Kc_end)
        "Rice":       (1.05, 1.20, 0.90),
        "Wheat":      (0.30, 1.15, 0.25),
        "Cotton":     (0.35, 1.20, 0.60),
        "Maize":      (0.30, 1.20, 0.35),
        "Sugarcane":  (0.40, 1.25, 0.75),
        "Groundnut":  (0.40, 1.15, 0.60),
        "Other":      (0.50, 1.00, 0.50),
    }

    def classify_stage(self, current_doy: int,
                       sos: int, lgp: int) -> int:
        """
        Assign growth stage for a pixel given current DOY and phenology.

        Parameters
        ----------
        current_doy : int  — current day of year (1–365)
        sos         : int  — start-of-season DOY
        lgp         : int  — length of growing period (days)

        Returns
        -------
        int  — stage index (0–3)
        """
        if lgp <= 0:
            return 0

        relative_doy = current_doy - sos
        if relative_doy < 0:
            return 0
        elif relative_doy <= 0.15 * lgp:
            return 0  # Sowing
        elif relative_doy <= 0.50 * lgp:
            return 1  # Vegetative
        elif relative_doy <= 0.75 * lgp:
            return 2  # Flowering
        else:
            return 3  # Maturity

    def classify_stage_array(self, current_doy: int,
                             sos_arr: NDArray,
                             lgp_arr: NDArray) -> NDArray:
        """
        Vectorised growth stage classification for arrays of pixels.

        Returns
        -------
        NDArray int8  — stage index per pixel (0–3)
        """
        stages = np.zeros(len(sos_arr), dtype=np.int8)
        rel_doy = current_doy - sos_arr
        frac = np.where(lgp_arr > 0, rel_doy / lgp_arr, 0.0)
        stages = np.where(frac < 0,    0, stages)
        stages = np.where((frac >= 0) & (frac <= 0.15), 0, stages)
        stages = np.where((frac > 0.15) & (frac <= 0.50), 1, stages)
        stages = np.where((frac > 0.50) & (frac <= 0.75), 2, stages)
        stages = np.where(frac > 0.75, 3, stages)
        return stages

    def get_kc(self, crop_name: str, stage: int) -> float:
        """
        Get FAO-56 crop coefficient (Kc) for given crop and growth stage.

        Stage → Kc mapping:
          0 (Sowing)    → Kc_ini
          1 (Vegetative)→ interpolate ini→mid
          2 (Flowering) → Kc_mid
          3 (Maturity)  → interpolate mid→end
        """
        kc_ini, kc_mid, kc_end = self.KC_TABLE.get(
            crop_name, self.KC_TABLE["Other"])

        if stage == 0:
            return kc_ini
        elif stage == 1:
            return (kc_ini + kc_mid) / 2.0
        elif stage == 2:
            return kc_mid
        else:
            return (kc_mid + kc_end) / 2.0


# ═══════════════════════════════════════════════════════════════════════════════
# ── FEATURE MATRIX BUILDER ────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureMatrixBuilder:
    """
    Assembles the 200+ feature matrix for ML model training / inference.

    Feature Groups:
      A. Spectral (per-timestep):
         NDVI, EVI, NDWI, LAI              → 4 × T features
      B. SAR (per-timestep):
         VV_dB, VH_dB, VV/VH ratio         → 3 × T features
      C. GLCM Texture (SAR VV):
         contrast, dissimilarity,
         homogeneity, energy, correlation   → 5 × T_sar features
      D. Temporal Aggregates:
         NDVI mean, std, min, max, range    → 5 features
         SAR VV mean, std                  → 2 features
         SAR VH mean, std                  → 2 features
      E. Phenological:
         SOS, Peak NDVI, Peak DOY, LGP, EOS → 5 features
      F. Stress Indices:
         VCI, SMI                           → 2 features
      G. Positional:
         lat, lon                           → 2 features
    """

    def build(self, pixel_data: dict) -> NDArray:
        """
        Build a feature vector for a single pixel.

        Parameters
        ----------
        pixel_data : dict with keys:
          ndvi_ts    : NDArray (T,)
          evi_ts     : NDArray (T,)   [optional]
          ndwi_ts    : NDArray (T,)   [optional]
          lai_ts     : NDArray (T,)   [optional]
          vv_ts      : NDArray (Tsar,)
          vh_ts      : NDArray (Tsar,)
          glcm       : dict           [optional]
          pheno      : dict (sos, peak_ndvi, peak_doy, lgp, eos)
          vci        : float
          smi        : float
          lat        : float
          lon        : float

        Returns
        -------
        NDArray float32  — 1D feature vector
        """
        features = []

        # A — Spectral time-series
        for key in ["ndvi_ts", "evi_ts", "ndwi_ts", "lai_ts"]:
            ts = pixel_data.get(key, pixel_data.get("ndvi_ts",
                                np.zeros(12)))
            features.extend(ts.tolist())

        # B — SAR time-series
        vv = pixel_data.get("vv_ts", np.zeros(8))
        vh = pixel_data.get("vh_ts", np.zeros(8))
        ratio = vv - vh
        features.extend(vv.tolist())
        features.extend(vh.tolist())
        features.extend(ratio.tolist())

        # C — GLCM (last SAR acquisition)
        glcm = pixel_data.get("glcm", {})
        for prop in ["contrast", "dissimilarity",
                     "homogeneity", "energy", "correlation"]:
            val = glcm.get(prop, 0.0)
            features.append(float(val) if np.isscalar(val) else float(val.mean()))

        # D — Temporal aggregates
        ndvi_ts = pixel_data.get("ndvi_ts", np.zeros(12))
        vv_ts   = pixel_data.get("vv_ts",   np.zeros(8))
        vh_ts   = pixel_data.get("vh_ts",   np.zeros(8))
        for ts in [ndvi_ts, vv_ts, vh_ts]:
            clean = ts[~np.isnan(ts)] if np.any(np.isnan(ts)) else ts
            if len(clean) == 0:
                clean = np.array([0.0])
            features.extend([clean.mean(), clean.std(), clean.min(),
                              clean.max(), clean.max() - clean.min()])

        # E — Phenological metrics
        pheno = pixel_data.get("pheno", {})
        for key in ["sos", "peak_ndvi", "peak_doy", "lgp", "eos"]:
            features.append(float(pheno.get(key, 0.0) or 0.0))

        # F — Stress indices
        features.append(float(pixel_data.get("vci", 50.0)))
        features.append(float(pixel_data.get("smi", 50.0)))

        # G — Position
        features.append(float(pixel_data.get("lat", 0.0)))
        features.append(float(pixel_data.get("lon", 0.0)))

        return np.array(features, dtype=np.float32)

    def build_batch(self, batch_data: dict) -> NDArray:
        """
        Build feature matrix for N pixels.

        Parameters
        ----------
        batch_data : dict with same keys as pixel_data but each
                     value has an extra leading dimension N.

        Returns
        -------
        NDArray  — shape (N, n_features) float32
        """
        N = len(batch_data["ndvi_ts"])
        rows = []
        for i in range(N):
            pixel = {
                "ndvi_ts":  batch_data["ndvi_ts"][i],
                "vv_ts":    batch_data["sar_vv_ts"][i],
                "vh_ts":    batch_data["sar_vh_ts"][i],
                "pheno":    {k: batch_data.get("pheno_" + k, np.zeros(N))[i]
                             for k in ["sos", "peak_ndvi", "peak_doy", "lgp", "eos"]},
                "vci":      batch_data.get("vci", np.full(N, 50.0))[i],
                "smi":      batch_data.get("smi", np.full(N, 50.0))[i],
                "lat":      batch_data.get("lat", np.zeros(N))[i],
                "lon":      batch_data.get("lon", np.zeros(N))[i],
            }
            rows.append(self.build(pixel))

        X = np.vstack(rows)
        logger.info("Feature matrix built: shape=%s", X.shape)
        return X


# ─── Helper: stress label from VCI ───────────────────────────────────────────

def vci_to_stress_label(vci: NDArray) -> NDArray:
    """
    Convert VCI values to categorical stress labels.

    0 — No Stress   (VCI ≥ 50)
    1 — Mild        (35 ≤ VCI < 50)
    2 — Moderate    (10 ≤ VCI < 35)
    3 — Severe      (VCI < 10)
    """
    labels = np.zeros_like(vci, dtype=np.int8)
    labels = np.where(vci < 50, 1, labels)   # Mild
    labels = np.where(vci < 35, 2, labels)   # Moderate
    labels = np.where(vci < 10, 3, labels)   # Severe
    return labels


STRESS_LABEL_NAMES = {0: "No Stress", 1: "Mild", 2: "Moderate", 3: "Severe"}
STRESS_COLORS      = {0: "#2ecc71",   1: "#f1c40f", 2: "#e67e22", 3: "#e74c3c"}


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, T, Tsar = 100, 12, 8

    batch = {
        "ndvi_ts":   rng.uniform(0.2, 0.9, (N, T)).astype(np.float32),
        "sar_vv_ts": rng.uniform(-20, -8, (N, Tsar)).astype(np.float32),
        "sar_vh_ts": rng.uniform(-28, -15, (N, Tsar)).astype(np.float32),
        "lat":       rng.uniform(15.5, 18.5, N).astype(np.float32),
        "lon":       rng.uniform(78.5, 82.0, N).astype(np.float32),
    }

    builder = FeatureMatrixBuilder()
    X = builder.build_batch(batch)
    print(f"Feature matrix shape: {X.shape}")

    gsc = GrowthStageClassifier()
    stages = gsc.classify_stage_array(200, np.full(N, 120), np.full(N, 150))
    print(f"Stage distribution: {np.bincount(stages)}")
