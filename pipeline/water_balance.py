"""
water_balance.py — AgroSat AI Water Balance Module
===================================================
Implements FAO-56 Penman-Monteith Reference Evapotranspiration (ET₀)
and crop water balance to determine irrigation demand.

Method:
  ETc     = Kc × ET₀               (crop water requirement)
  Deficit = ETc − ET_actual − Rain  (8-day water deficit, mm)
  Advisory= thresholded deficit map → Irrigate Now / Monitor / Adequate

Outputs:
  - ET₀ raster (mm/day)
  - ETc raster (mm/8-day, crop + stage aware)
  - Deficit raster (mm/8-day)
  - Advisory raster (0=Adequate, 1=Monitor, 2=Irrigate Now)

Reference: Allen et al. (1998) FAO-56
BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.water_balance")


# ═══════════════════════════════════════════════════════════════════════════════
# ── FAO-56 PENMAN-MONTEITH REFERENCE ET₀ ─────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class PenmanMonteith:
    """
    FAO-56 Penman-Monteith Reference Evapotranspiration (ET₀).

    Computes daily ET₀ (mm/day) from standard meteorological inputs.
    All units follow FAO-56 notation.

    Formula:
      ET₀ = [0.408 Δ(Rn−G) + γ(900/(T+273)) u₂(es−ea)] /
            [Δ + γ(1 + 0.34 u₂)]

    Where:
      Rn : Net radiation (MJ/m²/day)
      G  : Soil heat flux density (≈ 0 daily) (MJ/m²/day)
      T  : Mean air temperature (°C)
      u₂ : Wind speed at 2m height (m/s)
      es : Saturation vapour pressure (kPa)
      ea : Actual vapour pressure (kPa)
      Δ  : Slope of saturation vapour pressure curve (kPa/°C)
      γ  : Psychrometric constant (kPa/°C)
    """

    def saturation_vapour_pressure(self, T: NDArray) -> NDArray:
        """es [kPa] from air temperature T [°C]. FAO-56 Eq.11."""
        return 0.6108 * np.exp(17.27 * T / (T + 237.3))

    def delta_svp(self, T: NDArray) -> NDArray:
        """Δ — slope of SVP curve [kPa/°C]. FAO-56 Eq.13."""
        return 4098.0 * self.saturation_vapour_pressure(T) / (T + 237.3) ** 2

    def psychrometric_constant(self, altitude: float = 100.0) -> float:
        """γ [kPa/°C] from altitude [m]. FAO-56 Eq.8."""
        P = 101.3 * ((293.0 - 0.0065 * altitude) / 293.0) ** 5.26
        return 0.000665 * P

    def net_radiation_from_sunshine(self, lat_rad: float, doy: int,
                                    T_min: NDArray, T_max: NDArray,
                                    sunshine_frac: NDArray = None,
                                    elevation: float = 100.0) -> NDArray:
        """
        Estimate daily net radiation Rn [MJ/m²/day] from sunshine fraction.

        Uses extraterrestrial radiation (Ra) approach (FAO-56 Eq.21–40).

        Parameters
        ----------
        lat_rad       : float  — latitude in radians
        doy           : int    — day of year (1–365)
        T_min, T_max  : NDArray — daily min/max temperature [°C]
        sunshine_frac : NDArray — ratio n/N [0, 1]; if None, assume 0.6
        elevation     : float  — metres above sea level
        """
        if sunshine_frac is None:
            sunshine_frac = np.full_like(T_min, 0.6, dtype=np.float32)

        T_mean = (T_min + T_max) / 2.0

        # Solar declination [rad] (FAO-56 Eq.24)
        delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)

        # Sunset hour angle [rad] (FAO-56 Eq.25)
        ws = np.arccos(-np.tan(lat_rad) * np.tan(delta))

        # Inverse relative Earth-Sun distance (FAO-56 Eq.23)
        dr = 1 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)

        # Extraterrestrial radiation Ra [MJ/m²/day] (FAO-56 Eq.21)
        Ra = (24.0 * 60.0 / np.pi * 0.082 * dr *
              (ws * np.sin(lat_rad) * np.sin(delta) +
               np.cos(lat_rad) * np.cos(delta) * np.sin(ws)))

        # Solar radiation Rs [MJ/m²/day] (FAO-56 Eq.35)
        Rs = (0.25 + 0.50 * sunshine_frac) * Ra

        # Clear-sky solar radiation Rso (FAO-56 Eq.37)
        Rso = (0.75 + 2e-5 * elevation) * Ra

        # Net shortwave radiation Rns (FAO-56 Eq.38, albedo=0.23 grass ref)
        Rns = (1.0 - 0.23) * Rs

        # Net longwave radiation Rnl (FAO-56 Eq.39)
        T_min_K = T_min + 273.16
        T_max_K = T_max + 273.16
        e_a = self.saturation_vapour_pressure(T_min)   # approximate
        Rnl = (4.903e-9 * (T_max_K ** 4 + T_min_K ** 4) / 2.0 *
               (0.34 - 0.14 * np.sqrt(e_a)) *
               (1.35 * Rs / (Rso + 1e-6) - 0.35))

        Rn = Rns - Rnl
        return Rn.astype(np.float32)

    def compute_et0(self, T_mean: NDArray, T_min: NDArray, T_max: NDArray,
                    u2: NDArray, RH_mean: NDArray,
                    Rn: NDArray,
                    G: Optional[NDArray] = None) -> NDArray:
        """
        Compute daily reference ET₀ [mm/day] using FAO-56 PM equation.

        Parameters
        ----------
        T_mean   : NDArray  — mean daily air temperature [°C]
        T_min    : NDArray  — minimum daily temperature [°C]
        T_max    : NDArray  — maximum daily temperature [°C]
        u2       : NDArray  — wind speed at 2m [m/s]
        RH_mean  : NDArray  — mean relative humidity [%]
        Rn       : NDArray  — net radiation [MJ/m²/day]
        G        : NDArray  — soil heat flux [MJ/m²/day]; default = 0

        Returns
        -------
        NDArray float32  — ET₀ in mm/day (clipped to ≥ 0)
        """
        if G is None:
            G = np.zeros_like(T_mean)

        γ = self.psychrometric_constant()
        Δ = self.delta_svp(T_mean)

        # Saturation vapour pressure
        es_max = self.saturation_vapour_pressure(T_max)
        es_min = self.saturation_vapour_pressure(T_min)
        es = (es_max + es_min) / 2.0

        # Actual vapour pressure from RH
        ea = RH_mean / 100.0 * es

        # Vapour pressure deficit
        vpd = np.clip(es - ea, 0.0, None)

        # FAO-56 PM numerator
        numer = (0.408 * Δ * (Rn - G) +
                 γ * (900.0 / (T_mean + 273.0)) * u2 * vpd)

        # FAO-56 PM denominator
        denom = Δ + γ * (1.0 + 0.34 * u2)

        et0 = numer / (denom + 1e-6)
        return np.clip(et0, 0.0, None).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# ── CROP WATER BALANCE & IRRIGATION ADVISORY ──────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class WaterBalanceModel:
    """
    8-day crop water balance and irrigation advisory generator.

    Process:
      1. Compute ET₀ (FAO-56 PM) — 8-day sum from daily values
      2. ETc = Kc × ET₀           — stage-aware (Kc from GrowthStage)
      3. Deficit = ETc − ET_actual − Rainfall
      4. Advisory = threshold classification

    Advisory Thresholds (mm/8-day):
      deficit > 40 mm  → 2  : Irrigate Now   (critical)
      20–40 mm         → 1  : Monitor        (moderate)
      < 20 mm          → 0  : Adequate       (no action)
    """

    # Advisory thresholds [mm/8-day]
    IRRIGATE_THRESHOLD = 40.0   # mm — critical deficit → irrigate immediately
    MONITOR_THRESHOLD  = 20.0   # mm — moderate deficit → plan irrigation

    # Advisory labels and colours
    ADVISORY_LABELS = {0: "Adequate", 1: "Monitor", 2: "Irrigate Now"}
    ADVISORY_COLORS = {0: "#27ae60", 1: "#e67e22", 2: "#c0392b"}

    def __init__(self, irrigate_thresh: float = None,
                 monitor_thresh: float = None):
        if irrigate_thresh is not None:
            self.IRRIGATE_THRESHOLD = irrigate_thresh
        if monitor_thresh is not None:
            self.MONITOR_THRESHOLD = monitor_thresh
        self.pm = PenmanMonteith()

    def compute_8day_et0(self, daily_weather: dict) -> NDArray:
        """
        Compute 8-day cumulative ET₀ from daily weather grids.

        Parameters
        ----------
        daily_weather : dict with keys (each value: NDArray (8, N_pixels)):
          T_mean, T_min, T_max, u2, RH_mean, Rn

        Returns
        -------
        NDArray float32  — 8-day sum ET₀ (mm/8-day) shape (N_pixels,)
        """
        et0_8day = np.zeros(daily_weather["T_mean"].shape[1], dtype=np.float32)
        for d in range(8):
            et0_daily = self.pm.compute_et0(
                T_mean  = daily_weather["T_mean"][d],
                T_min   = daily_weather["T_min"][d],
                T_max   = daily_weather["T_max"][d],
                u2      = daily_weather["u2"][d],
                RH_mean = daily_weather["RH_mean"][d],
                Rn      = daily_weather["Rn"][d],
            )
            et0_8day += et0_daily
        logger.debug("8-day ET₀ computed. Mean=%.2f mm", et0_8day.mean())
        return et0_8day

    def compute_etc(self, et0_8day: NDArray, kc_array: NDArray) -> NDArray:
        """
        Crop water requirement ETc = Kc × ET₀.

        Parameters
        ----------
        et0_8day  : NDArray  — reference ET₀ (mm/8-day)
        kc_array  : NDArray  — crop coefficient per pixel (stage-aware)

        Returns
        -------
        NDArray float32  — ETc (mm/8-day)
        """
        return (kc_array * et0_8day).astype(np.float32)

    def compute_deficit(self, etc: NDArray,
                        et_actual: NDArray,
                        rainfall_8day: NDArray) -> NDArray:
        """
        Irrigation water deficit per pixel.

        Deficit = ETc − ET_actual − Rainfall_8day

        Positive deficit → irrigation needed.
        Negative deficit → adequate water / water logging risk.

        Parameters
        ----------
        etc           : NDArray  — crop ET requirement (mm/8-day)
        et_actual     : NDArray  — MODIS MOD16 actual ET (mm/8-day)
        rainfall_8day : NDArray  — cumulative rainfall (mm/8-day)

        Returns
        -------
        NDArray float32  — deficit (mm), may be negative
        """
        deficit = etc - et_actual - rainfall_8day
        logger.info("Water deficit stats — mean=%.1f mm, max=%.1f mm, "
                    "fraction needing irrigation=%.1f%%",
                    deficit.mean(), deficit.max(),
                    (deficit > self.IRRIGATE_THRESHOLD).mean() * 100)
        return deficit.astype(np.float32)

    def generate_advisory(self, deficit: NDArray) -> NDArray:
        """
        Convert deficit array to 3-class advisory raster.

        Returns
        -------
        NDArray int8:
          0 — Adequate     (deficit < 20 mm)
          1 — Monitor      (20 ≤ deficit < 40 mm)
          2 — Irrigate Now (deficit ≥ 40 mm)
        """
        advisory = np.zeros_like(deficit, dtype=np.int8)
        advisory = np.where(deficit >= self.MONITOR_THRESHOLD,  1, advisory)
        advisory = np.where(deficit >= self.IRRIGATE_THRESHOLD, 2, advisory)
        counts = np.bincount(advisory.flatten(), minlength=3)
        total  = advisory.size
        logger.info("Advisory: Adequate=%d%%, Monitor=%d%%, Irrigate Now=%d%%",
                    int(counts[0]/total*100),
                    int(counts[1]/total*100),
                    int(counts[2]/total*100))
        return advisory

    def run_full_pipeline(self, daily_weather: dict,
                          kc_array: NDArray,
                          et_actual: NDArray,
                          rainfall_8day: NDArray) -> dict:
        """
        Execute full 8-day water balance pipeline.

        Parameters
        ----------
        daily_weather : dict  — daily met grids (see compute_8day_et0)
        kc_array      : NDArray  — Kc per pixel (from GrowthStageClassifier)
        et_actual     : NDArray  — MODIS actual ET (mm/8-day)
        rainfall_8day : NDArray  — cumulative rainfall (mm/8-day)

        Returns
        -------
        dict with keys: et0, etc, deficit, advisory
        """
        et0      = self.compute_8day_et0(daily_weather)
        etc      = self.compute_etc(et0, kc_array)
        deficit  = self.compute_deficit(etc, et_actual, rainfall_8day)
        advisory = self.generate_advisory(deficit)
        return dict(et0=et0, etc=etc, deficit=deficit, advisory=advisory)


# ── Demo Weather Generator ────────────────────────────────────────────────────

def generate_demo_weather(n_pixels: int, rng: np.random.Generator = None) -> dict:
    """
    Generate realistic 8-day weather grids for the Krishna-Godavari basin.
    Used for demo / testing when actual weather data is unavailable.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    shape = (8, n_pixels)  # 8 days × N pixels

    T_max  = rng.uniform(28, 38, shape).astype(np.float32)
    T_min  = T_max - rng.uniform(8, 14, shape).astype(np.float32)
    T_mean = (T_max + T_min) / 2.0
    u2     = rng.uniform(1.0, 4.0, shape).astype(np.float32)
    RH     = rng.uniform(50, 85, shape).astype(np.float32)

    # Approximate Rn (MJ/m²/day) for tropical India
    Rn = rng.uniform(8, 18, shape).astype(np.float32)

    return dict(T_mean=T_mean, T_min=T_min, T_max=T_max,
                u2=u2, RH_mean=RH, Rn=Rn)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    N = 1000

    weather     = generate_demo_weather(N, rng)
    kc_arr      = rng.uniform(0.9, 1.2, N).astype(np.float32)
    et_actual   = rng.uniform(10, 40, N).astype(np.float32)
    rain_8day   = rng.uniform(0, 60, N).astype(np.float32)

    model   = WaterBalanceModel()
    results = model.run_full_pipeline(weather, kc_arr, et_actual, rain_8day)

    print(f"ET₀  (8-day mean): {results['et0'].mean():.2f} mm")
    print(f"ETc  (8-day mean): {results['etc'].mean():.2f} mm")
    print(f"Deficit     mean:  {results['deficit'].mean():.2f} mm")
    unique, counts = np.unique(results["advisory"], return_counts=True)
    for u, c in zip(unique, counts):
        label = WaterBalanceModel.ADVISORY_LABELS[int(u)]
        print(f"  {label}: {c} pixels ({100*c/N:.1f}%)")
