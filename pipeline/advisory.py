"""
advisory.py — AgroSat AI Advisory Generator
============================================
Orchestrates the end-to-end pipeline run and assembles final outputs:
  - Crop classification map
  - Moisture stress map (stage-aware)
  - 8-day irrigation advisory raster
  - GeoTIFF exports + summary statistics

This is the main entry point for batch / scheduled pipeline runs.

BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from pipeline.ingest     import generate_demo_data, PILOT_BBOX
from pipeline.features   import (FeatureMatrixBuilder, GrowthStageClassifier,
                                  compute_vci, compute_smi,
                                  vci_to_stress_label, STRESS_LABEL_NAMES)
from pipeline.water_balance import WaterBalanceModel, generate_demo_weather
from pipeline.preprocess import save_geotiff

logger = logging.getLogger("agrosat.advisory")

# ── Constants ─────────────────────────────────────────────────────────────────
CROP_NAMES   = {0: "Rice", 1: "Wheat", 2: "Cotton", 3: "Other"}
CROP_COLORS  = {0: "#27ae60", 1: "#f1c40f", 2: "#2980b9", 3: "#95a5a6"}

OUTPUT_DIR   = Path("outputs")
DATA_DIR     = Path("data")


# ═══════════════════════════════════════════════════════════════════════════════
# ── PIPELINE ORCHESTRATOR ─────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class AgroSatPipeline:
    """
    End-to-end AgroSat AI pipeline orchestrator.

    Run modes:
      - 'demo'   — uses synthetically generated data (no GEE/API needed)
      - 'live'   — pulls real satellite data from GEE + Bhuvan

    Outputs (all written to outputs/):
      - crop_map.npy       / crop_map.tif
      - stress_map.npy     / stress_map.tif
      - advisory_map.npy   / advisory_map.tif
      - pipeline_summary.json
    """

    def __init__(self, mode: str = "demo", output_dir: Path = OUTPUT_DIR):
        self.mode       = mode
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.feature_builder = FeatureMatrixBuilder()
        self.stage_clf       = GrowthStageClassifier()
        self.water_model     = WaterBalanceModel()

        logger.info("AgroSatPipeline initialised (mode=%s).", mode)

    # ── Data Loading ──────────────────────────────────────────────────────────

    def load_data(self, n_pixels: int = 5000) -> dict:
        """Load satellite data — demo or live."""
        if self.mode == "demo":
            raw_dir = DATA_DIR / "raw"
            demo_path = raw_dir / "demo_data.npy"
            if demo_path.exists():
                logger.info("Loading existing demo data from %s.", demo_path)
                data = np.load(demo_path, allow_pickle=True).item()
            else:
                logger.info("Generating fresh demo data.")
                data = generate_demo_data(raw_dir, n_pixels=n_pixels)
            return data
        else:
            raise NotImplementedError(
                "Live mode requires GEE credentials. "
                "Run pipeline/ingest.py --mode gee first."
            )

    # ── Crop Classification ───────────────────────────────────────────────────

    def run_crop_classification(self, data: dict) -> NDArray:
        """
        Run RF + XGBoost ensemble crop classifier.

        Falls back to label-based demo if model file not found.
        """
        model_path = Path("models") / "crop_classifier.pkl"
        if model_path.exists():
            import joblib  # type: ignore
            clf = joblib.load(model_path)
            X = self.feature_builder.build_batch(data)
            predictions = clf.predict(X)
            logger.info("Crop classifier (loaded model) complete.")
        else:
            # Use ground truth labels as demo (model not yet trained)
            predictions = data["labels"].copy()
            logger.info("Crop classifier (demo labels — train model first).")

        # Log class distribution
        unique, counts = np.unique(predictions, return_counts=True)
        for u, c in zip(unique, counts):
            logger.info("  %s: %d pixels (%.1f%%)",
                        CROP_NAMES.get(int(u), "Unknown"), c,
                        100 * c / len(predictions))
        return predictions.astype(np.int8)

    # ── Moisture Stress ───────────────────────────────────────────────────────

    def run_stress_detection(self, data: dict,
                              current_doy: int = 200) -> dict:
        """
        Compute VCI, SMI, growth stage, and categorical stress label.
        Uses LSTM model if available, otherwise threshold-based VCI.

        Returns
        -------
        dict with keys: vci, smi, stages, stress_labels, stage_names
        """
        ndvi_ts  = data["ndvi_ts"]    # (N, T)
        vv_ts    = data["sar_vv_ts"]  # (N, T)
        N, T = ndvi_ts.shape

        # VCI from multi-temporal NDVI
        ndvi_min  = ndvi_ts.min(axis=1)
        ndvi_max  = ndvi_ts.max(axis=1)
        ndvi_curr = ndvi_ts[:, -1]   # most recent composite
        vci = compute_vci(ndvi_curr, ndvi_min, ndvi_max)

        # SMI from SAR VV backscatter
        vv_curr = vv_ts[:, -1]
        vv_min  = vv_ts.min(axis=1)
        vv_max  = vv_ts.max(axis=1)
        smi = compute_smi(vv_curr, vv_min, vv_max)

        # Stress label from VCI
        stress_labels = vci_to_stress_label(vci)

        # Growth stage assignment using SOS/LGP from phenology
        # (use approximate values for demo)
        sos_arr = np.full(N, 150, dtype=np.float32)  # DOY 150 ~ June 1
        lgp_arr = np.full(N, 150, dtype=np.float32)  # 150-day season
        stages  = self.stage_clf.classify_stage_array(
            current_doy, sos_arr, lgp_arr)

        stage_counts = np.bincount(stages, minlength=4)
        for i, cnt in enumerate(stage_counts):
            logger.info("  Stage %s: %d pixels (%.1f%%)",
                        GrowthStageClassifier.STAGE_NAMES[i], cnt,
                        100 * cnt / N)

        logger.info("Stress detection complete. VCI mean=%.1f, SMI mean=%.1f",
                    vci.mean(), smi.mean())
        return dict(vci=vci, smi=smi, stages=stages,
                    stress_labels=stress_labels)

    # ── Irrigation Advisory ───────────────────────────────────────────────────

    def run_irrigation_advisory(self, data: dict,
                                 stress_results: dict,
                                 crop_predictions: NDArray,
                                 current_doy: int = 200) -> dict:
        """
        Generate 8-day pixel-level irrigation advisory.

        Returns
        -------
        dict with keys: et0, etc, deficit, advisory
        """
        N = len(data["ndvi_ts"])

        # Build Kc array (stage-aware, crop-aware)
        kc_array = np.zeros(N, dtype=np.float32)
        for i in range(N):
            crop_name  = CROP_NAMES.get(int(crop_predictions[i]), "Other")
            stage      = int(stress_results["stages"][i])
            kc_array[i] = self.stage_clf.get_kc(crop_name, stage)

        # Generate synthetic weather (replace with real IMD/ERA5 data)
        rng     = np.random.default_rng(current_doy)
        weather = generate_demo_weather(N, rng)

        # Run water balance
        results = self.water_model.run_full_pipeline(
            daily_weather = weather,
            kc_array      = kc_array,
            et_actual     = data["et_actual"],
            rainfall_8day = data["rainfall"],
        )
        return results

    # ── GeoTIFF Export ────────────────────────────────────────────────────────

    def export_geotiffs(self, data: dict,
                         crop_map: NDArray,
                         stress_map: NDArray,
                         advisory_map: NDArray) -> None:
        """
        Reproject point-cloud pixel data to a regular grid and save GeoTIFFs.

        For demo data (scattered pixels), this performs a simple
        nearest-neighbour gridding at 0.01° (~1km) resolution.
        """
        from scipy.interpolate import griddata  # type: ignore

        lat, lon = data["lat"], data["lon"]
        lat_range = (PILOT_BBOX["south"], PILOT_BBOX["north"])
        lon_range = (PILOT_BBOX["west"],  PILOT_BBOX["east"])

        res = 0.01  # degrees (~1km)
        lon_grid = np.arange(lon_range[0], lon_range[1], res)
        lat_grid = np.arange(lat_range[0], lat_range[1], res)
        lon_g, lat_g = np.meshgrid(lon_grid, lat_grid[::-1])

        points = np.column_stack([lon, lat])

        def grid_array(values: NDArray) -> NDArray:
            return griddata(points, values.astype(np.float64),
                            (lon_g, lat_g), method="nearest").astype(np.float32)

        logger.info("Gridding and exporting GeoTIFFs...")

        save_geotiff(
            grid_array(crop_map.astype(np.float32)),
            self.output_dir / "crop_map.tif",
            lat_range, lon_range,
            band_names=["crop_class"],
        )
        save_geotiff(
            grid_array(stress_map.astype(np.float32)),
            self.output_dir / "stress_map.tif",
            lat_range, lon_range,
            band_names=["stress_class"],
        )
        save_geotiff(
            grid_array(advisory_map.astype(np.float32)),
            self.output_dir / "advisory_map.tif",
            lat_range, lon_range,
            band_names=["advisory_class"],
        )
        logger.info("GeoTIFF exports complete → %s/", self.output_dir)

    # ── Full Run ──────────────────────────────────────────────────────────────

    def run(self, n_pixels: int = 5000,
            current_doy: Optional[int] = None) -> dict:
        """
        Execute the complete AgroSat AI pipeline.

        Parameters
        ----------
        n_pixels    : int  — number of pixels in demo mode
        current_doy : int  — day of year for advisory (default: today)

        Returns
        -------
        dict with all pipeline results.
        """
        if current_doy is None:
            current_doy = int(datetime.now().strftime("%j"))

        logger.info("=" * 60)
        logger.info("AgroSat AI Pipeline Run — DOY %d", current_doy)
        logger.info("=" * 60)

        # 1. Load data
        data = self.load_data(n_pixels=n_pixels)

        # 2. Crop classification
        crop_predictions = self.run_crop_classification(data)

        # 3. Moisture stress detection
        stress_results = self.run_stress_detection(data, current_doy)

        # 4. Irrigation advisory
        advisory_results = self.run_irrigation_advisory(
            data, stress_results, crop_predictions, current_doy)

        # 5. Save intermediate arrays
        np.save(self.output_dir / "crop_map.npy",   crop_predictions)
        np.save(self.output_dir / "stress_map.npy", stress_results["stress_labels"])
        np.save(self.output_dir / "advisory_map.npy", advisory_results["advisory"])
        np.save(self.output_dir / "lat.npy", data["lat"])
        np.save(self.output_dir / "lon.npy", data["lon"])

        # 6. Export GeoTIFFs (requires scipy + rasterio)
        try:
            self.export_geotiffs(
                data,
                crop_map     = crop_predictions,
                stress_map   = stress_results["stress_labels"],
                advisory_map = advisory_results["advisory"],
            )
        except Exception as e:
            logger.warning("GeoTIFF export failed: %s (rasterio/scipy needed).", e)

        # 7. Build summary
        N = len(crop_predictions)
        summary = {
            "run_timestamp":  datetime.now().isoformat(),
            "current_doy":    current_doy,
            "n_pixels":       N,
            "pilot_area":     "Krishna–Godavari canal command",
            "crop_distribution": {
                CROP_NAMES[i]: int((crop_predictions == i).sum())
                for i in range(4)
            },
            "stress_distribution": {
                STRESS_LABEL_NAMES[i]: int(
                    (stress_results["stress_labels"] == i).sum())
                for i in range(4)
            },
            "advisory_distribution": {
                WaterBalanceModel.ADVISORY_LABELS[i]: int(
                    (advisory_results["advisory"] == i).sum())
                for i in range(3)
            },
            "mean_vci":      float(stress_results["vci"].mean()),
            "mean_deficit_mm": float(advisory_results["deficit"].mean()),
        }

        import json
        summary_path = self.output_dir / "pipeline_summary.json"
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Pipeline summary saved → %s", summary_path)

        logger.info("=" * 60)
        logger.info("Pipeline run complete.")
        logger.info("=" * 60)

        return {
            "data":            data,
            "crop_map":        crop_predictions,
            "stress_results":  stress_results,
            "advisory_results": advisory_results,
            "summary":         summary,
        }


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="AgroSat AI Pipeline")
    parser.add_argument("--mode",    choices=["demo", "live"], default="demo")
    parser.add_argument("--pixels",  type=int, default=5000)
    parser.add_argument("--doy",     type=int, default=None,
                        help="Day of year (1-365). Default: today.")
    parser.add_argument("--outdir",  default="outputs")
    args = parser.parse_args()

    pipeline = AgroSatPipeline(mode=args.mode, output_dir=Path(args.outdir))
    results  = pipeline.run(n_pixels=args.pixels, current_doy=args.doy)

    print("\n--- Pipeline Summary ----------------------------")
    import json
    print(json.dumps(results["summary"], indent=2))
