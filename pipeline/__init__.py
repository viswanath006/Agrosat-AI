"""
AgroSat AI — pipeline package
"""
from pipeline.ingest       import (init_gee, Sentinel2Ingestor, Sentinel1Ingestor,
                                    MODISIngestor, RainfallIngestor, BhuvanIngestor,
                                    generate_demo_data, PILOT_BBOX)
from pipeline.preprocess   import (OpticalPreprocessor, SARPreprocessor,
                                    TemporalProcessor, save_geotiff, load_geotiff)
from pipeline.features     import (FeatureMatrixBuilder, GrowthStageClassifier,
                                    compute_vci, compute_smi, vci_to_stress_label,
                                    STRESS_LABEL_NAMES, STRESS_COLORS)
from pipeline.water_balance import (PenmanMonteith, WaterBalanceModel,
                                     generate_demo_weather)
from pipeline.advisory      import AgroSatPipeline

__all__ = [
    "init_gee", "Sentinel2Ingestor", "Sentinel1Ingestor",
    "MODISIngestor", "RainfallIngestor", "BhuvanIngestor",
    "generate_demo_data", "PILOT_BBOX",
    "OpticalPreprocessor", "SARPreprocessor", "TemporalProcessor",
    "save_geotiff", "load_geotiff",
    "FeatureMatrixBuilder", "GrowthStageClassifier",
    "compute_vci", "compute_smi", "vci_to_stress_label",
    "STRESS_LABEL_NAMES", "STRESS_COLORS",
    "PenmanMonteith", "WaterBalanceModel", "generate_demo_weather",
    "AgroSatPipeline",
]
