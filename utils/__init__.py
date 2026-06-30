"""
AgroSat AI — utils package
"""
from utils.raster_utils import (
    reproject_raster, zonal_statistics, class_array_to_rgb,
    save_rgb_preview, add_raster_to_folium, points_to_grid,
    compute_raster_stats, CROP_PALETTE, STRESS_PALETTE, ADVISORY_PALETTE,
)
from utils.validation import (
    compute_accuracy_metrics, load_gps_points,
    extract_predictions_at_points, generate_validation_report, demo_validation,
)

__all__ = [
    "reproject_raster", "zonal_statistics", "class_array_to_rgb",
    "save_rgb_preview", "add_raster_to_folium", "points_to_grid",
    "compute_raster_stats", "CROP_PALETTE", "STRESS_PALETTE", "ADVISORY_PALETTE",
    "compute_accuracy_metrics", "load_gps_points",
    "extract_predictions_at_points", "generate_validation_report", "demo_validation",
]
