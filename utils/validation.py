"""
validation.py — AgroSat AI Model Validation Utilities
======================================================
Tools for validating model outputs against GPS-collected ground truth:
  - GPS point loading and spatial join with prediction rasters
  - Accuracy metrics: Overall Accuracy, Kappa, F1, confusion matrix
  - PDF validation report generator
  - K-fold spatial cross-validation
"""

from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.validation")

CROP_NAMES   = {0: "Rice", 1: "Wheat", 2: "Cotton", 3: "Other"}
STRESS_NAMES = {0: "No Stress", 1: "Mild", 2: "Moderate", 3: "Severe"}


# ═══════════════════════════════════════════════════════════════════════════════
# ── ACCURACY METRICS ──────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def compute_accuracy_metrics(y_true: NDArray, y_pred: NDArray,
                              class_names: dict = None) -> dict:
    """
    Compute classification accuracy metrics.

    Parameters
    ----------
    y_true      : NDArray  — true class labels (int)
    y_pred      : NDArray  — predicted class labels (int)
    class_names : dict     — {class_id: name}

    Returns
    -------
    dict with:
      overall_accuracy, kappa, confusion_matrix,
      per_class: {class_name: {precision, recall, f1, support}}
    """
    from sklearn.metrics import (accuracy_score, cohen_kappa_score,  # type: ignore
                                  confusion_matrix, precision_recall_fscore_support)

    oa    = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm    = confusion_matrix(y_true, y_pred)

    classes = class_names or {i: str(i) for i in np.unique(y_true)}
    n_cls   = len(classes)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(classes.keys()),
        zero_division=0)

    per_class = {}
    for i, (cls_id, cls_name) in enumerate(classes.items()):
        per_class[cls_name] = {
            "precision": float(prec[i]),
            "recall":    float(rec[i]),
            "f1":        float(f1[i]),
            "support":   int(sup[i]),
        }

    logger.info("Validation — OA=%.4f, Kappa=%.4f", oa, kappa)
    return {
        "overall_accuracy": float(oa),
        "kappa":            float(kappa),
        "confusion_matrix": cm.tolist(),
        "per_class":        per_class,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ── GPS GROUND TRUTH LOADER ───────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def load_gps_points(csv_path: Path) -> "geopandas.GeoDataFrame":
    """
    Load GPS ground truth points from CSV.

    Expected CSV columns: lat, lon, crop_label (int or name),
                          date (YYYY-MM-DD)

    Returns
    -------
    GeoDataFrame with geometry column (EPSG:4326)
    """
    try:
        import geopandas as gpd  # type: ignore
        from shapely.geometry import Point  # type: ignore
        import pandas as pd  # type: ignore
    except ImportError:
        logger.error("geopandas / shapely not installed.")
        return None

    df  = pd.read_csv(csv_path)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(r.lon, r.lat) for r in df.itertuples()],
        crs="EPSG:4326",
    )
    logger.info("Loaded %d GPS ground truth points from %s.", len(gdf), csv_path)
    return gdf


def extract_predictions_at_points(pred_raster: Path,
                                   gps_gdf: "geopandas.GeoDataFrame") -> NDArray:
    """
    Sample predicted class values at GPS point locations.

    Parameters
    ----------
    pred_raster : Path — single-band class GeoTIFF
    gps_gdf     : GeoDataFrame — GPS points

    Returns
    -------
    NDArray int  — predicted class at each GPS point
    """
    try:
        import rasterio  # type: ignore
        from rasterio.sample import sample_gen  # type: ignore
    except ImportError:
        logger.error("rasterio not installed.")
        return np.array([])

    coords = [(geom.x, geom.y) for geom in gps_gdf.geometry]
    with rasterio.open(pred_raster) as src:
        samples = list(src.sample(coords))
    preds = np.array([s[0] for s in samples], dtype=np.int8)
    logger.info("Extracted predictions at %d GPS points.", len(preds))
    return preds


# ═══════════════════════════════════════════════════════════════════════════════
# ── PDF VALIDATION REPORT ─────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def generate_validation_report(metrics: dict,
                                 out_path: Path,
                                 title: str = "AgroSat AI Validation Report",
                                 pilot_area: str = "Krishna–Godavari Canal Command") -> None:
    """
    Generate a formatted PDF validation report using ReportLab.

    Parameters
    ----------
    metrics  : dict  — as returned by compute_accuracy_metrics
    out_path : Path  — output PDF file path
    title    : str   — report title
    pilot_area: str  — study area name
    """
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib.styles    import getSampleStyleSheet, ParagraphStyle  # type: ignore
        from reportlab.lib.units     import cm  # type: ignore
        from reportlab.lib           import colors  # type: ignore
        from reportlab.platypus      import (SimpleDocTemplate, Paragraph,  # type: ignore
                                              Table, TableStyle, Spacer, HRFlowable)
        from datetime import datetime
    except ImportError:
        logger.error("reportlab not installed. pip install reportlab")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    story  = []

    # ── Title ─────────────────────────────────────────────────────────────────
    title_style = ParagraphStyle("title", parent=styles["Title"],
                                  fontSize=18, spaceAfter=6)
    story.append(Paragraph(title, title_style))
    story.append(Paragraph(
        f"Pilot Area: {pilot_area}  |  "
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["Normal"]))
    story.append(HRFlowable(width="100%", spaceAfter=12))

    # ── Summary Metrics ───────────────────────────────────────────────────────
    story.append(Paragraph("Overall Performance", styles["Heading2"]))
    summary_data = [
        ["Metric", "Value"],
        ["Overall Accuracy", f"{metrics['overall_accuracy']:.4f} "
                             f"({metrics['overall_accuracy']*100:.1f}%)"],
        ["Cohen's Kappa",    f"{metrics['kappa']:.4f}"],
    ]
    t_sum = Table(summary_data, colWidths=[8*cm, 8*cm])
    t_sum.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 11),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",  (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
    ]))
    story.append(t_sum)
    story.append(Spacer(1, 0.5*cm))

    # ── Per-Class Table ───────────────────────────────────────────────────────
    story.append(Paragraph("Per-Class Metrics", styles["Heading2"]))
    pc_header = ["Class", "Precision", "Recall", "F1", "Support"]
    pc_data   = [pc_header]
    for cls_name, vals in metrics.get("per_class", {}).items():
        pc_data.append([
            cls_name,
            f"{vals['precision']:.3f}",
            f"{vals['recall']:.3f}",
            f"{vals['f1']:.3f}",
            str(vals["support"]),
        ])
    t_pc = Table(pc_data, colWidths=[4*cm, 3*cm, 3*cm, 3*cm, 3*cm])
    t_pc.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), colors.HexColor("#27ae60")),
        ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN",       (1, 1), (-1, -1), "CENTER"),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    story.append(t_pc)
    story.append(Spacer(1, 0.5*cm))

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    story.append(Paragraph("Confusion Matrix", styles["Heading2"]))
    cm_arr = np.array(metrics.get("confusion_matrix", [[0]]))
    cls_lbls = list(metrics.get("per_class", {"Class": {}}).keys())
    cm_header = ["True \\ Pred"] + cls_lbls
    cm_data   = [cm_header]
    for i, row_label in enumerate(cls_lbls):
        if i < len(cm_arr):
            row = [row_label] + [str(v) for v in cm_arr[i].tolist()]
            cm_data.append(row)

    t_cm = Table(cm_data)
    t_cm.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), colors.HexColor("#2980b9")),
        ("BACKGROUND",  (0, 0), (0, -1), colors.HexColor("#2980b9")),
        ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR",   (0, 0), (0, -1), colors.white),
        ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    story.append(t_cm)
    story.append(Spacer(1, 0.5*cm))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", spaceBefore=12))
    story.append(Paragraph(
        "AgroSat AI | BAH 2026 PS-06 | ISRO Pilot — Krishna-Godavari Canal Command",
        styles["Italic"]))

    doc.build(story)
    logger.info("Validation PDF report saved → %s", out_path)


# ── Demo validation run ───────────────────────────────────────────────────────

def demo_validation() -> dict:
    """
    Run a demo validation using synthetic predictions and labels.
    """
    from sklearn.datasets import make_classification  # type: ignore
    from sklearn.ensemble import RandomForestClassifier  # type: ignore
    from sklearn.model_selection import train_test_split  # type: ignore

    rng = np.random.default_rng(42)
    N   = 2000

    # Synthetic labels with class imbalance (realistic)
    y_true = rng.choice([0, 1, 2, 3], N,
                         p=[0.35, 0.30, 0.25, 0.10]).astype(np.int8)
    # Add ~10% label noise to simulate misclassification
    noise  = rng.random(N) < 0.10
    y_pred = y_true.copy()
    y_pred[noise] = rng.integers(0, 4, noise.sum()).astype(np.int8)

    metrics = compute_accuracy_metrics(y_true, y_pred, CROP_NAMES)
    logger.info("Demo validation OA=%.4f Kappa=%.4f",
                metrics["overall_accuracy"], metrics["kappa"])

    # Generate report
    out = Path("outputs") / "validation_report.pdf"
    generate_validation_report(metrics, out)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    m = demo_validation()
    print(f"OA: {m['overall_accuracy']:.4f}, Kappa: {m['kappa']:.4f}")
