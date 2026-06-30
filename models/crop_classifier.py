"""
crop_classifier.py — AgroSat AI Crop Type Classifier
=====================================================
Implements a Random Forest + XGBoost ensemble classifier to map
crop types (Rice, Wheat, Cotton, Other) using 200+ multi-temporal
spectral and SAR features.

Target: > 85% Overall Accuracy with Cohen's Kappa ≥ 0.80 on
        GPS-validated ground truth points.

Training data: Pilot area (Krishna–Godavari canal command, AP/TS)
BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.crop_classifier")

# ── Class definitions ─────────────────────────────────────────────────────────
CROP_NAMES  = {0: "Rice", 1: "Wheat", 2: "Cotton", 3: "Other"}
N_CLASSES   = 4
MODEL_PATH  = Path("models") / "crop_classifier.pkl"


# ═══════════════════════════════════════════════════════════════════════════════
# ── ENSEMBLE CLASSIFIER ────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class CropTypeEnsemble:
    """
    Random Forest + XGBoost Soft-Voting Ensemble for crop type classification.

    Architecture:
      - RandomForestClassifier (500 trees, balanced class weights)
      - XGBClassifier          (300 estimators, scale_pos_weight)
      - SoftVotingEnsemble     (RF weight=0.4, XGB weight=0.6)

    Features (200+):
      See pipeline/features.py → FeatureMatrixBuilder for full list.

    Hyperparameters:
      - RF: n_estimators=500, max_depth=20, min_samples_leaf=5
      - XGB: n_estimators=300, max_depth=8, lr=0.05, subsample=0.8
    """

    def __init__(self, rf_weight: float = 0.4, xgb_weight: float = 0.6,
                 n_jobs: int = -1):
        self.rf_weight  = rf_weight
        self.xgb_weight = xgb_weight
        self.n_jobs     = n_jobs
        self.rf_model   = None
        self.xgb_model  = None
        self.is_trained = False
        self._build_models()

    def _build_models(self) -> None:
        """Instantiate RF and XGB with tuned hyperparameters."""
        try:
            from sklearn.ensemble import RandomForestClassifier  # type: ignore
            self.rf_model = RandomForestClassifier(
                n_estimators      = 500,
                max_depth         = 20,
                min_samples_leaf  = 5,
                max_features      = "sqrt",
                class_weight      = "balanced",
                n_jobs            = self.n_jobs,
                random_state      = 42,
                oob_score         = True,   # out-of-bag for validation
                verbose           = 0,
            )
            logger.info("RandomForest model initialised (500 trees).")
        except ImportError:
            logger.error("scikit-learn not installed. pip install scikit-learn")
            self.rf_model = None

        try:
            from xgboost import XGBClassifier  # type: ignore
            self.xgb_model = XGBClassifier(
                n_estimators      = 300,
                max_depth         = 8,
                learning_rate     = 0.05,
                subsample         = 0.8,
                colsample_bytree  = 0.8,
                min_child_weight  = 5,
                gamma             = 0.1,
                reg_alpha         = 0.1,
                reg_lambda        = 1.0,
                use_label_encoder = False,
                eval_metric       = "mlogloss",
                tree_method       = "hist",   # GPU-ready: set device="cuda"
                n_jobs            = self.n_jobs,
                random_state      = 42,
                verbosity         = 0,
            )
            logger.info("XGBoost model initialised (300 estimators).")
        except ImportError:
            logger.error("xgboost not installed. pip install xgboost")
            self.xgb_model = None

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X_train: NDArray, y_train: NDArray,
            X_val: Optional[NDArray] = None,
            y_val: Optional[NDArray] = None) -> "CropTypeEnsemble":
        """
        Train RF and XGB on the feature matrix.

        Parameters
        ----------
        X_train : NDArray  — (N_train, n_features)
        y_train : NDArray  — (N_train,) int class labels
        X_val   : NDArray  — optional validation set for XGB early stopping
        y_val   : NDArray  — optional validation labels

        Returns
        -------
        self
        """
        logger.info("Training on %d samples, %d features, %d classes.",
                    *X_train.shape, N_CLASSES)

        # Handle NaN in features
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)

        if self.rf_model is not None:
            logger.info("Fitting RandomForest...")
            self.rf_model.fit(X_train, y_train)
            logger.info("RF OOB score: %.4f", self.rf_model.oob_score_)

        if self.xgb_model is not None:
            logger.info("Fitting XGBoost...")
            eval_set = [(X_val, y_val)] if X_val is not None else None
            self.xgb_model.fit(
                X_train, y_train,
                eval_set        = eval_set,
                verbose         = False,
            )
            logger.info("XGBoost training complete.")

        self.is_trained = True
        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_proba(self, X: NDArray) -> NDArray:
        """
        Soft-voting ensemble probability.

        Returns
        -------
        NDArray  — shape (N, n_classes) weighted probability
        """
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        proba = np.zeros((len(X), N_CLASSES), dtype=np.float32)
        total_weight = 0.0

        if self.rf_model is not None and self.is_trained:
            proba += self.rf_weight * self.rf_model.predict_proba(X)
            total_weight += self.rf_weight

        if self.xgb_model is not None and self.is_trained:
            proba += self.xgb_weight * self.xgb_model.predict_proba(X)
            total_weight += self.xgb_weight

        if total_weight > 0:
            proba /= total_weight
        return proba

    def predict(self, X: NDArray) -> NDArray:
        """Predict class labels (argmax of soft-vote probabilities)."""
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int8)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X_test: NDArray, y_test: NDArray) -> dict:
        """
        Compute validation metrics.

        Returns
        -------
        dict with keys: overall_accuracy, kappa, per_class_accuracy,
                        confusion_matrix, feature_importance (RF)
        """
        from sklearn.metrics import (accuracy_score, cohen_kappa_score,  # type: ignore
                                      confusion_matrix, classification_report)

        y_pred = self.predict(X_test)

        oa    = accuracy_score(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        cm    = confusion_matrix(y_test, y_pred)
        report= classification_report(y_test, y_pred,
                                       target_names=list(CROP_NAMES.values()),
                                       output_dict=True)

        logger.info("Validation — OA=%.4f, Kappa=%.4f", oa, kappa)
        if oa < 0.85:
            logger.warning("OA=%.4f below 85%% target. "
                           "Consider more training data or feature engineering.",
                           oa)
        else:
            logger.info("✓ OA target (>85%%) achieved.")

        # RF feature importance
        fi = None
        if self.rf_model is not None and hasattr(self.rf_model, "feature_importances_"):
            fi = self.rf_model.feature_importances_

        return dict(
            overall_accuracy   = float(oa),
            kappa              = float(kappa),
            confusion_matrix   = cm.tolist(),
            classification_report = report,
            feature_importance = fi.tolist() if fi is not None else None,
        )

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path: Path = MODEL_PATH) -> None:
        """Serialize the trained ensemble to disk using joblib."""
        import joblib  # type: ignore
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"rf": self.rf_model, "xgb": self.xgb_model,
                     "rf_w": self.rf_weight, "xgb_w": self.xgb_weight},
                    path, compress=3)
        logger.info("Ensemble saved → %s", path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "CropTypeEnsemble":
        """Load a previously saved ensemble from disk."""
        import joblib  # type: ignore
        data = joblib.load(path)
        inst = cls(rf_weight=data["rf_w"], xgb_weight=data["xgb_w"])
        inst.rf_model  = data["rf"]
        inst.xgb_model = data["xgb"]
        inst.is_trained = True
        logger.info("Ensemble loaded ← %s", path)
        return inst


# ═══════════════════════════════════════════════════════════════════════════════
# ── TRAINING PIPELINE ─────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def train_crop_classifier(data_path: Optional[Path] = None,
                           test_split: float = 0.20,
                           val_split:  float = 0.10) -> dict:
    """
    Full training pipeline for the crop type ensemble.

    Steps:
      1. Load demo data (or real data from data_path)
      2. Build feature matrix (200+ features)
      3. Split train / val / test
      4. Fit RF + XGBoost ensemble
      5. Evaluate on held-out test set
      6. Save model checkpoint

    Parameters
    ----------
    data_path  : Path  — .npy file with demo_data dict; None = generate
    test_split : float — fraction for test set
    val_split  : float — fraction of remaining for validation

    Returns
    -------
    dict  — evaluation metrics
    """
    from sklearn.model_selection import train_test_split  # type: ignore
    from sklearn.preprocessing   import StandardScaler    # type: ignore
    import joblib  # type: ignore

    from pipeline.ingest   import generate_demo_data
    from pipeline.features import FeatureMatrixBuilder

    # ── Load data ─────────────────────────────────────────────────────────────
    if data_path and Path(data_path).exists():
        data = np.load(data_path, allow_pickle=True).item()
        logger.info("Data loaded from %s.", data_path)
    else:
        logger.info("Generating demo data for training.")
        data = generate_demo_data(Path("data/raw"), n_pixels=10000)

    # ── Build features ────────────────────────────────────────────────────────
    builder = FeatureMatrixBuilder()
    X = builder.build_batch(data)
    y = data["labels"]

    logger.info("Dataset: X=%s, y=%s, class counts=%s",
                X.shape, y.shape, np.bincount(y))

    # ── Normalise (RF doesn't need it, but helps XGB) ─────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    joblib.dump(scaler, Path("models") / "scaler.pkl", compress=3)

    # ── Train/val/test split ─────────────────────────────────────────────────
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, y, test_size=test_split, stratify=y, random_state=42)

    val_frac = val_split / (1 - test_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, stratify=y_temp, random_state=42)

    logger.info("Split — Train: %d, Val: %d, Test: %d",
                len(X_train), len(X_val), len(X_test))

    # ── Train ensemble ────────────────────────────────────────────────────────
    clf = CropTypeEnsemble()
    clf.fit(X_train, y_train, X_val, y_val)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    metrics = clf.evaluate(X_test, y_test)

    # ── Save ──────────────────────────────────────────────────────────────────
    clf.save()
    metrics_path = Path("models") / "crop_classifier_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    logger.info("Metrics saved → %s", metrics_path)

    return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to .npy data file")
    args = parser.parse_args()

    metrics = train_crop_classifier(
        data_path=Path(args.data) if args.data else None)
    print(f"\n✓ Overall Accuracy : {metrics['overall_accuracy']:.4f}")
    print(f"✓ Cohen's Kappa    : {metrics['kappa']:.4f}")
