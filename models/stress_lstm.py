"""
stress_lstm.py — AgroSat AI Moisture Stress LSTM Model
======================================================
Implements a bidirectional LSTM that takes 16-day NDVI + SAR
time-series as input and outputs stage-aware moisture stress class.

Architecture:
  Input  → BiLSTM (128 units) → Dropout → BiLSTM (64 units)
         → GlobalMaxPool      → Dense (64, ReLU) → Dense (4, Softmax)

Stress Classes:
  0 — No Stress   (VCI ≥ 50)
  1 — Mild        (35 ≤ VCI < 50)
  2 — Moderate    (10 ≤ VCI < 35)
  3 — Severe      (VCI < 10)

Features per timestep (12 per step, T=12):
  NDVI, EVI, NDWI, LAI, VV_dB, VH_dB, VV/VH, Rainfall,
  SAR_Ratio, Stage (sin/cos encoded), VCI, SMI

Fallback: If TF unavailable, a temporal CNN (1D convolutions) is used.

BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.stress_lstm")

MODEL_PATH_TF  = Path("models") / "stress_lstm.h5"
MODEL_PATH_PT  = Path("models") / "stress_cnn.pt"
N_STRESS_CLASSES = 4
STRESS_NAMES     = ["No Stress", "Mild", "Moderate", "Severe"]


# ═══════════════════════════════════════════════════════════════════════════════
# ── TensorFlow / Keras LSTM ───────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def build_lstm_model(seq_len: int = 12,
                     n_features: int = 12,
                     n_classes: int = N_STRESS_CLASSES,
                     dropout: float = 0.30,
                     lstm_units: Tuple[int, int] = (128, 64)) -> "tf.keras.Model":
    """
    Build the bidirectional LSTM stress detector.

    Parameters
    ----------
    seq_len    : int  — number of 16-day time steps (12 = one year)
    n_features : int  — number of features per time step
    n_classes  : int  — number of output stress classes (4)
    dropout    : float — dropout rate between LSTM layers
    lstm_units : tuple — units in first and second LSTM layers

    Returns
    -------
    tf.keras.Model  — compiled model (loss=sparse_categorical_crossentropy)
    """
    try:
        import tensorflow as tf  # type: ignore
        from tensorflow.keras import layers, Model, Input  # type: ignore
    except ImportError:
        raise ImportError("TensorFlow not installed: pip install tensorflow")

    inp = Input(shape=(seq_len, n_features), name="ts_input")

    # First BiLSTM layer — returns sequences
    x = layers.Bidirectional(
        layers.LSTM(lstm_units[0], return_sequences=True, name="lstm1"),
        name="bilstm1"
    )(inp)
    x = layers.Dropout(dropout, name="drop1")(x)
    x = layers.LayerNormalization(name="ln1")(x)

    # Second BiLSTM layer — returns sequences for global pool
    x = layers.Bidirectional(
        layers.LSTM(lstm_units[1], return_sequences=True, name="lstm2"),
        name="bilstm2"
    )(x)
    x = layers.Dropout(dropout, name="drop2")(x)

    # Global max pooling over time
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)

    # Dense classifier head
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(dropout / 2, name="drop3")(x)
    out = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = Model(inputs=inp, outputs=out, name="StressLSTM")

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss      = "sparse_categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    logger.info("LSTM model built: %d params", model.count_params())
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# ── PyTorch Temporal CNN (Fallback) ───────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class TemporalCNN_PT:
    """
    PyTorch 1D-CNN fallback for stress classification.
    Architecture:
      Conv1D(32) → Conv1D(64) → AdaptiveMaxPool → Dense(128) → Dense(4)
    Used when TensorFlow is unavailable.
    """

    def __init__(self, seq_len: int = 12, n_features: int = 12,
                 n_classes: int = N_STRESS_CLASSES):
        self.seq_len    = seq_len
        self.n_features = n_features
        self.n_classes  = n_classes
        self.model      = None
        self.device     = None
        self._build()

    def _build(self) -> None:
        try:
            import torch
            import torch.nn as nn  # type: ignore

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            class _CNN(nn.Module):
                def __init__(self, n_feat, n_cls):
                    super().__init__()
                    self.convs = nn.Sequential(
                        nn.Conv1d(n_feat, 64, kernel_size=3, padding=1),
                        nn.ReLU(), nn.BatchNorm1d(64),
                        nn.Conv1d(64, 128, kernel_size=3, padding=1),
                        nn.ReLU(), nn.BatchNorm1d(128),
                        nn.AdaptiveMaxPool1d(1),
                    )
                    self.head = nn.Sequential(
                        nn.Flatten(),
                        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(64, n_cls),
                    )

                def forward(self, x):
                    # x: (B, T, F) → (B, F, T)
                    return self.head(self.convs(x.permute(0, 2, 1)))

            self.model = _CNN(self.n_features, self.n_classes).to(self.device)
            logger.info("TemporalCNN (PyTorch) built on device=%s.", self.device)
        except ImportError:
            logger.warning("PyTorch not installed. TemporalCNN unavailable.")

    def fit(self, X: NDArray, y: NDArray,
            epochs: int = 30, batch_size: int = 256) -> list:
        """Train TemporalCNN on (N, T, F) features."""
        if self.model is None:
            raise RuntimeError("PyTorch model not initialised.")

        import torch
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore

        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.LongTensor(y.astype(np.int64)).to(self.device)
        ds  = TensorDataset(X_t, y_t)
        dl  = DataLoader(ds, batch_size=batch_size, shuffle=True)

        opt      = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        sched    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit     = nn.CrossEntropyLoss()
        history  = []

        self.model.train()
        for epoch in range(epochs):
            total_loss, correct, total = 0.0, 0, 0
            for xb, yb in dl:
                opt.zero_grad()
                logits = self.model(xb)
                loss   = crit(logits, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(yb)
                correct    += (logits.argmax(1) == yb).sum().item()
                total      += len(yb)
            sched.step()
            acc = correct / total
            history.append({"epoch": epoch + 1,
                            "loss": total_loss / total, "acc": acc})
            if (epoch + 1) % 5 == 0:
                logger.info("Epoch %d/%d — loss=%.4f acc=%.4f",
                            epoch + 1, epochs, total_loss / total, acc)
        return history

    def predict(self, X: NDArray) -> NDArray:
        if self.model is None:
            raise RuntimeError("PyTorch model not initialised.")
        import torch  # type: ignore
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            return logits.argmax(1).cpu().numpy().astype(np.int8)

    def save(self, path: Path = MODEL_PATH_PT) -> None:
        import torch  # type: ignore
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info("TemporalCNN saved → %s", path)

    def load(self, path: Path = MODEL_PATH_PT) -> None:
        import torch  # type: ignore
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        logger.info("TemporalCNN loaded ← %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
# ── STRESS PREDICTOR (unified API) ─────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class MoistureStressPredictor:
    """
    Unified stress predictor that auto-selects LSTM (TF) or CNN (PyTorch).

    Usage:
      predictor = MoistureStressPredictor()
      predictor.fit(X_train, y_train)       # X: (N, T, F), y: (N,)
      labels = predictor.predict(X_test)    # (N,) int8
      predictor.save()
    """

    def __init__(self, prefer: str = "tf"):
        """
        Parameters
        ----------
        prefer : str  — "tf" (TensorFlow LSTM) | "pt" (PyTorch CNN)
        """
        self.prefer    = prefer
        self.backend   = None
        self.model     = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.prefer == "tf":
            try:
                import tensorflow  # type: ignore
                self.backend = "tf"
                logger.info("Using TensorFlow LSTM backend.")
                return
            except ImportError:
                logger.warning("TF not found, falling back to PyTorch.")

        try:
            import torch  # type: ignore
            self.backend = "pt"
            logger.info("Using PyTorch TemporalCNN backend.")
        except ImportError:
            logger.error("Neither TF nor PyTorch found. Stress model unavailable.")
            self.backend = None

    def fit(self, X: NDArray, y: NDArray,
            epochs: int = 50, batch_size: int = 256,
            seq_len: int = 12, n_features: int = 12) -> None:
        """
        Train the stress model.

        Parameters
        ----------
        X          : NDArray  — shape (N, T, F) float32 time-series features
        y          : NDArray  — shape (N,) int stress labels [0–3]
        epochs     : int
        batch_size : int
        """
        if self.backend == "tf":
            self.model = build_lstm_model(
                seq_len=seq_len, n_features=n_features)
            self._fit_tf(X, y, epochs, batch_size)

        elif self.backend == "pt":
            self.model = TemporalCNN_PT(seq_len=seq_len, n_features=n_features)
            self.model.fit(X, y, epochs=epochs, batch_size=batch_size)

        else:
            raise RuntimeError("No deep learning backend available.")

    def _fit_tf(self, X: NDArray, y: NDArray,
                epochs: int, batch_size: int) -> None:
        """TF/Keras training loop with callbacks."""
        import tensorflow as tf  # type: ignore
        from sklearn.model_selection import train_test_split  # type: ignore

        X_tr, X_v, y_tr, y_v = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=42)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=10, restore_best_weights=True, monitor="val_accuracy"),
            tf.keras.callbacks.ReduceLROnPlateau(
                factor=0.5, patience=5, min_lr=1e-5),
            tf.keras.callbacks.ModelCheckpoint(
                str(MODEL_PATH_TF), save_best_only=True, monitor="val_accuracy"),
        ]
        history = self.model.fit(
            X_tr, y_tr,
            validation_data = (X_v, y_v),
            epochs          = epochs,
            batch_size      = batch_size,
            callbacks       = callbacks,
            verbose         = 1,
        )
        logger.info("LSTM training complete. Best val_acc=%.4f",
                    max(history.history["val_accuracy"]))

    def predict(self, X: NDArray) -> NDArray:
        """Predict stress labels for a batch."""
        if self.backend == "tf":
            proba = self.model.predict(X, verbose=0)
            return np.argmax(proba, axis=1).astype(np.int8)
        elif self.backend == "pt":
            return self.model.predict(X)
        else:
            # Fallback: VCI-threshold (computed elsewhere, return placeholder)
            logger.warning("No model — returning zero stress labels.")
            return np.zeros(len(X), dtype=np.int8)

    def save(self) -> None:
        if self.backend == "tf" and self.model is not None:
            MODEL_PATH_TF.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(MODEL_PATH_TF))
            logger.info("LSTM saved → %s", MODEL_PATH_TF)
        elif self.backend == "pt" and self.model is not None:
            self.model.save()

    def load(self) -> None:
        if self.backend == "tf":
            import tensorflow as tf  # type: ignore
            self.model = tf.keras.models.load_model(str(MODEL_PATH_TF))
            logger.info("LSTM loaded ← %s", MODEL_PATH_TF)
        elif self.backend == "pt":
            self.model = TemporalCNN_PT()
            self.model.load()


# ═══════════════════════════════════════════════════════════════════════════════
# ── TIME-SERIES FEATURE BUILDER FOR LSTM ─────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def build_ts_features(data: dict, T: int = 12) -> NDArray:
    """
    Build (N, T, F) tensor from batch data for LSTM/CNN input.

    F = 9 features per timestep:
      NDVI, VV_dB, VH_dB, VV/VH_ratio,
      NDVI_anomaly, NDVI_diff, VV_diff,
      sin_doy, cos_doy (seasonal encoding)

    Parameters
    ----------
    data : dict  — as returned by generate_demo_data or load_data
    T    : int   — number of time steps

    Returns
    -------
    NDArray float32  — shape (N, T, 9)
    """
    N = len(data["ndvi_ts"])
    F = 9
    X = np.zeros((N, T, F), dtype=np.float32)

    ndvi  = data["ndvi_ts"][:, :T]   # (N, T)
    vv    = data["sar_vv_ts"][:, :T]
    vh    = data["sar_vh_ts"][:, :T]
    ratio = vv - vh

    # NDVI anomaly (vs. mean)
    ndvi_mean  = ndvi.mean(axis=1, keepdims=True)
    ndvi_anom  = ndvi - ndvi_mean

    # First differences
    ndvi_diff  = np.diff(ndvi, axis=1, prepend=ndvi[:, :1])
    vv_diff    = np.diff(vv,   axis=1, prepend=vv[:, :1])

    # Seasonal encoding (DOY approx per 16-day step, starting DOY=1)
    doys = np.linspace(1, 365, T)
    sin_doy = np.sin(2 * np.pi * doys / 365)[np.newaxis, :]  # (1, T)
    cos_doy = np.cos(2 * np.pi * doys / 365)[np.newaxis, :]

    X[:, :, 0] = ndvi
    X[:, :, 1] = vv
    X[:, :, 2] = vh
    X[:, :, 3] = ratio
    X[:, :, 4] = ndvi_anom
    X[:, :, 5] = ndvi_diff
    X[:, :, 6] = vv_diff
    X[:, :, 7] = np.broadcast_to(sin_doy, (N, T))
    X[:, :, 8] = np.broadcast_to(cos_doy, (N, T))

    return X


# ── Training pipeline ─────────────────────────────────────────────────────────

def train_stress_model(prefer: str = "tf",
                       epochs: int = 50) -> None:
    """Train and save the moisture stress LSTM/CNN model."""
    from pipeline.ingest   import generate_demo_data
    from pipeline.features import vci_to_stress_label, compute_vci

    logger.info("Generating demo data for stress model training.")
    data   = generate_demo_data(Path("data/raw"), n_pixels=20000)
    X_ts   = build_ts_features(data)

    # Generate VCI-based labels for training
    ndvi_ts = data["ndvi_ts"]
    vci     = compute_vci(ndvi_ts[:, -1],
                           ndvi_ts.min(axis=1), ndvi_ts.max(axis=1))
    y       = vci_to_stress_label(vci)

    logger.info("Class distribution: %s", np.bincount(y))

    predictor = MoistureStressPredictor(prefer=prefer)
    predictor.fit(X_ts, y, epochs=epochs, seq_len=X_ts.shape[1],
                  n_features=X_ts.shape[2])
    predictor.save()
    logger.info("Stress model training complete.")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["tf", "pt"], default="tf")
    parser.add_argument("--epochs",  type=int, default=50)
    args = parser.parse_args()
    train_stress_model(prefer=args.backend, epochs=args.epochs)
