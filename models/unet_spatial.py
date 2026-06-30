"""
unet_spatial.py — AgroSat AI U-Net Spatial Segmentation Model
=============================================================
Implements a U-Net convolutional encoder-decoder for pixel-level
crop type / stress segmentation on satellite image patches.

Architecture:
  Encoder: 4× (Conv→BN→ReLU → Conv→BN→ReLU → MaxPool)
  Bottleneck: Conv→BN→ReLU × 2
  Decoder: 4× (BilinearUpsample → Skip-concat → Conv→BN→ReLU × 2)
  Head: 1×1 Conv → Softmax (n_classes channels)

Input: (B, C, H, W) — multi-channel satellite patch (e.g., 12 bands)
Output: (B, n_classes, H, W) — per-pixel class probability map

Use for:
  - Crop segmentation from Sentinel-2 patches (256×256 at 10m)
  - Stress heatmap generation at field level

BAH 2026 | PS-06
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("agrosat.unet")

MODEL_PATH = Path("models") / "unet_spatial.pt"


# ═══════════════════════════════════════════════════════════════════════════════
# ── U-NET BUILDING BLOCKS (PyTorch) ───────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _double_conv(in_ch: int, out_ch: int) -> "nn.Sequential":
    """Two Conv2d + BN + ReLU layers (U-Net basic block)."""
    import torch.nn as nn  # type: ignore
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(object):
    """
    Lightweight U-Net for satellite image segmentation.

    Parameters
    ----------
    in_channels  : int   — number of input spectral bands (default 12)
    n_classes    : int   — output classes (4 crop types or 4 stress classes)
    base_filters : int   — feature maps in first encoder level (default 32)
    depth        : int   — encoder depth / number of pooling levels (default 4)

    Example:
      unet = UNet(in_channels=12, n_classes=4, base_filters=32, depth=4)
      unet.build()
      logits = unet.forward(patch_tensor)  # (B, 4, H, W)
    """

    def __init__(self, in_channels: int = 12, n_classes: int = 4,
                 base_filters: int = 32, depth: int = 4):
        self.in_channels  = in_channels
        self.n_classes    = n_classes
        self.base_filters = base_filters
        self.depth        = depth
        self.model        = None
        self.device       = None

    def build(self) -> "UNet":
        """Construct and return the PyTorch U-Net model."""
        try:
            import torch
            import torch.nn as nn  # type: ignore
        except ImportError:
            raise ImportError("PyTorch not installed: pip install torch")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        class _UNetModel(nn.Module):
            def __init__(self_, in_ch, n_cls, base, depth):
                super().__init__()
                # ── Encoder ───────────────────────────────────────────────
                self_.encoders = nn.ModuleList()
                self_.pools    = nn.ModuleList()
                ch = base
                prev_ch = in_ch
                for d in range(depth):
                    self_.encoders.append(_double_conv(prev_ch, ch))
                    self_.pools.append(nn.MaxPool2d(2))
                    prev_ch = ch
                    ch = min(ch * 2, 512)

                # ── Bottleneck ────────────────────────────────────────────
                self_.bottleneck = _double_conv(prev_ch, ch)

                # ── Decoder ───────────────────────────────────────────────
                self_.upsamples = nn.ModuleList()
                self_.decoders  = nn.ModuleList()
                enc_channels = [base * (2 ** min(d, int(np.log2(512 / base))))
                                for d in range(depth)]
                dec_ch = ch
                for d in reversed(range(depth)):
                    skip_ch = enc_channels[d]
                    self_.upsamples.append(
                        nn.Upsample(scale_factor=2, mode="bilinear",
                                    align_corners=True))
                    self_.decoders.append(
                        _double_conv(dec_ch + skip_ch, skip_ch))
                    dec_ch = skip_ch

                # ── Output head ───────────────────────────────────────────
                self_.head = nn.Conv2d(dec_ch, n_cls, kernel_size=1)

            def forward(self_, x):
                # Encoder pass, save skip connections
                skips = []
                for enc, pool in zip(self_.encoders, self_.pools):
                    x = enc(x)
                    skips.append(x)
                    x = pool(x)

                x = self_.bottleneck(x)

                # Decoder pass with skip connections
                for up, dec, skip in zip(self_.upsamples, self_.decoders,
                                          reversed(skips)):
                    x = up(x)
                    # Crop skip if sizes differ (odd dims)
                    if x.shape != skip.shape:
                        x = x[:, :, :skip.shape[2], :skip.shape[3]]
                    x = torch.cat([x, skip], dim=1)
                    x = dec(x)

                return self_.head(x)   # (B, n_classes, H, W)

        import torch  # type: ignore
        self.model = _UNetModel(
            self.in_channels, self.n_classes,
            self.base_filters, self.depth).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info("U-Net built: %d parameters, device=%s", n_params, self.device)
        return self

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, train_patches: NDArray, train_masks: NDArray,
            val_patches: Optional[NDArray] = None,
            val_masks:   Optional[NDArray] = None,
            epochs: int = 30, batch_size: int = 8,
            lr: float = 1e-3) -> List[dict]:
        """
        Train the U-Net on (B, C, H, W) image patches.

        Parameters
        ----------
        train_patches : NDArray  — (N, C, H, W) float32
        train_masks   : NDArray  — (N, H, W) int class labels
        val_patches   : NDArray  — optional validation patches
        val_masks     : NDArray  — optional validation masks
        epochs        : int
        batch_size    : int
        lr            : float

        Returns
        -------
        list of dicts — training history (loss, iou per epoch)
        """
        import torch
        import torch.nn as nn  # type: ignore
        from torch.utils.data import DataLoader, TensorDataset  # type: ignore

        if self.model is None:
            self.build()

        X   = torch.FloatTensor(train_patches).to(self.device)
        y   = torch.LongTensor(train_masks.astype(np.int64)).to(self.device)
        ds  = TensorDataset(X, y)
        dl  = DataLoader(ds, batch_size=batch_size, shuffle=True)

        opt   = torch.optim.Adam(self.model.parameters(), lr=lr,
                                  weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        # Dice + CE combined loss
        ce    = nn.CrossEntropyLoss()

        history = []
        self.model.train()

        for epoch in range(epochs):
            epoch_loss, epoch_iou = 0.0, 0.0
            for xb, yb in dl:
                opt.zero_grad()
                logits = self.model(xb)       # (B, C, H, W)
                loss   = ce(logits, yb)

                # Dice loss component
                probs  = torch.softmax(logits, dim=1)
                smooth = 1.0
                for cls in range(self.n_classes):
                    pred_cls = probs[:, cls]
                    true_cls = (yb == cls).float()
                    dice = (2 * (pred_cls * true_cls).sum() + smooth) / \
                           (pred_cls.sum() + true_cls.sum() + smooth)
                    loss = loss - 0.2 * dice   # combined: CE + Dice

                loss.backward()
                opt.step()
                epoch_loss += loss.item()

                # mIoU approximation
                pred_cls = logits.argmax(dim=1)
                inter = ((pred_cls == yb) & (yb != 255)).float().sum()
                total = (pred_cls.numel())
                epoch_iou += (inter / total).item()

            sched.step()
            avg_loss = epoch_loss / len(dl)
            avg_iou  = epoch_iou  / len(dl)
            history.append({"epoch": epoch + 1,
                            "loss": avg_loss, "miou": avg_iou})
            if (epoch + 1) % 5 == 0:
                logger.info("Epoch %d/%d | loss=%.4f | mIoU=%.4f",
                            epoch + 1, epochs, avg_loss, avg_iou)

        return history

    def predict_patch(self, patch: NDArray) -> NDArray:
        """
        Run inference on a single (C, H, W) patch.

        Returns
        -------
        NDArray int8  — (H, W) predicted class map
        """
        import torch  # type: ignore
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(patch[np.newaxis]).to(self.device)
            logits = self.model(x)             # (1, n_cls, H, W)
            return logits.squeeze(0).argmax(0).cpu().numpy().astype(np.int8)

    def predict_batch(self, patches: NDArray,
                       batch_size: int = 8) -> NDArray:
        """
        Inference on a batch of patches.

        Returns
        -------
        NDArray int8  — (N, H, W)
        """
        import torch  # type: ignore
        self.model.eval()
        all_preds = []
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                xb = torch.FloatTensor(patches[i:i+batch_size]).to(self.device)
                logits = self.model(xb)
                preds  = logits.argmax(dim=1).cpu().numpy().astype(np.int8)
                all_preds.append(preds)
        return np.concatenate(all_preds, axis=0)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path: Path = MODEL_PATH) -> None:
        import torch  # type: ignore
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict":  self.model.state_dict(),
            "in_channels": self.in_channels,
            "n_classes":   self.n_classes,
            "base_filters": self.base_filters,
            "depth":       self.depth,
        }, path)
        logger.info("U-Net saved → %s", path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "UNet":
        import torch  # type: ignore
        ckpt = torch.load(path, map_location="cpu")
        inst = cls(in_channels=ckpt["in_channels"],
                   n_classes=ckpt["n_classes"],
                   base_filters=ckpt["base_filters"],
                   depth=ckpt["depth"])
        inst.build()
        inst.model.load_state_dict(ckpt["state_dict"])
        logger.info("U-Net loaded ← %s", path)
        return inst


# ── Patch Extraction Utility ─────────────────────────────────────────────────

def extract_patches(image: NDArray, patch_size: int = 256,
                     stride: int = 128) -> Tuple[NDArray, List]:
    """
    Extract overlapping patches from a large multi-band raster for U-Net input.

    Parameters
    ----------
    image      : NDArray  — (C, H, W) full image
    patch_size : int      — spatial size of each patch
    stride     : int      — stride (overlap = patch_size − stride)

    Returns
    -------
    patches : NDArray  — (N_patches, C, patch_size, patch_size)
    coords  : list     — [(row, col), ...] top-left corner of each patch
    """
    C, H, W = image.shape
    patches, coords = [], []
    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            patch = image[:, r:r+patch_size, c:c+patch_size]
            patches.append(patch)
            coords.append((r, c))
    if not patches:
        return np.array([image[:, :patch_size, :patch_size]]), [(0, 0)]
    return np.stack(patches, axis=0), coords


def reconstruct_from_patches(patch_preds: NDArray, coords: List,
                               H: int, W: int, n_classes: int) -> NDArray:
    """
    Reconstruct a full prediction map from overlapping patch predictions
    using majority voting for overlapping regions.

    Parameters
    ----------
    patch_preds : NDArray  — (N_patches, ph, pw) int class predictions
    coords      : list     — [(row, col), ...] as from extract_patches
    H, W        : int      — full image dimensions
    n_classes   : int      — number of classes

    Returns
    -------
    NDArray int8  — (H, W) full prediction map
    """
    votes = np.zeros((n_classes, H, W), dtype=np.int32)
    ph, pw = patch_preds.shape[1], patch_preds.shape[2]

    for pred, (r, c) in zip(patch_preds, coords):
        r_end = min(r + ph, H)
        c_end = min(c + pw, W)
        for cls in range(n_classes):
            votes[cls, r:r_end, c:c_end] += (pred[:r_end-r, :c_end-c] == cls)

    return votes.argmax(axis=0).astype(np.int8)


# ── Demo Training ─────────────────────────────────────────────────────────────

def demo_train_unet() -> None:
    """Quick demo: train U-Net on synthetic image patches."""
    rng = np.random.default_rng(42)
    N, C, H, W = 32, 12, 256, 256

    # Synthetic 12-band patches
    patches = rng.uniform(0, 1, (N, C, H, W)).astype(np.float32)
    # Random class masks (0–3)
    masks   = rng.integers(0, 4, (N, H, W)).astype(np.int64)

    unet = UNet(in_channels=C, n_classes=4, base_filters=32, depth=3)
    unet.build()
    history = unet.fit(patches, masks, epochs=5, batch_size=4)
    logger.info("Demo training complete. Final loss=%.4f", history[-1]["loss"])
    unet.save()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        demo_train_unet()
    except ImportError as e:
        logger.error("PyTorch not installed: %s", e)
