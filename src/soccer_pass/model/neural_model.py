"""Compact Permutation-Equivariant Set-Attention neural pass-prediction model.

Each pass frame is treated as a variable-sized set of candidate teammates
`{x_1, ..., x_N}`. Multi-head self-attention with key-padding masks lets every
candidate directly attend to all competing teammates in the frame, naturally
handling variable broadcast visibility without fixed slot assumptions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from soccer_pass.features import FEATURE_NAMES
from soccer_pass.model.evaluate import fit_temperature, group_softmax


class _PassSetDataset(Dataset):
    """Packs flat candidate rows into per-pass padded tensors (N_max, F) + valid mask."""

    def __init__(self, X: np.ndarray, y: np.ndarray, group_sizes: np.ndarray) -> None:
        self.n_passes = len(group_sizes)
        self.max_n = int(np.max(group_sizes))
        self.n_feat = X.shape[1]

        self.X_pad = np.zeros((self.n_passes, self.max_n, self.n_feat), dtype=np.float32)
        self.mask = np.ones((self.n_passes, self.max_n), dtype=bool)  # True = padded/ignored
        self.targets = np.zeros(self.n_passes, dtype=np.int64)
        self.lengths = group_sizes.astype(np.int64)

        offset = 0
        for i, sz in enumerate(group_sizes):
            s = int(sz)
            self.X_pad[i, :s] = X[offset : offset + s]
            self.mask[i, :s] = False
            self.targets[i] = int(np.argmax(y[offset : offset + s]))
            offset += s

    def __len__(self) -> int:
        return self.n_passes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X_pad[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.tensor(self.targets[idx], dtype=torch.long),
        )


class SetAttentionNet(nn.Module):
    """Permutation-equivariant Transformer encoder scoring candidate teammates."""

    def __init__(
        self,
        in_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Return candidate logits of shape (B, N_max) with -1e9 at padded positions."""
        h = self.input_proj(x)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        logits = self.head(h).squeeze(-1)
        return logits.masked_fill(key_padding_mask, -1e9)


@dataclass
class NeuralConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.18
    lr: float = 2.0e-3
    weight_decay: float = 2e-2
    batch_size: int = 256
    max_epochs: int = 35
    patience: int = 6
    seed: int = 42


def _select_device() -> torch.device:
    # Single-threaded CPU avoids macOS dual-libomp contention with LightGBM
    # and is faster than MPS for tiny sequence lengths (N <= 10).
    torch.set_num_threads(1)
    return torch.device("cpu")


@dataclass
class SetAttentionPassModel:
    """Trained Set-Attention neural pass predictor with feature normalization & calibration."""

    net: SetAttentionNet
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES
    temperature: float = 1.0
    config: NeuralConfig = field(default_factory=NeuralConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X.astype(np.float32) - self.mean) / self.std, -8.0, 8.0)

    @classmethod
    def train(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_groups: np.ndarray,
        *,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        config: NeuralConfig | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SetAttentionPassModel:
        cfg = config or NeuralConfig()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        mean = np.mean(X_train, axis=0).astype(np.float32)
        std = np.std(X_train, axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)

        Xtr_s = np.clip((X_train.astype(np.float32) - mean) / std, -8.0, 8.0)
        Xva_s = np.clip((X_val.astype(np.float32) - mean) / std, -8.0, 8.0)

        ds_train = _PassSetDataset(Xtr_s, y_train, train_groups)
        ds_val = _PassSetDataset(Xva_s, y_val, val_groups)

        dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
        dl_val = DataLoader(ds_val, batch_size=256, shuffle=False)

        device = _select_device()
        net = SetAttentionNet(
            in_features=X_train.shape[1],
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for _ in range(cfg.max_epochs):
            net.train()
            for xb, mb, yb in dl_train:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = net(xb, mb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            net.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for xb, mb, yb in dl_val:
                    xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                    logits = net(xb, mb)
                    val_loss_sum += float(criterion(logits, yb).item()) * len(yb)
                    val_count += len(yb)
            val_loss = val_loss_sum / max(val_count, 1)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= cfg.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()

        model = cls(
            net=net,
            mean=mean,
            std=std,
            feature_names=tuple(feature_names),
            temperature=1.0,
            config=cfg,
            metadata=dict(metadata or {}),
        )
        val_logits = model.predict_logits(X_val, val_groups)
        model.temperature = fit_temperature(val_logits, y_val, val_groups)
        return model

    def predict_logits(self, X: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        """Return flat candidate logits aligned with the input rows."""
        X_s = self._standardize(X)
        dummy_y = np.zeros(len(X), dtype=np.float32)
        ds = _PassSetDataset(X_s, dummy_y, group_sizes)
        dl = DataLoader(ds, batch_size=256, shuffle=False)

        self.net.eval()
        out_chunks: list[np.ndarray] = []
        idx_cursor = 0
        with torch.no_grad():
            for xb, mb, _ in dl:
                logits = self.net(xb, mb).cpu().numpy()
                bsz = logits.shape[0]
                for i in range(bsz):
                    ln = int(group_sizes[idx_cursor + i])
                    out_chunks.append(logits[i, :ln])
                idx_cursor += bsz
        return np.concatenate(out_chunks).astype(np.float64)

    def predict_proba(self, X: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X, group_sizes)
        return group_softmax(logits, group_sizes, temperature=self.temperature)

    def predict_single_frame_proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        X_s = self._standardize(X)
        xb = torch.from_numpy(X_s).unsqueeze(0)  # (1, N, F)
        mb = torch.zeros((1, len(X)), dtype=torch.bool)
        self.net.eval()
        with torch.no_grad():
            logits = self.net(xb, mb).squeeze(0).cpu().numpy().astype(np.float64)
        return group_softmax(logits, np.array([len(X)], dtype=np.int64), temperature=self.temperature)

    def save(self, artifact_dir: Path) -> Path:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        weights_file = artifact_dir / "set_attention.pt"
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "mean": self.mean,
                "std": self.std,
            },
            weights_file,
        )
        meta = {
            "model_type": "set_attention_transformer",
            "weights_file": weights_file.name,
            "feature_names": list(self.feature_names),
            "temperature": self.temperature,
            "arch": {
                "in_features": len(self.feature_names),
                "d_model": self.config.d_model,
                "n_heads": self.config.n_heads,
                "n_layers": self.config.n_layers,
                "dropout": self.config.dropout,
            },
            "metadata": self.metadata,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return artifact_dir

    @classmethod
    def load(cls, artifact_dir: Path) -> SetAttentionPassModel:
        torch.set_num_threads(1)
        artifact_dir = Path(artifact_dir)
        meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        arch = meta["arch"]
        net = SetAttentionNet(
            in_features=int(arch["in_features"]),
            d_model=int(arch["d_model"]),
            n_heads=int(arch["n_heads"]),
            n_layers=int(arch["n_layers"]),
            dropout=float(arch["dropout"]),
        )
        ckpt = torch.load(
            artifact_dir / meta["weights_file"],
            map_location="cpu",
            weights_only=False,
        )
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        cfg = NeuralConfig(
            d_model=int(arch["d_model"]),
            n_heads=int(arch["n_heads"]),
            n_layers=int(arch["n_layers"]),
            dropout=float(arch["dropout"]),
        )
        return cls(
            net=net,
            mean=np.asarray(ckpt["mean"], dtype=np.float32),
            std=np.asarray(ckpt["std"], dtype=np.float32),
            feature_names=tuple(meta["feature_names"]),
            temperature=float(meta["temperature"]),
            config=cfg,
            metadata=meta.get("metadata", {}),
        )
