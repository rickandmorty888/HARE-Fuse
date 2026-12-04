from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .torch_fc_experts import DEVICE


def _zscore_time(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return (x - x.mean(dim=-1, keepdim=True)) / torch.clamp(x.std(dim=-1, keepdim=True), min=eps)


def segment_timeseries(x: np.ndarray, segment_length: int, remainder: str = "drop") -> np.ndarray:
    if x.ndim != 3:
        raise ValueError("Expected ROI time-series shaped (N, ROI, T).")
    if segment_length <= 1:
        raise ValueError("segment_length must be > 1.")
    n, r, t = x.shape
    n_full = t // segment_length
    rem = t % segment_length
    if n_full == 0:
        raise ValueError(f"segment_length={segment_length} is longer than T={t}.")
    pieces = [x[:, :, i * segment_length : (i + 1) * segment_length] for i in range(n_full)]
    if rem and remainder == "pad":
        tail = x[:, :, n_full * segment_length :]
        pad = np.repeat(tail[:, :, -1:], segment_length - rem, axis=2)
        pieces.append(np.concatenate([tail, pad], axis=2))
    elif rem and remainder == "merge_last" and pieces:
        start = t - segment_length
        pieces[-1] = x[:, :, start:t]
    return np.stack(pieces, axis=1).astype(np.float32)


class SegmentGraphEncoder(nn.Module):
    def __init__(self, n_roi: int, hidden_dim: int, spatial_module: str, dropout: float) -> None:
        super().__init__()
        self.n_roi = n_roi
        self.spatial_module = spatial_module
        self.adj_residual = nn.Parameter(torch.zeros(n_roi, n_roi))
        if spatial_module == "graph_mlp":
            self.node_proj = nn.Sequential(nn.Linear(n_roi, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        elif spatial_module == "gcn":
            self.node_proj = nn.Linear(n_roi, hidden_dim)
            self.gcn_update = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        else:
            raise ValueError(f"Unknown spatial_module={spatial_module}")
        self.out_norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, seg: torch.Tensor) -> torch.Tensor:
        seg = _zscore_time(seg)
        fc = torch.matmul(seg, seg.transpose(1, 2)) / max(seg.shape[-1] - 1, 1)
        fc = torch.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
        eye = torch.eye(fc.shape[1], device=fc.device, dtype=torch.bool)
        fc = fc.masked_fill(eye[None, :, :], 0.0)
        adj = fc + torch.tanh(self.adj_residual)[None, :, :] * 0.10
        if self.spatial_module == "graph_mlp":
            node = self.node_proj(adj)
        else:
            a = adj.abs()
            a = a / torch.clamp(a.sum(dim=-1, keepdim=True), min=1e-5)
            node = self.node_proj(adj)
            node = node + self.gcn_update(torch.matmul(a, node))
        pooled = torch.cat([node.mean(dim=1), node.max(dim=1).values], dim=1)
        return self.out_norm(pooled)


class ASTNetStyleNet(nn.Module):
    def __init__(self, n_roi: int, hidden_dim: int, spatial_module: str, temporal_module: str, n_segments: int, dropout: float) -> None:
        super().__init__()
        self.segment_encoder = SegmentGraphEncoder(n_roi, hidden_dim, spatial_module, dropout)
        seg_dim = hidden_dim * 2
        self.temporal_module = temporal_module
        if temporal_module == "gru":
            self.temporal = nn.GRU(seg_dim, hidden_dim, batch_first=True, bidirectional=True)
            subj_dim = hidden_dim * 4
        elif temporal_module == "tcn":
            self.temporal = nn.Sequential(
                nn.Conv1d(seg_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
            subj_dim = hidden_dim * 2
        elif temporal_module == "transformer_small":
            layer = nn.TransformerEncoderLayer(d_model=seg_dim, nhead=4, dim_feedforward=max(seg_dim * 2, 64), dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(layer, num_layers=1)
            self.pos = nn.Parameter(torch.zeros(1, n_segments, seg_dim))
            subj_dim = seg_dim * 2
        else:
            raise ValueError(f"Unknown temporal_module={temporal_module}")
        self.head = nn.Sequential(nn.LayerNorm(subj_dim), nn.Dropout(dropout), nn.Linear(subj_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        b, s, r, t = x.shape
        seg_emb = [self.segment_encoder(x[:, i]) for i in range(s)]
        z = torch.stack(seg_emb, dim=1)
        if self.temporal_module == "gru":
            out, _ = self.temporal(z)
            return torch.cat([out.mean(dim=1), out[:, -1]], dim=1)
        if self.temporal_module == "tcn":
            out = self.temporal(z.transpose(1, 2)).transpose(1, 2)
            return torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        out = self.temporal(z + self.pos[:, : z.shape[1]])
        return torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(x)
        return emb, self.head(emb)


class ADHDASTNetStyleExpert:
    modality_name = "adhd_astnet_style"

    def __init__(
        self,
        *,
        segment_length: int = 19,
        segment_remainder: str = "drop",
        spatial_module: str = "graph_mlp",
        temporal_module: str = "gru",
        hidden_dim: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
        patience: int = 8,
        batch_size: int = 32,
        seed: int = 2026,
        class_weight: bool = True,
    ) -> None:
        self.segment_length = segment_length
        self.segment_remainder = segment_remainder
        self.spatial_module = spatial_module
        self.temporal_module = temporal_module
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.seed = seed
        self.class_weight = class_weight
        self.model: ASTNetStyleNet | None = None
        self.diagnostics_: dict[str, object] = {}

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ADHDASTNetStyleExpert":
        return joblib.load(path)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _prep(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError("ADHDASTNetStyleExpert expects input shaped (N, ROI, T).")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return segment_timeseries(x, self.segment_length, self.segment_remainder)

    def fit(self, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None, aux: dict[str, object] | None = None) -> "ADHDASTNetStyleExpert":
        del aux
        self._set_seed()
        train_idx = np.arange(len(y)) if train_idx is None else np.asarray(train_idx, dtype=int)
        val_idx = train_idx if val_idx is None else np.asarray(val_idx, dtype=int)
        seg = self._prep(X)
        _, n_segments, n_roi, _ = seg.shape
        self.model = ASTNetStyleNet(n_roi, self.hidden_dim, self.spatial_module, self.temporal_module, n_segments, self.dropout).to(DEVICE)
        ds = TensorDataset(torch.tensor(seg[train_idx], dtype=torch.float32), torch.tensor(y[train_idx], dtype=torch.long))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        val_x = torch.tensor(seg[val_idx], dtype=torch.float32, device=DEVICE)
        val_y = np.asarray(y[val_idx], dtype=int)
        ce_weight = None
        if self.class_weight:
            counts = np.bincount(y[train_idx].astype(int), minlength=2).astype(np.float32)
            weights = counts.sum() / np.maximum(counts, 1.0)
            ce_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
        best_auc, best_state, bad = -1.0, None, 0
        curve: list[float] = []
        for epoch in range(self.max_epochs):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                _, logits = self.model(xb)
                loss = F.cross_entropy(logits, yb, weight=ce_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
            auc = self._val_auc(val_x, val_y)
            curve.append(float(auc))
            if auc > best_auc:
                best_auc = float(auc)
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= self.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.diagnostics_ = {
            "baseline_label": "ASTNet-style temporal exact-split baseline, adapted implementation not official reproduction",
            "segment_length": self.segment_length,
            "segment_remainder": self.segment_remainder,
            "n_segments": int(n_segments),
            "spatial_module": self.spatial_module,
            "temporal_module": self.temporal_module,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "best_val_auc": float(best_auc),
            "best_epoch": int(np.argmax(curve)) if curve else -1,
            "val_auc_curve": curve,
            "test_used_for_selection": False,
        }
        return self

    def _val_auc(self, x: torch.Tensor, y: np.ndarray) -> float:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            _, logits = self.model(x)
            p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        if not np.all(np.isfinite(p)) or len(np.unique(y)) < 2:
            return 0.5
        return float(roc_auc_score(y, p))

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("ADHDASTNetStyleExpert is not fit.")
        seg = self._prep(X)
        self.model.eval()
        outs = []
        for start in range(0, len(seg), self.batch_size):
            xb = torch.tensor(seg[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                emb, _ = self.model(xb)
                outs.append(emb.detach().cpu().numpy())
        return np.vstack(outs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("ADHDASTNetStyleExpert is not fit.")
        seg = self._prep(X)
        self.model.eval()
        probs = []
        for start in range(0, len(seg), self.batch_size):
            xb = torch.tensor(seg[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                _, logits = self.model(xb)
                probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        out = np.vstack(probs)
        return np.nan_to_num(out, nan=0.5, posinf=1.0, neginf=0.0)
