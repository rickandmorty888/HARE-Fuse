from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ..pretraining.objectives import augment_edges, masked_roi_reconstruction_batch, nt_xent_loss
from .torch_fc_experts import DEVICE


class ROIProfileEncoder(nn.Module):
    def __init__(self, n_edges: int, latent_dim: int = 96, dropout: float = 0.20) -> None:
        super().__init__()
        hidden = max(latent_dim * 2, 128)
        self.encoder = nn.Sequential(
            nn.Linear(n_edges, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Linear(latent_dim, n_edges)
        self.projector = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent_dim, 2))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.embed(x)
        return self.decoder(z), self.projector(z), self.classifier(z)


class ADHDPretrainedTemporalConnectomeExpert:
    modality_name = "pretrained_temporal_connectome"

    def __init__(
        self,
        *,
        mode: str = "pretrained_finetune",
        seed: int = 2026,
        latent_dim: int = 96,
        pretrain_epochs: int = 8,
        linear_probe_epochs: int = 0,
        finetune_epochs: int = 12,
        patience: int = 4,
        batch_size: int = 64,
        lr: float = 1e-3,
        finetune_lr: float = 5e-4,
        weight_decay: float = 1e-3,
        mask_roi_rate: float = 0.12,
        contrastive_weight: float = 0.20,
        reconstruction_weight: float = 1.0,
        edge_dropout: float = 0.15,
        edge_noise: float = 0.03,
        roi_dropout: float = 0.05,
        dropout: float = 0.20,
        use_temporal_summary: bool = False,
    ) -> None:
        self.mode = mode
        self.seed = seed
        self.latent_dim = latent_dim
        self.pretrain_epochs = pretrain_epochs
        self.linear_probe_epochs = linear_probe_epochs
        self.finetune_epochs = finetune_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.finetune_lr = finetune_lr
        self.weight_decay = weight_decay
        self.mask_roi_rate = mask_roi_rate
        self.contrastive_weight = contrastive_weight
        self.reconstruction_weight = reconstruction_weight
        self.edge_dropout = edge_dropout
        self.edge_noise = edge_noise
        self.roi_dropout = roi_dropout
        self.dropout = dropout
        self.use_temporal_summary = use_temporal_summary
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model: ROIProfileEncoder | None = None
        self.linear_probe_: LogisticRegression | None = None
        self.diagnostics_: dict[str, object] = {}

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ADHDPretrainedTemporalConnectomeExpert":
        return joblib.load(path)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _prep_fit(self, x: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
        z = self.imputer.fit_transform(x[train_idx])
        self.scaler.fit(z)
        return self.scaler.transform(self.imputer.transform(x)).astype(np.float32)

    def _prep_predict(self, x: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self.imputer.transform(x)).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_idx: np.ndarray | None = None,
        val_idx: np.ndarray | None = None,
        aux: dict[str, object] | None = None,
    ) -> "ADHDPretrainedTemporalConnectomeExpert":
        del aux
        self._set_seed()
        train_idx = np.arange(len(y)) if train_idx is None else np.asarray(train_idx, dtype=int)
        val_idx = train_idx if val_idx is None else np.asarray(val_idx, dtype=int)
        x_scaled = self._prep_fit(X, train_idx)
        self.model = ROIProfileEncoder(x_scaled.shape[1], self.latent_dim, self.dropout).to(DEVICE)
        self.diagnostics_ = {
            "mode": self.mode,
            "pretraining_scope": "fit_train_idx_only_no_test_subjects_from_runner",
            "objectives": ["masked_roi_profile_reconstruction", "graph_contrastive_consistency"],
            "use_temporal_summary": self.use_temporal_summary,
            "site_adversarial": "diagnostic_only_not_trained",
        }
        if self.mode != "scratch" and self.pretrain_epochs > 0:
            self._pretrain_ssl(x_scaled, train_idx)
        if self.mode in {"pretrained_linear_probe", "linear_probe"}:
            self._fit_linear_probe(x_scaled, y, train_idx)
            return self
        if self.mode == "adapter_only":
            for name, p in self.model.named_parameters():
                p.requires_grad = name.startswith("classifier")
        if self.mode == "scratch":
            self.diagnostics_["pretraining_loss_curve"] = []
        self._finetune(x_scaled, y, train_idx, val_idx, freeze_encoder=False)
        return self

    def _loader(self, x: np.ndarray, idx: np.ndarray, labels: np.ndarray | None = None, shuffle: bool = True) -> DataLoader:
        tensors = [torch.tensor(x[idx], dtype=torch.float32)]
        if labels is not None:
            tensors.append(torch.tensor(labels[idx], dtype=torch.long))
        return DataLoader(TensorDataset(*tensors), batch_size=self.batch_size, shuffle=shuffle)

    def _pretrain_ssl(self, x: np.ndarray, train_idx: np.ndarray) -> None:
        assert self.model is not None
        loader = self._loader(x, train_idx)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for _epoch in range(self.pretrain_epochs):
            losses = []
            self.model.train()
            for (xb,) in loader:
                xb = xb.to(DEVICE)
                masked, edge_mask = masked_roi_reconstruction_batch(xb, self.mask_roi_rate)
                recon, _, _ = self.model(masked)
                recon_loss = (((recon - xb) ** 2) * edge_mask.float()).sum() / torch.clamp(edge_mask.float().sum(), min=1.0)
                v1 = augment_edges(xb, self.edge_dropout, self.edge_noise, self.roi_dropout)
                v2 = augment_edges(xb, self.edge_dropout, self.edge_noise, self.roi_dropout)
                _, z1, _ = self.model(v1)
                _, z2, _ = self.model(v2)
                contrast_loss = nt_xent_loss(z1, z2)
                loss = self.reconstruction_weight * recon_loss + self.contrastive_weight * contrast_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            curve.append(float(np.mean(losses)) if losses else 0.0)
        self.diagnostics_["pretraining_loss_curve"] = curve

    def _fit_linear_probe(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> None:
        z = self.transform(x)
        self.linear_probe_ = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=self.seed)
        self.linear_probe_.fit(z[train_idx], y[train_idx])
        self.diagnostics_["downstream_mode"] = "frozen_encoder_logistic_regression"

    def _finetune(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, freeze_encoder: bool) -> None:
        assert self.model is not None
        for name, p in self.model.named_parameters():
            if freeze_encoder and not name.startswith("classifier"):
                p.requires_grad = False
        loader = self._loader(x, train_idx, y)
        opt = torch.optim.AdamW((p for p in self.model.parameters() if p.requires_grad), lr=self.finetune_lr, weight_decay=self.weight_decay)
        val_x = torch.tensor(x[val_idx], dtype=torch.float32, device=DEVICE)
        val_y = y[val_idx]
        counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        ce_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
        best_auc, best_state, bad = -1.0, None, 0
        curve = []
        for _epoch in range(self.finetune_epochs):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                _, _, logits = self.model(xb)
                loss = F.cross_entropy(logits, yb, weight=ce_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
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
        self.diagnostics_["fine_tune_val_auc_curve"] = curve
        self.diagnostics_["best_val_auc"] = best_auc
        self.diagnostics_["downstream_mode"] = self.mode

    def _val_auc(self, x: torch.Tensor, y: np.ndarray) -> float:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            _, _, logits = self.model(x)
            p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("ADHDPretrainedTemporalConnectomeExpert is not fit.")
        x = self._prep_predict(X)
        self.model.eval()
        outs = []
        for start in range(0, len(x), self.batch_size):
            xb = torch.tensor(x[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                outs.append(self.model.embed(xb).detach().cpu().numpy())
        return np.vstack(outs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.linear_probe_ is not None:
            return self.linear_probe_.predict_proba(self.transform(X))
        if self.model is None:
            raise RuntimeError("ADHDPretrainedTemporalConnectomeExpert is not fit.")
        x = self._prep_predict(X)
        self.model.eval()
        probs = []
        for start in range(0, len(x), self.batch_size):
            xb = torch.tensor(x[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                _, _, logits = self.model(xb)
                probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        return np.vstack(probs)
