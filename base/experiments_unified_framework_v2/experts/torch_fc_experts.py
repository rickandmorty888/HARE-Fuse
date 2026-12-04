from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .fc_utils import fc_vector_to_matrix, infer_n_roi


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FCMatrixTokenNet(nn.Module):
    def __init__(self, n_roi: int, token_dim: int = 48, n_layers: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Linear(n_roi, token_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=token_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(token_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.proj(x))
        pooled = torch.cat([z.mean(dim=1), z.max(dim=1).values], dim=1)
        return self.head(pooled)


class GraphAwareFCNet(nn.Module):
    def __init__(self, n_roi: int, token_dim: int = 32, dropout: float = 0.35) -> None:
        super().__init__()
        self.profile_proj = nn.Linear(n_roi + 3, token_dim)
        self.gate = nn.Sequential(nn.Linear(n_roi + 3, token_dim), nn.Sigmoid())
        self.token_mixer = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(token_dim * 3),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 3, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        degree = x.mean(dim=2, keepdim=True)
        abs_degree = x.abs().mean(dim=2, keepdim=True)
        variability = x.std(dim=2, keepdim=True)
        node = torch.cat([x, degree, abs_degree, variability], dim=2)
        z = self.profile_proj(node) * self.gate(node)
        z = z + self.token_mixer(z)
        pooled = torch.cat([z.mean(dim=1), z.max(dim=1).values, z.std(dim=1)], dim=1)
        return self.head(pooled)

class MaskedEdgeNet(nn.Module):
    def __init__(self, n_edges: int, latent_dim: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        hidden = max(latent_dim * 2, 64)
        self.encoder = nn.Sequential(nn.Linear(n_edges, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent_dim), nn.GELU())
        self.decoder = nn.Linear(latent_dim, n_edges)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent_dim, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), self.classifier(z)


class TorchBinaryExpert:
    modality_name = "fc"

    def __init__(self, *, seed: int = 2026, max_epochs: int = 40, patience: int = 8, lr: float = 1e-3, weight_decay: float = 1e-3, batch_size: int = 64) -> None:
        self.seed = seed
        self.max_epochs = max_epochs
        self.patience = patience
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model: nn.Module | None = None
        self.diagnostics_: dict[str, object] = {}

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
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


class FCMatrixTokenExpert(TorchBinaryExpert):
    modality_name = "fc_matrix_token"

    def __init__(self, *, n_roi: int | None = None, token_dim: int = 48, n_layers: int = 1, dropout: float = 0.25, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_roi = n_roi
        self.token_dim = token_dim
        self.n_layers = n_layers
        self.dropout = dropout

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None) -> "FCMatrixTokenExpert":
        self._set_seed()
        train_idx = np.arange(len(y)) if train_idx is None else train_idx
        val_idx = train_idx if val_idx is None else val_idx
        x_scaled = self._prep_fit(x, train_idx)
        n_roi = infer_n_roi(x_scaled.shape[1]) if self.n_roi is None else self.n_roi
        self.n_roi = n_roi
        mats = fc_vector_to_matrix(x_scaled, n_roi)
        self.model = FCMatrixTokenNet(n_roi, self.token_dim, self.n_layers, self.dropout).to(DEVICE)
        self._fit_classifier(mats, y, train_idx, val_idx)
        self.diagnostics_.update({"n_roi": n_roi, "diagonal": "zero", "encoder": "linear_projection_transformer_mean_max_pool"})
        return self

    def _fit_classifier(self, mats: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        assert self.model is not None
        ds = TensorDataset(torch.tensor(mats[train_idx], dtype=torch.float32), torch.tensor(y[train_idx], dtype=torch.long))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        val_x = torch.tensor(mats[val_idx], dtype=torch.float32, device=DEVICE)
        val_y = y[val_idx]
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        ce_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
        best_auc, best_state, bad = -1.0, None, 0
        curve = []
        for _epoch in range(self.max_epochs):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.model(xb), yb, weight=ce_weight)
                loss.backward()
                opt.step()
            auc = self._val_auc_tensor(val_x, val_y)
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

    def _val_auc_tensor(self, x: torch.Tensor, y: np.ndarray) -> float:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1)[:, 1].detach().cpu().numpy()
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None or self.n_roi is None:
            raise RuntimeError("FCMatrixTokenExpert is not fit.")
        mats = fc_vector_to_matrix(self._prep_predict(x), self.n_roi)
        self.model.eval()
        probs = []
        for start in range(0, len(mats), self.batch_size):
            xb = torch.tensor(mats[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                probs.append(torch.softmax(self.model(xb), dim=1).detach().cpu().numpy())
        return np.vstack(probs)


class GraphAwareFCExpert(FCMatrixTokenExpert):
    modality_name = "graph_aware_fc"

    def __init__(self, *, n_roi: int | None = None, token_dim: int = 32, dropout: float = 0.35, **kwargs) -> None:
        super().__init__(n_roi=n_roi, token_dim=token_dim, n_layers=1, dropout=dropout, **kwargs)

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None) -> "GraphAwareFCExpert":
        self._set_seed()
        train_idx = np.arange(len(y)) if train_idx is None else train_idx
        val_idx = train_idx if val_idx is None else val_idx
        x_scaled = self._prep_fit(x, train_idx)
        n_roi = infer_n_roi(x_scaled.shape[1]) if self.n_roi is None else self.n_roi
        self.n_roi = n_roi
        mats = fc_vector_to_matrix(x_scaled, n_roi)
        self.model = GraphAwareFCNet(n_roi, self.token_dim, self.dropout).to(DEVICE)
        self._fit_classifier(mats, y, train_idx, val_idx)
        self.diagnostics_.update(
            {
                "n_roi": n_roi,
                "diagonal": "zero",
                "encoder": "roi_connectivity_profile_with_degree_abs_degree_variability_gated_token_mixer",
            }
        )
        return self


class SMRIMLPNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.30) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SMRI_MLPExpert(TorchBinaryExpert):
    """Small train-only standardized MLP for subject-level morphometry."""

    modality_name = "smri_mlp"

    def __init__(self, *, hidden_dim: int = 32, dropout: float = 0.30, **kwargs) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.input_dim: int | None = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        train_idx: np.ndarray | None = None,
        val_idx: np.ndarray | None = None,
    ) -> "SMRI_MLPExpert":
        self._set_seed()
        y = np.asarray(y, dtype=np.int64)
        train_idx = np.arange(len(y), dtype=int) if train_idx is None else np.asarray(train_idx, dtype=int)
        val_idx = train_idx if val_idx is None else np.asarray(val_idx, dtype=int)
        x_scaled = self._prep_fit(np.asarray(x), train_idx)
        self.input_dim = int(x_scaled.shape[1])
        self.model = SMRIMLPNet(self.input_dim, self.hidden_dim, self.dropout).to(DEVICE)

        dataset = TensorDataset(
            torch.tensor(x_scaled[train_idx], dtype=torch.float32),
            torch.tensor(y[train_idx], dtype=torch.long),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        validation_x = torch.tensor(x_scaled[val_idx], dtype=torch.float32, device=DEVICE)
        validation_y = y[val_idx]
        counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        class_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        best_auc, best_state, bad_epochs = -1.0, None, 0
        validation_curve = []
        for _ in range(self.max_epochs):
            self.model.train()
            for values, targets in loader:
                values, targets = values.to(DEVICE), targets.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.model(values), targets, weight=class_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                probability = torch.softmax(self.model(validation_x), dim=1)[:, 1].cpu().numpy()
            auc = float(roc_auc_score(validation_y, probability)) if len(np.unique(validation_y)) > 1 else 0.5
            validation_curve.append(auc)
            if auc > best_auc + 1e-12:
                best_auc = auc
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= self.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        if parameter_count > 30000:
            raise RuntimeError(f"SMRI_MLPExpert exceeds 30K parameters: {parameter_count}")
        self.diagnostics_.update({
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "parameter_count": parameter_count,
            "best_validation_auc": best_auc,
            "validation_auc_curve": validation_curve,
            "preprocessing": "train-only median imputation and standard scaling",
        })
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SMRI_MLPExpert is not fit.")
        values = self._prep_predict(np.asarray(x))
        self.model.eval()
        probabilities = []
        for start in range(0, len(values), self.batch_size):
            batch = torch.tensor(values[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                probabilities.append(torch.softmax(self.model(batch), dim=1).cpu().numpy())
        return np.vstack(probabilities)

class MaskedEdgeAdapterExpert(TorchBinaryExpert):
    modality_name = "masked_edge_adapter"

    def __init__(self, *, latent_dim: int = 96, mask_rate: float = 0.15, pretrain_epochs: int = 25, finetune_epochs: int | None = None, dropout: float = 0.25, **kwargs) -> None:
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.mask_rate = mask_rate
        self.pretrain_epochs = pretrain_epochs
        if finetune_epochs is not None:
            self.max_epochs = finetune_epochs
        self.dropout = dropout

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None) -> "MaskedEdgeAdapterExpert":
        self._set_seed()
        train_idx = np.arange(len(y)) if train_idx is None else train_idx
        val_idx = train_idx if val_idx is None else val_idx
        x_scaled = self._prep_fit(x, train_idx)
        self.model = MaskedEdgeNet(x_scaled.shape[1], self.latent_dim, self.dropout).to(DEVICE)
        self._pretrain(x_scaled, train_idx)
        self._finetune(x_scaled, y, train_idx, val_idx)
        self.diagnostics_.update({"mask_rate": self.mask_rate, "pretraining_scope": "train_fold_only"})
        return self

    def _pretrain(self, x: np.ndarray, train_idx: np.ndarray) -> None:
        assert isinstance(self.model, MaskedEdgeNet)
        ds = TensorDataset(torch.tensor(x[train_idx], dtype=torch.float32))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for _epoch in range(self.pretrain_epochs):
            losses = []
            self.model.train()
            for (xb,) in loader:
                xb = xb.to(DEVICE)
                mask = (torch.rand_like(xb) < self.mask_rate).float()
                x_masked = xb * (1.0 - mask)
                recon, _ = self.model(x_masked)
                loss = (((recon - xb) ** 2) * mask).sum() / torch.clamp(mask.sum(), min=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            curve.append(float(np.mean(losses)))
        self.diagnostics_["pretraining_loss_curve"] = curve

    def _finetune(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        assert isinstance(self.model, MaskedEdgeNet)
        ds = TensorDataset(torch.tensor(x[train_idx], dtype=torch.float32), torch.tensor(y[train_idx], dtype=torch.long))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        val_x = torch.tensor(x[val_idx], dtype=torch.float32, device=DEVICE)
        val_y = y[val_idx]
        best_auc, best_state, bad = -1.0, None, 0
        curve = []
        counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        ce_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=DEVICE)
        for _epoch in range(self.max_epochs):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                _, logits = self.model(xb)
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

    def _val_auc(self, x: torch.Tensor, y: np.ndarray) -> float:
        assert isinstance(self.model, MaskedEdgeNet)
        self.model.eval()
        with torch.no_grad():
            _, logits = self.model(x)
            p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("MaskedEdgeAdapterExpert is not fit.")
        x_scaled = self._prep_predict(x)
        self.model.eval()
        probs = []
        for start in range(0, len(x_scaled), self.batch_size):
            xb = torch.tensor(x_scaled[start : start + self.batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                _, logits = self.model(xb)
                probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        return np.vstack(probs)
