"""Low-capacity ROI-aware experts for isolated HARE-Fuse development.

These sklearn-compatible estimators are intentionally dependency-light.  The
graph expert is BrainGNN-inspired rather than a faithful BrainGNN reproduction:
it preserves signed FC channels and introduces ROI identity into message
passing, while avoiding a large pooling stack in the small-cohort setting.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_n_roi(n_edges: int) -> int:
    n_roi = int((1 + math.sqrt(1 + 8 * n_edges)) / 2)
    if n_roi * (n_roi - 1) // 2 != n_edges:
        raise ValueError(f"{n_edges} is not an upper-triangular FC edge count")
    return n_roi


def vector_to_matrix(values: np.ndarray, n_roi: int) -> np.ndarray:
    matrix = np.zeros((len(values), n_roi, n_roi), dtype=np.float32)
    row, column = np.triu_indices(n_roi, k=1)
    matrix[:, row, column] = values
    matrix[:, column, row] = values
    return matrix


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SignedROIBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.positive_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.negative_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.normalization = nn.LayerNorm(output_dim)

    def forward(
        self,
        values: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        output = self.self_linear(values)
        output = output + torch.bmm(positive, self.positive_linear(values))
        output = output + torch.bmm(negative, self.negative_linear(values))
        return F.gelu(self.normalization(output))


class SignedROIAwareNetwork(nn.Module):
    def __init__(
        self,
        n_roi: int,
        roi_embedding_dim: int = 8,
        hidden_dim: int = 24,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.roi_embedding = nn.Embedding(n_roi, roi_embedding_dim)
        self.block1 = SignedROIBlock(4 + roi_embedding_dim, hidden_dim)
        self.block2 = SignedROIBlock(hidden_dim, hidden_dim)
        self.attention = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        node_statistics: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        roi = self.roi_embedding.weight[None].expand(len(node_statistics), -1, -1)
        hidden = self.block1(torch.cat((node_statistics, roi), dim=2), positive, negative)
        hidden = self.dropout(hidden)
        hidden = self.block2(hidden, positive, negative)
        attention = torch.softmax(self.attention(hidden).squeeze(2), dim=1)
        attended = torch.sum(attention[:, :, None] * hidden, dim=1)
        pooled = torch.cat((attended, hidden.max(dim=1).values), dim=1)
        return self.head(pooled), attention


class SignedROIAwareGraphExpert:
    """BrainGNN-inspired signed ROI-aware static-FC expert."""

    modality_name = "signed_roi_aware_graph"

    def __init__(
        self,
        *,
        top_k: int = 10,
        roi_embedding_dim: int = 8,
        hidden_dim: int = 24,
        dropout: float = 0.30,
        max_epochs: int = 35,
        learning_rate: float = 8e-4,
        weight_decay: float = 2e-3,
        batch_size: int = 32,
        seed: int = 2026,
        **_: object,
    ) -> None:
        self.top_k = int(top_k)
        self.roi_embedding_dim = int(roi_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.max_epochs = int(max_epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.imputer = SimpleImputer(strategy="median")
        self.statistic_scaler = StandardScaler()
        self.n_roi: int | None = None
        self.model: SignedROIAwareNetwork | None = None
        self.diagnostics_: dict[str, object] = {}

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)

    @staticmethod
    def _node_statistics(matrix: np.ndarray) -> np.ndarray:
        bounded = np.tanh(matrix)
        positive = np.maximum(bounded, 0.0)
        negative = np.maximum(-bounded, 0.0)
        return np.stack(
            (
                positive.mean(axis=2),
                negative.mean(axis=2),
                np.abs(bounded).mean(axis=2),
                bounded.std(axis=2),
            ),
            axis=2,
        ).astype(np.float32)

    def _fit_arrays(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edges = self.imputer.fit_transform(values).astype(np.float32)
        self.n_roi = infer_n_roi(edges.shape[1])
        matrix = vector_to_matrix(edges, self.n_roi)
        statistics = self._node_statistics(matrix)
        statistics = self.statistic_scaler.fit_transform(
            statistics.reshape(-1, statistics.shape[-1])
        ).reshape(statistics.shape).astype(np.float32)
        return statistics, matrix

    def _predict_arrays(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.n_roi is None:
            raise RuntimeError("SignedROIAwareGraphExpert is not initialized")
        edges = self.imputer.transform(values).astype(np.float32)
        matrix = vector_to_matrix(edges, self.n_roi)
        statistics = self._node_statistics(matrix)
        statistics = self.statistic_scaler.transform(
            statistics.reshape(-1, statistics.shape[-1])
        ).reshape(statistics.shape).astype(np.float32)
        return statistics, matrix

    def _signed_adjacency(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bounded = torch.tanh(matrix)
        return self._topk_normalize(torch.relu(bounded)), self._topk_normalize(torch.relu(-bounded))

    def _topk_normalize(self, weights: torch.Tensor) -> torch.Tensor:
        diagonal = torch.eye(weights.shape[-1], device=weights.device, dtype=torch.bool)[None]
        selectable = weights.masked_fill(diagonal, -1.0)
        k = min(self.top_k, weights.shape[-1] - 1)
        neighbours = torch.topk(selectable, k=k, dim=2).indices
        mask = torch.zeros_like(weights)
        mask.scatter_(2, neighbours, 1.0)
        mask = torch.maximum(mask, mask.transpose(1, 2))
        graph = weights * mask
        degree = graph.sum(dim=2).clamp_min(1e-8)
        return graph / torch.sqrt(degree[:, :, None] * degree[:, None, :])

    def fit(
        self,
        values: np.ndarray,
        labels: np.ndarray,
        train_idx: np.ndarray | None = None,
        val_idx: np.ndarray | None = None,
    ) -> "SignedROIAwareGraphExpert":
        set_seed(self.seed)
        values = np.asarray(values, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        train_idx = np.arange(len(labels), dtype=int) if train_idx is None else np.asarray(train_idx, dtype=int)
        statistics, matrix = self._fit_arrays(values[train_idx])
        train_labels = labels[train_idx]
        assert self.n_roi is not None
        self.model = SignedROIAwareNetwork(
            self.n_roi, self.roi_embedding_dim, self.hidden_dim, self.dropout
        ).to(DEVICE)
        counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        class_weight = counts.sum() / np.maximum(counts, 1.0)
        class_weight = torch.as_tensor(class_weight / class_weight.mean(), dtype=torch.float32, device=DEVICE)
        loader = DataLoader(
            TensorDataset(
                torch.as_tensor(statistics),
                torch.as_tensor(matrix),
                torch.as_tensor(train_labels, dtype=torch.long),
            ),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        losses = []
        for _ in range(self.max_epochs):
            self.model.train()
            batch_losses = []
            for node_values, raw_matrix, target in loader:
                node_values = node_values.to(DEVICE)
                raw_matrix = raw_matrix.to(DEVICE)
                target = target.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                positive, negative = self._signed_adjacency(raw_matrix)
                logits, attention = self.model(node_values, positive, negative)
                entropy = -(attention * torch.log(attention.clamp_min(1e-8))).sum(dim=1).mean()
                loss = F.cross_entropy(logits, target, weight=class_weight) + 1e-4 * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite signed ROI-aware graph loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(batch_losses)))
        self.model.eval()
        self.diagnostics_ = {
            "n_roi": self.n_roi,
            "top_k_per_sign": self.top_k,
            "hidden_dim": self.hidden_dim,
            "epochs": self.max_epochs,
            "train_loss_final": losses[-1],
            "architecture_identity": "BrainGNN-inspired signed ROI-aware adaptation",
        }
        return self

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SignedROIAwareGraphExpert is not fit")
        statistics, matrix = self._predict_arrays(np.asarray(values, dtype=np.float32))
        probabilities = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(statistics), self.batch_size):
                node_values = torch.as_tensor(statistics[start : start + self.batch_size]).to(DEVICE)
                raw_matrix = torch.as_tensor(matrix[start : start + self.batch_size]).to(DEVICE)
                positive, negative = self._signed_adjacency(raw_matrix)
                logits, _ = self.model(node_values, positive, negative)
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(probabilities)


class TemporalConvNetwork(nn.Module):
    def __init__(self, n_roi: int, hidden_dim: int = 24, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_roi, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.features(values)
        pooled = torch.cat((hidden.mean(dim=2), hidden.max(dim=2).values), dim=1)
        return self.head(pooled)


class TemporalConvEvidenceExpert:
    """Compact supervised temporal hypothesis over raw ROI-BOLD."""

    modality_name = "temporal_conv_evidence"

    def __init__(
        self,
        *,
        hidden_dim: int = 24,
        dropout: float = 0.25,
        max_epochs: int = 35,
        learning_rate: float = 8e-4,
        weight_decay: float = 2e-3,
        batch_size: int = 32,
        seed: int = 2026,
        **_: object,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.max_epochs = int(max_epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.roi_mean: np.ndarray | None = None
        self.roi_std: np.ndarray | None = None
        self.model: TemporalConvNetwork | None = None
        self.diagnostics_: dict[str, object] = {}

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)

    def _fit_transform(self, values: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.roi_mean = clean.mean(axis=(0, 2), keepdims=True)
        self.roi_std = clean.std(axis=(0, 2), keepdims=True).clip(min=1e-5)
        return (clean - self.roi_mean) / self.roi_std

    def _transform(self, values: np.ndarray) -> np.ndarray:
        if self.roi_mean is None or self.roi_std is None:
            raise RuntimeError("TemporalConvEvidenceExpert is not initialized")
        clean = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return (clean - self.roi_mean) / self.roi_std

    def fit(
        self,
        values: np.ndarray,
        labels: np.ndarray,
        train_idx: np.ndarray | None = None,
        val_idx: np.ndarray | None = None,
    ) -> "TemporalConvEvidenceExpert":
        set_seed(self.seed)
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 3:
            raise ValueError(f"TemporalConvEvidenceExpert expects N x ROI x T, got {values.shape}")
        labels = np.asarray(labels, dtype=np.int64)
        train_idx = np.arange(len(labels), dtype=int) if train_idx is None else np.asarray(train_idx, dtype=int)
        transformed = self._fit_transform(values[train_idx])
        train_labels = labels[train_idx]
        self.model = TemporalConvNetwork(values.shape[1], self.hidden_dim, self.dropout).to(DEVICE)
        counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        class_weight = counts.sum() / np.maximum(counts, 1.0)
        class_weight = torch.as_tensor(class_weight / class_weight.mean(), dtype=torch.float32, device=DEVICE)
        loader = DataLoader(
            TensorDataset(
                torch.as_tensor(transformed),
                torch.as_tensor(train_labels, dtype=torch.long),
            ),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        losses = []
        for _ in range(self.max_epochs):
            self.model.train()
            batch_losses = []
            for bold, target in loader:
                bold, target = bold.to(DEVICE), target.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(bold)
                loss = F.cross_entropy(logits, target, weight=class_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite temporal convolution loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(batch_losses)))
        self.model.eval()
        self.diagnostics_ = {
            "n_roi": int(values.shape[1]),
            "timepoints": int(values.shape[2]),
            "hidden_dim": self.hidden_dim,
            "epochs": self.max_epochs,
            "train_loss_final": losses[-1],
        }
        return self

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TemporalConvEvidenceExpert is not fit")
        transformed = self._transform(np.asarray(values, dtype=np.float32))
        probabilities = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(transformed), self.batch_size):
                bold = torch.as_tensor(transformed[start : start + self.batch_size]).to(DEVICE)
                probabilities.append(torch.softmax(self.model(bold), dim=1).cpu().numpy())
        return np.vstack(probabilities)
