from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def infer_nodes(n_edges: int) -> int:
    nodes = int((1 + np.sqrt(1 + 8 * n_edges)) / 2)
    if nodes * (nodes - 1) // 2 != n_edges:
        raise ValueError(f"Cannot infer FC matrix from {n_edges} upper-triangle edges")
    return nodes


class GlobalNonlinearConnectomeNet(nn.Module):
    """Clean-room global nonlinear connectome hypothesis."""

    def __init__(self, nodes: int, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Linear(nodes, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.pool_score = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, matrix: torch.Tensor) -> torch.Tensor:
        tokens = self.input_norm(self.input_projection(matrix))
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + attended)
        tokens = self.output_norm(tokens + self.feed_forward(tokens))
        weights = torch.softmax(self.pool_score(tokens).squeeze(-1), dim=1)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return self.classifier(pooled).squeeze(-1)


@dataclass
class GlobalNonlinearConfig:
    hidden_dim: int = 32
    heads: int = 4
    dropout: float = 0.2
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 40
    patience: int = 8
    early_stop_fraction: float = 0.1


class GlobalNonlinearConnectomeExpert:
    modality_name = "fc"

    def __init__(self, config: dict, seed: int) -> None:
        self.config = GlobalNonlinearConfig(**config)
        self.seed = int(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_: list[dict] = []

    @staticmethod
    def _matrix(vectors: np.ndarray) -> np.ndarray:
        nodes = infer_nodes(vectors.shape[1])
        rows, cols = np.triu_indices(nodes, 1)
        matrix = np.zeros((len(vectors), nodes, nodes), dtype=np.float32)
        matrix[:, rows, cols] = vectors
        matrix[:, cols, rows] = vectors
        return matrix

    def fit(
        self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray
    ) -> "GlobalNonlinearConnectomeExpert":
        set_seed(self.seed)
        train_idx = np.asarray(train_idx, dtype=int)
        x_train = np.asarray(x[train_idx], dtype=np.float32)
        y_train = np.asarray(y[train_idx], dtype=np.float32)
        self.preprocessor_ = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        ).fit(x_train)
        transformed = self.preprocessor_.transform(x_train).astype(np.float32)
        fit_local, stop_local = train_test_split(
            np.arange(len(train_idx)),
            test_size=self.config.early_stop_fraction,
            stratify=y_train,
            random_state=self.seed,
        )
        nodes = infer_nodes(transformed.shape[1])
        self.model_ = GlobalNonlinearConnectomeNet(
            nodes, self.config.hidden_dim, self.config.heads, self.config.dropout
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        n_pos = max(float(y_train[fit_local].sum()), 1.0)
        n_neg = max(float(len(fit_local) - y_train[fit_local].sum()), 1.0)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(n_neg / n_pos, device=self.device)
        )
        fit_matrix = torch.from_numpy(self._matrix(transformed[fit_local]))
        fit_labels = torch.from_numpy(y_train[fit_local])
        loader = DataLoader(
            TensorDataset(fit_matrix, fit_labels),
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        stop_matrix = torch.from_numpy(self._matrix(transformed[stop_local])).to(self.device)
        stop_labels = torch.from_numpy(y_train[stop_local]).to(self.device)
        best_loss, best_epoch, best_state, stale = float("inf"), -1, None, 0
        for epoch in range(self.config.max_epochs):
            self.model_.train()
            total, count = 0.0, 0
            for batch_matrix, batch_labels in loader:
                batch_matrix = batch_matrix.to(self.device)
                batch_labels = batch_labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model_(batch_matrix), batch_labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite GlobalNonlinearConnectome training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                optimizer.step()
                total += float(loss.detach()) * len(batch_labels)
                count += len(batch_labels)
            self.model_.eval()
            with torch.inference_mode():
                stop_loss = float(criterion(self.model_(stop_matrix), stop_labels))
            self.history_.append(
                {
                    "epoch": epoch,
                    "train_loss": total / max(count, 1),
                    "early_stop_loss": stop_loss,
                }
            )
            if stop_loss < best_loss - 1e-6:
                best_loss, best_epoch = stop_loss, epoch
                best_state = copy.deepcopy(self.model_.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.config.patience:
                    break
        if best_state is None:
            raise RuntimeError("GlobalNonlinearConnectome did not produce a checkpoint")
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.best_epoch_ = int(best_epoch)
        self.early_stop_fit_local_ = fit_local
        self.early_stop_held_local_ = stop_local
        self.parameter_count_ = int(sum(p.numel() for p in self.model_.parameters()))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        transformed = self.preprocessor_.transform(
            np.asarray(x, dtype=np.float32)
        ).astype(np.float32)
        matrix = self._matrix(transformed)
        self.model_.to(self.device).eval()
        output = []
        with torch.inference_mode():
            for start in range(0, len(matrix), self.config.batch_size):
                batch = torch.from_numpy(
                    matrix[start : start + self.config.batch_size]
                ).to(self.device)
                output.append(torch.sigmoid(self.model_(batch)).cpu().numpy())
        probability = np.concatenate(output).astype(np.float64)
        return np.column_stack([1.0 - probability, probability])

    def save(self, path: str) -> None:
        self.model_.to("cpu")
        joblib.dump(self, path)
        self.model_.to(self.device)

    @classmethod
    def load(cls, path: str) -> "GlobalNonlinearConnectomeExpert":
        model = joblib.load(path)
        model.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.model_.to(model.device).eval()
        return model
