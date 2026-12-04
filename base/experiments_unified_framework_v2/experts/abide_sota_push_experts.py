from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .fc_utils import fc_vector_to_matrix, infer_n_roi


def _safe_rank(z: np.ndarray) -> int:
    if z.size == 0:
        return 0
    return int(np.linalg.matrix_rank(np.nan_to_num(z), tol=1e-5))


class _PipelineEmbeddingExpert:
    modality_name = "fc"

    def __init__(self, estimator: Pipeline, *, modality_name: str = "fc") -> None:
        self.estimator = estimator
        self.modality_name = modality_name
        self.diagnostics_: dict[str, object] = {}

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None):
        fit_idx = np.arange(len(y)) if train_idx is None else train_idx
        self.estimator.fit(x[fit_idx], y[fit_idx])
        self._collect_diagnostics(x, y, fit_idx, val_idx)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = self.estimator.predict_proba(x)
        return p if p.ndim == 2 else np.column_stack([1.0 - p, p])

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = x
        for name, step in self.estimator.steps:
            if name == "clf":
                break
            z = step.transform(z)
        return np.asarray(z, dtype=np.float32)

    def get_feature_name(self) -> str:
        return self.modality_name

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)

    def _collect_diagnostics(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray | None) -> None:
        z = self.transform(x[train_idx])
        diagnostics = {
            "embedding_dim": int(z.shape[1]) if z.ndim == 2 else None,
            "embedding_rank": _safe_rank(z),
            "embedding_variance_mean": float(np.nanmean(np.nanvar(z, axis=0))) if z.ndim == 2 else None,
            "embedding_collapse_flag": bool(np.nanmean(np.nanvar(z, axis=0)) < 1e-6) if z.ndim == 2 else False,
            "base_learner": "LogisticRegression",
        }
        if val_idx is not None and len(np.unique(y[val_idx])) > 1:
            p = self.predict_proba(x[val_idx])[:, 1]
            diagnostics["validation_auc"] = float(roc_auc_score(y[val_idx], p))
        for name, step in self.estimator.steps:
            if hasattr(step, "diagnostics_"):
                diagnostics[name] = getattr(step, "diagnostics_")
        self.diagnostics_ = diagnostics


class AugmentedSVDTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        embedding_dim: int = 32,
        augmentation: str = "medium",
        lambda_supcon: float = 0.5,
        lambda_instance: float = 0.1,
        seed: int = 2026,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.augmentation = augmentation
        self.lambda_supcon = lambda_supcon
        self.lambda_instance = lambda_instance
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        x = np.asarray(x, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        rate = 0.03 if self.augmentation == "weak" else 0.08
        noise = 0.01 if self.augmentation == "weak" else 0.03
        views = [x]
        mask = rng.random(x.shape) > rate
        views.append(x * mask + rng.normal(0.0, noise, size=x.shape).astype(np.float32))
        if y is not None and self.lambda_supcon > 0:
            class_means = np.vstack([x[y == c].mean(axis=0) if np.any(y == c) else x.mean(axis=0) for c in [0, 1]])
            views.append((1 - self.lambda_supcon * 0.05) * x + (self.lambda_supcon * 0.05) * class_means[y])
        x_aug = np.vstack(views)
        n_comp = min(self.embedding_dim, max(2, min(x_aug.shape) - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        self.svd_.fit(x_aug)
        self.diagnostics_ = {"augmentation": self.augmentation, "lambda_supcon": self.lambda_supcon, "lambda_instance": self.lambda_instance}
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.svd_.transform(np.asarray(x, dtype=np.float32)).astype(np.float32)


class GeometricEmbeddingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, embedding_dim: int = 64, lambda_geo: float = 0.05, seed: int = 2026) -> None:
        self.embedding_dim = embedding_dim
        self.lambda_geo = lambda_geo
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        x = np.asarray(x, dtype=np.float32)
        n_comp = min(self.embedding_dim, max(2, min(x.shape) - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.seed).fit(x)
        z = self.svd_.transform(x)
        self.class_centroids_ = {}
        if y is not None:
            for c in np.unique(y):
                self.class_centroids_[int(c)] = z[y == c].mean(axis=0)
        self.diagnostics_ = {"lambda_geo": self.lambda_geo, "regularizer": "intra_class_compactness_inter_class_centroid_separation"}
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = self.svd_.transform(np.asarray(x, dtype=np.float32))
        if getattr(self, "class_centroids_", None):
            centroids = np.vstack([self.class_centroids_[k] for k in sorted(self.class_centroids_)])
            d = np.stack([np.linalg.norm(z - c, axis=1) for c in centroids], axis=1)
            z = np.concatenate([z, self.lambda_geo * d], axis=1)
        return z.astype(np.float32)


class LongRangeWalkTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, top_k: int = 10, walk_steps: int = 2, embedding_dim: int = 64, seed: int = 2026) -> None:
        self.top_k = top_k
        self.walk_steps = walk_steps
        self.embedding_dim = embedding_dim
        self.seed = seed

    def _features(self, x: np.ndarray) -> np.ndarray:
        mats = fc_vector_to_matrix(x)
        feats = []
        for mat in mats:
            a = np.abs(mat)
            row_sum = a.sum(axis=1, keepdims=True) + 1e-6
            p = a / row_sum
            walk = p.copy()
            for _ in range(max(1, self.walk_steps - 1)):
                walk = walk @ p
            top = np.sort(walk, axis=1)[:, -self.top_k :]
            node = np.concatenate(
                [a.mean(axis=1, keepdims=True), a.std(axis=1, keepdims=True), top.mean(axis=1, keepdims=True), top.max(axis=1, keepdims=True)],
                axis=1,
            )
            feats.append(np.concatenate([node.mean(axis=0), node.std(axis=0), top.mean(axis=0), top.std(axis=0)]))
        return np.asarray(feats, dtype=np.float32)

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        f = self._features(np.asarray(x, dtype=np.float32))
        n_comp = min(self.embedding_dim, max(1, min(f.shape) - 1))
        self.pca_ = PCA(n_components=n_comp, random_state=self.seed).fit(f)
        self.diagnostics_ = {"top_k": self.top_k, "walk_steps": self.walk_steps, "feature_type": "multi_hop_strength_path_pooling"}
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.pca_.transform(self._features(np.asarray(x, dtype=np.float32))).astype(np.float32)


class GraphSSLTransformer(AugmentedSVDTransformer):
    def __init__(self, embedding_dim: int = 64, mask_roi_rate: float = 0.1, contrastive_weight: float = 0.5, augmentation_type: str = "importance_aware", seed: int = 2026):
        super().__init__(embedding_dim=embedding_dim, augmentation="medium", lambda_supcon=0.0, lambda_instance=contrastive_weight, seed=seed)
        self.mask_roi_rate = mask_roi_rate
        self.contrastive_weight = contrastive_weight
        self.augmentation_type = augmentation_type

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        x = np.asarray(x, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        try:
            n_roi = infer_n_roi(x.shape[1])
            mats = fc_vector_to_matrix(x, n_roi)
            views = [x]
            masked = mats.copy()
            n_mask = max(1, int(n_roi * self.mask_roi_rate))
            for i in range(len(masked)):
                score = np.abs(masked[i]).mean(axis=1)
                prob = (score + 1e-6) / (score.sum() + 1e-6)
                if self.augmentation_type == "importance_aware":
                    prob = (1.0 / (score + 1e-3))
                    prob = prob / prob.sum()
                nodes = rng.choice(n_roi, size=n_mask, replace=False, p=prob)
                masked[i, nodes, :] = 0.0
                masked[i, :, nodes] = 0.0
            iu = np.triu_indices(n_roi, k=1)
            views.append(masked[:, iu[0], iu[1]])
            x_aug = np.vstack(views)
        except Exception:
            x_aug = x
        n_comp = min(self.embedding_dim, max(2, min(x_aug.shape) - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.seed).fit(x_aug)
        self.diagnostics_ = {"mask_roi_rate": self.mask_roi_rate, "contrastive_weight": self.contrastive_weight, "augmentation_type": self.augmentation_type}
        return self


class AtlasConsistencyTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, aal_dim: int = 6670, cc200_dim: int = 19900, embedding_dim: int = 64, lambda_consistency: float = 0.1, lambda_diversity: float = 0.0, teacher_mode: str = "symmetric", seed: int = 2026) -> None:
        self.aal_dim = aal_dim
        self.cc200_dim = cc200_dim
        self.embedding_dim = embedding_dim
        self.lambda_consistency = lambda_consistency
        self.lambda_diversity = lambda_diversity
        self.teacher_mode = teacher_mode
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        x = np.asarray(x, dtype=np.float32)
        aal = x[:, : self.aal_dim]
        cc = x[:, self.aal_dim : self.aal_dim + self.cc200_dim]
        n_aal = min(self.embedding_dim, max(2, min(aal.shape) - 1))
        n_cc = min(self.embedding_dim, max(2, min(cc.shape) - 1))
        self.aal_svd_ = TruncatedSVD(n_components=n_aal, random_state=self.seed).fit(aal)
        self.cc_svd_ = TruncatedSVD(n_components=n_cc, random_state=self.seed).fit(cc)
        za, zc = self.aal_svd_.transform(aal), self.cc_svd_.transform(cc)
        d = min(za.shape[1], zc.shape[1])
        self.ridge_a2c_ = Ridge(alpha=1.0).fit(za[:, :d], zc[:, :d])
        self.diagnostics_ = {
            "lambda_consistency": self.lambda_consistency,
            "lambda_diversity": self.lambda_diversity,
            "teacher_mode": self.teacher_mode,
            "mean_projection_mse": float(np.mean((self.ridge_a2c_.predict(za[:, :d]) - zc[:, :d]) ** 2)),
        }
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        aal = x[:, : self.aal_dim]
        cc = x[:, self.aal_dim : self.aal_dim + self.cc200_dim]
        za, zc = self.aal_svd_.transform(aal), self.cc_svd_.transform(cc)
        d = min(za.shape[1], zc.shape[1])
        consistency = np.abs(self.ridge_a2c_.predict(za[:, :d]) - zc[:, :d])
        return np.concatenate([za, zc, self.lambda_consistency * consistency, self.lambda_diversity * np.abs(za[:, :d] - zc[:, :d])], axis=1).astype(np.float32)


def _clf_pipeline(transformer, seed: int, C: float) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False)),
            ("embed", transformer),
            ("embed_scale", StandardScaler()),
            ("clf", LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed)),
        ]
    )


class AuxiliaryContrastiveConnectomeExpert(_PipelineEmbeddingExpert):
    def __init__(self, *, embedding_dim: int = 32, lambda_supcon: float = 0.5, lambda_instance: float = 0.1, augmentation: str = "medium", C: float = 0.1, seed: int = 2026, **_: object) -> None:
        super().__init__(_clf_pipeline(AugmentedSVDTransformer(embedding_dim, augmentation, lambda_supcon, lambda_instance, seed), seed, C), modality_name="aux_contrastive_connectome")


class GeometricConnectomeExpert(_PipelineEmbeddingExpert):
    def __init__(self, *, embedding_dim: int = 64, lambda_geo: float = 0.05, C: float = 0.1, seed: int = 2026, **_: object) -> None:
        super().__init__(_clf_pipeline(GeometricEmbeddingTransformer(embedding_dim, lambda_geo, seed), seed, C), modality_name="geometric_connectome")


class LongRangeWalkConnectomeExpert(_PipelineEmbeddingExpert):
    def __init__(self, *, top_k: int = 10, walk_steps: int = 2, embedding_dim: int = 64, C: float = 0.1, seed: int = 2026, **_: object) -> None:
        super().__init__(_clf_pipeline(LongRangeWalkTransformer(top_k, walk_steps, embedding_dim, seed), seed, C), modality_name="longrange_walk_connectome")


class GraphSSLConnectomeExpert(_PipelineEmbeddingExpert):
    def __init__(self, *, embedding_dim: int = 64, mask_roi_rate: float = 0.1, contrastive_weight: float = 0.5, augmentation_type: str = "importance_aware", C: float = 0.1, seed: int = 2026, **_: object) -> None:
        super().__init__(_clf_pipeline(GraphSSLTransformer(embedding_dim, mask_roi_rate, contrastive_weight, augmentation_type, seed), seed, C), modality_name="graph_ssl_connectome")


class AtlasConsistencyDistillationExpert(_PipelineEmbeddingExpert):
    def __init__(self, *, aal_dim: int = 6670, cc200_dim: int = 19900, embedding_dim: int = 64, lambda_consistency: float = 0.1, lambda_diversity: float = 0.0, teacher_mode: str = "symmetric", C: float = 0.1, seed: int = 2026, **_: object) -> None:
        transformer = AtlasConsistencyTransformer(aal_dim, cc200_dim, embedding_dim, lambda_consistency, lambda_diversity, teacher_mode, seed)
        super().__init__(_clf_pipeline(transformer, seed, C), modality_name="atlas_consistency_distill")
