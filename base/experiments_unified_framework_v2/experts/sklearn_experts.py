from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .base import SklearnExpert
from .dynamic_features import DynamicFCDistributionTransformer, TemporalStabilityTransformer


def _pca_step(n_components: int | None, seed: int):
    if n_components is None:
        return []
    return [("pca", PCA(n_components=n_components, random_state=seed, svd_solver="auto"))]


class FCExpert(SklearnExpert):
    modality_name = "fc"

    def __init__(self, *, C: float = 0.01, class_weight: str | None = "balanced", seed: int = 2026, pca_components: int | None = None) -> None:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                *_pca_step(pca_components, seed),
                ("clf", LogisticRegression(C=C, class_weight=class_weight, solver="liblinear", max_iter=3000, random_state=seed)),
            ]
        )
        super().__init__(pipe, self.modality_name)


class BOLDPCAExpert(SklearnExpert):
    modality_name = "bold_summary"

    def __init__(self, *, C: float = 0.1, seed: int = 2026, pca_components: int | None = 64) -> None:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                *_pca_step(pca_components, seed),
                ("clf", LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed)),
            ]
        )
        super().__init__(pipe, self.modality_name)


class BOLDTemporalExpert(SklearnExpert):
    """Lightweight temporal wrapper using mean/std/slope summaries.

    The previous project has heavier Torch temporal CNN scripts. This wrapper
    keeps the common expert interface fast and fold-safe for the unified runner.
    """

    modality_name = "bold_raw"

    def __init__(self, *, seed: int = 2026) -> None:
        pipe = Pipeline(
            [
                ("summary", BoldSummaryTransformer()),
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=250, early_stopping=True, random_state=seed)),
            ]
        )
        super().__init__(pipe, self.modality_name)


class DemographicExpert(SklearnExpert):
    modality_name = "demographic"

    def __init__(self, *, C: float = 1.0, seed: int = 2026) -> None:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed)),
            ]
        )
        super().__init__(pipe, self.modality_name)


class GenericImagingExpert(SklearnExpert):
    def __init__(self, modality_name: str, *, C: float = 0.1, seed: int = 2026, pca_components: int | None = 64) -> None:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                *_pca_step(pca_components, seed),
                ("clf", LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed)),
            ]
        )
        super().__init__(pipe, modality_name)


class SMRIExpert(GenericImagingExpert):
    def __init__(
        self,
        *,
        learner: str = "ridge_logistic",
        C: float = 0.1,
        seed: int = 2026,
        pca_components: int | None = None,
        n_estimators: int = 500,
        max_features: str | float = "sqrt",
        min_samples_leaf: int = 2,
        max_iter: int = 150,
        learning_rate: float = 0.04,
        l2_regularization: float = 1e-3,
    ) -> None:
        clf = _make_dynamic_clf(
            learner,
            C,
            seed,
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_iter=max_iter,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
        )
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                *_pca_step(pca_components, seed),
                ("clf", clf),
            ]
        )
        SklearnExpert.__init__(self, pipe, "smri")


class ADHD200SMRIExpert(SMRIExpert):
    pass


class RSMRIExpert(GenericImagingExpert):
    def __init__(self, **kwargs) -> None:
        super().__init__("rsmri", **kwargs)


class DTIExpert(GenericImagingExpert):
    def __init__(self, **kwargs) -> None:
        super().__init__("dti", **kwargs)


class TaskFMRIExpert(GenericImagingExpert):
    def __init__(self, **kwargs) -> None:
        super().__init__("task_fmri", **kwargs)


class DynamicFCDistributionExpert(SklearnExpert):
    modality_name = "bold_raw"

    def __init__(
        self,
        *,
        window_size: int = 10,
        overlap: float = 0.0,
        learner: str = "logreg",
        C: float = 0.1,
        seed: int = 2026,
        pca_components: int | None = 128,
        n_estimators: int = 120,
        max_features: str | float = "sqrt",
        min_samples_leaf: int = 3,
        max_iter: int = 120,
        learning_rate: float = 0.04,
        l2_regularization: float = 1e-3,
    ) -> None:
        clf = _make_dynamic_clf(
            learner,
            C,
            seed,
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_iter=max_iter,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
        )
        stride = max(1, int(round(window_size * (1.0 - float(overlap)))))
        steps = [
            ("dynamic_fc", DynamicFCDistributionTransformer(window_size=window_size, stride=stride)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            *_pca_step(pca_components, seed),
            ("clf", clf),
        ]
        super().__init__(Pipeline(steps), self.modality_name)


class TemporalStabilityExpert(SklearnExpert):
    modality_name = "bold_raw"

    def __init__(
        self,
        *,
        learner: str = "logreg",
        C: float = 0.1,
        seed: int = 2026,
        pca_components: int | None = 64,
        n_estimators: int = 120,
        max_features: str | float = "sqrt",
        min_samples_leaf: int = 3,
        max_iter: int = 120,
        learning_rate: float = 0.04,
        l2_regularization: float = 1e-3,
    ) -> None:
        clf = _make_dynamic_clf(
            learner,
            C,
            seed,
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_iter=max_iter,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
        )
        steps = [
            ("temporal_stability", TemporalStabilityTransformer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            *_pca_step(pca_components, seed),
            ("clf", clf),
        ]
        super().__init__(Pipeline(steps), self.modality_name)


def _make_dynamic_clf(
    learner: str,
    C: float,
    seed: int,
    *,
    n_estimators: int = 120,
    max_features: str | float = "sqrt",
    min_samples_leaf: int = 3,
    max_iter: int = 120,
    learning_rate: float = 0.04,
    l2_regularization: float = 1e-3,
):
    if learner == "extra_trees":
        return ExtraTreesClassifier(n_estimators=n_estimators, max_features=max_features, min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=seed, n_jobs=1)
    if learner == "random_forest":
        return RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=seed, n_jobs=1)
    if learner == "hist_gbdt":
        return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=learning_rate, l2_regularization=l2_regularization, random_state=seed)
    if learner == "ridge_logistic":
        return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=3000, random_state=seed)
    if learner == "linear_svm":
        return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced", max_iter=5000, random_state=seed), cv=3)
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed)


class BoldSummaryTransformer:
    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> "BoldSummaryTransformer":
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            return x
        mean = x.mean(axis=2)
        std = x.std(axis=2)
        slope = x[:, :, -1] - x[:, :, 0]
        return np.concatenate([mean, std, slope], axis=1).astype(np.float32)
