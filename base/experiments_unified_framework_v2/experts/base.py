from __future__ import annotations

from pathlib import Path
from typing import Protocol

import joblib
import numpy as np


class ModalityExpert(Protocol):
    modality_name: str

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None) -> "ModalityExpert":
        ...

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        ...

    def get_feature_name(self) -> str:
        ...


class SklearnExpert:
    modality_name = "generic"

    def __init__(self, estimator, modality_name: str | None = None) -> None:
        self.estimator = estimator
        self.diagnostics_: dict[str, object] = {}
        if modality_name is not None:
            self.modality_name = modality_name

    def fit(self, x: np.ndarray, y: np.ndarray, train_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None) -> "SklearnExpert":
        fit_idx = np.arange(len(y)) if train_idx is None else train_idx
        self.estimator.fit(x[fit_idx], y[fit_idx])
        self._collect_diagnostics()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        prob = self.estimator.predict_proba(x)
        if prob.ndim == 1:
            return np.column_stack([1.0 - prob, prob])
        return prob

    def get_feature_name(self) -> str:
        return self.modality_name

    def _collect_diagnostics(self) -> None:
        named_steps = getattr(self.estimator, "named_steps", {})
        diagnostics: dict[str, object] = {}
        for name, step in named_steps.items():
            if hasattr(step, "diagnostics_"):
                diagnostics[name] = getattr(step, "diagnostics_")
        clf = named_steps.get("clf")
        if clf is not None:
            diagnostics["base_learner"] = clf.__class__.__name__
        self.diagnostics_ = diagnostics

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "SklearnExpert":
        return joblib.load(path)
