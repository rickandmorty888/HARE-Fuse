"""Train-only V5.4 calibrated latent conditional-fusion engine.

The original nine experts are preserved. Their cross-fitted family scores
are cross-calibrated before a discrimination-plus-calibration rule selects a
protected anchor. A small representation encoder learns one bounded auxiliary
correction after train-only conditional residualization. Outer validation and
test partitions are never materialized.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(str(_SOURCE_ROOT))
PROJECT = Path(str(_DATA_ROOT))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(PROJECT), str(HERE)]

import backbone
from scripts.benchmark_v1.data_registry import load_views
from scripts.benchmark_v1.fold_registry import normalize_id, split_8_1_1
from scripts.benchmark_v1.run_shared_private_fusion_v1 import (
    TrainOnlyPreprocessor,
    dynamic_mean_std,
)
from experiments_unified_framework_v2.experts import create_expert

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
OUTPUT_ROOT = _WORK_ROOT / CONFIG["output_root"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FAMILIES = backbone.FAMILIES
FAMILY_PRIORITY = ("static_fc", "smri", "dynamic_fc", "temporal_bold")
FAMILY_ARRAY_INDEX = {
    "static_fc": 0,
    "temporal_bold": 1,
    "dynamic_fc": 2,
    "smri": 3,
}

EXPERTS = (
    ("Basic_FCExpert", "static_fc", "fc", {"name": "fc", "C": 0.01, "class_weight": "balanced"}),
    ("AuxContrastiveConnectome", "static_fc", "fc", {"name": "aux_contrastive_connectome", "embedding_dim": 32, "lambda_supcon": 0.5, "lambda_instance": 0.1, "augmentation": "medium", "C": 0.1}),
    ("GeometricConnectome", "static_fc", "fc", {"name": "geometric_connectome", "embedding_dim": 64, "lambda_geo": 0.05, "C": 0.1}),
    ("LongRangeWalkConnectome", "static_fc", "fc", {"name": "longrange_walk_connectome", "embedding_dim": 64, "walk_steps": 2, "top_k": 10, "C": 0.1}),
    ("GraphSSLConnectome", "static_fc", "fc", {"name": "graph_ssl_connectome", "embedding_dim": 64, "mask_roi_rate": 0.1, "contrastive_weight": 0.5, "augmentation_type": "importance_aware", "C": 0.1}),
    ("Temporal_ET_500_sqrt_leaf2", "temporal_bold", "bold", {"name": "temporal_stability", "learner": "extra_trees", "n_estimators": 500, "max_features": "sqrt", "min_samples_leaf": 2, "pca_components": None}),
    ("Temporal_ET_800_log2_leaf4", "temporal_bold", "bold", {"name": "temporal_stability", "learner": "extra_trees", "n_estimators": 800, "max_features": "log2", "min_samples_leaf": 4, "pca_components": None}),
    ("DynamicFC_w12_extra_trees", "dynamic_fc", "bold", {"name": "dynamic_fc_distribution", "window_size": 12, "overlap": 0.0, "learner": "extra_trees", "n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2, "pca_components": None}),
    ("SMRI_ridge_logistic", "smri", "smri", {"name": "smri", "learner": "ridge_logistic", "C": 0.1, "pca_components": None}),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hash() -> str:
    digest = hashlib.sha256()
    for name in ("backbone.py", "engine.py", "reload_audit.py", "config.json"):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def probability(model, values: np.ndarray) -> np.ndarray:
    result = np.asarray(model.predict_proba(values))
    return result[:, 1] if result.ndim == 2 else result


def metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    p = sigmoid(logits)
    return {
        "AUROC": float(roc_auc_score(labels, p)),
        "AUPRC": float(average_precision_score(labels, p)),
        "BAcc_at_0_5": float(balanced_accuracy_score(labels, p >= 0.5)),
        "NLL": float(log_loss(labels, p, labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, p)),
    }


def choose(scores: dict[str, float], candidates: tuple[str, ...]) -> str:
    best = max(scores[name] for name in candidates)
    tolerance = float(CONFIG["selection_tolerance"])
    return next(name for name in FAMILY_PRIORITY if name in candidates and best - scores[name] < tolerance)


def fit_calibrator(logits: np.ndarray, labels: np.ndarray, seed: int) -> LogisticRegression:
    """Fit one-dimensional Platt scaling on train-side logits."""
    model = LogisticRegression(
        C=float(CONFIG["calibration_C"]),
        solver="liblinear",
        max_iter=2000,
        random_state=seed,
    )
    model.fit(np.asarray(logits, dtype=np.float64).reshape(-1, 1), labels)
    return model


def apply_calibrator(model: LogisticRegression, logits: np.ndarray) -> np.ndarray:
    probability_value = model.predict_proba(
        np.asarray(logits, dtype=np.float64).reshape(-1, 1)
    )[:, 1]
    return logit(probability_value)


def crossfit_family_calibration(
    raw_family_logits: dict[str, np.ndarray],
    labels: np.ndarray,
    seed: int,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, LogisticRegression],
    list[dict],
    np.ndarray,
]:
    """Cross-fit Platt scaling and fit final train-side calibrators."""
    splitter = StratifiedKFold(
        n_splits=int(CONFIG["calibration_folds"]),
        shuffle=True,
        random_state=seed + 5000,
    )
    calibration_assignment = np.full(len(labels), -1, dtype=int)
    for fold, (_, held) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        calibration_assignment[held] = fold
    calibrated: dict[str, np.ndarray] = {}
    final_models: dict[str, LogisticRegression] = {}
    provenance: list[dict] = []
    for family_index, family in enumerate(FAMILIES):
        output = np.full(len(labels), np.nan, dtype=np.float64)
        values = raw_family_logits[family]
        for fold in range(int(CONFIG["calibration_folds"])):
            fit = np.where(calibration_assignment != fold)[0]
            held = np.where(calibration_assignment == fold)[0]
            calibrator = fit_calibrator(
                values[fit], labels[fit], seed + 5100 + family_index * 100 + fold
            )
            output[held] = apply_calibrator(calibrator, values[held])
            provenance.append(
                {
                    "family": family,
                    "calibration_fold": fold,
                    "fit_n": len(fit),
                    "held_n": len(held),
                    "fit_scope": "calibration_fold_train_only",
                }
            )
        if not np.isfinite(output).all():
            raise RuntimeError(f"Incomplete cross-calibration for {family}")
        calibrated[family] = output
        final_models[family] = fit_calibrator(
            values, labels, seed + 6000 + family_index
        )
    return calibrated, final_models, provenance, calibration_assignment


def apply_family_calibrators(
    raw_family_logits: dict[str, np.ndarray],
    calibrators: dict[str, LogisticRegression],
) -> dict[str, np.ndarray]:
    return {
        family: apply_calibrator(calibrators[family], raw_family_logits[family])
        for family in FAMILIES
    }


def select_anchor(
    raw_family_metrics: dict[str, dict[str, float]],
    calibrated_family_metrics: dict[str, dict[str, float]],
) -> tuple[str, list[dict]]:
    """Use raw OOF ranking metrics and cross-calibrated probability guardrails."""
    max_auroc = max(value["AUROC"] for value in raw_family_metrics.values())
    auroc_candidates = [
        family
        for family in FAMILIES
        if max_auroc - raw_family_metrics[family]["AUROC"]
        <= float(CONFIG["anchor_auroc_tolerance"])
    ]
    min_brier = min(
        calibrated_family_metrics[family]["Brier"]
        for family in auroc_candidates
    )
    brier_candidates = [
        family
        for family in auroc_candidates
        if calibrated_family_metrics[family]["Brier"] - min_brier
        <= float(CONFIG["anchor_brier_tolerance"])
    ]
    max_auprc = max(
        raw_family_metrics[family]["AUPRC"] for family in brier_candidates
    )
    auprc_candidates = [
        family
        for family in brier_candidates
        if max_auprc - raw_family_metrics[family]["AUPRC"]
        <= float(CONFIG["selection_tolerance"])
    ]
    min_nll = min(
        calibrated_family_metrics[family]["NLL"]
        for family in auprc_candidates
    )
    nll_candidates = [
        family
        for family in auprc_candidates
        if calibrated_family_metrics[family]["NLL"] - min_nll
        <= float(CONFIG["selection_tolerance"])
    ]
    selected = next(
        family for family in FAMILY_PRIORITY if family in nll_candidates
    )
    trace = []
    for family in FAMILIES:
        trace.append(
            {
                "family": family,
                **{
                    f"raw_{key}": value
                    for key, value in raw_family_metrics[family].items()
                },
                **{
                    f"calibrated_{key}": value
                    for key, value in calibrated_family_metrics[family].items()
                },
                "auroc_eligible": family in auroc_candidates,
                "brier_eligible": family in brier_candidates,
                "auprc_eligible": family in auprc_candidates,
                "nll_eligible": family in nll_candidates,
                "selected_anchor": family == selected,
            }
        )
    return selected, trace


class TrainOnlyAccess:
    def __init__(self, data: dict, split: dict) -> None:
        self.data = data
        self.split = split
        self.lookup = {normalize_id(value): i for i, value in enumerate(data["subject_id"])}
        self.counts = {"train": 0, "validation": 0, "test": 0}

    def train_indexes(self) -> np.ndarray:
        ids = self.split["train"].subject_id.astype(str).map(normalize_id)
        indexes = np.asarray([self.lookup[value] for value in ids], dtype=int)
        self.counts["train"] += 1
        return indexes

    def assert_closed(self) -> None:
        if self.counts["validation"] or self.counts["test"]:
            raise RuntimeError(f"OUTER_PARTITION_ACCESS: {self.counts}")


def dynamic(data: dict, indexes: np.ndarray) -> np.ndarray:
    cache = data.setdefault("_v537_dynamic", {})
    missing = [int(index) for index in indexes if int(index) not in cache]
    if missing:
        values = dynamic_mean_std(data["bold"][missing], window=12)
        for index, value in zip(missing, values):
            cache[index] = np.asarray(value, dtype=np.float32)
    return np.asarray([cache[int(index)] for index in indexes], dtype=np.float32)


def fit_preprocessor(data: dict, indexes: np.ndarray, seed: int):
    return TrainOnlyPreprocessor(random_state=seed).fit(
        data["fc"][indexes],
        dynamic(data, indexes),
        data["smri"][indexes],
        data["bold"][indexes],
    )


def transform(preprocessor, data: dict, indexes: np.ndarray) -> tuple[np.ndarray, ...]:
    result = preprocessor.transform(
        data["fc"][indexes],
        dynamic(data, indexes),
        data["smri"][indexes],
        data["bold"][indexes],
    )
    return tuple(np.asarray(value, dtype=np.float32) for value in result)


def family_values(family: str, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
    return arrays[FAMILY_ARRAY_INDEX[family]]


def make_encoder(family: str, values: np.ndarray, seed: int) -> nn.Module:
    set_seed(seed)
    input_dim = values.shape[1]
    return backbone.FamilyEncoder(
        family,
        input_dim,
        int(CONFIG["embedding_dim"]),
        (
            0.0
            if family == "temporal_bold"
            else float(CONFIG.get("dropout", 0.10))
        ),
    ).to(DEVICE)


def loader(values: np.ndarray, labels: np.ndarray, seed: int) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.as_tensor(values, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.float32),
        ),
        batch_size=int(CONFIG["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_encoder(
    model: nn.Module,
    values: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> list[dict[str, float]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(CONFIG.get("encoder_lr", CONFIG["learning_rate"])),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    history = []
    for epoch in range(int(CONFIG["encoder_epochs"])):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for x, y in loader(values, labels, seed + epoch):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x)["logit"], y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite encoder loss")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite encoder gradient")
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(y)
            sample_count += len(y)
        history.append(
            {
                "epoch": int(epoch + 1),
                "loss": loss_sum / max(sample_count, 1),
                "optimizer_steps": int(
                    np.ceil(sample_count / int(CONFIG["batch_size"]))
                ),
            }
        )
    model.eval()
    return history


@torch.no_grad()
def encode(model: nn.Module, values: np.ndarray) -> np.ndarray:
    model.eval()
    tensor = torch.as_tensor(values, dtype=torch.float32, device=DEVICE)
    return model(tensor)["representation"].cpu().numpy()


def make_residual(seed: int) -> nn.Module:
    set_seed(seed)
    return backbone.ConditionalInnovationResidual(
        int(CONFIG["embedding_dim"]),
        int(CONFIG["residual_hidden_dim"]),
        float(CONFIG["residual_bound"]),
    ).to(DEVICE)


def train_residual(
    model: nn.Module,
    anchor: np.ndarray,
    innovation: np.ndarray,
    pseudo_target: np.ndarray,
    seed: int,
) -> list[dict[str, float]]:
    dataset = TensorDataset(
        torch.as_tensor(anchor, dtype=torch.float32),
        torch.as_tensor(innovation, dtype=torch.float32),
        torch.as_tensor(pseudo_target, dtype=torch.float32),
    )
    batches = DataLoader(
        dataset,
        batch_size=int(CONFIG["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(CONFIG.get("residual_lr", CONFIG["learning_rate"])),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    history = []
    for epoch in range(int(CONFIG["residual_epochs"])):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for anchor_value, innovation_value, target in batches:
            anchor_value = anchor_value.to(DEVICE)
            innovation_value = innovation_value.to(DEVICE)
            target = target.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            correction = model(anchor_value, innovation_value)["correction"]
            loss = nn.functional.smooth_l1_loss(correction, target)
            loss = loss + float(CONFIG["residual_shrinkage"]) * correction.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite residual loss")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite residual gradient")
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(target)
            sample_count += len(target)
        history.append(
            {
                "epoch": int(epoch + 1),
                "loss": loss_sum / max(sample_count, 1),
                "optimizer_steps": int(
                    np.ceil(sample_count / int(CONFIG["batch_size"]))
                ),
            }
        )
    model.eval()
    return history


@torch.no_grad()
def correction(model: nn.Module, anchor: np.ndarray, innovation: np.ndarray) -> np.ndarray:
    model.eval()
    return model(
        torch.as_tensor(anchor, dtype=torch.float32, device=DEVICE),
        torch.as_tensor(innovation, dtype=torch.float32, device=DEVICE),
    )["correction"].cpu().numpy()


def aggregate_family_scores(expert_probability: np.ndarray) -> dict[str, np.ndarray]:
    family = {}
    for name in FAMILIES:
        columns = [i for i, item in enumerate(EXPERTS) if item[1] == name]
        family[name] = logit(expert_probability[:, columns].mean(axis=1))
    return family


def fit_fold_cache(
    data: dict,
    train_indexes: np.ndarray,
    labels: np.ndarray,
    assignment: np.ndarray,
    seed: int,
) -> tuple[list[dict], np.ndarray, list[dict]]:
    cache: list[dict] = []
    oof = np.full((len(labels), len(EXPERTS)), np.nan)
    provenance: list[dict] = []
    for fold in range(int(CONFIG["inner_folds"])):
        fit_local = np.where(assignment != fold)[0]
        held_local = np.where(assignment == fold)[0]
        fit_global = train_indexes[fit_local]
        held_global = train_indexes[held_local]
        fit_probability = np.zeros((len(fit_local), len(EXPERTS)), dtype=np.float32)
        held_probability = np.zeros((len(held_local), len(EXPERTS)), dtype=np.float32)
        for column, (name, family, modality, specification) in enumerate(EXPERTS):
            parameters = dict(specification)
            parameters["seed"] = seed + fold * 100 + column
            model = create_expert(**parameters)
            model.fit(data[modality], data["y"], fit_global, held_global)
            fit_probability[:, column] = probability(model, data[modality][fit_global])
            held_probability[:, column] = probability(model, data[modality][held_global])
            provenance.append({
                "stage": "expert_oof",
                "inner_fold": fold,
                "expert": name,
                "family": family,
                "fit_n": len(fit_local),
                "held_n": len(held_local),
                "preprocessing_scope": "inner_fit_only",
            })
        oof[held_local] = held_probability
        preprocessor = fit_preprocessor(data, fit_global, seed + fold)
        fit_arrays = transform(preprocessor, data, fit_global)
        held_arrays = transform(preprocessor, data, held_global)
        fit_representation = {}
        held_representation = {}
        for family_index, family in enumerate(FAMILIES):
            model_seed = seed + 1000 + fold * 100 + family_index
            model = make_encoder(family, family_values(family, fit_arrays), model_seed)
            train_encoder(model, family_values(family, fit_arrays), labels[fit_local], model_seed)
            fit_representation[family] = encode(model, family_values(family, fit_arrays))
            held_representation[family] = encode(model, family_values(family, held_arrays))
        cache.append({
            "fold": fold,
            "fit_local": fit_local,
            "held_local": held_local,
            "fit_family_logits": aggregate_family_scores(fit_probability),
            "held_family_logits": aggregate_family_scores(held_probability),
            "fit_representation": fit_representation,
            "held_representation": held_representation,
        })
    if not np.isfinite(oof).all():
        raise RuntimeError("Incomplete expert OOF matrix")
    return cache, oof, provenance


def crossfit_auxiliary(
    cache: list[dict],
    labels: np.ndarray,
    anchor_probability_oof: np.ndarray,
    anchor: str,
    auxiliary: str,
    seed: int,
    shuffle_replicate: int | None = None,
) -> np.ndarray:
    output = np.full(len(labels), np.nan)
    for item in cache:
        fit_local = item["fit_local"]
        held_local = item["held_local"]
        anchor_fit = item["fit_representation"][anchor]
        anchor_held = item["held_representation"][anchor]
        auxiliary_fit = item["fit_representation"][auxiliary].copy()
        auxiliary_held = item["held_representation"][auxiliary].copy()
        if shuffle_replicate is not None:
            rng = np.random.default_rng(seed + 100000 * (shuffle_replicate + 1) + item["fold"])
            auxiliary_fit = auxiliary_fit[rng.permutation(len(auxiliary_fit))]
            auxiliary_held = auxiliary_held[rng.permutation(len(auxiliary_held))]
        residualizer = Ridge(alpha=float(CONFIG["innovation_ridge_alpha"]))
        residualizer.fit(anchor_fit, auxiliary_fit)
        innovation_fit = auxiliary_fit - residualizer.predict(anchor_fit)
        innovation_held = auxiliary_held - residualizer.predict(anchor_held)
        pseudo_target = labels[fit_local] - anchor_probability_oof[fit_local]
        model_seed = seed + 2000 + item["fold"]
        model = make_residual(model_seed)
        train_residual(model, anchor_fit, innovation_fit, pseudo_target, model_seed)
        output[held_local] = correction(model, anchor_held, innovation_held)
    if not np.isfinite(output).all():
        raise RuntimeError("Incomplete auxiliary OOF correction")
    return output


def best_scale(labels: np.ndarray, anchor_logit: np.ndarray, delta: np.ndarray) -> tuple[float, dict]:
    rows = []
    for scale in CONFIG["scale_grid"]:
        row = {"scale": float(scale), **metrics(labels, anchor_logit + float(scale) * delta)}
        rows.append(row)
    best_auroc = max(row["AUROC"] for row in rows)
    eligible = [row for row in rows if best_auroc - row["AUROC"] < float(CONFIG["selection_tolerance"])]
    selected = min(eligible, key=lambda row: row["scale"])
    return float(selected["scale"]), {"selected": selected, "grid": rows}


def refit_outer_train(
    data: dict,
    train_indexes: np.ndarray,
    labels: np.ndarray,
    expert_oof: np.ndarray,
    anchor_oof_logit: np.ndarray,
    family_calibrators: dict[str, LogisticRegression],
    anchor: str,
    auxiliary: str | None,
    selected_scale: float,
    seed: int,
    result_dir: Path,
) -> dict:
    expert_dir = result_dir / "outer_train_experts"
    expert_dir.mkdir(parents=True, exist_ok=True)
    full_probability = np.zeros((len(labels), len(EXPERTS)), dtype=np.float32)
    for column, (name, _, modality, specification) in enumerate(EXPERTS):
        parameters = dict(specification)
        parameters["seed"] = seed + column
        model = create_expert(**parameters)
        model.fit(data[modality], data["y"], train_indexes, None)
        full_probability[:, column] = probability(model, data[modality][train_indexes])
        joblib.dump(model, expert_dir / f"{name}.joblib")
    preprocessor = fit_preprocessor(data, train_indexes, seed)
    arrays = transform(preprocessor, data, train_indexes)
    encoders = {}
    representations = {}
    for family_index, family in enumerate(FAMILIES):
        model_seed = seed + 1000 + family_index
        model = make_encoder(family, family_values(family, arrays), model_seed)
        train_encoder(model, family_values(family, arrays), labels, model_seed)
        encoders[family] = deepcopy(model.state_dict())
        representations[family] = encode(model, family_values(family, arrays))
    residualizer = residual_model = None
    selected_correction = np.zeros(len(labels), dtype=np.float32)
    if auxiliary is not None:
        residualizer = Ridge(alpha=float(CONFIG["innovation_ridge_alpha"]))
        residualizer.fit(representations[anchor], representations[auxiliary])
        innovation = representations[auxiliary] - residualizer.predict(representations[anchor])
        pseudo_target = labels - sigmoid(anchor_oof_logit)
        residual_model = make_residual(seed + 2000)
        train_residual(residual_model, representations[anchor], innovation, pseudo_target, seed + 2000)
        selected_correction = correction(
            residual_model, representations[anchor], innovation
        )
    raw_full_family_logits = aggregate_family_scores(full_probability)
    full_family_logits = apply_family_calibrators(
        raw_full_family_logits, family_calibrators
    )
    final_logit = (
        full_family_logits[anchor]
        + float(selected_scale) * selected_correction
    )
    artifact = {
        "expert_names": [item[0] for item in EXPERTS],
        "expert_families": [item[1] for item in EXPERTS],
        "preprocessor": preprocessor,
        "encoder_states": encoders,
        "encoder_input_dims": {family: family_values(family, arrays).shape[1] for family in FAMILIES},
        "anchor": anchor,
        "auxiliary": auxiliary,
        "selected_scale": float(selected_scale),
        "innovation_ridge": residualizer,
        "residual_state": None if residual_model is None else deepcopy(residual_model.state_dict()),
        "code_sha256": code_hash(),
    }
    joblib.dump(preprocessor, result_dir / "outer_train_preprocessor.joblib")
    joblib.dump(family_calibrators, result_dir / "family_calibrators.joblib")
    torch.save({key: value for key, value in artifact.items() if key not in ("preprocessor", "innovation_ridge")}, result_dir / "outer_train_neural_artifact.pt")
    if residualizer is not None:
        joblib.dump(residualizer, result_dir / "innovation_ridge.joblib")
    np.savez_compressed(
        result_dir / "outer_train_refit_reference.npz",
        subject_id=np.asarray(
            [normalize_id(data["subject_id"][index]) for index in train_indexes]
        ),
        y_true=labels,
        expert_probability=full_probability,
        anchor_logit=full_family_logits[anchor],
        correction=selected_correction,
        final_logit=final_logit,
    )
    return artifact


def run_fresh_reload(dataset: str, outer_fold: int, result_dir: Path) -> dict:
    command = [
        sys.executable,
        str(HERE / "reload_audit.py"),
        "--dataset",
        dataset,
        "--fold",
        str(outer_fold),
        "--result-dir",
        str(result_dir),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    (result_dir / "fresh_reload_stdout.log").write_text(
        completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Fresh-process reload failed:\n"
            + completed.stdout
            + completed.stderr
        )
    return json.loads(
        (result_dir / "fresh_reload_audit.json").read_text(encoding="utf-8")
    )


def run_train_only(dataset: str, outer_fold: int, permutations: int, resume: bool = False) -> dict:
    if dataset not in ("ABIDE", "ADHD200"):
        raise ValueError(dataset)
    if outer_fold not in range(10):
        raise ValueError("outer_fold must be 0..9")
    result_dir = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}_train_only"
    pass_path = result_dir / "PASS_V5_4_TRAIN_ONLY.json"
    if resume and pass_path.exists():
        payload = json.loads(pass_path.read_text(encoding="utf-8"))
        if payload.get("code_sha256") == code_hash():
            print(json.dumps(payload, indent=2))
            return payload
    result_dir.mkdir(parents=True, exist_ok=True)
    seed = int(CONFIG["fixed_seed"]) + outer_fold + (0 if dataset == "ABIDE" else 100)
    set_seed(seed)
    data = load_views(dataset)
    split = split_8_1_1(dataset, outer_fold)
    access = TrainOnlyAccess(data, split)
    train_indexes = access.train_indexes()
    labels = data["y"][train_indexes].astype(int)
    splitter = StratifiedKFold(int(CONFIG["inner_folds"]), shuffle=True, random_state=seed)
    assignment = np.full(len(labels), -1, dtype=int)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        assignment[held] = fold
    if np.any(assignment < 0) or np.any(np.bincount(np.arange(len(labels))) != 1):
        raise RuntimeError("Invalid OOF assignment")
    cache, expert_oof, provenance = fit_fold_cache(data, train_indexes, labels, assignment, seed)
    raw_family_logits = aggregate_family_scores(expert_oof)
    (
        calibrated_family_logits,
        family_calibrators,
        calibration_provenance,
        calibration_assignment,
    ) = crossfit_family_calibration(raw_family_logits, labels, seed)
    raw_family_metrics = {
        family: metrics(labels, raw_family_logits[family]) for family in FAMILIES
    }
    family_metrics = {
        family: metrics(labels, calibrated_family_logits[family])
        for family in FAMILIES
    }
    anchor, anchor_selection_trace = select_anchor(
        raw_family_metrics, family_metrics
    )
    anchor_probability_oof = sigmoid(calibrated_family_logits[anchor])
    auxiliary_rows = []
    candidate_corrections = {}
    for auxiliary in (family for family in FAMILIES if family != anchor):
        delta = crossfit_auxiliary(
            cache,
            labels,
            anchor_probability_oof,
            anchor,
            auxiliary,
            seed,
        )
        scale, selection = best_scale(
            labels, calibrated_family_logits[anchor], delta
        )
        candidate_corrections[auxiliary] = delta
        auxiliary_rows.append({
            "auxiliary": auxiliary,
            "scale": scale,
            "AUROC": selection["selected"]["AUROC"],
            "AUPRC": selection["selected"]["AUPRC"],
            "gain_over_anchor": selection["selected"]["AUROC"] - family_metrics[anchor]["AUROC"],
        })
    best = max(auxiliary_rows, key=lambda row: (row["AUROC"], -FAMILY_PRIORITY.index(row["auxiliary"])))
    if best["gain_over_anchor"] < float(CONFIG["minimum_auxiliary_gain"]) or best["scale"] == 0.0:
        selected_auxiliary = None
        selected_scale = 0.0
        selected_delta = np.zeros(len(labels), dtype=np.float32)
    else:
        selected_auxiliary = best["auxiliary"]
        selected_scale = float(best["scale"])
        selected_delta = candidate_corrections[selected_auxiliary]
    final_logit = (
        calibrated_family_logits[anchor] + selected_scale * selected_delta
    )
    equal_expert_logit = logit(expert_oof.mean(axis=1))
    family_balanced_logit = logit(
        np.column_stack(
            [sigmoid(calibrated_family_logits[x]) for x in FAMILIES]
        ).mean(axis=1)
    )
    controls = [
        {"variant": "nine_expert_equal_average", **metrics(labels, equal_expert_logit)},
        {"variant": "four_family_balanced_average", **metrics(labels, family_balanced_logit)},
        {
            "variant": "selected_anchor",
            **metrics(labels, calibrated_family_logits[anchor]),
        },
        {"variant": "selected_conditional_innovation", **metrics(labels, final_logit)},
    ]
    permutation_rows = []
    if selected_auxiliary is not None:
        for replicate in range(permutations):
            shuffled_delta = crossfit_auxiliary(
                cache,
                labels,
                anchor_probability_oof,
                anchor,
                selected_auxiliary,
                seed,
                replicate,
            )
            shuffled_logit = (
                calibrated_family_logits[anchor]
                + selected_scale * shuffled_delta
            )
            permutation_rows.append({
                "replicate": replicate,
                **metrics(labels, shuffled_logit),
            })
    refit_outer_train(
        data,
        train_indexes,
        labels,
        expert_oof,
        calibrated_family_logits[anchor],
        family_calibrators,
        anchor,
        selected_auxiliary,
        selected_scale,
        seed,
        result_dir,
    )
    reload_audit = run_fresh_reload(dataset, outer_fold, result_dir)
    subject_ids = np.asarray([normalize_id(data["subject_id"][i]) for i in train_indexes])
    pd.DataFrame({
        "subject_id": subject_ids,
        "y_true": labels,
        "inner_fold": assignment,
        **{f"p_{EXPERTS[i][0]}": expert_oof[:, i] for i in range(len(EXPERTS))},
        **{
            f"raw_logit_family_{family}": raw_family_logits[family]
            for family in FAMILIES
        },
        **{
            f"calibrated_logit_family_{family}": calibrated_family_logits[family]
            for family in FAMILIES
        },
        "selected_correction": selected_delta,
        "selected_final_logit": final_logit,
    }).to_csv(result_dir / "train_oof_predictions.csv", index=False)
    pd.DataFrame([
        {
            "family": family,
            **{f"raw_{key}": value for key, value in raw_family_metrics[family].items()},
            **{f"calibrated_{key}": value for key, value in family_metrics[family].items()},
        }
        for family in FAMILIES
    ]).to_csv(result_dir / "family_oof_metrics.csv", index=False)
    pd.DataFrame(anchor_selection_trace).to_csv(
        result_dir / "anchor_selection_trace.csv", index=False
    )
    pd.DataFrame(calibration_provenance).to_csv(
        result_dir / "calibration_crossfit_provenance.csv", index=False
    )
    pd.DataFrame(
        {
            "subject_id": subject_ids,
            "calibration_fold": calibration_assignment,
        }
    ).to_csv(result_dir / "calibration_fold_manifest.csv", index=False)
    pd.DataFrame(auxiliary_rows).to_csv(result_dir / "auxiliary_selection.csv", index=False)
    pd.DataFrame(controls).to_csv(result_dir / "train_only_controls.csv", index=False)
    pd.DataFrame(permutation_rows).to_csv(result_dir / "paired_auxiliary_permutation_null.csv", index=False)
    pd.DataFrame(provenance).to_csv(result_dir / "expert_fit_provenance.csv", index=False)
    pd.DataFrame({
        "subject_id": subject_ids,
        "inner_fold": assignment,
    }).to_csv(result_dir / "oof_fold_manifest.csv", index=False)
    access.assert_closed()
    payload = {
        "status": "PASS_V5_4_TRAIN_ONLY",
        "dataset": dataset,
        "outer_fold": outer_fold,
        "n_outer_train": len(train_indexes),
        "experts": [item[0] for item in EXPERTS],
        "anchor_family": anchor,
        "anchor_selection_rule": (
            "AUROC tolerance -> Brier tolerance -> AUPRC -> NLL -> fixed priority"
        ),
        "auxiliary_family": selected_auxiliary,
        "selected_scale": selected_scale,
        "family_oof_metrics": family_metrics,
        "final_train_only_oof_metrics": metrics(labels, final_logit),
        "outer_validation_access": access.counts["validation"],
        "outer_test_access": access.counts["test"],
        "device": str(DEVICE),
        "fresh_reload": reload_audit,
        "code_sha256": code_hash(),
        "output_dir": str(result_dir),
    }
    pass_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload
