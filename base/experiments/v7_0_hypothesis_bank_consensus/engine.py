from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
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
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(str(_SOURCE_ROOT))
PROJECT = Path(str(_DATA_ROOT))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(PROJECT), str(HERE)]

import backbone
from scripts.benchmark_v1.data_registry import load_views as load_benchmark_views
from scripts.benchmark_v1.fold_registry import load_manifest, normalize_id
from experiments_unified_framework_v2.experts import create_expert


CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
OUTPUT_ROOT = _WORK_ROOT / CONFIG["output_root"]
COBRE_DATA = Path(str(_WORK_ROOT / 'data/external/COBRE/model_ready_v1'))
COBRE_MANIFEST = Path(
    str(_WORK_ROOT / 'results/versioned_experiments/cobre_functional_only_hare_v1/manifests/COBRE_outer10fold_manifest.csv')
)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    family: str
    modality: str
    implementation: str
    rationale: str
    parameters: dict


BASE_BANK = (
    Hypothesis(
        "EdgeLinearFC", "static_fc", "fc", "existing_sklearn",
        "Linear discrimination on standardized connectome edges.",
        {"name": "fc", "C": 0.01, "class_weight": "balanced"},
    ),
    Hypothesis(
        "CentroidGeometryFC", "static_fc", "fc", "existing_sklearn",
        "Low-rank FC coordinates augmented by train-fitted class-centroid distances.",
        {"name": "geometric_connectome", "embedding_dim": 64, "lambda_geo": 0.05, "C": 0.1},
    ),
    Hypothesis(
        "MultiHopWalkFC", "static_fc", "fc", "existing_sklearn",
        "Higher-order topology from two-step random-walk connectivity summaries.",
        {"name": "longrange_walk_connectome", "embedding_dim": 64, "walk_steps": 2, "top_k": 10, "C": 0.1},
    ),
    Hypothesis(
        "ROIMaskedLowRankFC", "static_fc", "fc", "existing_sklearn",
        "Low-rank connectome evidence robust to train-side ROI masking.",
        {"name": "graph_ssl_connectome", "embedding_dim": 64, "mask_roi_rate": 0.1, "contrastive_weight": 0.5, "augmentation_type": "importance_aware", "C": 0.1},
    ),
    Hypothesis(
        "GlobalNonlinearConnectome", "static_fc", "fc", "clean_global_nonlinear",
        "Global nonlinear interactions among FC node-profile tokens.", {},
    ),
    Hypothesis(
        "TemporalStabilityTree", "temporal_bold", "bold", "existing_sklearn",
        "Nonlinear tree model over ROI temporal-stability and spectral summaries.",
        {"name": "temporal_stability", "learner": "extra_trees", "n_estimators": 500, "max_features": "sqrt", "min_samples_leaf": 2, "pca_components": None},
    ),
    Hypothesis(
        "DynamicFCDistributionTree", "dynamic_fc", "bold", "existing_sklearn",
        "Nonlinear tree model over sliding-window FC distribution and change summaries.",
        {"name": "dynamic_fc_distribution", "window_size": 12, "overlap": 0.0, "learner": "extra_trees", "n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2, "pca_components": None},
    ),
    Hypothesis(
        "StructuralMorphometryLinear", "smri", "smri", "existing_sklearn",
        "Linear discrimination on standardized FreeSurfer morphometry.",
        {"name": "smri", "learner": "ridge_logistic", "C": 0.1, "pca_components": None},
    ),
)


def bank_for(dataset: str) -> tuple[Hypothesis, ...]:
    return tuple(h for h in BASE_BANK if not (dataset == "COBRE" and h.family == "smri"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for name in ("backbone.py", "engine.py", "run_train_only_consensus.py", "config.json"):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_cobre_views() -> dict:
    fc_path = COBRE_DATA / "cobre_cc200_fc_fisherz_v1.npz"
    bold_path = COBRE_DATA / "cobre_cc200_roi_bold_t150_v1.npz"
    fc = np.load(fc_path, allow_pickle=False)
    bold = np.load(bold_path, allow_pickle=False)
    ids = fc["subject_ids"].astype(str)
    labels = fc["y_true"].astype(int)
    if not np.array_equal(ids, bold["subject_ids"].astype(str)):
        raise RuntimeError("COBRE FC/BOLD subject mismatch")
    if not np.array_equal(labels, bold["y_true"].astype(int)):
        raise RuntimeError("COBRE FC/BOLD label mismatch")
    x_fc = np.asarray(fc["X_fc"], np.float32)
    x_bold = np.asarray(bold["X_ts"], np.float32)
    if x_fc.shape != (145, 19900) or x_bold.shape != (145, 200, 150):
        raise RuntimeError(f"Unexpected COBRE shapes: {x_fc.shape}, {x_bold.shape}")
    return {
        "subject_id": ids,
        "y": labels,
        "fc": x_fc,
        "bold": x_bold,
        "paths": {"fc": str(fc_path), "bold": str(bold_path)},
    }


def load_data(dataset: str) -> dict:
    return load_cobre_views() if dataset == "COBRE" else load_benchmark_views(dataset)


def outer_train_indexes(dataset: str, outer_fold: int, data: dict) -> tuple[np.ndarray, np.ndarray, Path]:
    if dataset == "COBRE":
        manifest_path = COBRE_MANIFEST
        frame = pd.read_csv(manifest_path, dtype={"subject_id": str})
        frame["fold0"] = frame["outer_fold"].astype(int)
    else:
        frame, manifest_path = load_manifest(dataset)
    validation_fold = (outer_fold + 1) % 10
    train = frame.loc[~frame.fold0.isin((outer_fold, validation_fold))].copy()
    lookup = {normalize_id(value): index for index, value in enumerate(data["subject_id"])}
    ids = np.asarray([normalize_id(value) for value in train.subject_id], dtype=str)
    if any(value not in lookup for value in ids):
        raise RuntimeError("Outer-train manifest contains subjects absent from inputs")
    indexes = np.asarray([lookup[value] for value in ids], dtype=int)
    if len(set(indexes)) != len(indexes):
        raise RuntimeError("Duplicate outer-train subjects")
    return indexes, ids, Path(manifest_path)


def make_expert(hypothesis: Hypothesis, seed: int):
    if hypothesis.implementation == "clean_global_nonlinear":
        return backbone.GlobalNonlinearConnectomeExpert(CONFIG["global_nonlinear"], seed)
    parameters = dict(hypothesis.parameters)
    parameters["seed"] = int(seed)
    return create_expert(**parameters)


def fit_expert(hypothesis: Hypothesis, data: dict, indexes: np.ndarray, seed: int):
    model = make_expert(hypothesis, seed)
    if hypothesis.implementation == "clean_global_nonlinear":
        model.fit(data[hypothesis.modality], data["y"], indexes)
    else:
        # Do not pass a held set: existing experts otherwise compute diagnostics
        # on held labels, even though those diagnostics do not alter fitting.
        model.fit(data[hypothesis.modality], data["y"], indexes, None)
    return model


def probability(model, values: np.ndarray) -> np.ndarray:
    result = np.asarray(model.predict_proba(values), dtype=np.float64)
    return result[:, 1] if result.ndim == 2 else result


def save_expert(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save"):
        model.save(str(path))
    else:
        joblib.dump(model, path)


def load_expert(hypothesis: Hypothesis, path: Path):
    if hypothesis.implementation == "clean_global_nonlinear":
        return backbone.GlobalNonlinearConnectomeExpert.load(str(path))
    return joblib.load(path)


def fit_calibrator(probability_values: np.ndarray, labels: np.ndarray, seed: int) -> LogisticRegression:
    model = LogisticRegression(
        C=float(CONFIG["calibration_C"]), solver="liblinear", max_iter=2000,
        random_state=int(seed),
    )
    model.fit(logit(probability_values).reshape(-1, 1), labels)
    return model


def apply_calibrator(model: LogisticRegression, probability_values: np.ndarray) -> np.ndarray:
    return model.predict_proba(logit(probability_values).reshape(-1, 1))[:, 1]


def crossfit_calibration(
    raw: np.ndarray, labels: np.ndarray, seed: int
) -> tuple[np.ndarray, list[LogisticRegression], LogisticRegression]:
    calibrated = np.full(len(labels), np.nan, dtype=np.float64)
    models = []
    splitter = StratifiedKFold(
        n_splits=int(CONFIG["calibration_folds"]), shuffle=True, random_state=int(seed)
    )
    for fit, held in splitter.split(np.zeros(len(labels)), labels):
        model = fit_calibrator(raw[fit], labels[fit], seed + len(models))
        calibrated[held] = apply_calibrator(model, raw[held])
        models.append(model)
    if not np.isfinite(calibrated).all():
        raise RuntimeError("Incomplete cross-fitted calibration")
    return calibrated, models, fit_calibrator(raw, labels, seed + 1000)


def mixture_nll(labels: np.ndarray, matrix: np.ndarray, weights: np.ndarray) -> float:
    return float(log_loss(labels, np.clip(matrix @ weights, 1e-6, 1 - 1e-6), labels=[0, 1]))


def fit_simplex_weights(matrix: np.ndarray, labels: np.ndarray, rho: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    count = matrix.shape[1]
    uniform = np.full(count, 1.0 / count, dtype=np.float64)

    def objective(weights: np.ndarray) -> float:
        return mixture_nll(labels, matrix, weights) + float(rho) * float(np.sum((weights - uniform) ** 2))

    result = minimize(
        objective, uniform, method="SLSQP", bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Convex family optimizer failed: {result.message}")
    weights = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0)
    weights /= weights.sum()
    return weights


def select_rho(matrix: np.ndarray, labels: np.ndarray, seed: int) -> tuple[float, list[dict]]:
    if matrix.shape[1] == 1:
        return float(CONFIG["rho_grid"][0]), []
    rows = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    for rho in map(float, CONFIG["rho_grid"]):
        fold_losses = []
        for fit, held in splitter.split(np.zeros(len(labels)), labels):
            weights = fit_simplex_weights(matrix[fit], labels[fit], rho)
            fold_losses.append(mixture_nll(labels[held], matrix[held], weights))
        rows.append({"rho": rho, "mean_held_nll": float(np.mean(fold_losses))})
    best = min(rows, key=lambda row: (row["mean_held_nll"], -row["rho"]))
    return float(best["rho"]), rows


def metrics(labels: np.ndarray, probability_values: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probability_values, dtype=np.float64), 1e-6, 1 - 1e-6)
    return {
        "AUROC": float(roc_auc_score(labels, p)),
        "AUPRC": float(average_precision_score(labels, p)),
        "NLL": float(log_loss(labels, p, labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, p)),
    }


def hypothesis_registry(dataset: str) -> pd.DataFrame:
    rows = []
    for hypothesis in bank_for(dataset):
        rows.append(
            {
                **asdict(hypothesis),
                "parameters": json.dumps(hypothesis.parameters, sort_keys=True),
                "status": "FROZEN_V7_0",
                "uses_outer_validation": False,
                "uses_outer_test": False,
            }
        )
    return pd.DataFrame(rows)


def run(dataset: str, outer_fold: int, resume: bool = False) -> dict:
    output = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}_train_only"
    gate = output / "PASS_V7_0_FAMILY_CONSENSUS.json"
    if resume and gate.exists():
        prior = json.loads(gate.read_text(encoding="utf-8"))
        if prior.get("source_hash") == source_hash():
            return prior
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seed = int(CONFIG["fixed_seed"]) + outer_fold + {"ABIDE": 0, "ADHD200": 100, "COBRE": 200}[dataset]
    backbone.set_seed(seed)
    data = load_data(dataset)
    train_global, train_ids, manifest_path = outer_train_indexes(dataset, outer_fold, data)
    labels = np.asarray(data["y"][train_global], dtype=int)
    bank = bank_for(dataset)
    expert_names = [hypothesis.name for hypothesis in bank]
    families = list(dict.fromkeys(hypothesis.family for hypothesis in bank))

    meta_assignment = np.full(len(labels), -1, dtype=int)
    splitter = StratifiedKFold(
        n_splits=int(CONFIG["meta_folds"]), shuffle=True, random_state=seed
    )
    for meta_fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        meta_assignment[held] = meta_fold
    if np.any(meta_assignment < 0):
        raise RuntimeError("Incomplete meta-fold assignment")

    strict_raw = np.full((len(labels), len(bank)), np.nan, dtype=np.float64)
    strict_calibrated = np.full_like(strict_raw, np.nan)
    family_predictions = {
        variant: {family: np.full(len(labels), np.nan, dtype=np.float64) for family in families}
        for variant in ("F0_uniform", "F1_free", "F2_shrinkage")
    }
    weight_rows, rho_rows, base_manifest_rows, calibration_rows, provenance_rows = [], [], [], [], []

    for meta_fold in range(int(CONFIG["meta_folds"])):
        meta_dir = output / "meta_folds" / f"meta_fold_{meta_fold}"
        meta_train_local = np.where(meta_assignment != meta_fold)[0]
        meta_held_local = np.where(meta_assignment == meta_fold)[0]
        meta_train_global = train_global[meta_train_local]
        meta_held_global = train_global[meta_held_local]
        base_labels = labels[meta_train_local]
        base_assignment = np.full(len(meta_train_local), -1, dtype=int)
        base_splitter = StratifiedKFold(
            n_splits=int(CONFIG["base_folds"]), shuffle=True, random_state=seed + 100 * meta_fold
        )
        for base_fold, (_, held) in enumerate(base_splitter.split(np.zeros(len(base_labels)), base_labels)):
            base_assignment[held] = base_fold
        base_oof = np.full((len(meta_train_local), len(bank)), np.nan, dtype=np.float64)

        for local_index, subject_id in enumerate(train_ids[meta_train_local]):
            base_manifest_rows.append(
                {"meta_fold": meta_fold, "subject_id": subject_id, "base_fold": int(base_assignment[local_index]), "role": "meta_train_base_oof"}
            )
        for subject_id in train_ids[meta_held_local]:
            base_manifest_rows.append(
                {"meta_fold": meta_fold, "subject_id": subject_id, "base_fold": -1, "role": "meta_held"}
            )

        for base_fold in range(int(CONFIG["base_folds"])):
            fit_local = np.where(base_assignment != base_fold)[0]
            held_local = np.where(base_assignment == base_fold)[0]
            fit_global = meta_train_global[fit_local]
            held_global = meta_train_global[held_local]
            for column, hypothesis in enumerate(bank):
                model_seed = seed + meta_fold * 10000 + base_fold * 100 + column
                model = fit_expert(hypothesis, data, fit_global, model_seed)
                base_oof[held_local, column] = probability(
                    model, data[hypothesis.modality][held_global]
                )
                provenance_rows.append(
                    {
                        "stage": "base_expert_oof", "meta_fold": meta_fold,
                        "base_fold": base_fold, "expert": hypothesis.name,
                        "fit_n": len(fit_global), "held_n": len(held_global),
                        "meta_held_labels_seen": False,
                    }
                )
        if not np.isfinite(base_oof).all():
            raise RuntimeError(f"Incomplete base OOF matrix for meta fold {meta_fold}")

        base_calibrated = np.full_like(base_oof, np.nan)
        final_calibrators = []
        for column, hypothesis in enumerate(bank):
            calibrated, _, final_calibrator = crossfit_calibration(
                base_oof[:, column], base_labels, seed + meta_fold * 1000 + column
            )
            base_calibrated[:, column] = calibrated
            final_calibrators.append(final_calibrator)
            calibration_rows.append(
                {
                    "meta_fold": meta_fold, "expert": hypothesis.name,
                    "coefficient": float(final_calibrator.coef_.ravel()[0]),
                    "intercept": float(final_calibrator.intercept_.ravel()[0]),
                    "fit_n": len(base_labels), "meta_held_labels_seen": False,
                }
            )

        held_raw = np.full((len(meta_held_local), len(bank)), np.nan, dtype=np.float64)
        held_calibrated = np.full_like(held_raw, np.nan)
        for column, hypothesis in enumerate(bank):
            model_seed = seed + meta_fold * 10000 + 9000 + column
            model = fit_expert(hypothesis, data, meta_train_global, model_seed)
            raw = probability(model, data[hypothesis.modality][meta_held_global])
            held_raw[:, column] = raw
            held_calibrated[:, column] = apply_calibrator(final_calibrators[column], raw)
            model_path = meta_dir / "experts" / f"{hypothesis.name}.joblib"
            save_expert(model, model_path)
            reloaded = load_expert(hypothesis, model_path)
            reloaded_probability = probability(
                reloaded, data[hypothesis.modality][meta_held_global]
            )
            maximum_difference = float(np.max(np.abs(raw - reloaded_probability)))
            if maximum_difference > 1e-7:
                raise RuntimeError(f"Reload mismatch for {hypothesis.name}: {maximum_difference}")
            provenance_rows.append(
                {
                    "stage": "meta_train_full_refit", "meta_fold": meta_fold,
                    "base_fold": -1, "expert": hypothesis.name,
                    "fit_n": len(meta_train_global), "held_n": len(meta_held_global),
                    "meta_held_labels_seen": False, "reload_max_abs_difference": maximum_difference,
                }
            )
        strict_raw[meta_held_local] = held_raw
        strict_calibrated[meta_held_local] = held_calibrated

        for family in families:
            columns = [i for i, hypothesis in enumerate(bank) if hypothesis.family == family]
            train_matrix = base_calibrated[:, columns]
            held_matrix = held_calibrated[:, columns]
            uniform = np.full(len(columns), 1.0 / len(columns), dtype=np.float64)
            free = fit_simplex_weights(train_matrix, base_labels, 0.0)
            selected_rho, trace = select_rho(
                train_matrix, base_labels, seed + meta_fold * 100 + len(columns)
            )
            shrinkage = fit_simplex_weights(train_matrix, base_labels, selected_rho)
            for trace_row in trace:
                rho_rows.append({"meta_fold": meta_fold, "family": family, **trace_row})
            for variant, weights in (
                ("F0_uniform", uniform), ("F1_free", free), ("F2_shrinkage", shrinkage)
            ):
                family_predictions[variant][family][meta_held_local] = held_matrix @ weights
                for hypothesis_column, weight in zip(columns, weights):
                    weight_rows.append(
                        {
                            "meta_fold": meta_fold, "family": family, "variant": variant,
                            "expert": bank[hypothesis_column].name, "weight": float(weight),
                            "selected_rho": selected_rho if variant == "F2_shrinkage" else 0.0,
                            "meta_held_labels_seen": False,
                        }
                    )
        meta_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_calibrators, meta_dir / "expert_calibrators.joblib")

    if not np.isfinite(strict_raw).all() or not np.isfinite(strict_calibrated).all():
        raise RuntimeError("Strict meta-held expert predictions are incomplete")
    if any(not np.isfinite(values).all() for variants in family_predictions.values() for values in variants.values()):
        raise RuntimeError("Strict meta-held family predictions are incomplete")

    hypothesis_registry(dataset).to_csv(output / "hypothesis_registry.csv", index=False)
    pd.DataFrame(
        {"subject_id": train_ids, "y_true": labels, "meta_fold": meta_assignment}
    ).to_csv(output / "meta_fold_manifest.csv", index=False)
    pd.DataFrame(base_manifest_rows).to_csv(output / "double_crossfit_manifest.csv", index=False)
    pd.DataFrame(strict_raw, columns=expert_names).assign(
        subject_id=train_ids, y_true=labels, meta_fold=meta_assignment
    ).to_csv(output / "expert_meta_held_raw_predictions.csv", index=False)
    pd.DataFrame(strict_calibrated, columns=expert_names).assign(
        subject_id=train_ids, y_true=labels, meta_fold=meta_assignment
    ).to_csv(output / "expert_meta_held_calibrated_predictions.csv", index=False)

    family_rows, wide = [], {"subject_id": train_ids, "y_true": labels, "meta_fold": meta_assignment}
    for variant, values_by_family in family_predictions.items():
        for family, values in values_by_family.items():
            wide[f"{variant}__{family}"] = values
            family_rows.append(
                {"dataset": dataset, "outer_fold": outer_fold, "variant": variant, "family": family, **metrics(labels, values)}
            )
    pd.DataFrame(wide).to_csv(output / "family_meta_held_predictions.csv", index=False)
    pd.DataFrame(family_rows).to_csv(output / "family_consensus_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(output / "family_weights.csv", index=False)
    pd.DataFrame(rho_rows).to_csv(output / "rho_selection_trace.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(output / "expert_calibration_audit.csv", index=False)
    pd.DataFrame(provenance_rows).to_csv(output / "fit_provenance.csv", index=False)

    correlation = pd.DataFrame(strict_calibrated, columns=expert_names).corr()
    redundancy_rows = []
    for family in families:
        names = [hypothesis.name for hypothesis in bank if hypothesis.family == family]
        for left_index, left in enumerate(names):
            for right in names[left_index + 1 :]:
                redundancy_rows.append(
                    {
                        "dataset": dataset, "outer_fold": outer_fold, "family": family,
                        "expert_a": left, "expert_b": right,
                        "pearson_probability_correlation": float(correlation.loc[left, right]),
                    }
                )
    pd.DataFrame(redundancy_rows).to_csv(output / "expert_redundancy_audit.csv", index=False)

    payload = {
        "status": "PASS_V7_0_DOUBLE_CROSSFIT_FAMILY_CONSENSUS",
        "dataset": dataset,
        "outer_fold": outer_fold,
        "n_outer_train": len(labels),
        "n_hypotheses": len(bank),
        "hypotheses": expert_names,
        "families": families,
        "variants": ["F0_uniform", "F1_free", "F2_shrinkage"],
        "double_crossfit": True,
        "expert_level_calibration": "cross_fitted_within_meta_train",
        "outer_validation_access": 0,
        "outer_test_access": 0,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "source_hash": source_hash(),
        "runtime_seconds": time.time() - started,
        "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
    }
    atomic_json(gate, payload)
    return payload
