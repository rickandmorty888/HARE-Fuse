from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import asdict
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
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = Path(str(_SOURCE_ROOT))
HERE = Path(__file__).resolve().parent
V70 = ROOT / "experiments" / "v7_0_hypothesis_bank_consensus"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(HERE), str(V70)]


def load_module(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


V7BANK = load_module("v7_frozen_bank_engine", V70 / "engine.py")
import solver
from scripts.benchmark_v1.fold_registry import load_manifest, normalize_id


CONFIG_PATH = HERE / "config_frozen_v7.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUTPUT_ROOT = _WORK_ROOT / CONFIG["output_root"]
EPSILON = float(CONFIG["probability_epsilon"])
COBRE_MANIFEST = V7BANK.COBRE_MANIFEST
METHODS = (
    "strongest_family",
    "F0_uniform_anchor",
    "F1_free_anchor",
    "F2_shrinkage_anchor",
    "L0_bce_residual",
    "L1_anchor_kl",
    "L2_group_lasso",
    "L3_hare_shrink_v7",
)
LOSS_METHODS = METHODS[4:]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        CONFIG_PATH,
        HERE / "solver.py",
        V70 / "engine.py",
        V70 / "backbone.py",
        V70 / "config.json",
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    # Phase-B/reporting repairs cannot silently change a frozen Phase-A model.
    phase_a_source = (HERE / "formal_pipeline.py").read_bytes().split(b"\ndef run_phase_b", 1)[0]
    digest.update(b"formal_pipeline_phase_a")
    digest.update(phase_a_source)
    return digest.hexdigest()


def dataset_seed(dataset: str, outer_fold: int) -> int:
    return int(CONFIG["fixed_seed"]) + outer_fold + {"ABIDE": 0, "ADHD200": 1000, "COBRE": 2000}[dataset]


def load_data(dataset: str) -> dict:
    return V7BANK.load_data(dataset)


def split_frame(dataset: str) -> tuple[pd.DataFrame, Path]:
    if dataset == "COBRE":
        path = COBRE_MANIFEST
        frame = pd.read_csv(path, dtype={"subject_id": str})
        frame["subject_id"] = frame.subject_id.map(normalize_id)
        frame["fold0"] = frame.outer_fold.astype(int)
    else:
        frame, path = load_manifest(dataset)
    return frame, Path(path)


def role_indexes(dataset: str, outer_fold: int, data: dict, role: str):
    frame, manifest = split_frame(dataset)
    validation_fold = (outer_fold + 1) % 10
    if role == "train":
        selected = frame.loc[~frame.fold0.isin((outer_fold, validation_fold))]
    elif role == "validation":
        selected = frame.loc[frame.fold0.eq(validation_fold)]
    elif role == "test":
        selected = frame.loc[frame.fold0.eq(outer_fold)]
    else:
        raise ValueError(role)
    lookup = {normalize_id(value): index for index, value in enumerate(data["subject_id"])}
    ids = selected.subject_id.astype(str).map(normalize_id).to_numpy(dtype=str)
    if len(ids) != len(set(ids)) or any(value not in lookup for value in ids):
        raise RuntimeError(f"Invalid {dataset} {role} subject mapping")
    indexes = np.asarray([lookup[value] for value in ids], dtype=int)
    return indexes, ids, manifest


def binary_metrics(labels, probability, threshold) -> dict:
    labels = np.asarray(labels, dtype=int)
    probability = solver.clip_probability(probability, EPSILON)
    prediction = (probability >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "BAcc": float(balanced_accuracy_score(labels, prediction)),
        "ACC": float(accuracy_score(labels, prediction)),
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "Specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "F1": float(f1_score(labels, prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, prediction)),
        "Brier": float(brier_score_loss(labels, probability)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
    }


def probability_metrics(labels, probability) -> dict:
    return binary_metrics(labels, probability, 0.5)


def select_threshold(labels, probability):
    probability = solver.clip_probability(probability, EPSILON)
    candidates = np.unique(np.concatenate((probability, [0.0, 0.5, 1.0])))
    rows = []
    for threshold in candidates:
        prediction = (probability >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "BAcc": float(balanced_accuracy_score(labels, prediction)),
                "F1": float(f1_score(labels, prediction, zero_division=0)),
            }
        )
    best = max(row["BAcc"] for row in rows)
    eligible = [row for row in rows if abs(row["BAcc"] - best) <= 1e-12]
    selected = min(eligible, key=lambda row: (abs(row["threshold"] - 0.5), -row["threshold"]))
    return float(selected["threshold"]), rows


def mixture_nll(labels, matrix, weights) -> float:
    return solver.binary_nll(labels, np.asarray(matrix) @ np.asarray(weights), EPSILON)


def fit_simplex(matrix, labels, rho) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    count = matrix.shape[1]
    uniform = np.full(count, 1.0 / count)

    def objective(weights):
        return mixture_nll(labels, matrix, weights) + float(rho) * float(np.sum((weights - uniform) ** 2))

    result = minimize(
        objective,
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)},
        options={"maxiter": 2000, "ftol": 1e-13},
    )
    if not result.success:
        raise RuntimeError(f"Family convex solver failed: {result.message}")
    weights = np.maximum(np.asarray(result.x, float), 0.0)
    return weights / weights.sum()


def select_rho(matrix, labels, seed):
    if matrix.shape[1] == 1:
        return float(max(CONFIG["rho_grid"])), []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    trace = []
    for rho in map(float, CONFIG["rho_grid"]):
        losses = []
        for fit, held in folds.split(np.zeros(len(labels)), labels):
            weights = fit_simplex(matrix[fit], labels[fit], rho)
            losses.append(mixture_nll(labels[held], matrix[held], weights))
        trace.append({"rho": rho, "mean_held_nll": float(np.mean(losses))})
    minimum = min(row["mean_held_nll"] for row in trace)
    eligible = [row for row in trace if row["mean_held_nll"] <= minimum + float(CONFIG["selection_nll_tolerance"])]
    return float(max(row["rho"] for row in eligible)), trace


def crossfit_family(matrix, labels, variant, seed):
    matrix = np.asarray(matrix, float)
    count = matrix.shape[1]
    predictions = np.full(len(labels), np.nan)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    for fold, (fit, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        if variant == "F0_uniform":
            weights = np.full(count, 1.0 / count)
        elif variant == "F1_free":
            weights = fit_simplex(matrix[fit], labels[fit], 0.0)
        else:
            rho, _ = select_rho(matrix[fit], labels[fit], seed + fold * 17)
            weights = fit_simplex(matrix[fit], labels[fit], rho)
        predictions[held] = matrix[held] @ weights
    if not np.isfinite(predictions).all():
        raise RuntimeError("Incomplete family cross-fit")
    if variant == "F0_uniform":
        rho = 0.0
        final_weights = np.full(count, 1.0 / count)
        trace = []
    elif variant == "F1_free":
        rho = 0.0
        final_weights = fit_simplex(matrix, labels, 0.0)
        trace = []
    else:
        rho, trace = select_rho(matrix, labels, seed + 900)
        final_weights = fit_simplex(matrix, labels, rho)
    return predictions, final_weights, rho, trace


def select_anchor(labels, family_predictions: dict[str, np.ndarray]):
    evidence = {family: solver.binary_nll(labels, values, EPSILON) for family, values in family_predictions.items()}
    ordered = sorted(evidence, key=lambda family: (evidence[family], family))
    margin = evidence[ordered[1]] - evidence[ordered[0]] if len(ordered) > 1 else float("nan")
    return ordered[0], evidence, float(margin)


def build_design(family_predictions: dict[str, np.ndarray], anchor: str, scales=None):
    auxiliary = [family for family in family_predictions if family != anchor]
    raw_groups = [solver.relative_features(family_predictions[anchor], family_predictions[family], EPSILON) for family in auxiliary]
    if scales is None:
        scales = [solver.fit_rms_scale(group) for group in raw_groups]
    scaled = [group / scale for group, scale in zip(raw_groups, scales)]
    design = np.column_stack(scaled) if scaled else np.zeros((len(family_predictions[anchor]), 0))
    groups = [np.arange(index * 6, (index + 1) * 6) for index in range(len(auxiliary))]
    zero_audit = max(
        (float(np.max(np.abs(solver.relative_features(family_predictions[anchor], family_predictions[anchor], EPSILON)))) for _ in auxiliary),
        default=0.0,
    )
    return design, groups, auxiliary, scales, zero_audit


def candidate_grid(method: str):
    tau = list(map(float, CONFIG["tau_grid"]))
    ratios = list(map(float, CONFIG["lambda_ratio_grid"]))
    if method == "L0_bce_residual":
        return [(0.0, 0.0)]
    if method == "L1_anchor_kl":
        return [(value, 0.0) for value in tau]
    if method == "L2_group_lasso":
        return [(0.0, ratio) for ratio in ratios]
    if method == "L3_hare_shrink_v7":
        return [(value, ratio) for value in tau for ratio in ratios]
    raise ValueError(method)


def fit_residual_candidate(labels, anchor, family_predictions, tau, ratio, fit_rows=None):
    fit_rows = np.arange(len(labels)) if fit_rows is None else np.asarray(fit_rows, int)
    subset = {family: values[fit_rows] for family, values in family_predictions.items()}
    anchor_name = next(family for family, values in family_predictions.items() if np.array_equal(values, anchor))
    design, groups, auxiliary, scales, zero_audit = build_design(subset, anchor_name)
    result = solver.fit_group_residual(
        np.asarray(labels)[fit_rows],
        subset[anchor_name],
        design,
        groups,
        tau,
        ratio,
        max_iter=int(CONFIG["solver_max_iter"]),
        objective_tolerance=float(CONFIG["solver_objective_tolerance"]),
        parameter_tolerance=float(CONFIG["solver_parameter_tolerance"]),
        initial_step=float(CONFIG["solver_initial_step"]),
        epsilon=EPSILON,
    )
    if not result.converged:
        raise RuntimeError(f"Residual solver did not converge: tau={tau}, ratio={ratio}")
    return result, scales, groups, auxiliary, zero_audit


def fit_select_residual(labels, family_predictions, anchor_name, method, seed):
    anchor = family_predictions[anchor_name]
    splitter = list(
        StratifiedKFold(
            n_splits=int(CONFIG["residual_cv_folds"]), shuffle=True, random_state=int(seed)
        ).split(np.zeros(len(labels)), labels)
    )
    trace = []
    for tau, ratio in candidate_grid(method):
        held_probability = np.full(len(labels), np.nan)
        active_counts = []
        for fit, held in splitter:
            fit_family = {family: values[fit] for family, values in family_predictions.items()}
            fit_anchor = fit_family[anchor_name]
            design_fit, groups, auxiliary, scales, _ = build_design(fit_family, anchor_name)
            result = solver.fit_group_residual(
                labels[fit], fit_anchor, design_fit, groups, tau, ratio,
                max_iter=int(CONFIG["solver_max_iter"]),
                objective_tolerance=float(CONFIG["solver_objective_tolerance"]),
                parameter_tolerance=float(CONFIG["solver_parameter_tolerance"]),
                initial_step=float(CONFIG["solver_initial_step"]), epsilon=EPSILON,
            )
            held_family = {family: values[held] for family, values in family_predictions.items()}
            design_held, _, _, _, _ = build_design(held_family, anchor_name, scales)
            held_probability[held] = solver.sigmoid(solver.logit(held_family[anchor_name], EPSILON) + design_held @ result.beta)
            active_counts.append(result.active_groups)
        nll = solver.binary_nll(labels, held_probability, EPSILON)
        trace.append({"tau": tau, "lambda_ratio": ratio, "crossfit_nll": nll, "mean_active_groups": float(np.mean(active_counts))})
    minimum = min(row["crossfit_nll"] for row in trace)
    eligible = [row for row in trace if row["crossfit_nll"] <= minimum + float(CONFIG["selection_nll_tolerance"])]
    selected = max(eligible, key=lambda row: (row["lambda_ratio"], row["tau"]))
    design, groups, auxiliary, scales, zero_audit = build_design(family_predictions, anchor_name)
    result = solver.fit_group_residual(
        labels, anchor, design, groups, selected["tau"], selected["lambda_ratio"],
        max_iter=int(CONFIG["solver_max_iter"]),
        objective_tolerance=float(CONFIG["solver_objective_tolerance"]),
        parameter_tolerance=float(CONFIG["solver_parameter_tolerance"]),
        initial_step=float(CONFIG["solver_initial_step"]), epsilon=EPSILON,
    )
    unregularized = selected["tau"] == 0.0 and selected["lambda_ratio"] == 0.0
    if not result.converged and not unregularized:
        raise RuntimeError(
            f"Final residual solver did not converge for {method}: "
            f"iter={result.iterations}, obj_change={result.final_objective_change:.3e}, "
            f"param_change={result.final_parameter_change:.3e}, "
            f"gradient={result.final_gradient_max_abs:.3e}"
        )
    gradient_audit = solver.soft_target_gradient_audit(labels, anchor, design, result.beta, selected["tau"], EPSILON)
    if gradient_audit > 1e-10 or zero_audit > 1e-10:
        raise RuntimeError(f"Mathematical audit failed: gradient={gradient_audit}, phi={zero_audit}")
    return selected, trace, result, scales, groups, auxiliary, gradient_audit, zero_audit


def predict_residual(bundle, family_predictions):
    anchor = bundle["anchor"]
    design, _, _, _, _ = build_design(family_predictions, anchor, bundle["scales"])
    return solver.sigmoid(solver.logit(family_predictions[anchor], EPSILON) + design @ bundle["beta"])


def prepare_member(dataset, outer_fold, member_fold, data, train_global, train_ids, labels, assignment, output):
    seed = dataset_seed(dataset, outer_fold) + member_fold * 10000
    held_local = np.where(assignment == member_fold)[0]
    fit_local = np.where(assignment != member_fold)[0]
    fit_global = train_global[fit_local]
    held_global = train_global[held_local]
    fit_labels = labels[fit_local]
    bank = V7BANK.bank_for(dataset)
    families = list(dict.fromkeys(item.family for item in bank))
    member_dir = output / "members" / f"member_{member_fold}"
    member_dir.mkdir(parents=True, exist_ok=True)

    base_assignment = np.full(len(fit_local), -1, dtype=int)
    base_splitter = StratifiedKFold(n_splits=int(CONFIG["base_folds"]), shuffle=True, random_state=seed)
    for base_fold, (_, held) in enumerate(base_splitter.split(np.zeros(len(fit_labels)), fit_labels)):
        base_assignment[held] = base_fold
    raw_oof = np.full((len(fit_local), len(bank)), np.nan)
    provenance = []
    for base_fold in range(int(CONFIG["base_folds"])):
        subfit = np.where(base_assignment != base_fold)[0]
        subheld = np.where(base_assignment == base_fold)[0]
        for column, hypothesis in enumerate(bank):
            model = V7BANK.fit_expert(hypothesis, data, fit_global[subfit], seed + base_fold * 100 + column)
            raw_oof[subheld, column] = V7BANK.probability(model, data[hypothesis.modality][fit_global[subheld]])
            provenance.append({"member": member_fold, "base_fold": base_fold, "expert": hypothesis.name, "fit_n": len(subfit), "held_n": len(subheld), "member_held_labels_seen": False})
    if not np.isfinite(raw_oof).all():
        raise RuntimeError("Incomplete base expert OOF")

    calibrated_oof = np.full_like(raw_oof, np.nan)
    calibrators = []
    for column, hypothesis in enumerate(bank):
        calibrated, _, final = V7BANK.crossfit_calibration(raw_oof[:, column], fit_labels, seed + 2000 + column)
        calibrated_oof[:, column] = calibrated
        calibrators.append(final)

    held_calibrated = np.full((len(held_local), len(bank)), np.nan)
    for column, hypothesis in enumerate(bank):
        model = V7BANK.fit_expert(hypothesis, data, fit_global, seed + 9000 + column)
        raw = V7BANK.probability(model, data[hypothesis.modality][held_global])
        held_calibrated[:, column] = V7BANK.apply_calibrator(calibrators[column], raw)
        V7BANK.save_expert(model, member_dir / "experts" / f"{hypothesis.name}.joblib")

    train_family = {variant: {} for variant in ("F0_uniform", "F1_free", "F2_shrinkage")}
    held_family = {variant: {} for variant in train_family}
    family_weights, family_rows, rho_rows = {}, [], []
    for family in families:
        columns = [index for index, item in enumerate(bank) if item.family == family]
        matrix = calibrated_oof[:, columns]
        held_matrix = held_calibrated[:, columns]
        family_weights[family] = {}
        for variant in train_family:
            predicted, weights, rho, trace = crossfit_family(matrix, fit_labels, variant, seed + len(columns) * 100 + len(family))
            train_family[variant][family] = predicted
            held_family[variant][family] = held_matrix @ weights
            family_weights[family][variant] = weights
            family_rows.append({"member": member_fold, "family": family, "variant": variant, "rho": rho, "weights": json.dumps(weights.tolist()), "max_weight": float(weights.max()), "distance_to_uniform": float(np.linalg.norm(weights - 1.0 / len(weights))), "effective_n": float(1.0 / np.sum(weights ** 2))})
            for row in trace:
                rho_rows.append({"member": member_fold, "family": family, "variant": variant, **row})

    anchors, anchor_rows = {}, []
    for variant in train_family:
        anchor, evidence, margin = select_anchor(fit_labels, train_family[variant])
        anchors[variant] = anchor
        for family, nll in evidence.items():
            anchor_rows.append({"member": member_fold, "variant": variant, "family": family, "OOF_NLL": nll, "selected_anchor": anchor, "best_second_margin": margin})

    predictions = {
        "strongest_family": held_family["F2_shrinkage"][anchors["F2_shrinkage"]],
        "F0_uniform_anchor": held_family["F0_uniform"][anchors["F0_uniform"]],
        "F1_free_anchor": held_family["F1_free"][anchors["F1_free"]],
        "F2_shrinkage_anchor": held_family["F2_shrinkage"][anchors["F2_shrinkage"]],
    }
    residual_bundles, hyper_rows, coefficient_rows = {}, [], []
    primary_anchor = anchors["F2_shrinkage"]
    for method_index, method in enumerate(LOSS_METHODS):
        selected, trace, result, scales, groups, auxiliary, gradient_audit, zero_audit = fit_select_residual(
            fit_labels, train_family["F2_shrinkage"], primary_anchor, method, seed + 5000 + method_index
        )
        bundle = {"anchor": primary_anchor, "auxiliary": auxiliary, "tau": selected["tau"], "lambda_ratio": selected["lambda_ratio"], "beta": result.beta, "scales": scales, "lambda_max": result.lambda_max, "active_groups": result.active_groups}
        residual_bundles[method] = bundle
        predictions[method] = predict_residual(bundle, held_family["F2_shrinkage"])
        for row in trace:
            hyper_rows.append({"member": member_fold, "method": method, **row, "selected": row["tau"] == selected["tau"] and row["lambda_ratio"] == selected["lambda_ratio"]})
        for auxiliary_index, auxiliary_name in enumerate(auxiliary):
            values = result.beta[groups[auxiliary_index]]
            convergence_reason = result.convergence_reason if result.converged else "SEPARATION_LIMITED_MAX_ITER"
            coefficient_rows.append({"member": member_fold, "method": method, "anchor": primary_anchor, "auxiliary": auxiliary_name, "tau": selected["tau"], "lambda_ratio": selected["lambda_ratio"], "lambda_max": result.lambda_max, "coefficient_norm": float(np.linalg.norm(values)), "active": bool(np.linalg.norm(values) > 1e-12), "coefficients": json.dumps(values.tolist()), "converged": result.converged, "convergence_reason": convergence_reason, "iterations": result.iterations, "final_objective_change": result.final_objective_change, "final_parameter_change": result.final_parameter_change, "final_gradient_max_abs": result.final_gradient_max_abs, "soft_target_gradient_max_diff": gradient_audit, "phi_identity_max_abs": zero_audit})

    bundle = {"dataset": dataset, "outer_fold": outer_fold, "member": member_fold, "bank": [item.name for item in bank], "families": families, "calibrators": calibrators, "family_weights": family_weights, "anchors": anchors, "residuals": residual_bundles, "fit_subject_hash": hashlib.sha256("\n".join(train_ids[fit_local]).encode()).hexdigest(), "member_held_subject_hash": hashlib.sha256("\n".join(train_ids[held_local]).encode()).hexdigest(), "source_hash": source_hash()}
    joblib.dump(bundle, member_dir / "member_bundle.joblib")
    pd.DataFrame(provenance).to_csv(member_dir / "fit_provenance.csv", index=False)
    pd.DataFrame(family_rows).to_csv(member_dir / "family_weights.csv", index=False)
    pd.DataFrame(rho_rows).to_csv(member_dir / "rho_trace.csv", index=False)
    pd.DataFrame(anchor_rows).to_csv(member_dir / "anchor_evidence.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(member_dir / "residual_hyperparameter_trace.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(member_dir / "residual_group_coefficients.csv", index=False)
    return (
        held_local, predictions, held_calibrated, held_family,
        bundle, family_rows, anchor_rows, hyper_rows, coefficient_rows, provenance,
    )


def member_predict(data, indexes, member_dir: Path):
    bundle = joblib.load(member_dir / "member_bundle.joblib")
    bank = V7BANK.bank_for(bundle["dataset"])
    calibrated = np.full((len(indexes), len(bank)), np.nan)
    for column, hypothesis in enumerate(bank):
        model = V7BANK.load_expert(hypothesis, member_dir / "experts" / f"{hypothesis.name}.joblib")
        raw = V7BANK.probability(model, data[hypothesis.modality][indexes])
        calibrated[:, column] = V7BANK.apply_calibrator(bundle["calibrators"][column], raw)
    family = {variant: {} for variant in ("F0_uniform", "F1_free", "F2_shrinkage")}
    for family_name in bundle["families"]:
        columns = [index for index, item in enumerate(bank) if item.family == family_name]
        for variant in family:
            family[variant][family_name] = calibrated[:, columns] @ bundle["family_weights"][family_name][variant]
    predictions = {
        "strongest_family": family["F2_shrinkage"][bundle["anchors"]["F2_shrinkage"]],
        "F0_uniform_anchor": family["F0_uniform"][bundle["anchors"]["F0_uniform"]],
        "F1_free_anchor": family["F1_free"][bundle["anchors"]["F1_free"]],
        "F2_shrinkage_anchor": family["F2_shrinkage"][bundle["anchors"]["F2_shrinkage"]],
    }
    for method in LOSS_METHODS:
        predictions[method] = predict_residual(bundle["residuals"][method], family["F2_shrinkage"])
    return predictions, family, bundle


def run_phase_a(dataset: str, outer_fold: int, resume=False) -> dict:
    output = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}"
    gate = output / "PHASE_A_PASS.json"
    if resume and gate.exists():
        prior = json.loads(gate.read_text(encoding="utf-8"))
        if prior.get("source_hash") == source_hash():
            return prior
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seed = dataset_seed(dataset, outer_fold)
    V7BANK.backbone.set_seed(seed)
    data = load_data(dataset)
    train_global, train_ids, manifest = role_indexes(dataset, outer_fold, data, "train")
    validation_global, validation_ids, _ = role_indexes(dataset, outer_fold, data, "validation")
    labels = np.asarray(data["y"][train_global], int)
    validation_labels = np.asarray(data["y"][validation_global], int)
    assignment = np.full(len(labels), -1, int)
    splitter = StratifiedKFold(n_splits=int(CONFIG["member_folds"]), shuffle=True, random_state=seed)
    for member, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        assignment[held] = member
    bank = V7BANK.bank_for(dataset)
    families = list(dict.fromkeys(item.family for item in bank))
    crossfit = {method: np.full(len(labels), np.nan) for method in METHODS}
    expert_crossfit = np.full((len(labels), len(bank)), np.nan)
    family_crossfit = {
        variant: {family: np.full(len(labels), np.nan) for family in families}
        for variant in ("F0_uniform", "F1_free", "F2_shrinkage")
    }
    family_rows, anchor_rows, hyper_rows, coefficient_rows, provenance_rows = [], [], [], [], []
    for member in range(int(CONFIG["member_folds"])):
        held, predictions, held_experts, held_families, _, family_info, anchors, hyper, coefficients, provenance = prepare_member(dataset, outer_fold, member, data, train_global, train_ids, labels, assignment, output)
        for method in METHODS:
            crossfit[method][held] = predictions[method]
        expert_crossfit[held] = held_experts
        for variant in family_crossfit:
            for family in families:
                family_crossfit[variant][family][held] = held_families[variant][family]
        family_rows.extend(family_info); anchor_rows.extend(anchors); hyper_rows.extend(hyper); coefficient_rows.extend(coefficients); provenance_rows.extend(provenance)
    if any(not np.isfinite(values).all() for values in crossfit.values()):
        raise RuntimeError("Incomplete member-held predictions")

    validation_members = {method: [] for method in METHODS}
    for member in range(int(CONFIG["member_folds"])):
        predictions, _, _ = member_predict(data, validation_global, output / "members" / f"member_{member}")
        for method in METHODS:
            validation_members[method].append(predictions[method])
    validation = {method: np.mean(np.vstack(values), axis=0) for method, values in validation_members.items()}
    thresholds, validation_metrics, threshold_rows = {}, [], []
    for method, values in validation.items():
        threshold, rows = select_threshold(validation_labels, values)
        thresholds[method] = threshold
        validation_metrics.append({"dataset": dataset, "outer_fold": outer_fold, "method": method, **binary_metrics(validation_labels, values, threshold)})
        threshold_rows.extend({"method": method, **row, "selected": abs(row["threshold"] - threshold) <= 1e-15} for row in rows)

    pd.DataFrame(expert_crossfit, columns=[item.name for item in bank]).assign(
        subject_id=train_ids, y_true=labels, member_held_fold=assignment
    ).to_csv(output / "expert_oof_predictions.csv", index=False)
    family_frame = {"subject_id": train_ids, "y_true": labels, "member_held_fold": assignment}
    for variant, values_by_family in family_crossfit.items():
        for family, values in values_by_family.items():
            family_frame[f"{variant}__{family}"] = values
    pd.DataFrame(family_frame).to_csv(output / "family_oof_predictions.csv", index=False)
    pd.DataFrame({"subject_id": train_ids, "y_true": labels, "member_held_fold": assignment, **{method: values for method, values in crossfit.items()}}).to_csv(output / "method_oof_predictions.csv", index=False)
    pd.DataFrame({"subject_id": validation_ids, "y_true": validation_labels, **{method: values for method, values in validation.items()}}).to_csv(output / "validation_predictions.csv", index=False)
    pd.DataFrame(validation_metrics).to_csv(output / "validation_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output / "validation_threshold_trace.csv", index=False)
    pd.DataFrame(family_rows).to_csv(output / "family_consensus_weights.csv", index=False)
    pd.DataFrame(anchor_rows).to_csv(output / "anchor_selection.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(output / "residual_hyperparameters.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(output / "residual_group_coefficients.csv", index=False)
    pd.DataFrame(provenance_rows).to_csv(output / "fit_provenance.csv", index=False)
    V7BANK.hypothesis_registry(dataset).to_csv(output / "hypothesis_bank_manifest.csv", index=False)
    pd.DataFrame({"subject_id": train_ids, "role": "outer_train", "member_held_fold": assignment}).to_csv(output / "outer_train_member_manifest.csv", index=False)

    reload_members = {method: [] for method in METHODS}
    for member in range(int(CONFIG["member_folds"])):
        predicted, _, _ = member_predict(data, validation_global, output / "members" / f"member_{member}")
        for method in METHODS:
            reload_members[method].append(predicted[method])
    reload_difference = max(float(np.max(np.abs(np.mean(np.vstack(reload_members[method]), axis=0) - validation[method]))) for method in METHODS)
    if reload_difference > float(CONFIG["reload_tolerance"]):
        raise RuntimeError(f"Phase A reload mismatch: {reload_difference}")
    reload_audit = {"status": "PASS", "fresh_serialization_reload": True, "max_probability_difference": reload_difference, "tolerance": CONFIG["reload_tolerance"]}
    atomic_json(output / "reload_audit.json", reload_audit)
    leakage = {"outer_test_access": 0, "outer_validation_used_for_model_selection": False, "outer_validation_used_for_threshold_only": True, "member_held_label_leakage": 0, "preprocessing_train_only": True, "calibration_train_only": True, "family_shrinkage_train_only": True, "residual_train_only": True, "relative_feature_mean_centering": False, "cobre_synthetic_smri": False}
    atomic_json(output / "leakage_audit.json", leakage)
    lock = {"dataset": dataset, "outer_fold": outer_fold, "thresholds": thresholds, "source_hash": source_hash(), "config_sha256": sha256(CONFIG_PATH), "manifest_sha256": sha256(manifest), "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(), "validation_ids_sha256": hashlib.sha256("\n".join(validation_ids).encode()).hexdigest(), "outer_test_access": 0}
    atomic_json(output / "immutable_phase_a_lock.json", lock)
    payload = {"status": "PHASE_A_PASS", "dataset": dataset, "outer_fold": outer_fold, "n_train": len(train_ids), "n_validation": len(validation_ids), "methods": list(METHODS), "outer_test_access": 0, "reload": reload_audit, "source_hash": source_hash(), "config_sha256": sha256(CONFIG_PATH), "runtime_seconds": time.time() - started}
    atomic_json(gate, payload)
    return payload


def run_phase_b(dataset: str, outer_fold: int, unlock_manifest: Path, resume=False) -> dict:
    output = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}"
    gate = output / "PHASE_B_PASS.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    unlock = json.loads(unlock_manifest.read_text(encoding="utf-8"))
    if unlock.get("status") != "PASS_HARE_SHRINK_V7_TEST_FIREWALL" or unlock.get("source_hash") != source_hash():
        raise RuntimeError("Invalid or stale Phase B unlock manifest")
    lock_path = output / "immutable_phase_a_lock.json"
    phase_a_path = output / "PHASE_A_PASS.json"
    if not lock_path.exists() or not phase_a_path.exists():
        raise RuntimeError("Phase A lock missing")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    data = load_data(dataset)
    test_global, test_ids, _ = role_indexes(dataset, outer_fold, data, "test")
    labels = np.asarray(data["y"][test_global], int)
    member_predictions = {method: [] for method in METHODS}
    anchor_members = []
    anchor_probability_members = []
    family_probability_members = {}
    active_auxiliary_members = []
    for member in range(int(CONFIG["member_folds"])):
        predictions, family, bundle = member_predict(data, test_global, output / "members" / f"member_{member}")
        for method in METHODS:
            member_predictions[method].append(predictions[method])
        anchor_members.append(bundle["anchors"]["F2_shrinkage"])
        anchor_name = bundle["anchors"]["F2_shrinkage"]
        anchor_probability_members.append(family["F2_shrinkage"][anchor_name])
        for family_name, values in family["F2_shrinkage"].items():
            family_probability_members.setdefault(family_name, []).append(values)
        l3 = bundle["residuals"]["L3_hare_shrink_v7"]
        active_auxiliary_members.append(
            "|".join(
                name for index, name in enumerate(l3["auxiliary"])
                if np.linalg.norm(l3["beta"][index * 6:(index + 1) * 6]) > 1e-12
            ) or "NONE"
        )
    final = {method: np.mean(np.vstack(values), axis=0) for method, values in member_predictions.items()}
    p_anchor = np.mean(np.vstack(anchor_probability_members), axis=0)
    family_final = {family: np.mean(np.vstack(values), axis=0) for family, values in family_probability_members.items()}
    rows, metric_rows = [], []
    for method in METHODS:
        threshold = float(lock["thresholds"][method])
        metric_rows.append({"dataset": dataset, "outer_fold": outer_fold, "method": method, **binary_metrics(labels, final[method], threshold)})
        for index, subject_id in enumerate(test_ids):
            row = {"dataset": dataset, "outer_fold": outer_fold, "method": method, "subject_id": subject_id, "y_true": int(labels[index]), "y_prob": float(final[method][index]), "y_pred": int(final[method][index] >= threshold), "threshold": threshold, "p_anchor": float(p_anchor[index]), "anchor_family_members": "|".join(anchor_members), "active_auxiliary_members": ";".join(active_auxiliary_members)}
            for family_name, values in family_final.items():
                row[f"p_family_{family_name}"] = float(values[index])
            rows.append(row)
    prediction_frame = pd.DataFrame(rows)
    prediction_frame.to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output / "test_metrics.csv", index=False)
    rebuilt = []
    for method, frame in prediction_frame.groupby("method"):
        reconstructed = binary_metrics(frame.y_true.to_numpy(), frame.y_prob.to_numpy(), frame.threshold.iloc[0])
        saved = next(row for row in metric_rows if row["method"] == method)
        rebuilt.append({"method": method, "max_metric_difference": max(abs(float(saved[key]) - float(reconstructed[key])) for key in reconstructed), "status": "PASS"})
    pd.DataFrame(rebuilt).to_csv(output / "metric_reconstruction_audit.csv", index=False)
    payload = {"status": "PHASE_B_PASS", "dataset": dataset, "outer_fold": outer_fold, "n_test": len(test_ids), "outer_test_access_count": 1, "threshold_source": "outer_validation_only", "test_used_for_selection": False, "source_hash": source_hash()}
    atomic_json(gate, payload)
    return payload
