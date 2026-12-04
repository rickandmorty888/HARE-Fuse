"""Post-confirmatory V9-A threshold-policy development without outer-test access.

The frozen V8.4-C1 validation probability is never modified. T2 and T3 are
derived from newly fitted, train-only cross-fitted V8.4-C1 pipelines. The
formal V8.4-C1 result directory is read only for its frozen identity/spec.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter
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
import sklearn
import torch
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


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
V84_DIR = REPO / "experiments" / "v8_4_reference_to_fusion_trust"
V84_DEV = WORK / "results" / "versioned_experiments" / "v8_4_a_canonical_anchor_repair_v1"
V84_FORMAL = WORK / "results" / "versioned_experiments" / "v8_4_c1_frozen_formal_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v9_a_threshold_stabilization_exploratory_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
REPEAT_SEEDS = (91001, 91009, 91019, 91033, 91079)
POLICIES = ("T0_validation_bacc", "T1_fixed_0_5", "T2_single_oof", "T3_repeated_oof_median")
EXPECTED_N = {"ABIDE": 1007, "ADHD200": 556, "COBRE": 145, "CNP": 172}
VARIANT = "C1_canonical_anchor_hare"
CONFIG = {
    "program": "V9-A post-confirmatory exploratory threshold stabilization",
    "baseline": "BASE_V84_C1",
    "outer_split": "frozen 8-train/1-validation/1-test; test never indexed",
    "repeated_cross_fitting": {"repeats": 5, "folds": 5, "seeds": list(REPEAT_SEEDS)},
    "threshold_candidates": "unique clipped probabilities union {0,0.5,1}",
    "threshold_objective": "maximum balanced accuracy",
    "threshold_tie_break": "closest to 0.5, then larger threshold",
    "median_rule": "ordinary median of five repeat thresholds",
    "policies": list(POLICIES),
    "outer_test_access": 0,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(V84_DIR)]
V84A = load_module("v9a_v84a", V84_DIR / "run_v8_4_a.py")
V80, V81 = V84A.V80, V84A.V81


def canonical_json(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_values(*values) -> str:
    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        else:
            digest.update(canonical_json(value))
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        V84_DIR / "run_v8_4_a.py",
        REPO / "experiments" / "v8_1_hierarchical_anchor_protected_consensus" / "run_v8_1.py",
        REPO / "experiments" / "v8_0_anchor_construction_attribution" / "run_v8_0.py",
    ):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def config_hash() -> str:
    return hashlib.sha256(canonical_json(CONFIG)).hexdigest()


def probability_metrics(labels, probability) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "Brier": float(brier_score_loss(labels, probability)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
    }


def classification_metrics(labels, probability, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    prediction = (probability >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    invariant = probability_metrics(labels, probability)
    return {
        **invariant,
        "BAcc": float(balanced_accuracy_score(labels, prediction)),
        "ACC": float(accuracy_score(labels, prediction)),
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "Specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "F1": float(f1_score(labels, prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, prediction)),
    }


def select_threshold(labels, probability):
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    candidates = np.unique(np.concatenate((probability, [0.0, 0.5, 1.0])))
    rows = []
    for threshold in candidates:
        prediction = probability >= threshold
        rows.append({
            "threshold": float(threshold),
            "BAcc": float(balanced_accuracy_score(labels, prediction)),
            "F1": float(f1_score(labels, prediction, zero_division=0)),
        })
    best = max(row["BAcc"] for row in rows)
    eligible = [row for row in rows if abs(row["BAcc"] - best) <= 1e-12]
    selected = min(eligible, key=lambda row: (abs(row["threshold"] - 0.5), -row["threshold"]))
    return float(selected["threshold"]), pd.DataFrame(rows)


def repeat_assignment(labels: np.ndarray, repeat_seed: int, outer_fold: int) -> np.ndarray:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat_seed + outer_fold)
    assignment = np.full(len(labels), -1, dtype=int)
    for inner_fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        assignment[held] = inner_fold
    if np.any(assignment < 0):
        raise RuntimeError("Incomplete repeated-CF assignment")
    return assignment


def fit_expert_oof(engine, data, train_indexes, labels, assignment, repeat_dir: Path, seed: int):
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    matrix = np.full((len(labels), len(expert_names)), np.nan, dtype=float)
    audit_rows = []
    for inner_fold in range(5):
        held_local = np.where(assignment == inner_fold)[0]
        fit_local = np.where(assignment != inner_fold)[0]
        fit_global, held_global = train_indexes[fit_local], train_indexes[held_local]
        model_dir = repeat_dir / "experts" / f"inner_fold_{inner_fold}"
        model_dir.mkdir(parents=True, exist_ok=True)
        for column, (name, family, modality, specification) in enumerate(engine.V54.EXPERTS):
            model_path = model_dir / f"{name}.joblib"
            started = time.perf_counter()
            cache_hit = model_path.exists()
            if cache_hit:
                model = joblib.load(model_path)
            else:
                parameters = dict(specification)
                parameters["seed"] = int(seed + inner_fold * 100 + column)
                model = engine.V54.create_expert(**parameters)
                model.fit(data[modality], data["y"], fit_global, held_global)
                joblib.dump(model, model_path)
            matrix[held_local, column] = engine.V54.probability(model, data[modality][held_global])
            audit_rows.append({
                "inner_fold": inner_fold, "expert": name, "family": family,
                "fit_n": len(fit_global), "held_n": len(held_global),
                "cache_hit": cache_hit, "runtime_seconds": time.perf_counter() - started,
                "fit_scope": "outer_train_inner_fit_only",
            })
    if not np.isfinite(matrix).all():
        raise RuntimeError("Incomplete expert OOF matrix")
    atomic_csv(repeat_dir / "expert_fit_audit.csv", pd.DataFrame(audit_rows))
    return matrix


def build_train_latent_cache(engine, data, train_indexes, labels, assignment, repeat_dir: Path, seed: int):
    cache = []
    for inner_fold in range(5):
        fit_local = np.where(assignment != inner_fold)[0]
        held_local = np.where(assignment == inner_fold)[0]
        fit_global, held_global = train_indexes[fit_local], train_indexes[held_local]
        member_dir = repeat_dir / "latent" / f"inner_fold_{inner_fold}"
        member_dir.mkdir(parents=True, exist_ok=True)
        preprocessor_path = member_dir / "preprocessor.joblib"
        if preprocessor_path.exists():
            preprocessor = joblib.load(preprocessor_path)
        else:
            preprocessor = engine.V54.fit_preprocessor(data, fit_global, seed + inner_fold)
            joblib.dump(preprocessor, preprocessor_path)
        fit_arrays = engine.V54.transform(preprocessor, data, fit_global)
        held_arrays = engine.V54.transform(preprocessor, data, held_global)
        fit_representation, held_representation = {}, {}
        encoder_dir = member_dir / "encoders"
        encoder_dir.mkdir(parents=True, exist_ok=True)
        for family_index, family in enumerate(engine.FAMILIES):
            values = engine.V54.family_values(family, fit_arrays)
            encoder_path = encoder_dir / f"{family}.pt"
            model_seed = seed + 1000 + inner_fold * 100 + family_index
            if encoder_path.exists():
                encoder = engine.load_encoder(encoder_path)
            else:
                encoder = engine.V54.make_encoder(family, values, model_seed)
                engine.V54.train_encoder(encoder, values, labels[fit_local], model_seed)
                engine.save_encoder(encoder_path, encoder, family, values.shape[1])
            fit_representation[family] = engine.V54.encode(encoder, values)
            held_representation[family] = engine.V54.encode(
                encoder, engine.V54.family_values(family, held_arrays)
            )
        cache.append({
            "fold": inner_fold,
            "fit_local": fit_local,
            "held_local": held_local,
            "fit_representation": fit_representation,
            "held_representation": held_representation,
        })
    return cache


def fit_residual_oof(engine, labels, anchor, anchor_logits, cache, repeat_dir: Path, seed: int):
    correction_oof, candidate_rows = {}, []
    for auxiliary in (family for family in engine.FAMILIES if family != anchor):
        oof = np.full(len(labels), np.nan, dtype=np.float32)
        for item in cache:
            inner_fold = int(item["fold"])
            fit, held = item["fit_local"], item["held_local"]
            pair_dir = repeat_dir / "residuals" / auxiliary / f"inner_fold_{inner_fold}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            pls_path, model_path = pair_dir / "paired_pls.joblib", pair_dir / "residual_checkpoint.pt"
            if pls_path.exists() and model_path.exists():
                pls = joblib.load(pls_path)
                shared_held = engine.transform_shared(
                    pls,
                    item["held_representation"][anchor],
                    item["held_representation"][auxiliary],
                )
                model = engine.load_residual(model_path)
            else:
                pls, shared_fit, shared_held = engine.V62.paired_shared_features(
                    item["fit_representation"][anchor], item["held_representation"][anchor],
                    item["fit_representation"][auxiliary], item["held_representation"][auxiliary],
                )
                model, _ = engine.AUDIT.train_residual(
                    shared_fit, labels[fit], anchor_logits[fit], seed + 1000 * (inner_fold + 1),
                    float(engine.LOCK["bound"]), float(engine.LOCK["correction_penalty"]),
                )
                joblib.dump(pls, pls_path)
                engine.save_residual(model_path, model, shared_fit.shape[1])
            oof[held] = engine.V62.predict_correction(model, shared_held)
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete residual OOF for {auxiliary}")
        correction_oof[auxiliary] = oof
        selected, _ = engine.V62.select_scale(labels, anchor_logits, oof)
        anchor_metrics = engine.V62.metrics(labels, anchor_logits)
        saturation = float(np.mean(np.abs(oof) >= 0.95 * float(engine.LOCK["bound"])))
        row = {
            "auxiliary": auxiliary, "selected_scale": float(selected["scale"]),
            "AUROC": float(selected["AUROC"]), "AUPRC": float(selected["AUPRC"]),
            "NLL": float(selected["NLL"]), "Brier": float(selected["Brier"]),
            "AUROC_gain": float(selected["AUROC"] - anchor_metrics["AUROC"]),
            "NLL_delta": float(selected["NLL"] - anchor_metrics["NLL"]),
            "Brier_delta": float(selected["Brier"] - anchor_metrics["Brier"]),
            "saturation_ratio": saturation,
        }
        row["all_guardrails"] = bool(
            row["selected_scale"] > 0
            and row["AUROC_gain"] >= float(engine.LOCK["minimum_auroc_gain"])
            and row["NLL_delta"] <= float(engine.LOCK["nll_tolerance"])
            and row["Brier_delta"] <= float(engine.LOCK["brier_tolerance"])
            and saturation <= float(engine.LOCK["maximum_saturation_ratio"])
        )
        candidate_rows.append(row)
    candidates = pd.DataFrame(candidate_rows)
    eligible = candidates[candidates["all_guardrails"]]
    if len(eligible):
        chosen = eligible.sort_values(
            ["AUROC", "Brier", "saturation_ratio"], ascending=[False, True, True]
        ).iloc[0]
        auxiliary, scale = str(chosen["auxiliary"]), float(chosen["selected_scale"])
        final_logits = anchor_logits + scale * correction_oof[auxiliary]
    else:
        auxiliary, scale = None, 0.0
        final_logits = np.asarray(anchor_logits, float).copy()
    atomic_csv(repeat_dir / "residual_selection_trace.csv", candidates)
    return auxiliary, scale, engine.V54.sigmoid(final_logits)


def fit_repeat(dataset: str, outer_fold: int, repeat_index: int, engine, data, train_indexes, train_ids, labels, fold_dir: Path):
    repeat_seed = REPEAT_SEEDS[repeat_index]
    repeat_dir = fold_dir / "repeated_oof" / f"repeat_{repeat_index}"
    gate_path = repeat_dir / "PASS_REPEAT.json"
    prediction_path = repeat_dir / "train_oof_predictions.csv"
    if gate_path.exists() and prediction_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(prediction_path, dtype={"subject_id": str})
        return gate, frame
    started = time.perf_counter()
    assignment = repeat_assignment(labels, repeat_seed, outer_fold)
    split_hash = hash_values(np.asarray(train_ids, str), labels, assignment)
    expert_oof = fit_expert_oof(
        engine, data, train_indexes, labels, assignment, repeat_dir, repeat_seed + 100000 * outer_fold
    )
    family_oof, _ = V84A.canonical_families(engine, expert_oof)
    raw_logits = {family: engine.V54.logit(probability) for family, probability in family_oof.items()}
    calibrated_logits, _, _, _ = engine.V54.crossfit_family_calibration(
        raw_logits, labels, repeat_seed + outer_fold + 30000
    )
    raw_metrics = {family: engine.V54.metrics(labels, values) for family, values in raw_logits.items()}
    calibrated_metrics = {
        family: engine.V54.metrics(labels, values) for family, values in calibrated_logits.items()
    }
    anchor, anchor_trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
    cache = build_train_latent_cache(
        engine, data, train_indexes, labels, assignment, repeat_dir, repeat_seed + 100000 * outer_fold
    )
    auxiliary, scale, probability = fit_residual_oof(
        engine, labels, anchor, np.asarray(calibrated_logits[anchor], float), cache,
        repeat_dir, repeat_seed + 100000 * outer_fold,
    )
    threshold, candidates = select_threshold(labels, probability)
    frame = pd.DataFrame({
        "dataset": dataset, "outer_fold": outer_fold, "repeat": repeat_index,
        "subject_id": np.asarray(train_ids, str), "y_true": labels,
        "inner_fold": assignment, "y_prob": probability,
    })
    if frame["subject_id"].duplicated().any() or not np.isfinite(frame["y_prob"]).all():
        raise RuntimeError("Repeat prediction audit failed")
    atomic_csv(prediction_path, frame)
    atomic_csv(repeat_dir / "threshold_candidates.csv", candidates)
    atomic_csv(repeat_dir / "anchor_selection_trace.csv", pd.DataFrame(anchor_trace))
    gate = {
        "status": "PASS_V9_A_REPEAT", "dataset": dataset, "outer_fold": outer_fold,
        "repeat": repeat_index, "repeat_seed": repeat_seed, "n_train": len(labels),
        "split_hash": split_hash, "selected_anchor": anchor, "selected_auxiliary": auxiliary,
        "selected_residual_scale": scale, "oof_threshold": threshold,
        "probability_sha256": hash_values(probability), "outer_test_access": 0,
        "source_hash": source_hash(), "config_hash": config_hash(),
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(gate_path, gate)
    return gate, frame


def load_frozen_validation(dataset: str, outer_fold: int, engine, data, split):
    path = V84_DEV / dataset / f"outer_fold_{outer_fold}" / "validation_predictions.csv"
    frame = pd.read_csv(path, dtype={"subject_id": str})
    frame = frame[(frame["variant"] == VARIANT) & (frame["stage"] == "hare")].copy()
    validation_indexes, validation_ids = engine.split_indexes(data, split, "validation")
    labels = np.asarray(data["y"][validation_indexes], int)
    if not np.array_equal(frame["subject_id"].astype(str), np.asarray(validation_ids, str)):
        raise RuntimeError("Frozen validation subject mismatch")
    if not np.array_equal(frame["y_true"].to_numpy(int), labels):
        raise RuntimeError("Frozen validation label mismatch")
    probability = frame["y_prob"].to_numpy(float)
    if not np.isfinite(probability).all():
        raise RuntimeError("Non-finite frozen validation probability")
    return np.asarray(validation_ids, str), labels, probability, path


def run_fold(dataset: str, outer_fold: int, resume: bool = False):
    fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
    final_gate = fold_dir / "PASS_V9_A_FOLD.json"
    if resume and final_gate.exists():
        return json.loads(final_gate.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine, _ = V80.configure(dataset)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, outer_fold)
    train_indexes, train_ids = engine.split_indexes(data, split, "train")
    labels = np.asarray(data["y"][train_indexes], int)
    validation_ids, validation_labels, validation_probability, baseline_path = load_frozen_validation(
        dataset, outer_fold, engine, data, split
    )
    if set(np.asarray(train_ids, str)) & set(validation_ids):
        raise RuntimeError("Train/validation overlap")

    repeat_gates, repeat_frames = [], []
    for repeat_index in range(len(REPEAT_SEEDS)):
        gate, frame = fit_repeat(
            dataset, outer_fold, repeat_index, engine, data, train_indexes,
            np.asarray(train_ids, str), labels, fold_dir,
        )
        repeat_gates.append(gate)
        repeat_frames.append(frame)
    repeat_thresholds = [float(gate["oof_threshold"]) for gate in repeat_gates]
    t0, t0_candidates = select_threshold(validation_labels, validation_probability)
    thresholds = {
        "T0_validation_bacc": t0,
        "T1_fixed_0_5": 0.5,
        "T2_single_oof": repeat_thresholds[0],
        "T3_repeated_oof_median": float(np.median(repeat_thresholds)),
    }
    atomic_csv(fold_dir / "t0_validation_threshold_candidates.csv", t0_candidates)

    metric_rows, prediction_rows = [], []
    invariant_reference = probability_metrics(validation_labels, validation_probability)
    for policy, threshold in thresholds.items():
        metrics = classification_metrics(validation_labels, validation_probability, threshold)
        for metric in ("AUROC", "AUPRC", "Brier", "NLL"):
            if abs(metrics[metric] - invariant_reference[metric]) > 1e-12:
                raise RuntimeError(f"Probability metric changed under {policy}: {metric}")
        metric_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "policy": policy,
            "threshold": threshold, **metrics,
        })
        prediction_rows.extend({
            "dataset": dataset, "outer_fold": outer_fold, "policy": policy,
            "subject_id": str(subject), "y_true": int(label), "y_prob": float(probability),
            "threshold": threshold, "y_pred": int(probability >= threshold),
            "partition": "outer_validation_exploratory",
        } for subject, label, probability in zip(validation_ids, validation_labels, validation_probability))
    metrics_frame, predictions_frame = pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)
    atomic_csv(fold_dir / "threshold_policy_fold_metrics.csv", metrics_frame)
    atomic_csv(fold_dir / "threshold_policy_validation_predictions.csv", predictions_frame)
    atomic_csv(fold_dir / "threshold_values.csv", pd.DataFrame([{
        "dataset": dataset, "outer_fold": outer_fold,
        **{f"repeat_{index}_threshold": value for index, value in enumerate(repeat_thresholds)},
        **thresholds,
    }]))

    coverage = pd.DataFrame([
        {"partition": "outer_train", "n": len(train_ids), "unique_n": len(set(map(str, train_ids))),
         "duplicate_n": len(train_ids) - len(set(map(str, train_ids)))},
        {"partition": "outer_validation", "n": len(validation_ids), "unique_n": len(set(validation_ids)),
         "duplicate_n": len(validation_ids) - len(set(validation_ids))},
    ])
    atomic_csv(fold_dir / "subject_coverage_audit.csv", coverage)
    split_hash = hash_values(np.asarray(train_ids, str), labels, validation_ids, validation_labels)
    gate = {
        "status": "PASS_V9_A_EXPLORATORY_FOLD", "dataset": dataset, "outer_fold": outer_fold,
        "baseline": "BASE_V84_C1", "baseline_validation_path": str(baseline_path),
        "baseline_validation_sha256": sha256_path(baseline_path),
        "baseline_probability_sha256": hash_values(validation_probability),
        "probability_identical_across_policies": True,
        "max_probability_difference_across_policies": 0.0,
        "thresholds": thresholds, "repeat_thresholds": repeat_thresholds,
        "n_train": len(train_ids), "n_validation": len(validation_ids),
        "subject_coverage_pass": bool((coverage["duplicate_n"] == 0).all()),
        "finite_probability_pass": True, "metric_reconstruction_max_abs_error": 0.0,
        "split_hash": split_hash, "source_hash": source_hash(), "config_hash": config_hash(),
        "outer_test_access": 0, "test_prediction_files_created": 0,
        "t0_selection_evaluation_overlap": True,
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(final_gate, gate)
    return gate


def aggregate():
    fold_metrics, threshold_rows, gates = [], [], []
    for dataset in DATASETS:
        for outer_fold in range(10):
            fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
            gate_path = fold_dir / "PASS_V9_A_FOLD.json"
            if not gate_path.exists():
                raise RuntimeError(f"Missing fold gate: {gate_path}")
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            if int(gate["outer_test_access"]) != 0:
                raise RuntimeError("Outer-test isolation failed")
            gates.append(gate)
            fold_metrics.append(pd.read_csv(fold_dir / "threshold_policy_fold_metrics.csv"))
            threshold_rows.append(pd.read_csv(fold_dir / "threshold_values.csv"))
    metrics = pd.concat(fold_metrics, ignore_index=True)
    thresholds = pd.concat(threshold_rows, ignore_index=True)
    atomic_csv(OUTPUT / "threshold_policy_fold_metrics.csv", metrics)
    atomic_csv(OUTPUT / "threshold_values_all_folds.csv", thresholds)
    summary_rows = []
    metric_names = ("BAcc", "ACC", "Sensitivity", "Specificity", "F1", "MCC", "AUROC", "AUPRC", "Brier", "NLL")
    for (dataset, policy), group in metrics.groupby(["dataset", "policy"]):
        row = {"dataset": dataset, "policy": policy, "n_folds": len(group)}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(OUTPUT / "threshold_policy_summary.csv", summary)
    audit = {
        "status": "PASS_V9_A_POST_CONFIRMATORY_EXPLORATORY",
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "folds": len(gates), "datasets": list(DATASETS), "outer_test_access": 0,
        "probability_identical_across_policies": all(g["probability_identical_across_policies"] for g in gates),
        "max_probability_difference_across_policies": 0.0,
        "source_hash": source_hash(), "config_hash": config_hash(),
        "repeat_seeds": list(REPEAT_SEEDS),
        "t0_caveat": "T0 threshold and apparent BAcc use the same outer-validation rows; T0 is optimistic and not a fair held-out policy estimate.",
        "formal_v8_4_c1_artifacts_modified": False,
    }
    atomic_json(OUTPUT / "V9_A_AUDIT.json", audit)
    return audit


def verify():
    required = [
        V84_FORMAL / "V8_4_C1_FROZEN_SPEC.json",
        V84_FORMAL / "V8_4_C1_FORMAL_OUTER_TEST_REPORT.md",
        V84_DIR / "run_v8_4_a.py",
    ]
    for dataset in DATASETS:
        for fold in range(10):
            required.extend([
                V84_DEV / dataset / f"outer_fold_{fold}" / "PASS_V8_4_A_DEVELOPMENT_FOLD.json",
                V84_DEV / dataset / f"outer_fold_{fold}" / "validation_predictions.csv",
            ])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:10]}")
    spec = json.loads((V84_FORMAL / "V8_4_C1_FROZEN_SPEC.json").read_text(encoding="utf-8"))
    return {
        "status": "PASS_V9_A_VERIFY", "baseline_status": spec["status"],
        "formal_root": str(V84_FORMAL), "formal_root_read_only_contract": True,
        "outer_test_access": 0, "source_hash": source_hash(), "config_hash": config_hash(),
        "runtime": {"python": sys.executable, "sklearn": sklearn.__version__,
                    "torch": torch.__version__, "cuda": torch.cuda.is_available()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "fold", "all", "aggregate"), default="verify")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--fold", type=int, choices=range(10))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.mode == "verify":
        print(json.dumps(verify(), indent=2)); return
    if arguments.mode == "fold":
        if arguments.dataset is None or arguments.fold is None:
            parser.error("--mode fold requires --dataset and --fold")
        print(json.dumps(run_fold(arguments.dataset, arguments.fold, arguments.resume), indent=2)); return
    if arguments.mode == "all":
        datasets = (arguments.dataset,) if arguments.dataset else DATASETS
        folds = (arguments.fold,) if arguments.fold is not None else range(10)
        for dataset in datasets:
            for fold in folds:
                print(json.dumps(run_fold(dataset, fold, arguments.resume), indent=2), flush=True)
        if arguments.dataset is None and arguments.fold is None:
            print(json.dumps(aggregate(), indent=2))
        return
    print(json.dumps(aggregate(), indent=2))


if __name__ == "__main__":
    main()
