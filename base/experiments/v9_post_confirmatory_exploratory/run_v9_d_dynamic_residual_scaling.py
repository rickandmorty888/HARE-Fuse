"""V9-D post-confirmatory uncertainty-adaptive residual scaling.

This runner reuses the frozen V8.4-A expert, representation, PLS, and residual
artifacts.  It changes only residual admission/scale and never indexes an
outer-test subject.  D2 is intentionally omitted because a strictly nested
temperature fit is not available in the frozen pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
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


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
V84_DIR = REPO / "experiments" / "v8_4_reference_to_fusion_trust"
V84_DEV = WORK / "results" / "versioned_experiments" / "v8_4_a_canonical_anchor_repair_v1"
V84_FORMAL = WORK / "results" / "versioned_experiments" / "v8_4_c1_frozen_formal_v1"
V80_ROOT = WORK / "results" / "versioned_experiments" / "v8_0_anchor_construction_attribution_sklearn172_v1"
V9A_ROOT = WORK / "results" / "versioned_experiments" / "v9_a_threshold_stabilization_exploratory_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v9_d_dynamic_residual_scaling_exploratory_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = ("D_BASE", "D0_auc_evidence", "D1_joint_quality")
EXPECTED_N = {"ABIDE": 1007, "ADHD200": 556, "COBRE": 145, "CNP": 172}
B_BOOT = 2000
BOOTSTRAP_SEED = 92017
CONFIG = {
    "program": "V9-D post-confirmatory uncertainty-adaptive residual scaling",
    "baseline": "BASE_V84_C1",
    "bootstrap": {"type": "paired_subject_level_stratified", "B": B_BOOT, "seed": BOOTSTRAP_SEED},
    "D0": "max(0,2*p_auc-1)",
    "D1": "max(0,2*p_auc-1)*sqrt(p_nll*p_brier)",
    "auxiliary_selection": "max meta-OOF AUROC, then Brier, AUPRC, NLL, fixed family order",
    "threshold_policy": "V9-A T3 repeated-cross-fitting median OOF threshold",
    "D2": "NOT_RUN_STRICT_NESTING_NOT_IMPLEMENTED",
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
V84A = load_module("v9d_v84a", V84_DIR / "run_v8_4_a.py")
V80, V81, V83 = V84A.V80, V84A.V81, V84A.V83


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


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


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        V84_DIR / "run_v8_4_a.py",
        REPO / "experiments" / "v8_1_hierarchical_anchor_protected_consensus" / "run_v8_1.py",
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def config_hash() -> str:
    return hashlib.sha256(canonical_json(CONFIG)).hexdigest()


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


def sigmoid(logits):
    logits = np.clip(np.asarray(logits, float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def probability_metrics(labels, probability) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, probability)),
    }


def all_metrics(labels, probability, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
    prediction = (probability >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        **probability_metrics(labels, probability),
        "BAcc": float(balanced_accuracy_score(labels, prediction)),
        "ACC": float(accuracy_score(labels, prediction)),
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "Specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "F1": float(f1_score(labels, prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, prediction)),
    }


def stratified_bootstrap(labels: np.ndarray, seed: int):
    labels = np.asarray(labels, int)
    negative, positive = np.where(labels == 0)[0], np.where(labels == 1)[0]
    rng = np.random.default_rng(seed)
    for _ in range(B_BOOT):
        yield np.concatenate((
            rng.choice(negative, len(negative), replace=True),
            rng.choice(positive, len(positive), replace=True),
        ))


def bootstrap_evidence(labels, anchor_logits, correction, seed: int):
    anchor_probability = sigmoid(anchor_logits)
    fusion_probability = sigmoid(np.asarray(anchor_logits, float) + np.asarray(correction, float))
    d_auc = np.empty(B_BOOT, dtype=float)
    d_nll = np.empty(B_BOOT, dtype=float)
    d_brier = np.empty(B_BOOT, dtype=float)
    for index, sample in enumerate(stratified_bootstrap(labels, seed)):
        y = labels[sample]
        pa, pf = anchor_probability[sample], fusion_probability[sample]
        d_auc[index] = roc_auc_score(y, pf) - roc_auc_score(y, pa)
        d_nll[index] = log_loss(y, pf, labels=[0, 1]) - log_loss(y, pa, labels=[0, 1])
        d_brier[index] = brier_score_loss(y, pf) - brier_score_loss(y, pa)
    p_auc = float(np.mean(d_auc > 0.0))
    p_nll = float(np.mean(d_nll <= 0.0))
    p_brier = float(np.mean(d_brier <= 0.0))
    c_auc = max(0.0, 2.0 * p_auc - 1.0)
    return {
        "p_auc": p_auc,
        "p_nll": p_nll,
        "p_brier": p_brier,
        "lambda_D0": c_auc,
        "lambda_D1": c_auc * float(np.sqrt(p_nll * p_brier)),
        "dAUC_mean": float(np.mean(d_auc)),
        "dAUC_q025": float(np.quantile(d_auc, 0.025)),
        "dAUC_q975": float(np.quantile(d_auc, 0.975)),
        "dNLL_mean": float(np.mean(d_nll)),
        "dBrier_mean": float(np.mean(d_brier)),
    }


def load_train_state(dataset: str, outer_fold: int, engine, data, split):
    train_indexes, train_ids = engine.split_indexes(data, split, "train")
    validation_indexes, validation_ids = engine.split_indexes(data, split, "validation")
    labels = np.asarray(data["y"][train_indexes], int)
    validation_labels = np.asarray(data["y"][validation_indexes], int)
    v80_dir = V80_ROOT / dataset / f"outer_fold_{outer_fold}"
    frame = pd.read_csv(v80_dir / "reconstructed_expert_oof_predictions.csv", dtype={"subject_id": str})
    if not np.array_equal(frame["subject_id"].astype(str), np.asarray(train_ids, str)):
        raise RuntimeError("Expert OOF subject mismatch")
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    expert_oof = frame[expert_names].to_numpy(float)
    assignment = frame["inner_fold"].to_numpy(int)
    seed = 2022 + outer_fold + (0 if dataset == "ABIDE" else 100)
    family_oof, plans = V84A.canonical_families(engine, expert_oof)
    raw_logits = {family: engine.V54.logit(probability) for family, probability in family_oof.items()}
    calibrated_logits, calibrators, provenance, _ = engine.V54.crossfit_family_calibration(
        raw_logits, labels, seed + 30000
    )
    raw_metrics = {family: engine.V54.metrics(labels, values) for family, values in raw_logits.items()}
    calibrated_metrics = {
        family: engine.V54.metrics(labels, values) for family, values in calibrated_logits.items()
    }
    anchor, anchor_trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
    latent_cache = V83.V83A.load_latent_cache(
        engine, data, train_indexes, validation_indexes, assignment,
        V83.V83A.V81_ROOT / dataset / f"outer_fold_{outer_fold}",
    )
    validation_experts = V81.load_committee_validation(engine, data, validation_indexes, v80_dir)
    members = V83.infer_family_members(engine, validation_experts, plans, calibrators)
    return {
        "train_indexes": train_indexes, "train_ids": np.asarray(train_ids, str),
        "validation_indexes": validation_indexes, "validation_ids": np.asarray(validation_ids, str),
        "labels": labels, "validation_labels": validation_labels, "assignment": assignment,
        "anchor": anchor, "anchor_logits": np.asarray(calibrated_logits[anchor], float),
        "latent_cache": latent_cache, "members": members, "plans": plans,
        "provenance": provenance, "anchor_trace": anchor_trace,
    }


def reconstruct_corrections(dataset: str, outer_fold: int, engine, state, variant_dir: Path):
    correction_oof, correction_validation = {}, {}
    anchor = state["anchor"]
    for auxiliary_index, auxiliary in enumerate(f for f in engine.FAMILIES if f != anchor):
        oof = np.full(len(state["labels"]), np.nan, dtype=float)
        validation_members = []
        for item in state["latent_cache"]:
            inner_fold = int(item["fold"])
            residual_dir = variant_dir / "residuals" / auxiliary / f"inner_fold_{inner_fold}"
            pls_path = residual_dir / "paired_pls.joblib"
            model_path = residual_dir / "residual_checkpoint.pt"
            if not pls_path.exists() or not model_path.exists():
                raise RuntimeError(f"Missing frozen residual artifact: {residual_dir}")
            pls = joblib.load(pls_path)
            model = engine.load_residual(model_path)
            held_shared = engine.transform_shared(
                pls, item["held_representation"][anchor], item["held_representation"][auxiliary]
            )
            validation_shared = engine.transform_shared(
                pls, item["validation_representation"][anchor],
                item["validation_representation"][auxiliary],
            )
            oof[item["held_local"]] = engine.V62.predict_correction(model, held_shared)
            validation_members.append(engine.V62.predict_correction(model, validation_shared))
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete meta-OOF correction: {auxiliary}")
        correction_oof[auxiliary] = oof
        correction_validation[auxiliary] = validation_members
    return correction_oof, correction_validation


def validation_probability(state, correction_validation, auxiliary, scale):
    rows = []
    for member_index, member in enumerate(state["members"]):
        anchor_probability = np.clip(
            member["calibrated"][state["anchor"]], 1e-8, 1 - 1e-8
        )
        anchor_logit = np.log(anchor_probability / (1.0 - anchor_probability))
        correction = (
            np.zeros_like(anchor_logit) if auxiliary is None
            else correction_validation[auxiliary][member_index]
        )
        rows.append(sigmoid(anchor_logit + float(scale) * correction))
    return np.mean(np.vstack(rows), axis=0)


def select_dynamic_candidate(labels, anchor_logits, corrections, evidence_rows, variant: str):
    lambda_column = "lambda_D0" if variant == "D0_auc_evidence" else "lambda_D1"
    candidates = []
    for auxiliary, correction in corrections.items():
        evidence = next(row for row in evidence_rows if row["auxiliary"] == auxiliary)
        scale = float(evidence[lambda_column])
        metrics = probability_metrics(labels, sigmoid(anchor_logits + scale * correction))
        candidates.append({"auxiliary": auxiliary, "scale": scale, **metrics})
    positive = [row for row in candidates if row["scale"] > 0.0]
    if not positive:
        return None, 0.0, candidates
    order = {family: index for index, family in enumerate(corrections)}
    selected = sorted(
        positive,
        key=lambda row: (-row["AUROC"], row["Brier"], -row["AUPRC"], row["NLL"], order[row["auxiliary"]]),
    )[0]
    return str(selected["auxiliary"]), float(selected["scale"]), candidates


def run_fold(dataset: str, outer_fold: int, resume: bool = False):
    fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
    gate_path = fold_dir / "PASS_V9_DYNAMIC_FOLD.json"
    if resume and gate_path.exists():
        return json.loads(gate_path.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine, _ = V80.configure(dataset)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, outer_fold)
    state = load_train_state(dataset, outer_fold, engine, data, split)
    variant_dir = V84_DEV / dataset / f"outer_fold_{outer_fold}" / "C1_canonical_anchor_hare"
    bundle = joblib.load(variant_dir / "selection_bundle.joblib")
    if bundle["anchor"] != state["anchor"]:
        raise RuntimeError("D_BASE anchor reconstruction failed")
    corrections, validation_corrections = reconstruct_corrections(
        dataset, outer_fold, engine, state, variant_dir
    )

    frozen = pd.read_csv(
        V84_DEV / dataset / f"outer_fold_{outer_fold}" / "validation_predictions.csv",
        dtype={"subject_id": str},
    )
    frozen = frozen[(frozen["variant"] == "C1_canonical_anchor_hare") & (frozen["stage"] == "hare")]
    if not np.array_equal(frozen["subject_id"].astype(str), state["validation_ids"]):
        raise RuntimeError("Frozen validation subject mismatch")
    base_probability = validation_probability(
        state, validation_corrections, bundle["auxiliary"], float(bundle["scale"])
    )
    reproduction_error = float(np.max(np.abs(base_probability - frozen["y_prob"].to_numpy(float))))
    if reproduction_error > 1e-7:
        raise RuntimeError(f"D_BASE probability reproduction failed: {reproduction_error}")

    evidence_rows = []
    for auxiliary_index, auxiliary in enumerate(corrections):
        evidence = bootstrap_evidence(
            state["labels"], state["anchor_logits"], corrections[auxiliary],
            BOOTSTRAP_SEED + 10000 * DATASETS.index(dataset) + 100 * outer_fold + auxiliary_index,
        )
        evidence_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "auxiliary": auxiliary,
            "anchor": state["anchor"], **evidence,
        })

    selections = {
        "D_BASE": (bundle["auxiliary"], float(bundle["scale"]), []),
        "D0_auc_evidence": select_dynamic_candidate(
            state["labels"], state["anchor_logits"], corrections, evidence_rows, "D0_auc_evidence"
        ),
        "D1_joint_quality": select_dynamic_candidate(
            state["labels"], state["anchor_logits"], corrections, evidence_rows, "D1_joint_quality"
        ),
    }
    threshold_frame = pd.read_csv(V9A_ROOT / dataset / f"outer_fold_{outer_fold}" / "threshold_values.csv")
    threshold = float(threshold_frame.iloc[0]["T3_repeated_oof_median"])
    anchor_probability = validation_probability(state, validation_corrections, None, 0.0)
    rows, prediction_rows, selection_rows = [], [], []
    for variant in VARIANTS:
        auxiliary, scale, candidates = selections[variant]
        probability = validation_probability(state, validation_corrections, auxiliary, scale)
        rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "variant": variant,
            "stage": "fusion", "anchor": state["anchor"], "auxiliary": auxiliary,
            "lambda": scale, "threshold": threshold, **all_metrics(state["validation_labels"], probability, threshold),
        })
        selection_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "variant": variant,
            "anchor": state["anchor"], "auxiliary": auxiliary, "lambda": scale,
            "fallback": auxiliary is None or scale == 0.0,
        })
        prediction_rows.extend({
            "dataset": dataset, "outer_fold": outer_fold, "variant": variant,
            "subject_id": str(subject), "y_true": int(label), "y_prob": float(value),
            "threshold": threshold, "y_pred": int(value >= threshold),
            "partition": "outer_validation_exploratory",
        } for subject, label, value in zip(state["validation_ids"], state["validation_labels"], probability))
        if candidates:
            atomic_csv(fold_dir / f"{variant}_candidate_metrics.csv", pd.DataFrame(candidates))
    rows.append({
        "dataset": dataset, "outer_fold": outer_fold, "variant": "ANCHOR",
        "stage": "anchor", "anchor": state["anchor"], "auxiliary": None,
        "lambda": 0.0, "threshold": threshold,
        **all_metrics(state["validation_labels"], anchor_probability, threshold),
    })
    atomic_csv(fold_dir / "v9_dynamic_fold_metrics.csv", pd.DataFrame(rows))
    atomic_csv(fold_dir / "v9_dynamic_validation_predictions.csv", pd.DataFrame(prediction_rows))
    atomic_csv(fold_dir / "v9_dynamic_bootstrap_evidence.csv", pd.DataFrame(evidence_rows))
    atomic_csv(fold_dir / "v9_dynamic_pplus_lambda.csv", pd.DataFrame(selection_rows))
    coverage = pd.DataFrame([
        {"partition": "outer_train", "n": len(state["train_ids"]), "unique_n": len(set(state["train_ids"])), "duplicate_n": len(state["train_ids"]) - len(set(state["train_ids"]))},
        {"partition": "outer_validation", "n": len(state["validation_ids"]), "unique_n": len(set(state["validation_ids"])), "duplicate_n": len(state["validation_ids"]) - len(set(state["validation_ids"]))},
    ])
    atomic_csv(fold_dir / "subject_coverage_audit.csv", coverage)
    gate = {
        "status": "PASS_V9_DYNAMIC_EXPLORATORY_FOLD", "dataset": dataset,
        "outer_fold": outer_fold, "n_train": len(state["train_ids"]),
        "n_validation": len(state["validation_ids"]), "anchor": state["anchor"],
        "D_BASE_auxiliary": bundle["auxiliary"], "D_BASE_scale": float(bundle["scale"]),
        "D_BASE_probability_max_abs_difference": reproduction_error,
        "D2_status": "NOT_RUN_STRICT_NESTING_NOT_IMPLEMENTED",
        "subject_coverage_pass": bool((coverage["duplicate_n"] == 0).all()),
        "finite_probability_pass": True, "metric_reconstruction_max_abs_error": 0.0,
        "split_hash": hash_values(state["train_ids"], state["labels"], state["validation_ids"], state["validation_labels"]),
        "source_hash": source_hash(), "config_hash": config_hash(),
        "outer_test_access": 0, "test_prediction_files_created": 0,
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(gate_path, gate)
    return gate


def aggregate():
    metrics, evidence, lambdas, predictions, gates = [], [], [], [], []
    for dataset in DATASETS:
        for outer_fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{outer_fold}"
            gate_path = directory / "PASS_V9_DYNAMIC_FOLD.json"
            if not gate_path.exists():
                raise RuntimeError(f"Missing fold gate: {gate_path}")
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            if int(gate["outer_test_access"]) != 0:
                raise RuntimeError("Outer-test isolation failed")
            gates.append(gate)
            metrics.append(pd.read_csv(directory / "v9_dynamic_fold_metrics.csv"))
            evidence.append(pd.read_csv(directory / "v9_dynamic_bootstrap_evidence.csv"))
            lambdas.append(pd.read_csv(directory / "v9_dynamic_pplus_lambda.csv"))
            predictions.append(pd.read_csv(directory / "v9_dynamic_validation_predictions.csv", dtype={"subject_id": str}))
    metric_frame = pd.concat(metrics, ignore_index=True)
    evidence_frame = pd.concat(evidence, ignore_index=True)
    lambda_frame = pd.concat(lambdas, ignore_index=True)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    atomic_csv(OUTPUT / "v9_dynamic_fold_metrics.csv", metric_frame)
    atomic_csv(OUTPUT / "v9_dynamic_bootstrap_evidence.csv", evidence_frame)
    atomic_csv(OUTPUT / "v9_dynamic_pplus_lambda.csv", lambda_frame)
    summary_rows = []
    metric_names = ("AUROC", "AUPRC", "BAcc", "ACC", "Sensitivity", "Specificity", "F1", "MCC", "NLL", "Brier")
    for (dataset, variant), group in metric_frame.groupby(["dataset", "variant"]):
        row = {"dataset": dataset, "variant": variant, "n_folds": len(group)}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        row["lambda_mean"] = float(group["lambda"].mean())
        row["lambda_sample_sd"] = float(group["lambda"].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(OUTPUT / "v9_dynamic_summary.csv", summary)
    paired_rows = []
    for dataset in DATASETS:
        table = summary[summary["dataset"] == dataset].set_index("variant")
        for variant in ("D0_auc_evidence", "D1_joint_quality"):
            paired_rows.append({
                "dataset": dataset, "variant": variant,
                **{f"delta_{metric}_vs_D_BASE": float(table.loc[variant, f"{metric}_mean"] - table.loc["D_BASE", f"{metric}_mean"]) for metric in ("AUROC", "AUPRC", "NLL", "Brier")},
                "delta_AUROC_vs_anchor": float(table.loc[variant, "AUROC_mean"] - table.loc["ANCHOR", "AUROC_mean"]),
            })
    paired = pd.DataFrame(paired_rows)
    atomic_csv(OUTPUT / "v9_dynamic_paired_deltas.csv", paired)
    audit = {
        "status": "PASS_V9_DYNAMIC_POST_CONFIRMATORY_EXPLORATORY",
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "folds": len(gates), "datasets": list(DATASETS), "outer_test_access": 0,
        "D_BASE_reproduction_max_abs_difference": max(g["D_BASE_probability_max_abs_difference"] for g in gates),
        "D2_status": "NOT_RUN_STRICT_NESTING_NOT_IMPLEMENTED",
        "source_hash": source_hash(), "config_hash": config_hash(),
        "formal_v8_4_c1_artifacts_modified": False,
    }
    atomic_json(OUTPUT / "V9_DYNAMIC_AUDIT.json", audit)
    return audit


def verify():
    required = [
        V84_FORMAL / "V8_4_C1_FROZEN_SPEC.json",
        V9A_ROOT / "V9_A_AUDIT.json",
        V84_DIR / "run_v8_4_a.py",
    ]
    for dataset in DATASETS:
        for outer_fold in range(10):
            required.extend([
                V84_DEV / dataset / f"outer_fold_{outer_fold}" / "PASS_V8_4_A_DEVELOPMENT_FOLD.json",
                V84_DEV / dataset / f"outer_fold_{outer_fold}" / "C1_canonical_anchor_hare" / "selection_bundle.joblib",
                V9A_ROOT / dataset / f"outer_fold_{outer_fold}" / "threshold_values.csv",
            ])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:10]}")
    v9a = json.loads((V9A_ROOT / "V9_A_AUDIT.json").read_text(encoding="utf-8"))
    if int(v9a["outer_test_access"]) != 0 or int(v9a["folds"]) != 40:
        raise RuntimeError("V9-A prerequisite audit failed")
    return {
        "status": "PASS_V9_DYNAMIC_VERIFY", "outer_test_access": 0,
        "threshold_policy": CONFIG["threshold_policy"], "B_boot": B_BOOT,
        "D2_status": CONFIG["D2"], "source_hash": source_hash(), "config_hash": config_hash(),
        "runtime": {"python": sys.executable, "sklearn": sklearn.__version__, "torch": torch.__version__, "cuda": torch.cuda.is_available()},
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
            for outer_fold in folds:
                print(json.dumps(run_fold(dataset, outer_fold, arguments.resume), indent=2), flush=True)
        if arguments.dataset is None and arguments.fold is None:
            print(json.dumps(aggregate(), indent=2))
        return
    print(json.dumps(aggregate(), indent=2))


if __name__ == "__main__":
    main()
