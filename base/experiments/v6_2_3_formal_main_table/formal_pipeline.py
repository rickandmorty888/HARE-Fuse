"""Formal V6.2.3 cross-fitted ensemble pipeline.

Phase A fits five inner pipelines on each outer-training partition, freezes
the train-OOF branch and validation-only threshold, and never indexes the
outer test partition. Phase B loads those frozen members in a fresh process
and accesses the outer test partition exactly once.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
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
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(str(_SOURCE_ROOT))
HERE = Path(__file__).resolve().parent
V62_DIR = ROOT / "experiments" / "v6_2_shared_interaction_residual"
V54_DIR = ROOT / "experiments" / "v5_4_1_validation_hpo"
OUTPUT_ROOT = Path(
    str(_WORK_ROOT / 'results/versioned_experiments/v6_2_3_formal_main_table')
)
LOCK_PATH = V62_DIR / "frozen_common_config.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(V54_DIR), str(V62_DIR)]
AUDIT = load_module("v623_bound_audit", V62_DIR / "run_bound_regularization_audit.py")
V62, V54 = AUDIT.V62, AUDIT.V54
CONFIG = AUDIT.CONFIG
FAMILIES = tuple(AUDIT.FAMILIES)
DEVICE = AUDIT.DEVICE
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    paths = [
        Path(__file__), LOCK_PATH, V62_DIR / "backbone.py",
        V62_DIR / "run_bound_regularization_audit.py",
        V62_DIR / "run_train_only_smoke.py", V54_DIR / "engine.py",
    ]
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_probability(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64), 1e-8, 1.0 - 1e-8)


def binary_metrics(labels: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=int)
    probability = normalize_probability(probability)
    prediction = (probability >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "BAcc": float(balanced_accuracy_score(labels, prediction)),
        "ACC": float(accuracy_score(labels, prediction)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "Precision": float(precision_score(labels, prediction, zero_division=0)),
        "NPV": float(npv),
        "F1": float(f1_score(labels, prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, prediction)),
        "Brier": float(brier_score_loss(labels, probability)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def select_validation_threshold(labels: np.ndarray, probability: np.ndarray):
    probability = normalize_probability(probability)
    candidates = np.unique(np.concatenate((probability, [0.0, 0.5, 1.0])))
    rows = []
    for threshold in candidates:
        prediction = (probability >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "BAcc": float(balanced_accuracy_score(labels, prediction)),
            "F1": float(f1_score(labels, prediction, zero_division=0)),
        })
    best = max(row["BAcc"] for row in rows)
    eligible = [row for row in rows if abs(row["BAcc"] - best) <= 1e-12]
    selected = min(eligible, key=lambda row: (abs(row["threshold"] - 0.5), -row["threshold"]))
    return float(selected["threshold"]), rows


def split_indexes(data: dict, split: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    lookup = {V54.normalize_id(value): index for index, value in enumerate(data["subject_id"])}
    ids = split[name].subject_id.astype(str).map(V54.normalize_id).to_numpy()
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"Duplicate {name} IDs")
    missing = [value for value in ids if value not in lookup]
    if missing:
        raise RuntimeError(f"Missing {name} IDs: {missing[:5]}")
    return np.asarray([lookup[value] for value in ids], dtype=int), ids.astype(str)


def combine_shared(
    ca: np.ndarray,
    cb: np.ndarray,
    auxiliary_private: np.ndarray | None = None,
) -> np.ndarray:
    blocks = [ca, cb, ca * cb, np.abs(ca - cb)]
    if auxiliary_private is not None:
        blocks.append(auxiliary_private)
    return np.column_stack(blocks).astype(np.float32)


def auxiliary_orthogonal_residual(pls, auxiliary: np.ndarray) -> np.ndarray:
    rotations = np.asarray(pls.y_rotations_, dtype=np.float64)
    basis, _ = np.linalg.qr(rotations, mode="reduced")
    values = np.asarray(auxiliary, dtype=np.float64)
    explained = (values @ basis) @ basis.T
    return (values - explained).astype(np.float32)


def transform_shared(pls, anchor: np.ndarray, auxiliary: np.ndarray) -> np.ndarray:
    ca, cb = pls.transform(anchor, auxiliary)
    return combine_shared(ca, cb, auxiliary_orthogonal_residual(pls, auxiliary))


def save_encoder(path: Path, model, family: str, input_dim: int) -> None:
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "family": family,
        "input_dim": int(input_dim),
        "embedding_dim": int(V54.CONFIG["embedding_dim"]),
    }, path)


def load_encoder(path: Path):
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    model = V54.make_encoder(payload["family"], np.zeros((2, payload["input_dim"]), dtype=np.float32), 0)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def save_residual(path: Path, model, input_dim: int) -> None:
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "input_dim": int(input_dim),
        "hidden_dim": int(CONFIG["residual_hidden_dim"]),
        "bound": float(LOCK["bound"]),
        "dropout": float(CONFIG["residual_dropout"]),
    }, path)


def load_residual(path: Path):
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    model = AUDIT.BACKBONE.SharedInteractionResidual(
        payload["input_dim"], payload["hidden_dim"], payload["bound"], payload["dropout"]
    ).to(DEVICE)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def verify_frozen_lock() -> dict:
    source = Path(LOCK["source_lock"])
    payload = json.loads(source.read_text(encoding="utf-8"))
    selected = payload["selected_common_config"]
    expected = ("B0p35_R1p00", 0.35, 1.0)
    actual = (selected["config_id"], float(selected["bound"]), float(selected["correction_penalty"]))
    if actual != expected:
        raise RuntimeError(f"Frozen common config mismatch: {actual}")
    if payload["outer_validation_access"] or payload["outer_test_access"]:
        raise RuntimeError("Frozen source lock accessed held-out data")
    return {"path": str(source), "sha256": sha256(source)}


def member_predictions(data: dict, indexes: np.ndarray, member_dir: Path, calibrators: dict,
                       anchor: str, auxiliary: str | None, scale: float) -> dict:
    expert_probability = np.zeros((len(indexes), len(V54.EXPERTS)), dtype=np.float32)
    for column, (name, _, modality, _) in enumerate(V54.EXPERTS):
        model = joblib.load(member_dir / "experts" / f"{name}.joblib")
        expert_probability[:, column] = V54.probability(model, data[modality][indexes])
    raw = V54.aggregate_family_scores(expert_probability)
    anchor_logit = V54.apply_calibrator(calibrators[anchor], raw[anchor])
    correction = np.zeros(len(indexes), dtype=np.float32)
    if auxiliary is not None and scale > 0:
        preprocessor = joblib.load(member_dir / "preprocessor.joblib")
        arrays = V54.transform(preprocessor, data, indexes)
        anchor_encoder = load_encoder(member_dir / "encoders" / f"{anchor}.pt")
        auxiliary_encoder = load_encoder(member_dir / "encoders" / f"{auxiliary}.pt")
        anchor_rep = V54.encode(anchor_encoder, V54.family_values(anchor, arrays))
        auxiliary_rep = V54.encode(auxiliary_encoder, V54.family_values(auxiliary, arrays))
        pair_dir = member_dir / "residuals" / auxiliary
        pls = joblib.load(pair_dir / "paired_pls.joblib")
        residual = load_residual(pair_dir / "residual_checkpoint.pt")
        correction = V62.predict_correction(residual, transform_shared(pls, anchor_rep, auxiliary_rep))
    final_logit = anchor_logit + float(scale) * correction
    return {
        "expert_probability": expert_probability,
        "anchor_logit": np.asarray(anchor_logit),
        "correction": np.asarray(correction),
        "final_probability": V54.sigmoid(final_logit),
    }


def run_phase_a(dataset: str, outer_fold: int, resume: bool = False) -> dict:
    output_dir = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}"
    pass_path = output_dir / "PASS_PHASE_A.json"
    if resume and pass_path.exists():
        payload = json.loads(pass_path.read_text(encoding="utf-8"))
        if payload.get("source_hash") == source_hash():
            return payload
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    lock_provenance = verify_frozen_lock()
    seed = int(CONFIG["fixed_seed"]) + outer_fold + (0 if dataset == "ABIDE" else 100)
    set_seed(seed)
    data = V54.load_views(dataset)
    split = V54.split_8_1_1(dataset, outer_fold)
    train_indexes, train_ids = split_indexes(data, split, "train")
    validation_indexes, validation_ids = split_indexes(data, split, "validation")
    labels = np.asarray(data["y"][train_indexes], dtype=int)
    validation_labels = np.asarray(data["y"][validation_indexes], dtype=int)
    assignment = np.full(len(labels), -1, dtype=int)
    splitter = StratifiedKFold(int(V54.CONFIG["inner_folds"]), shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        assignment[held] = fold
    if np.any(assignment < 0):
        raise RuntimeError("Incomplete inner assignment")

    expert_oof = np.full((len(labels), len(V54.EXPERTS)), np.nan, dtype=np.float32)
    cache, provenance, histories = [], [], []
    for fold in range(int(V54.CONFIG["inner_folds"])):
        member_dir = output_dir / "members" / f"inner_fold_{fold}"
        (member_dir / "experts").mkdir(parents=True, exist_ok=True)
        (member_dir / "encoders").mkdir(parents=True, exist_ok=True)
        fit_local = np.where(assignment != fold)[0]
        held_local = np.where(assignment == fold)[0]
        fit_global, held_global = train_indexes[fit_local], train_indexes[held_local]
        fit_probability = np.zeros((len(fit_local), len(V54.EXPERTS)), dtype=np.float32)
        held_probability = np.zeros((len(held_local), len(V54.EXPERTS)), dtype=np.float32)
        validation_probability = np.zeros((len(validation_indexes), len(V54.EXPERTS)), dtype=np.float32)
        for column, (name, family, modality, specification) in enumerate(V54.EXPERTS):
            parameters = dict(specification)
            parameters["seed"] = seed + fold * 100 + column
            model = V54.create_expert(**parameters)
            model.fit(data[modality], data["y"], fit_global, held_global)
            fit_probability[:, column] = V54.probability(model, data[modality][fit_global])
            held_probability[:, column] = V54.probability(model, data[modality][held_global])
            validation_probability[:, column] = V54.probability(model, data[modality][validation_indexes])
            joblib.dump(model, member_dir / "experts" / f"{name}.joblib")
            provenance.append({"stage": "expert", "inner_fold": fold, "expert": name,
                               "family": family, "fit_n": len(fit_local), "held_n": len(held_local),
                               "preprocessing_scope": "inner_fit_only"})
        expert_oof[held_local] = held_probability
        preprocessor = V54.fit_preprocessor(data, fit_global, seed + fold)
        joblib.dump(preprocessor, member_dir / "preprocessor.joblib")
        fit_arrays = V54.transform(preprocessor, data, fit_global)
        held_arrays = V54.transform(preprocessor, data, held_global)
        validation_arrays = V54.transform(preprocessor, data, validation_indexes)
        fit_rep, held_rep, validation_rep = {}, {}, {}
        for family_index, family in enumerate(FAMILIES):
            model_seed = seed + 1000 + fold * 100 + family_index
            values = V54.family_values(family, fit_arrays)
            encoder = V54.make_encoder(family, values, model_seed)
            history = V54.train_encoder(encoder, values, labels[fit_local], model_seed)
            histories.extend({"stage": "encoder", "inner_fold": fold, "family": family, **row} for row in history)
            fit_rep[family] = V54.encode(encoder, values)
            held_rep[family] = V54.encode(encoder, V54.family_values(family, held_arrays))
            validation_rep[family] = V54.encode(encoder, V54.family_values(family, validation_arrays))
            save_encoder(member_dir / "encoders" / f"{family}.pt", encoder, family, values.shape[1])
        cache.append({
            "fold": fold, "fit_local": fit_local, "held_local": held_local,
            "fit_representation": fit_rep, "held_representation": held_rep,
            "validation_representation": validation_rep,
            "validation_raw_family_logits": V54.aggregate_family_scores(validation_probability),
        })
        pd.DataFrame(validation_probability, columns=[item[0] for item in V54.EXPERTS]).assign(
            subject_id=validation_ids, y_true=validation_labels
        ).to_csv(member_dir / "validation_expert_predictions.csv", index=False)

    if not np.isfinite(expert_oof).all():
        raise RuntimeError("Incomplete expert OOF predictions")
    raw_logits = V54.aggregate_family_scores(expert_oof)
    calibrated, calibrators, calibration_provenance, _ = V54.crossfit_family_calibration(raw_logits, labels, seed)
    joblib.dump(calibrators, output_dir / "family_calibrators.joblib")
    raw_metrics = {family: V54.metrics(labels, raw_logits[family]) for family in FAMILIES}
    calibrated_metrics = {family: V54.metrics(labels, calibrated[family]) for family in FAMILIES}
    anchor, selection_trace = V54.select_anchor(raw_metrics, calibrated_metrics)
    anchor_logits = np.asarray(calibrated[anchor], dtype=np.float64)
    anchor_metrics = V62.metrics(labels, anchor_logits)

    correction_oof, correction_validation, candidate_rows = {}, {}, []
    for auxiliary in (family for family in FAMILIES if family != anchor):
        oof = np.full(len(labels), np.nan, dtype=np.float32)
        member_validation = []
        for item in cache:
            fold = int(item["fold"])
            fit, held = item["fit_local"], item["held_local"]
            member_dir = output_dir / "members" / f"inner_fold_{fold}"
            pair_dir = member_dir / "residuals" / auxiliary
            pair_dir.mkdir(parents=True, exist_ok=True)
            pls, shared_fit, shared_held = V62.paired_shared_features(
                item["fit_representation"][anchor], item["held_representation"][anchor],
                item["fit_representation"][auxiliary], item["held_representation"][auxiliary],
            )
            shared_validation = transform_shared(
                pls, item["validation_representation"][anchor], item["validation_representation"][auxiliary]
            )
            model, history = AUDIT.train_residual(
                shared_fit, labels[fit], anchor_logits[fit], seed + 1000 * (fold + 1),
                float(LOCK["bound"]), float(LOCK["correction_penalty"]),
            )
            oof[held] = V62.predict_correction(model, shared_held)
            member_validation.append(V62.predict_correction(model, shared_validation))
            histories.extend({"stage": "residual", "inner_fold": fold, "auxiliary": auxiliary, **row} for row in history)
            joblib.dump(pls, pair_dir / "paired_pls.joblib")
            save_residual(pair_dir / "residual_checkpoint.pt", model, shared_fit.shape[1])
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete OOF correction for {auxiliary}")
        correction_oof[auxiliary] = oof
        correction_validation[auxiliary] = member_validation
        selected, _ = V62.select_scale(labels, anchor_logits, oof)
        saturation = float(np.mean(np.abs(oof) >= 0.95 * float(LOCK["bound"])))
        row = {
            "dataset": dataset, "outer_fold": outer_fold, "anchor": anchor,
            "auxiliary": auxiliary, "selected_scale": float(selected["scale"]),
            "AUROC": float(selected["AUROC"]), "AUPRC": float(selected["AUPRC"]),
            "BAcc_at_0_5": float(selected["BAcc_at_0_5"]), "NLL": float(selected["NLL"]),
            "Brier": float(selected["Brier"]),
            "AUROC_gain": float(selected["AUROC"] - anchor_metrics["AUROC"]),
            "NLL_delta": float(selected["NLL"] - anchor_metrics["NLL"]),
            "Brier_delta": float(selected["Brier"] - anchor_metrics["Brier"]),
            "correction_mean_abs": float(np.mean(np.abs(oof))),
            "correction_p95_abs": float(np.quantile(np.abs(oof), 0.95)),
            "correction_saturation_ratio": saturation,
        }
        row["discrimination_guardrail"] = row["AUROC_gain"] >= float(LOCK["minimum_auroc_gain"])
        row["calibration_guardrail"] = row["NLL_delta"] <= float(LOCK["nll_tolerance"]) and row["Brier_delta"] <= float(LOCK["brier_tolerance"])
        row["saturation_guardrail"] = saturation <= float(LOCK["maximum_saturation_ratio"])
        row["all_guardrails"] = bool(row["discrimination_guardrail"] and row["calibration_guardrail"] and row["saturation_guardrail"] and row["selected_scale"] > 0)
        candidate_rows.append(row)

    candidates = pd.DataFrame(candidate_rows)
    eligible = candidates[candidates.all_guardrails]
    if len(eligible):
        chosen = eligible.sort_values(["AUROC", "Brier", "correction_saturation_ratio"], ascending=[False, True, True]).iloc[0]
        auxiliary, scale, fallback = str(chosen.auxiliary), float(chosen.selected_scale), False
        final_oof_logits = anchor_logits + scale * correction_oof[auxiliary]
    else:
        auxiliary, scale, fallback = None, 0.0, True
        final_oof_logits = anchor_logits.copy()
    final_oof_metrics = V62.metrics(labels, final_oof_logits)

    validation_member_probability = []
    for item in cache:
        raw = item["validation_raw_family_logits"]
        member_anchor = V54.apply_calibrator(calibrators[anchor], raw[anchor])
        member_correction = np.zeros(len(validation_labels)) if auxiliary is None else correction_validation[auxiliary][item["fold"]]
        validation_member_probability.append(V54.sigmoid(member_anchor + scale * member_correction))
    validation_probability = np.mean(np.vstack(validation_member_probability), axis=0)
    threshold, threshold_rows = select_validation_threshold(validation_labels, validation_probability)
    validation_metrics = binary_metrics(validation_labels, validation_probability, threshold)

    oof_frame = pd.DataFrame({"subject_id": train_ids, "y_true": labels, "inner_fold": assignment,
                              "anchor_logit": anchor_logits, "final_logit": final_oof_logits,
                              "p_anchor": V54.sigmoid(anchor_logits), "p_final": V54.sigmoid(final_oof_logits)})
    for name, values in correction_oof.items():
        oof_frame[f"delta_{name}"] = values
    oof_frame.to_csv(output_dir / "train_oof_predictions.csv", index=False)
    pd.DataFrame({"subject_id": validation_ids, "y_true": validation_labels,
                  "y_prob": validation_probability, "y_pred": (validation_probability >= threshold).astype(int),
                  "threshold": threshold}).to_csv(output_dir / "validation_predictions.csv", index=False)
    candidates.to_csv(output_dir / "candidate_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output_dir / "validation_threshold_candidates.csv", index=False)
    pd.DataFrame(histories).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(provenance + calibration_provenance).to_csv(output_dir / "preprocessing_provenance.csv", index=False)
    pd.DataFrame(selection_trace).to_csv(output_dir / "anchor_selection_trace.csv", index=False)
    pd.DataFrame({"subject_id": train_ids, "inner_fold": assignment}).to_csv(output_dir / "oof_fold_manifest.csv", index=False)
    atomic_json(output_dir / "validation_metrics.json", validation_metrics)

    selection_lock = {
        "status": "LOCKED_PHASE_A", "dataset": dataset, "outer_fold": outer_fold,
        "method": "V6.2.3 cross-fitted shared-interaction residual ensemble",
        "inference_members": 5, "anchor": anchor, "auxiliary": auxiliary,
        "selected_scale": scale, "fallback": fallback, "threshold": threshold,
        "threshold_rule": "maximize validation BAcc; ties closest to 0.5; then larger",
        "train_oof_selection_only": True, "validation_threshold_only": True,
        "outer_test_access": 0, "source_hash": source_hash(),
        "frozen_common_lock": lock_provenance,
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "validation_ids_sha256": hashlib.sha256("\n".join(validation_ids).encode()).hexdigest(),
        "anchor_metrics": anchor_metrics, "final_oof_metrics": final_oof_metrics,
        "validation_metrics": validation_metrics,
    }
    atomic_json(output_dir / "PHASE_A_SELECTION_LOCK.json", selection_lock)

    # Reload validation from disk to prove that the serialized ensemble closes.
    reload_calibrators = joblib.load(output_dir / "family_calibrators.joblib")
    reload_members = [member_predictions(data, validation_indexes, output_dir / "members" / f"inner_fold_{fold}",
                                         reload_calibrators, anchor, auxiliary, scale)["final_probability"]
                      for fold in range(int(V54.CONFIG["inner_folds"]))]
    reload_probability = np.mean(np.vstack(reload_members), axis=0)
    reload_difference = float(np.max(np.abs(reload_probability - validation_probability)))
    if reload_difference > 1e-7:
        raise RuntimeError(f"Validation reload mismatch: {reload_difference}")
    reload_audit = {"status": "PASS", "fresh_components_reload": True,
                    "max_probability_difference": reload_difference, "tolerance": 1e-7}
    atomic_json(output_dir / "phase_a_reload_audit.json", reload_audit)
    payload = {
        "status": "PASS_V6_2_3_FORMAL_PHASE_A_FOLD", "dataset": dataset, "outer_fold": outer_fold,
        "n_train": len(train_indexes), "n_validation": len(validation_indexes),
        "n_test_locked": len(split["test"]), "anchor": anchor, "auxiliary": auxiliary,
        "selected_scale": scale, "fallback": fallback, "threshold": threshold,
        "outer_test_access": 0, "reload": reload_audit, "source_hash": source_hash(),
        "runtime_seconds": time.time() - started, "output_dir": str(output_dir),
    }
    atomic_json(pass_path, payload)
    return payload


def run_phase_b(dataset: str, outer_fold: int, unlock_manifest: Path, resume: bool = False) -> dict:
    output_dir = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}"
    pass_path = output_dir / "PASS_PHASE_B.json"
    if resume and pass_path.exists():
        return json.loads(pass_path.read_text(encoding="utf-8"))
    unlock = json.loads(unlock_manifest.read_text(encoding="utf-8"))
    if unlock.get("status") != "UNLOCKED_ALL_20_PHASE_A":
        raise RuntimeError("Global outer-test unlock is absent")
    phase_a_path = output_dir / "PASS_PHASE_A.json"
    lock_path = output_dir / "PHASE_A_SELECTION_LOCK.json"
    if not phase_a_path.exists() or not lock_path.exists():
        raise RuntimeError("Missing Phase A lock")
    expected = unlock["fold_locks"].get(f"{dataset}:{outer_fold}")
    if expected != sha256(lock_path):
        raise RuntimeError("Phase A lock hash mismatch")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    data = V54.load_views(dataset)
    split = V54.split_8_1_1(dataset, outer_fold)
    test_indexes, test_ids = split_indexes(data, split, "test")
    labels = np.asarray(data["y"][test_indexes], dtype=int)
    calibrators = joblib.load(output_dir / "family_calibrators.joblib")
    members = [member_predictions(data, test_indexes, output_dir / "members" / f"inner_fold_{fold}",
                                  calibrators, lock["anchor"], lock["auxiliary"], lock["selected_scale"])
               for fold in range(int(V54.CONFIG["inner_folds"]))]
    probability_matrix = np.vstack([item["final_probability"] for item in members])
    probability = np.mean(probability_matrix, axis=0)
    threshold = float(lock["threshold"])
    prediction = (probability >= threshold).astype(int)
    frame = pd.DataFrame({"subject_id": test_ids, "y_true": labels, "y_prob": probability,
                          "y_pred": prediction, "threshold": threshold, "dataset": dataset,
                          "outer_fold": outer_fold})
    for fold in range(probability_matrix.shape[0]):
        frame[f"member_{fold}_probability"] = probability_matrix[fold]
    frame.to_csv(output_dir / "test_predictions.csv", index=False)
    metrics = binary_metrics(labels, probability, threshold)
    atomic_json(output_dir / "test_metrics.json", metrics)
    rebuilt = binary_metrics(frame.y_true.to_numpy(), frame.y_prob.to_numpy(), threshold)
    differences = {key: abs(float(metrics[key]) - float(rebuilt[key])) for key in metrics if key not in ("TP", "FP", "TN", "FN")}
    reconstruction = {"status": "PASS", "max_metric_difference": max(differences.values(), default=0.0),
                      "prediction_disagreement": int(np.sum(prediction != frame.y_pred.to_numpy())),
                      "n_test": len(frame)}
    if reconstruction["max_metric_difference"] > 1e-12 or reconstruction["prediction_disagreement"]:
        raise RuntimeError(f"Metric reconstruction failed: {reconstruction}")
    atomic_json(output_dir / "metric_reconstruction_audit.json", reconstruction)
    payload = {"status": "PASS_V6_2_3_FORMAL_PHASE_B_FOLD", "dataset": dataset,
               "outer_fold": outer_fold, "n_test": len(test_indexes), "test_access_count": 1,
               "test_used_for_selection": False, "threshold_source": "outer_validation_only",
               "fresh_process": True, "metric_reconstruction": "PASS", "metrics": metrics,
               "output_dir": str(output_dir)}
    atomic_json(pass_path, payload)
    return payload
