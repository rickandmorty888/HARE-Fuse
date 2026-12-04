"""V8.1 hierarchical anchor-protected family consensus.

This development-only experiment changes exactly one conceptual stage of
V6.2.3: expert-to-family aggregation.  It compares:

H0: uniform family mean;
H1: a cross-fitted reliable expert plus one protected augmentation scalar;
H2: the cross-fitted reliable expert alone.

The downstream family calibration, anchor selection, latent residual model,
and residual guardrails are unchanged.  Outer-test rows are never indexed.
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
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = Path(__file__).resolve().parent
V80_DIR = REPO / "experiments" / "v8_0_anchor_construction_attribution"
V80_ROOT = (
    WORK / "results" / "versioned_experiments"
    / "v8_0_anchor_construction_attribution_sklearn172_v1"
)
OUTPUT = (
    WORK / "results" / "versioned_experiments"
    / "v8_1_hierarchical_anchor_protected_consensus_v1"
)
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = ("H0_uniform", "H1_protected", "H2_expert_only")
GAMMA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)

# Reuse the frozen V6.2.3 tolerances instead of introducing new constants.
EXPERT_AUROC_TOLERANCE = 0.01
EXPERT_BRIER_TOLERANCE = 0.005
SELECTION_TOLERANCE = 0.001
MINIMUM_AUROC_GAIN = 0.005
NLL_TOLERANCE = 0.002
BRIER_TOLERANCE = 0.001


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(V80_DIR)]
V80 = load_module("v81_v80", V80_DIR / "run_v8_0.py")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V80_DIR / "run_v8_0.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def metrics(labels, probability) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "BAcc_at_0_5": float(balanced_accuracy_score(labels, probability >= 0.5)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, probability)),
    }


def select_expert(matrix, labels, names):
    evidence = [metrics(labels, matrix[:, column]) for column in range(matrix.shape[1])]
    max_auroc = max(row["AUROC"] for row in evidence)
    candidates = [
        index for index, row in enumerate(evidence)
        if max_auroc - row["AUROC"] <= EXPERT_AUROC_TOLERANCE
    ]
    min_brier = min(evidence[index]["Brier"] for index in candidates)
    candidates = [
        index for index in candidates
        if evidence[index]["Brier"] - min_brier <= EXPERT_BRIER_TOLERANCE
    ]
    max_auprc = max(evidence[index]["AUPRC"] for index in candidates)
    candidates = [
        index for index in candidates
        if max_auprc - evidence[index]["AUPRC"] <= SELECTION_TOLERANCE
    ]
    min_nll = min(evidence[index]["NLL"] for index in candidates)
    candidates = [
        index for index in candidates
        if evidence[index]["NLL"] - min_nll <= SELECTION_TOLERANCE
    ]
    selected = min(candidates)  # Frozen hypothesis order is the simplicity tie-break.
    trace = []
    for index, row in enumerate(evidence):
        trace.append({
            "expert_local_index": index,
            "expert": names[index],
            **row,
            "selected": index == selected,
        })
    return selected, trace


def protected_probability(matrix, expert_index, gamma):
    anchor = matrix[:, expert_index]
    if matrix.shape[1] == 1 or gamma == 0:
        return np.asarray(anchor, float)
    rest = np.delete(matrix, expert_index, axis=1).mean(axis=1)
    return (1.0 - float(gamma)) * anchor + float(gamma) * rest


def select_gamma(matrix, labels, expert_index):
    anchor = protected_probability(matrix, expert_index, 0.0)
    anchor_metrics = metrics(labels, anchor)
    rows = []
    for gamma in GAMMA_GRID:
        probability = protected_probability(matrix, expert_index, gamma)
        row = {
            "gamma": float(gamma),
            **metrics(labels, probability),
        }
        row["AUROC_gain"] = row["AUROC"] - anchor_metrics["AUROC"]
        row["NLL_delta"] = row["NLL"] - anchor_metrics["NLL"]
        row["Brier_delta"] = row["Brier"] - anchor_metrics["Brier"]
        row["eligible"] = bool(
            gamma > 0
            and row["AUROC_gain"] >= MINIMUM_AUROC_GAIN
            and row["NLL_delta"] <= NLL_TOLERANCE
            and row["Brier_delta"] <= BRIER_TOLERANCE
        )
        rows.append(row)
    eligible = [row for row in rows if row["eligible"]]
    if eligible:
        chosen = sorted(
            eligible,
            key=lambda row: (-row["AUROC"], row["Brier"], row["NLL"], row["gamma"]),
        )[0]
    else:
        chosen = rows[0]
    for row in rows:
        row["selected"] = row["gamma"] == chosen["gamma"]
    return float(chosen["gamma"]), rows


def family_plan(matrix, labels, names, variant):
    if variant == "H0_uniform":
        return {"mode": "uniform", "expert_index": None, "gamma": None}, [], []
    expert_index, expert_trace = select_expert(matrix, labels, names)
    if variant == "H2_expert_only" or matrix.shape[1] == 1:
        gamma, gamma_trace = 0.0, []
    else:
        gamma, gamma_trace = select_gamma(matrix, labels, expert_index)
    return {
        "mode": "protected",
        "expert_index": int(expert_index),
        "expert": names[expert_index],
        "gamma": float(gamma),
    }, expert_trace, gamma_trace


def apply_plan(matrix, plan):
    if plan["mode"] == "uniform":
        return np.asarray(matrix, float).mean(axis=1)
    return protected_probability(matrix, int(plan["expert_index"]), float(plan["gamma"]))


def crossfit_family_builder(engine, expert_oof, labels, variant, seed):
    columns = V80.family_columns(engine)
    names = [item[0] for item in engine.V54.EXPERTS]
    family_oof, final_plans, trace_rows = {}, {}, []
    for family_index, (family, indexes) in enumerate(columns.items()):
        matrix = np.asarray(expert_oof[:, indexes], float)
        local_names = [names[index] for index in indexes]
        output = np.full(len(labels), np.nan)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + family_index * 101)
        for meta_fold, (fit, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
            plan, expert_trace, gamma_trace = family_plan(matrix[fit], labels[fit], local_names, variant)
            output[held] = apply_plan(matrix[held], plan)
            for row in expert_trace:
                trace_rows.append({"family": family, "scope": "meta_fold", "meta_fold": meta_fold,
                                   "trace_type": "expert", **row})
            for row in gamma_trace:
                trace_rows.append({"family": family, "scope": "meta_fold", "meta_fold": meta_fold,
                                   "trace_type": "gamma", **row})
            trace_rows.append({"family": family, "scope": "meta_fold", "meta_fold": meta_fold,
                               "trace_type": "selection", **plan})
        if not np.isfinite(output).all():
            raise RuntimeError(f"Incomplete meta-cross-fitted family evidence: {family} {variant}")
        final_plan, expert_trace, gamma_trace = family_plan(matrix, labels, local_names, variant)
        final_plans[family] = final_plan
        family_oof[family] = output
        for row in expert_trace:
            trace_rows.append({"family": family, "scope": "complete_oof", "meta_fold": -1,
                               "trace_type": "expert", **row})
        for row in gamma_trace:
            trace_rows.append({"family": family, "scope": "complete_oof", "meta_fold": -1,
                               "trace_type": "gamma", **row})
        trace_rows.append({"family": family, "scope": "complete_oof", "meta_fold": -1,
                           "trace_type": "selection", **final_plan})
    return family_oof, final_plans, trace_rows


def load_committee_validation(engine, data, validation_indexes, v80_dir):
    matrices = []
    for member in range(int(engine.V54.CONFIG["inner_folds"])):
        matrix = np.zeros((len(validation_indexes), len(engine.V54.EXPERTS)), float)
        model_dir = v80_dir / "committee_experts" / f"inner_fold_{member}"
        for column, (name, _, modality, _) in enumerate(engine.V54.EXPERTS):
            model = joblib.load(model_dir / f"{name}.joblib")
            matrix[:, column] = engine.V54.probability(model, data[modality][validation_indexes])
        matrices.append(matrix)
    return matrices


def infer_families(engine, expert_matrices, plans, calibrators):
    columns = V80.family_columns(engine)
    members = []
    for matrix in expert_matrices:
        row = {}
        for family, indexes in columns.items():
            probability = apply_plan(matrix[:, indexes], plans[family])
            raw_logit = engine.V54.logit(probability)
            calibrated_logit = engine.V54.apply_calibrator(calibrators[family], raw_logit)
            row[family] = engine.V54.sigmoid(calibrated_logit)
        members.append(row)
    return members


def build_latent_cache(
    engine, data, train_indexes, validation_indexes, labels, assignment, output_dir, seed
):
    """Refit one shared latent pipeline in the current runtime.

    H0/H1/H2 all consume this same cache.  Refit avoids loading historical
    sklearn-1.6 preprocessing objects into the unified sklearn-1.7.2 run.
    """
    cache = []
    for fold in range(int(engine.V54.CONFIG["inner_folds"])):
        fit_local = np.where(assignment != fold)[0]
        held_local = np.where(assignment == fold)[0]
        fit_global = train_indexes[fit_local]
        held_global = train_indexes[held_local]
        member_dir = output_dir / "shared_latent" / f"inner_fold_{fold}"
        member_dir.mkdir(parents=True, exist_ok=True)
        preprocessor_path = member_dir / "preprocessor.joblib"
        if preprocessor_path.exists():
            preprocessor = joblib.load(preprocessor_path)
        else:
            preprocessor = engine.V54.fit_preprocessor(data, fit_global, seed + fold)
            joblib.dump(preprocessor, preprocessor_path)
        fit_arrays = engine.V54.transform(preprocessor, data, fit_global)
        held_arrays = engine.V54.transform(preprocessor, data, held_global)
        validation_arrays = engine.V54.transform(preprocessor, data, validation_indexes)
        fit_rep, held_rep, validation_rep = {}, {}, {}
        (member_dir / "encoders").mkdir(parents=True, exist_ok=True)
        for family_index, family in enumerate(engine.FAMILIES):
            encoder_path = member_dir / "encoders" / f"{family}.pt"
            values = engine.V54.family_values(family, fit_arrays)
            if encoder_path.exists():
                encoder = engine.load_encoder(encoder_path)
            else:
                model_seed = seed + 1000 + fold * 100 + family_index
                encoder = engine.V54.make_encoder(family, values, model_seed)
                engine.V54.train_encoder(encoder, values, labels[fit_local], model_seed)
                engine.save_encoder(encoder_path, encoder, family, values.shape[1])
            fit_rep[family] = engine.V54.encode(encoder, values)
            held_rep[family] = engine.V54.encode(encoder, engine.V54.family_values(family, held_arrays))
            validation_rep[family] = engine.V54.encode(
                encoder, engine.V54.family_values(family, validation_arrays)
            )
        cache.append({
            "fold": fold,
            "fit_local": fit_local,
            "held_local": held_local,
            "fit_representation": fit_rep,
            "held_representation": held_rep,
            "validation_representation": validation_rep,
        })
    return cache


def fit_residual_stage(engine, labels, anchor, anchor_logits, cache, output_dir, seed):
    correction_oof, correction_validation, candidate_rows = {}, {}, []
    for auxiliary in (family for family in engine.FAMILIES if family != anchor):
        oof = np.full(len(labels), np.nan, dtype=np.float32)
        member_validation = []
        for item in cache:
            fold = int(item["fold"])
            fit, held = item["fit_local"], item["held_local"]
            pair_dir = output_dir / "residuals" / auxiliary / f"inner_fold_{fold}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            pls, shared_fit, shared_held = engine.V62.paired_shared_features(
                item["fit_representation"][anchor], item["held_representation"][anchor],
                item["fit_representation"][auxiliary], item["held_representation"][auxiliary],
            )
            shared_validation = engine.transform_shared(
                pls,
                item["validation_representation"][anchor],
                item["validation_representation"][auxiliary],
            )
            model, _ = engine.AUDIT.train_residual(
                shared_fit,
                labels[fit],
                anchor_logits[fit],
                seed + 1000 * (fold + 1),
                float(engine.LOCK["bound"]),
                float(engine.LOCK["correction_penalty"]),
            )
            oof[held] = engine.V62.predict_correction(model, shared_held)
            member_validation.append(engine.V62.predict_correction(model, shared_validation))
            joblib.dump(pls, pair_dir / "paired_pls.joblib")
            engine.save_residual(pair_dir / "residual_checkpoint.pt", model, shared_fit.shape[1])
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete residual OOF: {auxiliary}")
        correction_oof[auxiliary] = oof
        correction_validation[auxiliary] = member_validation
        selected, _ = engine.V62.select_scale(labels, anchor_logits, oof)
        saturation = float(np.mean(np.abs(oof) >= 0.95 * float(engine.LOCK["bound"])))
        anchor_metrics = engine.V62.metrics(labels, anchor_logits)
        row = {
            "auxiliary": auxiliary,
            "selected_scale": float(selected["scale"]),
            "AUROC": float(selected["AUROC"]),
            "AUPRC": float(selected["AUPRC"]),
            "BAcc_at_0_5": float(selected["BAcc_at_0_5"]),
            "NLL": float(selected["NLL"]),
            "Brier": float(selected["Brier"]),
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
    eligible = candidates[candidates.all_guardrails]
    if len(eligible):
        chosen = eligible.sort_values(
            ["AUROC", "Brier", "saturation_ratio"], ascending=[False, True, True]
        ).iloc[0]
        auxiliary = str(chosen.auxiliary)
        scale = float(chosen.selected_scale)
        fallback = False
        final_oof_logits = anchor_logits + scale * correction_oof[auxiliary]
    else:
        auxiliary, scale, fallback = None, 0.0, True
        final_oof_logits = np.asarray(anchor_logits, float).copy()
    return {
        "auxiliary": auxiliary,
        "scale": scale,
        "fallback": fallback,
        "final_oof_logits": final_oof_logits,
        "validation_corrections": correction_validation,
        "candidates": candidates,
    }


def run_fold(dataset: str, fold: int, resume=False):
    engine, historical_root = V80.configure(dataset)
    old_dir = historical_root / dataset / f"outer_fold_{fold}"
    v80_dir = V80_ROOT / dataset / f"outer_fold_{fold}"
    output_dir = OUTPUT / dataset / f"outer_fold_{fold}"
    gate = output_dir / "PASS_V8_1_DEVELOPMENT_FOLD.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    if not (v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json").exists():
        raise RuntimeError(f"Missing V8.0 prerequisite: {v80_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed = 2022 + fold + (0 if dataset == "ABIDE" else 100)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, fold)
    train_indexes, train_ids = engine.split_indexes(data, split, "train")
    validation_indexes, validation_ids = engine.split_indexes(data, split, "validation")
    labels = np.asarray(data["y"][train_indexes], int)
    validation_labels = np.asarray(data["y"][validation_indexes], int)
    frame = pd.read_csv(v80_dir / "reconstructed_expert_oof_predictions.csv", dtype={"subject_id": str})
    if not np.array_equal(frame.subject_id.astype(str), np.asarray(train_ids, str)):
        raise RuntimeError("V8.0 expert OOF subject mismatch")
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    expert_oof = frame[expert_names].to_numpy(float)
    assignment = frame.inner_fold.to_numpy(int)
    validation_experts = load_committee_validation(engine, data, validation_indexes, v80_dir)
    latent_cache = build_latent_cache(
        engine, data, train_indexes, validation_indexes, labels, assignment, output_dir, seed
    )

    prediction_rows, metric_rows, plan_rows, regret_rows = [], [], [], []
    for variant_index, variant in enumerate(VARIANTS):
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        family_oof, plans, trace = crossfit_family_builder(
            engine, expert_oof, labels, variant, seed + variant_index * 10000
        )
        calibration_seed = seed + 30000 + variant_index * 10000
        raw_logits = {
            family: engine.V54.logit(values) for family, values in family_oof.items()
        }
        calibrated_logits, calibrators, provenance, _ = (
            engine.V54.crossfit_family_calibration(raw_logits, labels, calibration_seed)
        )
        raw_metrics = {
            family: engine.V54.metrics(labels, values) for family, values in raw_logits.items()
        }
        calibrated_metrics = {
            family: engine.V54.metrics(labels, values)
            for family, values in calibrated_logits.items()
        }
        anchor, anchor_trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
        member_families = infer_families(engine, validation_experts, plans, calibrators)
        anchor_logits = np.asarray(calibrated_logits[anchor], float)
        residual = fit_residual_stage(
            engine, labels, anchor, anchor_logits, latent_cache, variant_dir, seed + variant_index * 10000
        )
        validation_member_probability = []
        for member, family_values in enumerate(member_families):
            member_anchor_logit = engine.V54.logit(family_values[anchor])
            correction = (
                np.zeros(len(validation_labels))
                if residual["auxiliary"] is None
                else residual["validation_corrections"][residual["auxiliary"]][member]
            )
            validation_member_probability.append(
                engine.V54.sigmoid(member_anchor_logit + residual["scale"] * correction)
            )
        anchor_probability = np.mean(
            np.vstack([member[anchor] for member in member_families]), axis=0
        )
        final_probability = np.mean(np.vstack(validation_member_probability), axis=0)

        for stage, probability in (("anchor", anchor_probability), ("hare", final_probability)):
            row = {"dataset": dataset, "outer_fold": fold, "variant": variant, "stage": stage,
                   **metrics(validation_labels, probability)}
            metric_rows.append(row)
            prediction_rows.extend({
                "dataset": dataset,
                "outer_fold": fold,
                "variant": variant,
                "stage": stage,
                "subject_id": str(subject),
                "y_true": int(label),
                "y_prob": float(value),
                "partition": "outer_validation_development",
            } for subject, label, value in zip(validation_ids, validation_labels, probability))
        columns = V80.family_columns(engine)
        for family, indexes in columns.items():
            family_probability = np.mean(
                np.vstack([member[family] for member in member_families]), axis=0
            )
            plan = plans[family]
            if plan["mode"] == "uniform":
                selected_probability = max(
                    (np.mean(np.vstack([matrix[:, index] for matrix in validation_experts]), axis=0)
                     for index in indexes),
                    key=lambda values: roc_auc_score(validation_labels, values),
                )
                selected_expert = "posthoc_oracle_for_regret_only"
            else:
                global_index = indexes[int(plan["expert_index"])]
                selected_probability = np.mean(
                    np.vstack([matrix[:, global_index] for matrix in validation_experts]), axis=0
                )
                selected_expert = plan["expert"]
            selected_auc = float(roc_auc_score(validation_labels, selected_probability))
            family_auc = float(roc_auc_score(validation_labels, family_probability))
            regret_rows.append({
                "dataset": dataset,
                "outer_fold": fold,
                "variant": variant,
                "family": family,
                "selected_expert": selected_expert,
                "selected_expert_AUROC": selected_auc,
                "family_AUROC": family_auc,
                "family_regret": selected_auc - family_auc,
                "regret_reference": (
                    "posthoc_validation_oracle_only" if plan["mode"] == "uniform"
                    else "training_selected_expert"
                ),
            })
            plan_rows.append({
                "dataset": dataset,
                "outer_fold": fold,
                "variant": variant,
                "family": family,
                "selected_family_anchor": anchor,
                "selected_auxiliary": residual["auxiliary"],
                "selected_residual_scale": residual["scale"],
                "residual_fallback": residual["fallback"],
                **plan,
            })
        pd.DataFrame(trace).to_csv(variant_dir / "protected_family_selection_trace.csv", index=False)
        pd.DataFrame(anchor_trace).to_csv(variant_dir / "family_anchor_selection_trace.csv", index=False)
        pd.DataFrame(provenance).to_csv(variant_dir / "calibration_provenance.csv", index=False)
        residual["candidates"].to_csv(variant_dir / "residual_candidate_metrics.csv", index=False)
        joblib.dump({"plans": plans, "calibrators": calibrators, "anchor": anchor,
                     "auxiliary": residual["auxiliary"], "scale": residual["scale"]},
                    variant_dir / "selection_bundle.joblib")

    pd.DataFrame(prediction_rows).to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "validation_metrics.csv", index=False)
    pd.DataFrame(plan_rows).to_csv(output_dir / "family_plans.csv", index=False)
    pd.DataFrame(regret_rows).to_csv(output_dir / "family_regret.csv", index=False)
    payload = {
        "status": "PASS_V8_1_DEVELOPMENT_FOLD",
        "dataset": dataset,
        "outer_fold": fold,
        "n_train": int(len(train_indexes)),
        "n_validation": int(len(validation_indexes)),
        "outer_test_access": 0,
        "variants": list(VARIANTS),
        "gamma_grid": list(GAMMA_GRID),
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": float(time.perf_counter() - started),
        "output_dir": str(output_dir),
    }
    atomic_json(gate, payload)
    return payload


def aggregate():
    metrics_parts, plan_parts, regret_parts = [], [], []
    for dataset in DATASETS:
        for fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{fold}"
            gate = directory / "PASS_V8_1_DEVELOPMENT_FOLD.json"
            if not gate.exists():
                raise RuntimeError(f"Missing V8.1 fold: {dataset} {fold}")
            payload = json.loads(gate.read_text(encoding="utf-8"))
            if payload["outer_test_access"] != 0:
                raise RuntimeError(f"Outer-test access detected: {dataset} {fold}")
            metrics_parts.append(pd.read_csv(directory / "validation_metrics.csv"))
            plan_parts.append(pd.read_csv(directory / "family_plans.csv"))
            regret_parts.append(pd.read_csv(directory / "family_regret.csv"))
    metric_frame = pd.concat(metrics_parts, ignore_index=True)
    plan_frame = pd.concat(plan_parts, ignore_index=True)
    regret_frame = pd.concat(regret_parts, ignore_index=True)
    metric_frame.to_csv(OUTPUT / "fold_level_validation_metrics.csv", index=False)
    plan_frame.to_csv(OUTPUT / "family_plans_all_folds.csv", index=False)
    regret_frame.to_csv(OUTPUT / "family_regret_all_folds.csv", index=False)
    summary = []
    for keys, group in metric_frame.groupby(["dataset", "variant", "stage"], sort=False):
        row = {"dataset": keys[0], "variant": keys[1], "stage": keys[2], "n_folds": len(group)}
        for metric in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier"):
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUTPUT / "mean_sample_sd_validation_metrics.csv", index=False)
    regret_summary = []
    for keys, group in regret_frame.groupby(["dataset", "variant", "family"], sort=False):
        regret_summary.append({
            "dataset": keys[0],
            "variant": keys[1],
            "family": keys[2],
            "family_regret_mean": float(group.family_regret.mean()),
            "family_regret_sample_sd": float(group.family_regret.std(ddof=1)),
            "nonpositive_regret_folds": int(np.sum(group.family_regret <= 0)),
            "positive_regret_folds": int(np.sum(group.family_regret > 0)),
        })
    pd.DataFrame(regret_summary).to_csv(OUTPUT / "family_regret_summary.csv", index=False)
    payload = {
        "status": "PASS_V8_1_HIERARCHICAL_ANCHOR_PROTECTED_CONSENSUS",
        "datasets": list(DATASETS),
        "folds": 40,
        "outer_test_access": 0,
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(OUTPUT / "PASS_V8_1_FOUR_DATASET_DEVELOPMENT.json", payload)
    return payload


def verify():
    missing = []
    for dataset in DATASETS:
        _, historical_root = V80.configure(dataset)
        for fold in range(10):
            old_dir = historical_root / dataset / f"outer_fold_{fold}"
            v80_dir = V80_ROOT / dataset / f"outer_fold_{fold}"
            required = (
                old_dir / "PASS_PHASE_A.json",
                old_dir / "members" / "inner_fold_0" / "preprocessor.joblib",
                v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json",
                v80_dir / "reconstructed_expert_oof_predictions.csv",
            )
            missing.extend(str(path) for path in required if not path.exists())
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:8]}")
    return {
        "status": "PASS_V8_1_PREREQUISITE_VERIFY",
        "outer_test_access": 0,
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "fold", "all", "aggregate"), default="verify")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--fold", type=int, choices=range(10))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.mode == "verify":
        print(json.dumps(verify(), indent=2))
        return
    if arguments.mode == "fold":
        if arguments.dataset is None or arguments.fold is None:
            parser.error("--mode fold requires --dataset and --fold")
        print(json.dumps(run_fold(arguments.dataset, arguments.fold, arguments.resume), indent=2))
        return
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
