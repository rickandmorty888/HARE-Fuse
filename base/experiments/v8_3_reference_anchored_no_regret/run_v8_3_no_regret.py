"""V8.3 Reference-Anchored No-Regret HARE.

Development-only, four-arm controlled experiment:

V0: current raw-uniform static family and current residual admission;
V1: predefined Basic_FCExpert reference, one-SE gamma, current residual;
V2: predefined Basic_FCExpert reference, one-SE gamma and one-SE lambda;
V3: Basic_FCExpert-only static family with residual disabled.

Experts, non-static family builders, family calibration, anchor selection,
latent representations, PLS, residual MLP, folds, and seeds are frozen. The
outer-test partition is never requested or indexed.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = Path(__file__).resolve().parent
V83A_DIR = REPO / "experiments" / "v8_3_a_calibrated_static_reference"
V83A_ROOT = (
    WORK / "results" / "versioned_experiments"
    / "v8_3_a_calibrated_static_reference_v1"
)
V80_ROOT = (
    WORK / "results" / "versioned_experiments"
    / "v8_0_anchor_construction_attribution_sklearn172_v1"
)
OUTPUT = (
    WORK / "results" / "versioned_experiments"
    / "v8_3_reference_anchored_no_regret_v1"
)
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = (
    "V0_current",
    "V1_reference_one_se_gamma",
    "V2_reference_one_se_gamma_lambda",
    "V3_basic_only_no_residual",
)
REFERENCE_EXPERT = "Basic_FCExpert"
STATIC_FAMILY = "static_fc"
GAMMA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
BOOTSTRAP_REPLICATES = 1000
POOLED_BOOTSTRAP_REPLICATES = 10000


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(V83A_DIR)]
V83A = load_module("v83nr_v83a", V83A_DIR / "run_v8_3_a.py")
V81 = V83A.V81
V80 = V83A.V80


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V83A_DIR / "run_v8_3_a.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def metrics(labels, probability):
    return V83A.metrics(labels, probability)


def auc_standard_error(labels, probability, seed, replicates=BOOTSTRAP_REPLICATES):
    labels = np.asarray(labels, int)
    probability = np.asarray(probability, float)
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(replicates)):
        index = rng.integers(0, len(labels), size=len(labels))
        sampled = labels[index]
        if np.unique(sampled).size != 2:
            continue
        values.append(roc_auc_score(sampled, probability[index]))
    if len(values) < int(replicates) * 0.9:
        raise RuntimeError(f"Insufficient valid AUROC bootstraps: {len(values)}")
    return float(np.std(values, ddof=1)), len(values)


def select_gamma_one_se(engine, calibrated_logits, labels, seed):
    rows = []
    for gamma in GAMMA_GRID:
        probability = engine.V54.sigmoid(V83A.apply_static_logits(
            engine, calibrated_logits, "A2_basic_reference", gamma
        ))
        rows.append({"gamma": float(gamma), **metrics(labels, probability)})
    point_best = sorted(rows, key=lambda row: (-row["AUROC"], row["gamma"]))[0]
    best_probability = engine.V54.sigmoid(V83A.apply_static_logits(
        engine, calibrated_logits, "A2_basic_reference", point_best["gamma"]
    ))
    se, valid = auc_standard_error(labels, best_probability, seed)
    threshold = float(point_best["AUROC"] - se)
    near_best = [row for row in rows if row["AUROC"] >= threshold]
    selected = min(near_best, key=lambda row: row["gamma"])
    for row in rows:
        row["point_best"] = row["gamma"] == point_best["gamma"]
        row["best_AUROC_SE"] = se
        row["one_se_threshold"] = threshold
        row["within_one_se"] = row["AUROC"] >= threshold
        row["selected"] = row["gamma"] == selected["gamma"]
        row["bootstrap_valid_replicates"] = valid
    return float(selected["gamma"]), rows


def crossfit_reference_static(engine, matrix, labels, seed):
    output = np.full(len(labels), np.nan, dtype=float)
    trace = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for meta_fold, (fit, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        calibrators = V83A.fit_expert_calibrators(
            engine, matrix[fit], labels[fit], seed + 1000 + meta_fold * 100
        )
        fit_logits = V83A.calibrated_expert_logits(engine, matrix[fit], calibrators)
        held_logits = V83A.calibrated_expert_logits(engine, matrix[held], calibrators)
        gamma, rows = select_gamma_one_se(
            engine, fit_logits, labels[fit], seed + 5000 + meta_fold
        )
        output[held] = engine.V54.sigmoid(V83A.apply_static_logits(
            engine, held_logits, "A2_basic_reference", gamma
        ))
        trace.extend({
            "scope": "meta_fold", "meta_fold": meta_fold,
            "trace_type": "gamma", "fit_n": int(len(fit)),
            "held_n": int(len(held)), "held_labels_used_for_fit": False, **row,
        } for row in rows)
    if not np.isfinite(output).all():
        raise RuntimeError("Incomplete one-SE static OOF evidence")
    calibrators = V83A.fit_expert_calibrators(engine, matrix, labels, seed + 9000)
    complete_logits = V83A.calibrated_expert_logits(engine, matrix, calibrators)
    gamma, rows = select_gamma_one_se(engine, complete_logits, labels, seed + 14000)
    trace.extend({
        "scope": "complete_oof", "meta_fold": -1,
        "trace_type": "gamma", "fit_n": int(len(labels)),
        "held_n": 0, "held_labels_used_for_fit": False, **row,
    } for row in rows)
    return output, {
        "mode": "A2_basic_reference",
        "gamma": gamma,
        "calibrators": calibrators,
        "gamma_selection": "one_standard_error_minimum_complexity",
    }, trace


def build_families(engine, expert_oof, labels, variant, seed):
    columns = V80.family_columns(engine)
    names = [item[0] for item in engine.V54.EXPERTS]
    static_indexes = columns[STATIC_FAMILY]
    static_names = [names[index] for index in static_indexes]
    if not static_names or static_names[0] != REFERENCE_EXPERT:
        raise RuntimeError(f"Reference contract failed: {static_names}")
    family_oof = {
        family: np.asarray(expert_oof[:, indexes], float).mean(axis=1)
        for family, indexes in columns.items()
    }
    plans = {
        family: {"mode": "raw_probability_uniform", "gamma": None, "calibrators": None}
        for family in columns
    }
    trace = []
    if variant == "V0_current":
        pass
    elif variant == "V3_basic_only_no_residual":
        family_oof[STATIC_FAMILY] = np.asarray(expert_oof[:, static_indexes[0]], float)
        plans[STATIC_FAMILY] = {
            "mode": "raw_basic_only", "gamma": 0.0, "calibrators": None,
            "gamma_selection": "disabled_control",
        }
    else:
        family_oof[STATIC_FAMILY], plans[STATIC_FAMILY], trace = (
            crossfit_reference_static(
                engine, np.asarray(expert_oof[:, static_indexes], float), labels, seed
            )
        )
    return family_oof, plans, trace


def infer_family_members(engine, expert_matrices, plans, family_calibrators):
    columns = V80.family_columns(engine)
    members = []
    for matrix in expert_matrices:
        raw = {}
        for family, indexes in columns.items():
            values = np.asarray(matrix[:, indexes], float)
            plan = plans[family]
            if family != STATIC_FAMILY or plan["mode"] == "raw_probability_uniform":
                probability = values.mean(axis=1)
            elif plan["mode"] == "raw_basic_only":
                probability = values[:, 0]
            else:
                logits = V83A.calibrated_expert_logits(engine, values, plan["calibrators"])
                probability = engine.V54.sigmoid(V83A.apply_static_logits(
                    engine, logits, "A2_basic_reference", plan["gamma"]
                ))
            raw[family] = probability
        calibrated = {
            family: engine.V54.sigmoid(engine.V54.apply_calibrator(
                family_calibrators[family], engine.V54.logit(probability)
            ))
            for family, probability in raw.items()
        }
        members.append({"raw": raw, "calibrated": calibrated})
    return members


def train_residual_corrections(engine, labels, anchor, anchor_logits, cache, output_dir, seed):
    correction_oof, correction_validation = {}, {}
    diagnostics = []
    for auxiliary_index, auxiliary in enumerate(
        family for family in engine.FAMILIES if family != anchor
    ):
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
                pls, item["validation_representation"][anchor],
                item["validation_representation"][auxiliary],
            )
            model, _ = engine.AUDIT.train_residual(
                shared_fit, labels[fit], anchor_logits[fit],
                seed + 1000 * (fold + 1), float(engine.LOCK["bound"]),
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
        saturation = float(np.mean(np.abs(oof) >= 0.95 * float(engine.LOCK["bound"])))
        rows = []
        for scale in engine.V62.CONFIG["scale_grid"]:
            probability = engine.V54.sigmoid(anchor_logits + float(scale) * oof)
            rows.append({"scale": float(scale), **metrics(labels, probability)})
        point_best = sorted(rows, key=lambda row: (-row["AUROC"], row["scale"]))[0]
        best_probability = engine.V54.sigmoid(
            anchor_logits + point_best["scale"] * oof
        )
        se, valid = auc_standard_error(
            labels, best_probability, seed + 30000 + auxiliary_index
        )
        threshold = float(point_best["AUROC"] - se)
        near_best = [row for row in rows if row["AUROC"] >= threshold]
        selected = min(near_best, key=lambda row: row["scale"])
        if selected["scale"] > 0 and saturation > float(engine.LOCK["maximum_saturation_ratio"]):
            selected = next(row for row in rows if row["scale"] == 0.0)
            saturation_fallback = True
        else:
            saturation_fallback = False
        for row in rows:
            diagnostics.append({
                "auxiliary": auxiliary,
                **row,
                "point_best": row["scale"] == point_best["scale"],
                "best_AUROC_SE": se,
                "one_se_threshold": threshold,
                "within_one_se": row["AUROC"] >= threshold,
                "selected": row["scale"] == selected["scale"],
                "bootstrap_valid_replicates": valid,
                "correction_saturation_ratio": saturation,
                "saturation_fallback": saturation_fallback,
            })
    return correction_oof, correction_validation, pd.DataFrame(diagnostics)


def fit_residual_one_se(engine, labels, anchor, anchor_logits, cache, output_dir, seed):
    correction_oof, correction_validation, diagnostics = train_residual_corrections(
        engine, labels, anchor, anchor_logits, cache, output_dir, seed
    )
    selected_rows = diagnostics[diagnostics.selected].copy()
    selected_rows = selected_rows.sort_values(
        ["AUROC", "scale", "Brier"], ascending=[False, True, True]
    )
    chosen = selected_rows.iloc[0]
    auxiliary = str(chosen.auxiliary) if float(chosen.scale) > 0 else None
    scale = float(chosen.scale) if auxiliary is not None else 0.0
    fallback = auxiliary is None
    final = (
        np.asarray(anchor_logits, float).copy() if fallback
        else anchor_logits + scale * correction_oof[auxiliary]
    )
    return {
        "auxiliary": auxiliary,
        "scale": scale,
        "fallback": fallback,
        "final_oof_logits": final,
        "validation_corrections": correction_validation,
        "candidates": diagnostics,
    }


def disabled_residual(anchor_logits, validation_size):
    return {
        "auxiliary": None,
        "scale": 0.0,
        "fallback": True,
        "final_oof_logits": np.asarray(anchor_logits, float).copy(),
        "validation_corrections": {},
        "candidates": pd.DataFrame([{
            "auxiliary": "DISABLED_CONTROL", "scale": 0.0,
            "selected": True, "selection_rule": "residual_disabled",
        }]),
    }


def run_fold(dataset: str, fold: int, resume=False):
    engine, _ = V80.configure(dataset)
    v80_dir = V80_ROOT / dataset / f"outer_fold_{fold}"
    v83a_dir = V83A_ROOT / dataset / f"outer_fold_{fold}"
    output_dir = OUTPUT / dataset / f"outer_fold_{fold}"
    gate = output_dir / "PASS_V8_3_NO_REGRET_DEVELOPMENT_FOLD.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    for prerequisite in (
        v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json",
        v83a_dir / "PASS_V8_3_A_DEVELOPMENT_FOLD.json",
        v80_dir / "reconstructed_expert_oof_predictions.csv",
    ):
        if not prerequisite.exists():
            raise RuntimeError(f"Missing prerequisite: {prerequisite}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed = 2022 + fold + (0 if dataset == "ABIDE" else 100)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, fold)
    train_indexes, train_ids = engine.split_indexes(data, split, "train")
    validation_indexes, validation_ids = engine.split_indexes(data, split, "validation")
    labels = np.asarray(data["y"][train_indexes], int)
    validation_labels = np.asarray(data["y"][validation_indexes], int)
    frame = pd.read_csv(
        v80_dir / "reconstructed_expert_oof_predictions.csv", dtype={"subject_id": str}
    )
    if not np.array_equal(frame.subject_id.astype(str), np.asarray(train_ids, str)):
        raise RuntimeError("Expert OOF subject mismatch")
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    expert_oof = frame[expert_names].to_numpy(float)
    assignment = frame.inner_fold.to_numpy(int)
    validation_experts = V81.load_committee_validation(
        engine, data, validation_indexes, v80_dir
    )
    latent_cache = V83A.load_latent_cache(
        engine, data, train_indexes, validation_indexes, assignment,
        V83A.V81_ROOT / dataset / f"outer_fold_{fold}",
    )

    prediction_rows, metric_rows, plan_rows = [], [], []
    for variant in VARIANTS:
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        family_oof, plans, gamma_trace = build_families(
            engine, expert_oof, labels, variant, seed + 17000
        )
        raw_logits = {
            family: engine.V54.logit(probability)
            for family, probability in family_oof.items()
        }
        calibrated_logits, family_calibrators, provenance, _ = (
            engine.V54.crossfit_family_calibration(raw_logits, labels, seed + 30000)
        )
        raw_metrics = {
            family: engine.V54.metrics(labels, values)
            for family, values in raw_logits.items()
        }
        calibrated_metrics = {
            family: engine.V54.metrics(labels, values)
            for family, values in calibrated_logits.items()
        }
        anchor, anchor_trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
        members = infer_family_members(
            engine, validation_experts, plans, family_calibrators
        )
        anchor_logits = np.asarray(calibrated_logits[anchor], float)
        if variant == "V2_reference_one_se_gamma_lambda":
            residual = fit_residual_one_se(
                engine, labels, anchor, anchor_logits, latent_cache, variant_dir, seed
            )
            residual_rule = "one_standard_error_minimum_complexity"
        elif variant == "V3_basic_only_no_residual":
            residual = disabled_residual(anchor_logits, len(validation_labels))
            residual_rule = "disabled_control"
        else:
            residual = V81.fit_residual_stage(
                engine, labels, anchor, anchor_logits, latent_cache, variant_dir, seed
            )
            residual_rule = "frozen_v8_1_guardrails"
        raw_static = np.mean(np.vstack([
            member["raw"][STATIC_FAMILY] for member in members
        ]), axis=0)
        calibrated_static = np.mean(np.vstack([
            member["calibrated"][STATIC_FAMILY] for member in members
        ]), axis=0)
        anchor_probability = np.mean(np.vstack([
            member["calibrated"][anchor] for member in members
        ]), axis=0)
        final_members = []
        for member_index, member in enumerate(members):
            member_anchor_logit = engine.V54.logit(member["calibrated"][anchor])
            correction = (
                np.zeros(len(validation_labels)) if residual["auxiliary"] is None
                else residual["validation_corrections"][residual["auxiliary"]][member_index]
            )
            final_members.append(engine.V54.sigmoid(
                member_anchor_logit + residual["scale"] * correction
            ))
        final_probability = np.mean(np.vstack(final_members), axis=0)
        for stage, probability in (
            ("static_builder_raw", raw_static),
            ("static_family_calibrated", calibrated_static),
            ("anchor", anchor_probability),
            ("hare", final_probability),
        ):
            metric_rows.append({
                "dataset": dataset, "outer_fold": fold, "variant": variant,
                "stage": stage, **metrics(validation_labels, probability),
            })
            prediction_rows.extend({
                "dataset": dataset, "outer_fold": fold, "variant": variant,
                "stage": stage, "subject_id": str(subject), "y_true": int(label),
                "y_prob": float(value), "partition": "outer_validation_development",
            } for subject, label, value in zip(
                validation_ids, validation_labels, probability
            ))
        plan_rows.append({
            "dataset": dataset, "outer_fold": fold, "variant": variant,
            "static_mode": plans[STATIC_FAMILY]["mode"],
            "selected_gamma": plans[STATIC_FAMILY]["gamma"],
            "gamma_selection_rule": plans[STATIC_FAMILY].get("gamma_selection", "none"),
            "selected_family_anchor": anchor,
            "selected_auxiliary": residual["auxiliary"],
            "selected_residual_scale": residual["scale"],
            "residual_selection_rule": residual_rule,
            "residual_fallback": residual["fallback"],
        })
        pd.DataFrame(gamma_trace).to_csv(
            variant_dir / "one_se_gamma_trace.csv", index=False
        )
        pd.DataFrame(anchor_trace).to_csv(
            variant_dir / "family_anchor_selection_trace.csv", index=False
        )
        pd.DataFrame(provenance).to_csv(
            variant_dir / "family_calibration_provenance.csv", index=False
        )
        residual["candidates"].to_csv(
            variant_dir / "residual_selection_trace.csv", index=False
        )
        joblib.dump({
            "static_plan": plans[STATIC_FAMILY],
            "family_calibrators": family_calibrators,
            "anchor": anchor,
            "auxiliary": residual["auxiliary"],
            "scale": residual["scale"],
            "residual_selection_rule": residual_rule,
        }, variant_dir / "selection_bundle.joblib")

    predictions = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(metric_rows)
    plans_frame = pd.DataFrame(plan_rows)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
    plans_frame.to_csv(output_dir / "plans.csv", index=False)

    historical = pd.read_csv(
        v83a_dir / "validation_predictions.csv", dtype={"subject_id": str}
    )
    exact_rows = []
    for stage in ("anchor", "hare"):
        old = historical[
            (historical.variant == "A0_raw_uniform") & (historical.stage == stage)
        ].sort_values("subject_id")
        new = predictions[
            (predictions.variant == "V0_current") & (predictions.stage == stage)
        ].sort_values("subject_id")
        if not np.array_equal(old.subject_id.to_numpy(), new.subject_id.to_numpy()):
            raise RuntimeError(f"V0 subject mismatch: {stage}")
        difference = float(np.max(np.abs(old.y_prob.to_numpy() - new.y_prob.to_numpy())))
        exact_rows.append({"stage": stage, "max_abs_probability_difference": difference})
        if difference > 1e-7:
            raise RuntimeError(f"V0 reproduction failed {stage}: {difference}")
    pd.DataFrame(exact_rows).to_csv(output_dir / "v0_reproduction.csv", index=False)
    payload = {
        "status": "PASS_V8_3_NO_REGRET_DEVELOPMENT_FOLD",
        "dataset": dataset, "outer_fold": fold,
        "n_train": int(len(train_indexes)), "n_validation": int(len(validation_indexes)),
        "outer_test_access": 0, "variants": list(VARIANTS),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "v0_reproduction_max_abs_difference": float(max(
            row["max_abs_probability_difference"] for row in exact_rows
        )),
        "source_hash": source_hash(), "python_executable": sys.executable,
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": float(time.perf_counter() - started),
        "output_dir": str(output_dir),
    }
    atomic_json(gate, payload)
    return payload


def paired_bootstrap_delta(labels, candidate, baseline, seed, replicates=POOLED_BOOTSTRAP_REPLICATES):
    labels = np.asarray(labels, int)
    candidate = np.asarray(candidate, float)
    baseline = np.asarray(baseline, float)
    point = float(roc_auc_score(labels, candidate) - roc_auc_score(labels, baseline))
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(replicates)):
        index = rng.integers(0, len(labels), size=len(labels))
        if np.unique(labels[index]).size != 2:
            continue
        values.append(
            roc_auc_score(labels[index], candidate[index])
            - roc_auc_score(labels[index], baseline[index])
        )
    values = np.asarray(values, float)
    return {
        "delta_AUROC": point,
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "bootstrap_nonpositive_probability": float(np.mean(values <= 0)),
        "valid_replicates": int(len(values)),
    }


def aggregate():
    metric_parts, prediction_parts, plan_parts = [], [], []
    reproduction_max = 0.0
    for dataset in DATASETS:
        for fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{fold}"
            gate = directory / "PASS_V8_3_NO_REGRET_DEVELOPMENT_FOLD.json"
            if not gate.exists():
                raise RuntimeError(f"Missing V8.3 fold: {dataset} {fold}")
            payload = json.loads(gate.read_text(encoding="utf-8"))
            if payload["outer_test_access"] != 0:
                raise RuntimeError(f"Outer-test access detected: {dataset} {fold}")
            reproduction_max = max(
                reproduction_max, payload["v0_reproduction_max_abs_difference"]
            )
            metric_parts.append(pd.read_csv(directory / "validation_metrics.csv"))
            prediction_parts.append(pd.read_csv(
                directory / "validation_predictions.csv", dtype={"subject_id": str}
            ))
            plan_parts.append(pd.read_csv(directory / "plans.csv"))
    fold_metrics = pd.concat(metric_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    plans = pd.concat(plan_parts, ignore_index=True)
    fold_metrics.to_csv(OUTPUT / "fold_level_validation_metrics.csv", index=False)
    predictions.to_csv(OUTPUT / "validation_predictions_all_folds.csv", index=False)
    plans.to_csv(OUTPUT / "plans_all_folds.csv", index=False)

    summary_rows = []
    for keys, group in fold_metrics.groupby(["dataset", "variant", "stage"], sort=False):
        row = {"dataset": keys[0], "variant": keys[1], "stage": keys[2],
               "n_folds": int(len(group))}
        for name in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier"):
            row[f"{name}_mean"] = float(group[name].mean())
            row[f"{name}_sample_sd"] = float(group[name].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "mean_sample_sd_validation_metrics.csv", index=False)

    pooled_rows, bootstrap_rows = [], []
    for dataset in DATASETS:
        subset = predictions[(predictions.dataset == dataset) & (predictions.stage == "hare")]
        baseline = subset[subset.variant == "V0_current"].sort_values("subject_id")
        if baseline.subject_id.duplicated().any():
            raise RuntimeError(f"Pooled development subject duplication: {dataset}")
        for variant_index, variant in enumerate(VARIANTS):
            candidate = subset[subset.variant == variant].sort_values("subject_id")
            if not np.array_equal(candidate.subject_id.to_numpy(), baseline.subject_id.to_numpy()):
                raise RuntimeError(f"Pooled subject mismatch: {dataset} {variant}")
            pooled_rows.append({
                "dataset": dataset, "variant": variant, "stage": "hare",
                "n_subjects": int(len(candidate)),
                **metrics(candidate.y_true.to_numpy(), candidate.y_prob.to_numpy()),
            })
            if variant != "V0_current":
                bootstrap_rows.append({
                    "dataset": dataset, "variant": variant,
                    **paired_bootstrap_delta(
                        candidate.y_true.to_numpy(), candidate.y_prob.to_numpy(),
                        baseline.y_prob.to_numpy(), 88000 + variant_index * 1000 + DATASETS.index(dataset),
                    ),
                })
    pd.DataFrame(pooled_rows).to_csv(
        OUTPUT / "pooled_development_metrics.csv", index=False
    )
    pd.DataFrame(bootstrap_rows).to_csv(
        OUTPUT / "paired_subject_bootstrap_deltas.csv", index=False
    )

    hare = summary[summary.stage == "hare"]
    baseline = hare[hare.variant == "V0_current"].set_index("dataset")
    candidate = hare[hare.variant == "V2_reference_one_se_gamma_lambda"].set_index("dataset")
    auc_delta = candidate.AUROC_mean - baseline.AUROC_mean
    nll_delta = candidate.NLL_mean - baseline.NLL_mean
    brier_delta = candidate.Brier_mean - baseline.Brier_mean
    macro_delta = float(auc_delta.mean())
    no_regret = bool((auc_delta >= -0.003).all())
    calibration_ok = bool(nll_delta.mean() <= 0 and brier_delta.mean() <= 0)

    v80_summary = pd.read_csv(V80_ROOT / "mean_sample_sd_validation_metrics.csv")
    basic = v80_summary[
        v80_summary.variant == "S1_hare_basic_fc_committee"
    ].set_index("dataset")
    strong_datasets = ("ABIDE", "COBRE", "CNP")
    strong_protection = {
        dataset: bool(
            candidate.loc[dataset, "AUROC_mean"]
            >= basic.loc[dataset, "AUROC_mean"] - 0.005
        )
        for dataset in strong_datasets
    }
    promotion = bool(
        no_regret and macro_delta > 0.005 and calibration_ok
        and all(strong_protection.values())
    )
    payload = {
        "status": "PASS_V8_3_REFERENCE_ANCHORED_NO_REGRET_DEVELOPMENT",
        "promotion": "PROMOTE_V2" if promotion else "DO_NOT_PROMOTE_V2",
        "datasets": list(DATASETS), "folds": 40, "outer_test_access": 0,
        "v0_reproduction_max_abs_difference": reproduction_max,
        "v2_AUROC_delta_vs_v0": {key: float(value) for key, value in auc_delta.items()},
        "v2_macro_AUROC_delta_vs_v0": macro_delta,
        "no_dataset_AUROC_regret_below_minus_0_003": no_regret,
        "macro_NLL_and_Brier_not_worse": calibration_ok,
        "strong_predictor_protection": strong_protection,
        "source_hash": source_hash(), "sklearn_version": sklearn.__version__,
    }
    atomic_json(
        OUTPUT / "PASS_V8_3_REFERENCE_ANCHORED_NO_REGRET_DEVELOPMENT.json", payload
    )
    return payload


def verify():
    missing = []
    for dataset in DATASETS:
        for fold in range(10):
            for path in (
                V80_ROOT / dataset / f"outer_fold_{fold}" / "PASS_V8_0_DEVELOPMENT_FOLD.json",
                V83A_ROOT / dataset / f"outer_fold_{fold}" / "PASS_V8_3_A_DEVELOPMENT_FOLD.json",
                V83A.V81_ROOT / dataset / f"outer_fold_{fold}" / "shared_latent"
                / "inner_fold_0" / "preprocessor.joblib",
            ):
                if not path.exists():
                    missing.append(str(path))
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:8]}")
    return {
        "status": "PASS_V8_3_NO_REGRET_PREREQUISITE_VERIFY",
        "outer_test_access": 0, "source_hash": source_hash(),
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
