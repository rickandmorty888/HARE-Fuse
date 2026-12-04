"""V8.3-A: calibrated static-family reference experiment.

Development only. This experiment changes only the static-FC family builder:

A0: raw-probability uniform mean (the V8.1 H0 control);
A1: expert-wise cross-fitted calibration followed by a uniform logit mean;
A2: a predefined Basic_FCExpert reference plus a scalar augmentation gamma.

All non-static family builders, family calibration, family-anchor selection,
latent residual fitting, and residual guardrails are inherited unchanged from
V8.1. Outer-test rows are never requested or indexed.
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
from sklearn.model_selection import StratifiedKFold


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = Path(__file__).resolve().parent
V81_DIR = REPO / "experiments" / "v8_1_hierarchical_anchor_protected_consensus"
V81_ROOT = (
    WORK / "results" / "versioned_experiments"
    / "v8_1_hierarchical_anchor_protected_consensus_v1"
)
OUTPUT = (
    WORK / "results" / "versioned_experiments"
    / "v8_3_a_calibrated_static_reference_v1"
)
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = (
    "A0_raw_uniform",
    "A1_calibrated_logit_uniform",
    "A2_basic_reference",
)
STATIC_FAMILY = "static_fc"
REFERENCE_EXPERT = "Basic_FCExpert"
GAMMA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)

# Reuse the frozen V8.1 admission contract. No new performance thresholds.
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


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(V81_DIR)]
V81 = load_module("v83a_v81", V81_DIR / "run_v8_1.py")
V80 = V81.V80


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V81_DIR / "run_v8_1.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def metrics(labels, probability) -> dict[str, float]:
    return V81.metrics(labels, probability)


def calibrated_expert_logits(engine, matrix, calibrators):
    output = np.zeros_like(np.asarray(matrix, float))
    for column, calibrator in enumerate(calibrators):
        raw_logit = engine.V54.logit(matrix[:, column])
        output[:, column] = engine.V54.apply_calibrator(calibrator, raw_logit)
    return output


def fit_expert_calibrators(engine, matrix, labels, seed):
    models = []
    for column in range(matrix.shape[1]):
        models.append(engine.V54.fit_calibrator(
            engine.V54.logit(matrix[:, column]), labels, seed + column
        ))
    return models


def apply_static_logits(engine, calibrated_logits, variant, gamma):
    if variant == "A1_calibrated_logit_uniform":
        return np.asarray(calibrated_logits, float).mean(axis=1)
    if variant != "A2_basic_reference":
        raise ValueError(variant)
    reference = calibrated_logits[:, 0]
    other = calibrated_logits[:, 1:].mean(axis=1)
    return (1.0 - float(gamma)) * reference + float(gamma) * other


def select_gamma(engine, calibrated_logits, labels):
    baseline_probability = engine.V54.sigmoid(calibrated_logits[:, 0])
    baseline = metrics(labels, baseline_probability)
    rows = []
    for gamma in GAMMA_GRID:
        probability = engine.V54.sigmoid(
            apply_static_logits(engine, calibrated_logits, "A2_basic_reference", gamma)
        )
        row = {"gamma": float(gamma), **metrics(labels, probability)}
        row["AUROC_gain"] = row["AUROC"] - baseline["AUROC"]
        row["NLL_delta"] = row["NLL"] - baseline["NLL"]
        row["Brier_delta"] = row["Brier"] - baseline["Brier"]
        row["eligible"] = bool(
            gamma > 0
            and row["AUROC_gain"] >= MINIMUM_AUROC_GAIN
            and row["NLL_delta"] <= NLL_TOLERANCE
            and row["Brier_delta"] <= BRIER_TOLERANCE
        )
        rows.append(row)
    eligible = [row for row in rows if row["eligible"]]
    chosen = (
        sorted(
            eligible,
            key=lambda row: (-row["AUROC"], row["Brier"], row["NLL"], row["gamma"]),
        )[0]
        if eligible else rows[0]
    )
    for row in rows:
        row["selected"] = row["gamma"] == chosen["gamma"]
    return float(chosen["gamma"]), rows


def crossfit_static_builder(engine, matrix, labels, variant, seed):
    if variant == "A0_raw_uniform":
        return (
            np.asarray(matrix, float).mean(axis=1),
            {"mode": "raw_probability_uniform", "gamma": None, "calibrators": None},
            [{"scope": "complete_oof", "trace_type": "selection",
              "mode": "raw_probability_uniform", "gamma": np.nan}],
        )

    output = np.full(len(labels), np.nan, dtype=float)
    trace = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for meta_fold, (fit, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        calibrators = fit_expert_calibrators(
            engine, matrix[fit], labels[fit], seed + 1000 + meta_fold * 100
        )
        fit_logits = calibrated_expert_logits(engine, matrix[fit], calibrators)
        held_logits = calibrated_expert_logits(engine, matrix[held], calibrators)
        if variant == "A1_calibrated_logit_uniform":
            gamma, gamma_rows = None, []
        else:
            gamma, gamma_rows = select_gamma(engine, fit_logits, labels[fit])
        output[held] = engine.V54.sigmoid(
            apply_static_logits(engine, held_logits, variant, gamma)
        )
        for row in gamma_rows:
            trace.append({"scope": "meta_fold", "meta_fold": meta_fold,
                          "trace_type": "gamma", **row})
        trace.append({
            "scope": "meta_fold",
            "meta_fold": meta_fold,
            "trace_type": "selection",
            "mode": variant,
            "gamma": np.nan if gamma is None else gamma,
            "fit_n": int(len(fit)),
            "held_n": int(len(held)),
            "held_labels_used_for_fit": False,
        })
    if not np.isfinite(output).all():
        raise RuntimeError(f"Incomplete meta-cross-fitted static evidence: {variant}")

    final_calibrators = fit_expert_calibrators(engine, matrix, labels, seed + 9000)
    complete_logits = calibrated_expert_logits(engine, matrix, final_calibrators)
    if variant == "A1_calibrated_logit_uniform":
        final_gamma, gamma_rows = None, []
    else:
        final_gamma, gamma_rows = select_gamma(engine, complete_logits, labels)
    for row in gamma_rows:
        trace.append({"scope": "complete_oof", "meta_fold": -1,
                      "trace_type": "gamma", **row})
    trace.append({
        "scope": "complete_oof",
        "meta_fold": -1,
        "trace_type": "selection",
        "mode": variant,
        "gamma": np.nan if final_gamma is None else final_gamma,
        "fit_n": int(len(labels)),
        "held_n": 0,
        "held_labels_used_for_fit": False,
    })
    return output, {
        "mode": variant,
        "gamma": final_gamma,
        "calibrators": final_calibrators,
    }, trace


def build_families(engine, expert_oof, labels, variant, seed):
    columns = V80.family_columns(engine)
    names = [item[0] for item in engine.V54.EXPERTS]
    static_indexes = columns[STATIC_FAMILY]
    static_names = [names[index] for index in static_indexes]
    if not static_names or static_names[0] != REFERENCE_EXPERT:
        raise RuntimeError(
            f"Static reference contract failed: expected first expert {REFERENCE_EXPERT}, "
            f"observed {static_names}"
        )
    family_oof = {
        family: np.asarray(expert_oof[:, indexes], float).mean(axis=1)
        for family, indexes in columns.items()
    }
    static_oof, static_plan, trace = crossfit_static_builder(
        engine, np.asarray(expert_oof[:, static_indexes], float), labels, variant, seed
    )
    family_oof[STATIC_FAMILY] = static_oof
    plans = {
        family: {"mode": "raw_probability_uniform", "gamma": None, "calibrators": None}
        for family in columns
    }
    plans[STATIC_FAMILY] = static_plan
    return family_oof, plans, trace


def infer_family_members(engine, expert_matrices, plans, family_calibrators):
    columns = V80.family_columns(engine)
    members = []
    for matrix in expert_matrices:
        raw_probability = {}
        for family, indexes in columns.items():
            family_matrix = np.asarray(matrix[:, indexes], float)
            plan = plans[family]
            if family != STATIC_FAMILY or plan["mode"] == "raw_probability_uniform":
                probability = family_matrix.mean(axis=1)
            else:
                logits = calibrated_expert_logits(engine, family_matrix, plan["calibrators"])
                probability = engine.V54.sigmoid(
                    apply_static_logits(engine, logits, plan["mode"], plan["gamma"])
                )
            raw_probability[family] = probability
        calibrated_probability = {
            family: engine.V54.sigmoid(engine.V54.apply_calibrator(
                family_calibrators[family], engine.V54.logit(probability)
            ))
            for family, probability in raw_probability.items()
        }
        members.append({"raw": raw_probability, "calibrated": calibrated_probability})
    return members


def load_latent_cache(engine, data, train_indexes, validation_indexes, assignment, source_dir):
    cache = []
    for fold in range(int(engine.V54.CONFIG["inner_folds"])):
        fit_local = np.where(assignment != fold)[0]
        held_local = np.where(assignment == fold)[0]
        fit_global = train_indexes[fit_local]
        held_global = train_indexes[held_local]
        member_dir = source_dir / "shared_latent" / f"inner_fold_{fold}"
        preprocessor = joblib.load(member_dir / "preprocessor.joblib")
        fit_arrays = engine.V54.transform(preprocessor, data, fit_global)
        held_arrays = engine.V54.transform(preprocessor, data, held_global)
        validation_arrays = engine.V54.transform(preprocessor, data, validation_indexes)
        fit_rep, held_rep, validation_rep = {}, {}, {}
        for family in engine.FAMILIES:
            encoder = engine.load_encoder(member_dir / "encoders" / f"{family}.pt")
            fit_rep[family] = engine.V54.encode(
                encoder, engine.V54.family_values(family, fit_arrays)
            )
            held_rep[family] = engine.V54.encode(
                encoder, engine.V54.family_values(family, held_arrays)
            )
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


def run_fold(dataset: str, fold: int, resume: bool = False) -> dict:
    engine, _ = V80.configure(dataset)
    v80_dir = V81.V80_ROOT / dataset / f"outer_fold_{fold}"
    v81_dir = V81_ROOT / dataset / f"outer_fold_{fold}"
    output_dir = OUTPUT / dataset / f"outer_fold_{fold}"
    gate = output_dir / "PASS_V8_3_A_DEVELOPMENT_FOLD.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    for prerequisite in (
        v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json",
        v81_dir / "PASS_V8_1_DEVELOPMENT_FOLD.json",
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
        v80_dir / "reconstructed_expert_oof_predictions.csv",
        dtype={"subject_id": str},
    )
    if not np.array_equal(frame.subject_id.astype(str), np.asarray(train_ids, str)):
        raise RuntimeError("V8.0 expert OOF subject mismatch")
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    expert_oof = frame[expert_names].to_numpy(float)
    assignment = frame.inner_fold.to_numpy(int)
    validation_experts = V81.load_committee_validation(
        engine, data, validation_indexes, v80_dir
    )
    latent_cache = load_latent_cache(
        engine, data, train_indexes, validation_indexes, assignment, v81_dir
    )

    prediction_rows, metric_rows, plan_rows = [], [], []
    for variant in VARIANTS:
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        family_oof, plans, trace = build_families(
            engine, expert_oof, labels, variant, seed + 17000
        )
        raw_logits = {
            family: engine.V54.logit(values) for family, values in family_oof.items()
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
        member_families = infer_family_members(
            engine, validation_experts, plans, family_calibrators
        )
        anchor_logits = np.asarray(calibrated_logits[anchor], float)
        residual = V81.fit_residual_stage(
            engine, labels, anchor, anchor_logits, latent_cache, variant_dir, seed
        )
        raw_static_probability = np.mean(np.vstack([
            member["raw"][STATIC_FAMILY] for member in member_families
        ]), axis=0)
        calibrated_static_probability = np.mean(np.vstack([
            member["calibrated"][STATIC_FAMILY] for member in member_families
        ]), axis=0)
        anchor_probability = np.mean(np.vstack([
            member["calibrated"][anchor] for member in member_families
        ]), axis=0)
        member_final = []
        for member_index, member in enumerate(member_families):
            member_anchor_logit = engine.V54.logit(member["calibrated"][anchor])
            correction = (
                np.zeros(len(validation_labels))
                if residual["auxiliary"] is None
                else residual["validation_corrections"][residual["auxiliary"]][member_index]
            )
            member_final.append(engine.V54.sigmoid(
                member_anchor_logit + residual["scale"] * correction
            ))
        final_probability = np.mean(np.vstack(member_final), axis=0)

        stages = (
            ("static_builder_raw", raw_static_probability),
            ("static_family_calibrated", calibrated_static_probability),
            ("anchor", anchor_probability),
            ("hare", final_probability),
        )
        for stage, probability in stages:
            metric_rows.append({
                "dataset": dataset, "outer_fold": fold, "variant": variant,
                "stage": stage, **metrics(validation_labels, probability),
            })
            prediction_rows.extend({
                "dataset": dataset,
                "outer_fold": fold,
                "variant": variant,
                "stage": stage,
                "subject_id": str(subject),
                "y_true": int(label),
                "y_prob": float(value),
                "partition": "outer_validation_development",
            } for subject, label, value in zip(
                validation_ids, validation_labels, probability
            ))
        plan_rows.append({
            "dataset": dataset,
            "outer_fold": fold,
            "variant": variant,
            "static_mode": plans[STATIC_FAMILY]["mode"],
            "static_reference": REFERENCE_EXPERT if variant == "A2_basic_reference" else None,
            "selected_gamma": plans[STATIC_FAMILY]["gamma"],
            "selected_family_anchor": anchor,
            "selected_auxiliary": residual["auxiliary"],
            "selected_residual_scale": residual["scale"],
            "residual_fallback": residual["fallback"],
        })
        pd.DataFrame(trace).to_csv(
            variant_dir / "static_builder_selection_trace.csv", index=False
        )
        pd.DataFrame(anchor_trace).to_csv(
            variant_dir / "family_anchor_selection_trace.csv", index=False
        )
        pd.DataFrame(provenance).to_csv(
            variant_dir / "family_calibration_provenance.csv", index=False
        )
        residual["candidates"].to_csv(
            variant_dir / "residual_candidate_metrics.csv", index=False
        )
        joblib.dump({
            "static_plan": plans[STATIC_FAMILY],
            "family_calibrators": family_calibrators,
            "anchor": anchor,
            "auxiliary": residual["auxiliary"],
            "scale": residual["scale"],
        }, variant_dir / "selection_bundle.joblib")

    predictions = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(metric_rows)
    plans_frame = pd.DataFrame(plan_rows)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
    plans_frame.to_csv(output_dir / "static_builder_and_downstream_plans.csv", index=False)

    historical = pd.read_csv(
        v81_dir / "validation_predictions.csv", dtype={"subject_id": str}
    )
    exact_rows = []
    for stage in ("anchor", "hare"):
        old = historical[
            (historical.variant == "H0_uniform") & (historical.stage == stage)
        ].sort_values("subject_id")
        new = predictions[
            (predictions.variant == "A0_raw_uniform") & (predictions.stage == stage)
        ].sort_values("subject_id")
        if not np.array_equal(old.subject_id.to_numpy(), new.subject_id.to_numpy()):
            raise RuntimeError(f"A0 reproduction subject mismatch: {stage}")
        difference = float(np.max(np.abs(old.y_prob.to_numpy() - new.y_prob.to_numpy())))
        exact_rows.append({"stage": stage, "max_abs_probability_difference": difference})
        if difference > 1e-7:
            raise RuntimeError(f"A0 does not reproduce V8.1 H0 {stage}: {difference}")
    pd.DataFrame(exact_rows).to_csv(output_dir / "a0_v81_h0_reproduction.csv", index=False)

    payload = {
        "status": "PASS_V8_3_A_DEVELOPMENT_FOLD",
        "dataset": dataset,
        "outer_fold": fold,
        "n_train": int(len(train_indexes)),
        "n_validation": int(len(validation_indexes)),
        "outer_test_access": 0,
        "variants": list(VARIANTS),
        "reference_expert": REFERENCE_EXPERT,
        "gamma_grid": list(GAMMA_GRID),
        "a0_reproduction_max_abs_difference": float(max(
            row["max_abs_probability_difference"] for row in exact_rows
        )),
        "source_hash": source_hash(),
        "python_executable": sys.executable,
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": float(time.perf_counter() - started),
        "output_dir": str(output_dir),
    }
    atomic_json(gate, payload)
    return payload


def aggregate() -> dict:
    metric_parts, plan_parts, prediction_parts = [], [], []
    reproduction_max = 0.0
    for dataset in DATASETS:
        for fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{fold}"
            gate = directory / "PASS_V8_3_A_DEVELOPMENT_FOLD.json"
            if not gate.exists():
                raise RuntimeError(f"Missing V8.3-A fold: {dataset} {fold}")
            payload = json.loads(gate.read_text(encoding="utf-8"))
            if payload["outer_test_access"] != 0:
                raise RuntimeError(f"Outer-test access detected: {dataset} {fold}")
            reproduction_max = max(
                reproduction_max, payload["a0_reproduction_max_abs_difference"]
            )
            metric_parts.append(pd.read_csv(directory / "validation_metrics.csv"))
            plan_parts.append(pd.read_csv(
                directory / "static_builder_and_downstream_plans.csv"
            ))
            prediction_parts.append(pd.read_csv(
                directory / "validation_predictions.csv", dtype={"subject_id": str}
            ))
    fold_metrics = pd.concat(metric_parts, ignore_index=True)
    plans = pd.concat(plan_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    fold_metrics.to_csv(OUTPUT / "fold_level_validation_metrics.csv", index=False)
    plans.to_csv(OUTPUT / "static_builder_and_downstream_plans_all_folds.csv", index=False)
    predictions.to_csv(OUTPUT / "validation_predictions_all_folds.csv", index=False)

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

    delta_rows = []
    for dataset in DATASETS:
        for stage in ("static_builder_raw", "static_family_calibrated", "anchor", "hare"):
            subset = fold_metrics[
                (fold_metrics.dataset == dataset) & (fold_metrics.stage == stage)
            ]
            baseline = subset[subset.variant == "A0_raw_uniform"].set_index("outer_fold")
            for variant in VARIANTS[1:]:
                candidate = subset[subset.variant == variant].set_index("outer_fold")
                for metric in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier"):
                    delta = candidate[metric] - baseline[metric]
                    delta_rows.append({
                        "dataset": dataset,
                        "stage": stage,
                        "variant": variant,
                        "metric": metric,
                        "mean_delta_vs_A0": float(delta.mean()),
                        "sample_sd_delta": float(delta.std(ddof=1)),
                        "nondecrease_folds": int(np.sum(delta >= 0)) if metric not in ("NLL", "Brier")
                        else int(np.sum(delta <= 0)),
                    })
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(OUTPUT / "paired_deltas_vs_a0.csv", index=False)

    a2_hare = deltas[
        (deltas.variant == "A2_basic_reference")
        & (deltas.stage == "hare")
        & (deltas.metric == "AUROC")
    ]
    macro_delta = float(a2_hare.mean_delta_vs_A0.mean())
    all_dataset_floor = bool((a2_hare.mean_delta_vs_A0 >= -0.003).all())
    cnp_static = deltas[
        (deltas.dataset == "CNP")
        & (deltas.variant == "A2_basic_reference")
        & (deltas.stage == "static_builder_raw")
        & (deltas.metric == "AUROC")
    ].mean_delta_vs_A0.iloc[0]
    cnp_final = a2_hare[a2_hare.dataset == "CNP"].mean_delta_vs_A0.iloc[0]
    promotion = bool(
        all_dataset_floor and macro_delta > 0.005
        and cnp_static > 0.015 and cnp_final > 0.015
    )
    payload = {
        "status": "PASS_V8_3_A_FOUR_DATASET_DEVELOPMENT",
        "promotion": "PROMOTE_A2" if promotion else "DO_NOT_PROMOTE_A2",
        "datasets": list(DATASETS),
        "folds": 40,
        "outer_test_access": 0,
        "a0_reproduction_max_abs_difference": reproduction_max,
        "a2_hare_macro_AUROC_delta_vs_A0": macro_delta,
        "a2_all_dataset_AUROC_delta_ge_minus_0_003": all_dataset_floor,
        "a2_cnp_static_AUROC_delta_vs_A0": float(cnp_static),
        "a2_cnp_final_AUROC_delta_vs_A0": float(cnp_final),
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(OUTPUT / "PASS_V8_3_A_FOUR_DATASET_DEVELOPMENT.json", payload)
    return payload


def verify() -> dict:
    missing = []
    for dataset in DATASETS:
        for fold in range(10):
            v80_dir = V81.V80_ROOT / dataset / f"outer_fold_{fold}"
            v81_dir = V81_ROOT / dataset / f"outer_fold_{fold}"
            required = (
                v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json",
                v80_dir / "reconstructed_expert_oof_predictions.csv",
                v81_dir / "PASS_V8_1_DEVELOPMENT_FOLD.json",
                v81_dir / "shared_latent" / "inner_fold_0" / "preprocessor.joblib",
            )
            missing.extend(str(path) for path in required if not path.exists())
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:8]}")
    return {
        "status": "PASS_V8_3_A_PREREQUISITE_VERIFY",
        "outer_test_access": 0,
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
    }


def main() -> None:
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
