"""V8.4-A canonical-anchor repair, development partitions only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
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

REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = Path(__file__).resolve().parent
V83_DIR = REPO / "experiments" / "v8_3_reference_anchored_no_regret"
V83_ROOT = WORK / "results" / "versioned_experiments" / "v8_3_reference_anchored_no_regret_v1"
V80_ROOT = WORK / "results" / "versioned_experiments" / "v8_0_anchor_construction_attribution_sklearn172_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v8_4_a_canonical_anchor_repair_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = ("C0_v8_3_v1", "C1_canonical_anchor_hare")
STATIC_FAMILY = "static_fc"
REFERENCE_EXPERT = "Basic_FCExpert"
STATIC_FAMILY_MODE = os.environ.get("HARE_STATIC_FAMILY_MODE", "basic_only")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(V83_DIR)]
V83 = load_module("v84a_v83", V83_DIR / "run_v8_3_no_regret.py")
V80, V81 = V83.V80, V83.V81


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V83_DIR / "run_v8_3_no_regret.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical_families(engine, expert_oof, static_mode: str | None = None):
    static_mode = STATIC_FAMILY_MODE if static_mode is None else static_mode
    if static_mode not in {"basic_only", "all_static_mean"}:
        raise ValueError(f"Unknown static family mode: {static_mode}")
    columns = V80.family_columns(engine)
    names = [item[0] for item in engine.V54.EXPERTS]
    static_indexes = columns[STATIC_FAMILY]
    static_names = [names[index] for index in static_indexes]
    if not static_names or static_names[0] != REFERENCE_EXPERT:
        raise RuntimeError(f"Canonical reference contract failed: {static_names}")
    family_oof = {
        family: np.asarray(expert_oof[:, indexes], float).mean(axis=1)
        for family, indexes in columns.items()
    }
    plans = {
        family: {"mode": "raw_probability_uniform", "gamma": None, "calibrators": None}
        for family in columns
    }
    if static_mode == "basic_only":
        family_oof[STATIC_FAMILY] = np.asarray(expert_oof[:, static_indexes[0]], float)
        plans[STATIC_FAMILY] = {
            "mode": "raw_basic_only", "gamma": 0.0, "calibrators": None,
            "gamma_selection": "canonical_reference_predefined",
        }
    else:
        plans[STATIC_FAMILY] = {
            "mode": "raw_probability_uniform", "gamma": None, "calibrators": None,
            "static_construction": "all_static_expert_probability_mean",
        }
    return family_oof, plans


def historical_control(dataset: str, fold: int):
    source = V83_ROOT / dataset / f"outer_fold_{fold}"
    predictions = pd.read_csv(source / "validation_predictions.csv", dtype={"subject_id": str})
    predictions = predictions[predictions["variant"].eq("V1_reference_one_se_gamma")].copy()
    predictions["variant"] = "C0_v8_3_v1"
    metrics = pd.read_csv(source / "validation_metrics.csv")
    metrics = metrics[metrics["variant"].eq("V1_reference_one_se_gamma")].copy()
    metrics["variant"] = "C0_v8_3_v1"
    plans = pd.read_csv(source / "plans.csv")
    plans = plans[plans["variant"].eq("V1_reference_one_se_gamma")].copy()
    plans["variant"] = "C0_v8_3_v1"
    return predictions, metrics, plans


def run_fold(dataset: str, fold: int, resume: bool = False):
    engine, _ = V80.configure(dataset)
    v80_dir = V80_ROOT / dataset / f"outer_fold_{fold}"
    v83_dir = V83_ROOT / dataset / f"outer_fold_{fold}"
    output_dir = OUTPUT / dataset / f"outer_fold_{fold}"
    gate = output_dir / "PASS_V8_4_A_DEVELOPMENT_FOLD.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    prerequisites = (
        v80_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json",
        v80_dir / "reconstructed_expert_oof_predictions.csv",
        v83_dir / "PASS_V8_3_NO_REGRET_DEVELOPMENT_FOLD.json",
        V83.V83A.V81_ROOT / dataset / f"outer_fold_{fold}" / "shared_latent"
        / "inner_fold_0" / "preprocessor.joblib",
    )
    for prerequisite in prerequisites:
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
    frame = pd.read_csv(v80_dir / "reconstructed_expert_oof_predictions.csv", dtype={"subject_id": str})
    if not np.array_equal(frame["subject_id"].astype(str), np.asarray(train_ids, str)):
        raise RuntimeError("Expert OOF subject mismatch")
    expert_names = [item[0] for item in engine.V54.EXPERTS]
    expert_oof = frame[expert_names].to_numpy(float)
    assignment = frame["inner_fold"].to_numpy(int)
    validation_experts = V81.load_committee_validation(engine, data, validation_indexes, v80_dir)
    latent_cache = V83.V83A.load_latent_cache(
        engine, data, train_indexes, validation_indexes, assignment,
        V83.V83A.V81_ROOT / dataset / f"outer_fold_{fold}",
    )

    control_predictions, control_metrics, control_plan = historical_control(dataset, fold)
    expected_ids = np.asarray(validation_ids, str)
    for stage in ("anchor", "hare"):
        actual = control_predictions[control_predictions["stage"].eq(stage)]
        if not np.array_equal(actual["subject_id"].astype(str), expected_ids):
            raise RuntimeError(f"Historical C0 subject mismatch: {stage}")

    variant = "C1_canonical_anchor_hare"
    variant_dir = output_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    family_oof, plans = canonical_families(engine, expert_oof)
    raw_logits = {family: engine.V54.logit(probability) for family, probability in family_oof.items()}
    calibrated_logits, family_calibrators, provenance, _ = (
        engine.V54.crossfit_family_calibration(raw_logits, labels, seed + 30000)
    )
    raw_metrics = {family: engine.V54.metrics(labels, values) for family, values in raw_logits.items()}
    calibrated_metrics = {
        family: engine.V54.metrics(labels, values) for family, values in calibrated_logits.items()
    }
    anchor, anchor_trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
    members = V83.infer_family_members(engine, validation_experts, plans, family_calibrators)
    anchor_logits = np.asarray(calibrated_logits[anchor], float)
    residual = V81.fit_residual_stage(
        engine, labels, anchor, anchor_logits, latent_cache, variant_dir, seed
    )

    raw_static = np.mean(np.vstack([member["raw"][STATIC_FAMILY] for member in members]), axis=0)
    calibrated_static = np.mean(
        np.vstack([member["calibrated"][STATIC_FAMILY] for member in members]), axis=0
    )
    anchor_probability = np.mean(
        np.vstack([member["calibrated"][anchor] for member in members]), axis=0
    )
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

    prediction_rows, metric_rows = [], []
    for stage, probability in (
        ("static_builder_raw", raw_static),
        ("static_family_calibrated", calibrated_static),
        ("anchor", anchor_probability),
        ("hare", final_probability),
    ):
        metric_rows.append({
            "dataset": dataset, "outer_fold": fold, "variant": variant,
            "stage": stage, **V83.metrics(validation_labels, probability),
        })
        prediction_rows.extend({
            "dataset": dataset, "outer_fold": fold, "variant": variant,
            "stage": stage, "subject_id": str(subject), "y_true": int(label),
            "y_prob": float(value), "partition": "outer_validation_development",
        } for subject, label, value in zip(validation_ids, validation_labels, probability))
    c1_predictions = pd.DataFrame(prediction_rows)
    c1_metrics = pd.DataFrame(metric_rows)
    c1_plan = pd.DataFrame([{
        "dataset": dataset, "outer_fold": fold, "variant": variant,
        "static_mode": "raw_basic_only", "selected_gamma": 0.0,
        "gamma_selection_rule": "canonical_reference_predefined",
        "selected_family_anchor": anchor, "selected_auxiliary": residual["auxiliary"],
        "selected_residual_scale": residual["scale"],
        "residual_selection_rule": "frozen_v8_1_guardrails",
        "residual_fallback": residual["fallback"],
    }])
    predictions = pd.concat([control_predictions, c1_predictions], ignore_index=True)
    fold_metrics = pd.concat([control_metrics, c1_metrics], ignore_index=True)
    plans_frame = pd.concat([control_plan, c1_plan], ignore_index=True)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
    plans_frame.to_csv(output_dir / "plans.csv", index=False)
    pd.DataFrame(anchor_trace).to_csv(variant_dir / "family_anchor_selection_trace.csv", index=False)
    pd.DataFrame(provenance).to_csv(variant_dir / "family_calibration_provenance.csv", index=False)
    residual["candidates"].to_csv(variant_dir / "residual_selection_trace.csv", index=False)
    joblib.dump({
        "static_plan": plans[STATIC_FAMILY], "family_calibrators": family_calibrators,
        "anchor": anchor, "auxiliary": residual["auxiliary"], "scale": residual["scale"],
        "residual_selection_rule": "frozen_v8_1_guardrails",
    }, variant_dir / "selection_bundle.joblib")

    payload = {
        "status": "PASS_V8_4_A_DEVELOPMENT_FOLD", "dataset": dataset,
        "outer_fold": fold, "n_train": int(len(train_indexes)),
        "n_validation": int(len(validation_indexes)), "outer_test_access": 0,
        "variants": list(VARIANTS), "canonical_anchor": anchor,
        "selected_auxiliary": residual["auxiliary"],
        "selected_residual_scale": float(residual["scale"]),
        "source_hash": source_hash(), "python_executable": sys.executable,
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": float(time.perf_counter() - started), "output_dir": str(output_dir),
    }
    atomic_json(gate, payload)
    return payload


def aggregate():
    prediction_frames, metric_frames, plan_frames, gates = [], [], [], []
    for dataset in DATASETS:
        for fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{fold}"
            gate_path = directory / "PASS_V8_4_A_DEVELOPMENT_FOLD.json"
            if not gate_path.exists():
                raise RuntimeError(f"Missing fold gate: {gate_path}")
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            if int(gate["outer_test_access"]) != 0:
                raise RuntimeError("Outer-test isolation failed")
            gates.append(gate)
            prediction_frames.append(pd.read_csv(
                directory / "validation_predictions.csv", dtype={"subject_id": str}
            ))
            metric_frames.append(pd.read_csv(directory / "validation_metrics.csv"))
            plan_frames.append(pd.read_csv(directory / "plans.csv"))
    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.concat(metric_frames, ignore_index=True)
    plans = pd.concat(plan_frames, ignore_index=True)
    predictions.to_csv(OUTPUT / "validation_predictions_all_folds.csv", index=False)
    fold_metrics.to_csv(OUTPUT / "fold_level_validation_metrics.csv", index=False)
    plans.to_csv(OUTPUT / "plans_all_folds.csv", index=False)

    metric_names = ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier")
    summary_rows = []
    for keys, group in fold_metrics.groupby(["dataset", "variant", "stage"]):
        row = {"dataset": keys[0], "variant": keys[1], "stage": keys[2], "n_folds": len(group)}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "mean_sample_sd_validation_metrics.csv", index=False)

    pooled_rows = []
    expected_counts = {"ABIDE": 1007, "ADHD200": 556, "COBRE": 145, "CNP": 172}
    for keys, group in predictions.groupby(["dataset", "variant", "stage"]):
        if len(group) != expected_counts[keys[0]] or group["subject_id"].duplicated().any():
            raise RuntimeError(f"Prediction coverage failed: {keys}")
        pooled_rows.append({
            "dataset": keys[0], "variant": keys[1], "stage": keys[2],
            "n_subjects": len(group),
            **V83.metrics(group["y_true"].to_numpy(), group["y_prob"].to_numpy()),
        })
    pd.DataFrame(pooled_rows).to_csv(OUTPUT / "pooled_development_metrics.csv", index=False)

    hare = summary[summary["stage"].eq("hare")].set_index(["variant", "dataset"])
    deltas = {
        dataset: float(
            hare.loc[("C1_canonical_anchor_hare", dataset), "AUROC_mean"]
            - hare.loc[("C0_v8_3_v1", dataset), "AUROC_mean"]
        ) for dataset in DATASETS
    }
    payload = {
        "status": "PASS_V8_4_A_CANONICAL_ANCHOR_REPAIR_DEVELOPMENT",
        "folds": len(gates), "outer_test_access": 0,
        "c1_AUROC_delta_vs_c0": deltas,
        "c1_macro_AUROC_delta_vs_c0": float(np.mean(list(deltas.values()))),
        "source_hashes": sorted({gate["source_hash"] for gate in gates}),
        "source_hash": source_hash(), "sklearn_version": sklearn.__version__,
    }
    atomic_json(OUTPUT / "PASS_V8_4_A_CANONICAL_ANCHOR_REPAIR_DEVELOPMENT.json", payload)
    return payload


def verify():
    missing = []
    for dataset in DATASETS:
        for fold in range(10):
            for path in (
                V80_ROOT / dataset / f"outer_fold_{fold}" / "PASS_V8_0_DEVELOPMENT_FOLD.json",
                V83_ROOT / dataset / f"outer_fold_{fold}" / "PASS_V8_3_NO_REGRET_DEVELOPMENT_FOLD.json",
            ):
                if not path.exists():
                    missing.append(str(path))
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:8]}")
    return {"status": "PASS_V8_4_A_PREREQUISITE_VERIFY", "outer_test_access": 0,
            "source_hash": source_hash(), "sklearn_version": sklearn.__version__}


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
