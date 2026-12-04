"""V8.0 anchor-construction attribution without outer-test access.

This experiment orthogonally compares committee versus full outer-train
expert refits and uniform versus reliability-shrunk family aggregation.
All family weights, calibrators, and anchors are learned from outer-train
cross-fitted expert probabilities.  Only the frozen outer-validation split is
used for development evaluation; residual fusion is disabled in the 2x2.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = Path(__file__).resolve().parent
FORMAL = REPO / "experiments" / "v6_2_3_formal_main_table"
V7_DIR = REPO / "experiments" / "v7_hare_shrink_formal"
OUTPUT = WORK / "results" / "versioned_experiments" / "v8_0_anchor_construction_attribution_sklearn172_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
VARIANTS = (
    "V0_committee_uniform",
    "V1_full_refit_uniform",
    "V2_committee_shrinkage",
    "V3_full_refit_shrinkage",
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(FORMAL), str(V7_DIR)]
FP = load_module("v80_formal", FORMAL / "formal_pipeline.py")
V7 = load_module("v80_v7", V7_DIR / "formal_pipeline.py")


def configure(dataset: str):
    """Return the frozen V6 engine after applying the dataset adapter."""
    if dataset == "CNP":
        adapter = load_module(
            "v80_cnp_adapter",
            REPO / "experiments" / "v6_2_3_cnp_schaefer200_v1" / "run_cnp_hare_v1.py",
        )
        return adapter.FP, adapter.OUTPUT_ROOT
    if dataset == "COBRE":
        adapter = load_module(
            "v80_cobre_adapter",
            REPO / "experiments" / "cobre_functional_only_hare_v1" / "run_cobre_functional_hare_v1.py",
        )
        return adapter.FP, adapter.OUTPUT_ROOT
    root = WORK / "results" / "versioned_experiments" / "v6_2_3_formal_main_table"
    return FP, root


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), FORMAL / "formal_pipeline.py", V7_DIR / "formal_pipeline.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def probability_metrics(labels, probability) -> dict[str, float]:
    labels = np.asarray(labels, int)
    probability = np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "BAcc_at_0_5": float(balanced_accuracy_score(labels, probability >= 0.5)),
        "NLL": float(log_loss(labels, probability, labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, probability)),
    }


def split_indexes(engine, data, split, name):
    return engine.split_indexes(data, split, name)


def family_columns(engine) -> dict[str, list[int]]:
    return {
        family: [index for index, item in enumerate(engine.V54.EXPERTS) if item[1] == family]
        for family in engine.FAMILIES
    }


def fit_committee_experts(engine, data, split, old_dir: Path, output_dir: Path, seed: int):
    train_global, train_ids = split_indexes(engine, data, split, "train")
    labels = np.asarray(data["y"][train_global], int)
    manifest = pd.read_csv(old_dir / "oof_fold_manifest.csv", dtype={"subject_id": str})
    assignment_by_id = dict(zip(manifest.subject_id.astype(str), manifest.inner_fold.astype(int)))
    assignment = np.asarray([assignment_by_id[str(subject)] for subject in train_ids], int)
    validation_global, validation_ids = split_indexes(engine, data, split, "validation")
    validation_labels = np.asarray(data["y"][validation_global], int)
    matrix = np.full((len(labels), len(engine.V54.EXPERTS)), np.nan)
    validation_matrices = []
    audit_rows = []
    for member in range(int(engine.V54.CONFIG["inner_folds"])):
        held_local = np.where(assignment == member)[0]
        fit_local = np.where(assignment != member)[0]
        fit_global = train_global[fit_local]
        held_global = train_global[held_local]
        validation_matrix = np.zeros((len(validation_global), len(engine.V54.EXPERTS)), float)
        member_dir = output_dir / "committee_experts" / f"inner_fold_{member}"
        member_dir.mkdir(parents=True, exist_ok=True)
        for column, (name, family, modality, specification) in enumerate(engine.V54.EXPERTS):
            path = member_dir / f"{name}.joblib"
            started = time.perf_counter()
            if path.exists():
                model = joblib.load(path)
                cache = True
            else:
                parameters = dict(specification)
                parameters["seed"] = int(seed + member * 100 + column)
                model = engine.V54.create_expert(**parameters)
                model.fit(data[modality], data["y"], fit_global, held_global)
                joblib.dump(model, path)
                cache = False
            matrix[held_local, column] = engine.V54.probability(model, data[modality][held_global])
            validation_matrix[:, column] = engine.V54.probability(model, data[modality][validation_global])
            audit_rows.append({
                "inner_fold": member,
                "expert": name,
                "family": family,
                "fit_n": int(len(fit_global)),
                "held_n": int(len(held_global)),
                "validation_n": int(len(validation_global)),
                "fit_scope": "inner_fit_only",
                "outer_validation_used_for_fit": False,
                "cache_hit": cache,
                "runtime_seconds": float(time.perf_counter() - started),
            })
        validation_matrices.append(validation_matrix)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Incomplete newly fitted expert OOF matrix")
    pd.DataFrame(audit_rows).to_csv(output_dir / "committee_fit_audit.csv", index=False)
    return (
        train_global, np.asarray(train_ids, str), labels, assignment, matrix,
        validation_global, np.asarray(validation_ids, str), validation_labels,
        validation_matrices,
    )


def fit_full_refit_experts(engine, data, train_global, validation_global, output_dir, seed):
    model_dir = output_dir / "full_refit_experts"
    model_dir.mkdir(parents=True, exist_ok=True)
    matrix = np.zeros((len(validation_global), len(engine.V54.EXPERTS)), dtype=float)
    fit_rows = []
    for column, (name, family, modality, specification) in enumerate(engine.V54.EXPERTS):
        path = model_dir / f"{name}.joblib"
        started = time.perf_counter()
        if path.exists():
            model = joblib.load(path)
            cache = True
        else:
            parameters = dict(specification)
            parameters["seed"] = int(seed + 70000 + column)
            model = engine.V54.create_expert(**parameters)
            model.fit(data[modality], data["y"], train_global, None)
            joblib.dump(model, path)
            cache = False
        matrix[:, column] = engine.V54.probability(model, data[modality][validation_global])
        fit_rows.append({
            "expert": name,
            "family": family,
            "fit_n": int(len(train_global)),
            "validation_n": int(len(validation_global)),
            "fit_scope": "complete_outer_train_only",
            "cache_hit": cache,
            "runtime_seconds": float(time.perf_counter() - started),
        })
    pd.DataFrame(fit_rows).to_csv(output_dir / "full_refit_audit.csv", index=False)
    return matrix


def fit_external_fc(data, train_global, validation_global, *, matched_hare: bool, seed: int):
    solver = "liblinear" if matched_hare else "lbfgs"
    maximum = 3000 if matched_hare else 5000
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.01,
            class_weight="balanced",
            solver=solver,
            max_iter=maximum,
            random_state=int(seed),
        )),
    ])
    model.fit(data["fc"][train_global], data["y"][train_global])
    return model.predict_proba(data["fc"][validation_global])[:, 1]


def crossfitted_family(engine, expert_oof, labels, variant, seed):
    columns = family_columns(engine)
    oof_probability = {}
    final_weights = {}
    traces = []
    for family_index, (family, indexes) in enumerate(columns.items()):
        matrix = expert_oof[:, indexes]
        method = "F0_uniform" if variant == "uniform" else "F2_shrinkage"
        predictions, weights, rho, trace = V7.crossfit_family(
            matrix, labels, method, int(seed + 1000 * family_index)
        )
        oof_probability[family] = predictions
        final_weights[family] = weights
        for row in trace:
            traces.append({"family": family, "variant": variant, **row})
        traces.append({
            "family": family,
            "variant": variant,
            "selected_rho": float(rho),
            "weights": json.dumps([float(value) for value in weights]),
        })
    return oof_probability, final_weights, traces


def fit_family_calibration(engine, family_oof_probability, labels, seed):
    raw_logits = {family: engine.V54.logit(values) for family, values in family_oof_probability.items()}
    calibrated_logits, calibrators, provenance, _ = engine.V54.crossfit_family_calibration(
        raw_logits, labels, int(seed)
    )
    raw_metrics = {family: engine.V54.metrics(labels, values) for family, values in raw_logits.items()}
    calibrated_metrics = {
        family: engine.V54.metrics(labels, values) for family, values in calibrated_logits.items()
    }
    anchor, trace = engine.V54.select_anchor(raw_metrics, calibrated_metrics)
    return calibrators, anchor, raw_metrics, calibrated_metrics, trace, provenance


def infer_family(engine, expert_matrices, weights, calibrators):
    columns = family_columns(engine)
    member_probabilities = []
    for expert_matrix in expert_matrices:
        family = {}
        for name, indexes in columns.items():
            raw_probability = expert_matrix[:, indexes] @ np.asarray(weights[name], float)
            raw_logit = engine.V54.logit(raw_probability)
            family[name] = engine.V54.sigmoid(
                engine.V54.apply_calibrator(calibrators[name], raw_logit)
            )
        member_probabilities.append(family)
    return {
        family: np.mean(np.vstack([member[family] for member in member_probabilities]), axis=0)
        for family in columns
    }


def run_fold(dataset: str, fold: int, resume: bool = False) -> dict:
    engine, historical_root = configure(dataset)
    old_dir = historical_root / dataset / f"outer_fold_{fold}"
    if not (old_dir / "PASS_PHASE_A.json").exists():
        raise RuntimeError(f"Missing frozen V6 Phase-A artifact: {old_dir}")
    output_dir = OUTPUT / dataset / f"outer_fold_{fold}"
    gate = output_dir / "PASS_V8_0_DEVELOPMENT_FOLD.json"
    if resume and gate.exists():
        return json.loads(gate.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed = 2022 + fold + (0 if dataset == "ABIDE" else 100)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, fold)
    (
        train_global, train_ids, train_labels, assignment, expert_oof,
        validation_global, validation_ids, validation_labels, committee,
    ) = fit_committee_experts(
        engine, data, split, old_dir, output_dir, seed
    )
    full_refit = fit_full_refit_experts(
        engine, data, train_global, validation_global, output_dir, seed
    )

    prediction_rows = []
    metric_rows = []
    selection_rows = []
    stage_predictions = {
        "S0_external_full_refit_fc": fit_external_fc(
            data, train_global, validation_global, matched_hare=False, seed=seed
        ),
        "S0m_matched_hare_full_refit_fc": full_refit[:, 0],
        "S1_hare_basic_fc_committee": np.mean(
            np.vstack([matrix[:, 0] for matrix in committee]), axis=0
        ),
    }

    variant_outputs = {}
    for aggregation in ("uniform", "shrinkage"):
        family_oof, weights, weight_trace = crossfitted_family(
            engine, expert_oof, train_labels, aggregation, seed + (0 if aggregation == "uniform" else 5000)
        )
        calibrators, anchor, raw_metrics, calibrated_metrics, anchor_trace, calibration_provenance = fit_family_calibration(
            engine, family_oof, train_labels, seed + (10000 if aggregation == "uniform" else 15000)
        )
        committee_family = infer_family(engine, committee, weights, calibrators)
        refit_family = infer_family(engine, [full_refit], weights, calibrators)
        variant_names = {
            "uniform": ("V0_committee_uniform", "V1_full_refit_uniform"),
            "shrinkage": ("V2_committee_shrinkage", "V3_full_refit_shrinkage"),
        }[aggregation]
        variant_outputs[variant_names[0]] = committee_family[anchor]
        variant_outputs[variant_names[1]] = refit_family[anchor]
        if aggregation == "uniform":
            static_indexes = family_columns(engine)["static_fc"]
            stage_predictions["S2_static_uniform_committee"] = np.mean(
                np.vstack([matrix[:, static_indexes].mean(axis=1) for matrix in committee]), axis=0
            )
            stage_predictions["S3_static_calibrated_committee"] = committee_family["static_fc"]
            stage_predictions["S4_selected_anchor_committee"] = committee_family[anchor]
        for family in engine.FAMILIES:
            selection_rows.append({
                "dataset": dataset,
                "outer_fold": fold,
                "aggregation": aggregation,
                "family": family,
                "selected_anchor": anchor,
                "raw_oof_AUROC": raw_metrics[family]["AUROC"],
                "raw_oof_AUPRC": raw_metrics[family]["AUPRC"],
                "calibrated_oof_AUROC": calibrated_metrics[family]["AUROC"],
                "calibrated_oof_AUPRC": calibrated_metrics[family]["AUPRC"],
                "calibrated_oof_NLL": calibrated_metrics[family]["NLL"],
                "calibrated_oof_Brier": calibrated_metrics[family]["Brier"],
                "weights": json.dumps([float(value) for value in weights[family]]),
            })
        pd.DataFrame(weight_trace).to_csv(output_dir / f"{aggregation}_weight_selection_trace.csv", index=False)
        pd.DataFrame(anchor_trace).to_csv(output_dir / f"{aggregation}_anchor_selection_trace.csv", index=False)
        pd.DataFrame(calibration_provenance).to_csv(output_dir / f"{aggregation}_calibration_provenance.csv", index=False)
        joblib.dump({"weights": weights, "calibrators": calibrators, "anchor": anchor}, output_dir / f"{aggregation}_bundle.joblib")

    historical = pd.read_csv(old_dir / "validation_predictions.csv", dtype={"subject_id": str})
    if not np.array_equal(historical.subject_id.astype(str), np.asarray(validation_ids, str)):
        raise RuntimeError("Historical HARE validation IDs do not match")
    stage_predictions["S5_final_hare"] = historical.y_prob.to_numpy(float)

    all_predictions = {**stage_predictions, **variant_outputs}
    for name, values in all_predictions.items():
        metrics = probability_metrics(validation_labels, values)
        metric_rows.append({"dataset": dataset, "outer_fold": fold, "variant": name, **metrics})
        prediction_rows.extend({
            "dataset": dataset,
            "outer_fold": fold,
            "variant": name,
            "subject_id": str(subject),
            "y_true": int(label),
            "y_prob": float(probability),
            "partition": "outer_validation_development",
        } for subject, label, probability in zip(validation_ids, validation_labels, values))

    pd.DataFrame(prediction_rows).to_csv(output_dir / "validation_predictions_all_variants.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "validation_metrics_all_variants.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output_dir / "family_selection_and_weights.csv", index=False)
    pd.DataFrame({
        "subject_id": train_ids,
        "y_true": train_labels,
        "inner_fold": assignment,
        **{item[0]: expert_oof[:, index] for index, item in enumerate(engine.V54.EXPERTS)},
    }).to_csv(output_dir / "reconstructed_expert_oof_predictions.csv", index=False)

    payload = {
        "status": "PASS_V8_0_ANCHOR_CONSTRUCTION_DEVELOPMENT_FOLD",
        "dataset": dataset,
        "outer_fold": fold,
        "n_train": int(len(train_global)),
        "n_validation": int(len(validation_global)),
        "outer_test_access": 0,
        "residual_enabled_in_2x2": False,
        "variants": list(VARIANTS),
        "source_hash": source_hash(),
        "python_executable": sys.executable,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "runtime_seconds": float(time.perf_counter() - started),
        "output_dir": str(output_dir),
    }
    atomic_json(gate, payload)
    return payload


def aggregate() -> dict:
    metric_parts = []
    selection_parts = []
    for dataset in DATASETS:
        for fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{fold}"
            gate = directory / "PASS_V8_0_DEVELOPMENT_FOLD.json"
            if not gate.exists():
                raise RuntimeError(f"Missing V8.0 fold: {dataset} {fold}")
            payload = json.loads(gate.read_text(encoding="utf-8"))
            if payload["outer_test_access"] != 0:
                raise RuntimeError(f"Outer-test access detected: {dataset} {fold}")
            metric_parts.append(pd.read_csv(directory / "validation_metrics_all_variants.csv"))
            selection_parts.append(pd.read_csv(directory / "family_selection_and_weights.csv"))
    metrics = pd.concat(metric_parts, ignore_index=True)
    selections = pd.concat(selection_parts, ignore_index=True)
    metrics.to_csv(OUTPUT / "fold_level_validation_metrics.csv", index=False)
    selections.to_csv(OUTPUT / "family_selection_and_weights_all_folds.csv", index=False)
    summary_rows = []
    for (dataset, variant), group in metrics.groupby(["dataset", "variant"], sort=False):
        row = {"dataset": dataset, "variant": variant, "n_folds": int(len(group))}
        for metric in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier"):
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "mean_sample_sd_validation_metrics.csv", index=False)
    delta_rows = []
    pairs = (
        ("delta_refit_uniform", "V1_full_refit_uniform", "V0_committee_uniform"),
        ("delta_shrinkage_committee", "V2_committee_shrinkage", "V0_committee_uniform"),
        ("delta_joint", "V3_full_refit_shrinkage", "V0_committee_uniform"),
        ("delta_family_S2_minus_S1", "S2_static_uniform_committee", "S1_hare_basic_fc_committee"),
        ("delta_calibration_S3_minus_S2", "S3_static_calibrated_committee", "S2_static_uniform_committee"),
        ("delta_residual_S5_minus_S4", "S5_final_hare", "S4_selected_anchor_committee"),
    )
    for dataset in DATASETS:
        frame = metrics[metrics.dataset.eq(dataset)]
        for label, left, right in pairs:
            a = frame[frame.variant.eq(left)].sort_values("outer_fold")
            b = frame[frame.variant.eq(right)].sort_values("outer_fold")
            for metric in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier"):
                values = a[metric].to_numpy(float) - b[metric].to_numpy(float)
                delta_rows.append({
                    "dataset": dataset,
                    "comparison": label,
                    "metric": metric,
                    "mean_delta": float(values.mean()),
                    "sample_sd": float(values.std(ddof=1)),
                    "positive_folds": int(np.sum(values > 0)),
                    "negative_folds": int(np.sum(values < 0)),
                })
    pd.DataFrame(delta_rows).to_csv(OUTPUT / "attribution_deltas.csv", index=False)
    payload = {
        "status": "PASS_V8_0_FOUR_DATASET_ANCHOR_CONSTRUCTION_ATTRIBUTION",
        "datasets": list(DATASETS),
        "folds": 40,
        "outer_test_access": 0,
        "residual_enabled_in_2x2": False,
        "source_hash": source_hash(),
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(OUTPUT / "PASS_V8_0_FOUR_DATASET_ATTRIBUTION.json", payload)
    return payload


def verify() -> dict:
    missing = []
    for dataset in DATASETS:
        engine, root = configure(dataset)
        for fold in range(10):
            directory = root / dataset / f"outer_fold_{fold}"
            for name in ("PASS_PHASE_A.json", "oof_fold_manifest.csv", "validation_predictions.csv"):
                if not (directory / name).exists():
                    missing.append(str(directory / name))
    if missing:
        raise RuntimeError(f"Missing prerequisites: {missing[:5]}")
    return {
        "status": "PASS_V8_0_PREREQUISITE_VERIFY",
        "datasets": list(DATASETS),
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
        print(json.dumps(run_fold(arguments.dataset, arguments.fold, arguments.resume), indent=2), flush=True)
        return
    if arguments.mode == "all":
        datasets = (arguments.dataset,) if arguments.dataset else DATASETS
        folds = (arguments.fold,) if arguments.fold is not None else range(10)
        for dataset in datasets:
            for fold in folds:
                print(json.dumps(run_fold(dataset, fold, arguments.resume), indent=2), flush=True)
        if arguments.dataset is None and arguments.fold is None:
            print(json.dumps(aggregate(), indent=2), flush=True)
        return
    print(json.dumps(aggregate(), indent=2))


if __name__ == "__main__":
    main()
