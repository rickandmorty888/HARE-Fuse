"""V6.2.1 train-only audit of residual bound and correction regularization."""
from __future__ import annotations

import argparse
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

import numpy as np
import pandas as pd
import torch


ROOT = Path(str(_SOURCE_ROOT))
HERE = Path(__file__).resolve().parent
GRID = json.loads((HERE / "bound_regularization_grid.json").read_text(encoding="utf-8"))
OUTPUT_ROOT = _WORK_ROOT / GRID["output_root"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(HERE)]
V62 = load_module("v621_v62", HERE / "run_train_only_smoke.py")
V54 = V62.V54
BACKBONE = V62.BACKBONE
CONFIG = V62.CONFIG
FAMILIES = tuple(V62.FAMILIES)
DEVICE = V62.DEVICE


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_shared_cache(cache, anchor: str, auxiliary: str):
    output = []
    for item in cache:
        _, shared_fit, shared_held = V62.paired_shared_features(
            np.asarray(item["fit_representation"][anchor], dtype=np.float64),
            np.asarray(item["held_representation"][anchor], dtype=np.float64),
            np.asarray(item["fit_representation"][auxiliary], dtype=np.float64),
            np.asarray(item["held_representation"][auxiliary], dtype=np.float64),
        )
        output.append({
            "fold": int(item["fold"]),
            "fit": np.asarray(item["fit_local"], dtype=int),
            "held": np.asarray(item["held_local"], dtype=int),
            "shared_fit": shared_fit,
            "shared_held": shared_held,
        })
    return output


def train_residual(features, labels, anchor_logits, seed: int, bound: float, penalty: float):
    set_seed(seed)
    model = BACKBONE.SharedInteractionResidual(
        input_dim=features.shape[1],
        hidden_dim=int(CONFIG["residual_hidden_dim"]),
        bound=float(bound),
        dropout=float(CONFIG["residual_dropout"]),
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(CONFIG["residual_lr"]),
        weight_decay=float(CONFIG["residual_weight_decay"]),
    )
    x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    y = torch.as_tensor(labels, dtype=torch.float32, device=DEVICE)
    base = torch.as_tensor(anchor_logits, dtype=torch.float32, device=DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    model.train()
    for epoch in range(int(CONFIG["residual_epochs"])):
        order = torch.randperm(len(labels), generator=generator)
        losses, bces, regularizers = [], [], []
        for start in range(0, len(labels), int(CONFIG["residual_batch_size"])):
            indexes = order[start:start + int(CONFIG["residual_batch_size"])].to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            correction = model(x[indexes])
            bce = torch.nn.functional.binary_cross_entropy_with_logits(base[indexes] + correction, y[indexes])
            regularizer = correction.square().mean()
            loss = bce if float(penalty) == 0.0 else bce + float(penalty) * regularizer
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite V6.2.1 loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Non-finite V6.2.1 gradient")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bces.append(float(bce.detach().cpu()))
            regularizers.append(float(regularizer.detach().cpu()))
        history.append({
            "epoch": epoch + 1, "loss": float(np.mean(losses)),
            "bce": float(np.mean(bces)), "correction_l2": float(np.mean(regularizers)),
        })
    return model, history


def crossfit(shared_cache, labels, anchor_logits, seed: int, bound: float, penalty: float):
    output = np.full(len(labels), np.nan, dtype=np.float32)
    history_rows = []
    parameter_count = None
    for item in shared_cache:
        fold = int(item["fold"])
        fit, held = item["fit"], item["held"]
        model, history = train_residual(
            item["shared_fit"], labels[fit], anchor_logits[fit],
            seed + 1000 * (fold + 1), bound, penalty,
        )
        output[held] = V62.predict_correction(model, item["shared_held"])
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        history_rows.extend({"inner_fold": fold, **row} for row in history)
    if not np.isfinite(output).all():
        raise RuntimeError("Incomplete V6.2.1 OOF correction")
    return output, history_rows, int(parameter_count)


def configuration_id(bound: float, penalty: float) -> str:
    return f"B{bound:.2f}_R{penalty:.2f}".replace(".", "p")


def run(dataset: str, outer_fold: int, resume: bool):
    output_dir = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}_train_only"
    pass_path = output_dir / "PASS_V6_2_1_BOUND_REGULARIZATION_AUDIT.json"
    code_hash = sha256(Path(__file__))
    if resume and pass_path.exists():
        payload = json.loads(pass_path.read_text(encoding="utf-8"))
        if payload.get("code_sha256") == code_hash:
            return payload
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seed = int(CONFIG["fixed_seed"]) + outer_fold + (0 if dataset == "ABIDE" else 100)
    set_seed(seed)
    data = V54.load_views(dataset)
    split = V54.split_8_1_1(dataset, outer_fold)
    access = V54.TrainOnlyAccess(data, split)
    train_indexes = access.train_indexes()
    labels = np.asarray(data["y"][train_indexes], dtype=int)
    train_ids = np.asarray([V54.normalize_id(data["subject_id"][index]) for index in train_indexes])
    assignment = np.full(len(labels), -1, dtype=int)
    splitter = V54.StratifiedKFold(int(V54.CONFIG["inner_folds"]), shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        assignment[held] = fold
    cache, expert_oof, provenance = V54.fit_fold_cache(data, train_indexes, labels, assignment, seed)
    raw_logits = V54.aggregate_family_scores(expert_oof)
    calibrated, _, calibration_provenance, _ = V54.crossfit_family_calibration(raw_logits, labels, seed)
    raw_metrics = {family: V54.metrics(labels, raw_logits[family]) for family in FAMILIES}
    calibrated_metrics = {family: V54.metrics(labels, calibrated[family]) for family in FAMILIES}
    anchor, selection_trace = V54.select_anchor(raw_metrics, calibrated_metrics)
    anchor_logits = np.asarray(calibrated[anchor], dtype=np.float64)
    anchor_metrics = V62.metrics(labels, anchor_logits)
    shared = {
        auxiliary: build_shared_cache(cache, anchor, auxiliary)
        for auxiliary in FAMILIES if auxiliary != anchor
    }

    metric_rows, history_rows, prediction_columns = [], [], {}
    reference_dir = Path(CONFIG["output_root"]) / dataset / f"outer_fold_{outer_fold}_train_only"
    reference_predictions = pd.read_csv(reference_dir / "train_oof_predictions.csv", dtype={"subject_id": str})
    if not np.array_equal(reference_predictions.subject_id.astype(str), train_ids.astype(str)):
        raise RuntimeError("V6.2.1 reference subject order mismatch")

    combinations = [(float(CONFIG["residual_bound"]), 0.0)]
    combinations.extend(
        (float(bound), float(penalty))
        for bound in GRID["bounds"]
        for penalty in GRID["correction_penalties"]
        if not (float(bound) == float(CONFIG["residual_bound"]) and float(penalty) == 0.0)
    )
    reference_differences = []
    for bound, penalty in combinations:
        config_id = configuration_id(float(bound), float(penalty))
        for auxiliary in shared:
                config_started = time.time()
                correction, history, parameter_count = crossfit(
                    shared[auxiliary], labels, anchor_logits, seed, float(bound), float(penalty)
                )
                selected, scale_grid = V62.select_scale(labels, anchor_logits, correction)
                saturation = float(np.mean(np.abs(correction) >= 0.95 * float(bound)))
                metric_rows.append({
                    "dataset": dataset, "outer_fold": outer_fold, "config_id": config_id,
                    "bound": float(bound), "correction_penalty": float(penalty),
                    "anchor": anchor, "auxiliary": auxiliary,
                    "selected_scale": float(selected["scale"]),
                    "AUROC": float(selected["AUROC"]), "AUPRC": float(selected["AUPRC"]),
                    "BAcc_at_0_5": float(selected["BAcc_at_0_5"]),
                    "NLL": float(selected["NLL"]), "Brier": float(selected["Brier"]),
                    "AUROC_gain": float(selected["AUROC"] - anchor_metrics["AUROC"]),
                    "NLL_delta": float(selected["NLL"] - anchor_metrics["NLL"]),
                    "Brier_delta": float(selected["Brier"] - anchor_metrics["Brier"]),
                    "correction_mean_abs": float(np.mean(np.abs(correction))),
                    "correction_p95_abs": float(np.quantile(np.abs(correction), 0.95)),
                    "correction_saturation_ratio": saturation,
                    "parameter_count": parameter_count,
                    "runtime_seconds": time.time() - config_started,
                    "nan_detected": False,
                })
                history_rows.extend({
                    "config_id": config_id, "bound": float(bound),
                    "correction_penalty": float(penalty), "auxiliary": auxiliary, **row,
                } for row in history)
                prediction_columns[f"delta_{config_id}_{auxiliary}"] = correction
                if float(bound) == float(CONFIG["residual_bound"]) and float(penalty) == 0.0:
                    previous = reference_predictions[f"delta_{auxiliary}"].to_numpy(dtype=float)
                    reference_differences.append(float(np.max(np.abs(correction - previous))))
        if float(bound) == float(CONFIG["residual_bound"]) and float(penalty) == 0.0:
            reference_max_difference = max(reference_differences)
            if reference_max_difference > float(GRID["reference_probability_tolerance"]):
                raise RuntimeError(f"H00 exact reproduction failed: {reference_max_difference}")

    metrics_frame = pd.DataFrame(metric_rows)
    reference_max_difference = max(reference_differences)

    metrics_frame["calibration_guardrail"] = (
        (metrics_frame.NLL_delta <= float(GRID["calibration_nll_tolerance"]))
        & (metrics_frame.Brier_delta <= float(GRID["calibration_brier_tolerance"]))
    )
    metrics_frame["saturation_guardrail"] = (
        metrics_frame.correction_saturation_ratio <= float(GRID["maximum_saturation_ratio"])
    )
    metrics_frame["discrimination_guardrail"] = (
        metrics_frame.AUROC_gain >= float(GRID["minimum_auroc_gain"])
    )
    metrics_frame["all_guardrails"] = (
        metrics_frame.calibration_guardrail
        & metrics_frame.saturation_guardrail
        & metrics_frame.discrimination_guardrail
    )
    config_best = (
        metrics_frame.sort_values(
            ["config_id", "AUROC", "Brier", "correction_saturation_ratio"],
            ascending=[True, False, True, True],
        ).groupby("config_id", as_index=False).first()
    )
    feasible = config_best[config_best.all_guardrails]
    ranking_pool = feasible if len(feasible) else config_best
    selected = ranking_pool.sort_values(
        ["AUROC", "Brier", "correction_saturation_ratio", "bound", "correction_penalty"],
        ascending=[False, True, True, True, False],
    ).iloc[0]

    metrics_frame.to_csv(output_dir / "bound_regularization_metrics.csv", index=False)
    config_best.to_csv(output_dir / "best_auxiliary_by_config.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame({"subject_id": train_ids, "inner_fold": assignment, **prediction_columns}).to_csv(
        output_dir / "candidate_oof_corrections.csv", index=False
    )
    pd.DataFrame(selection_trace).to_csv(output_dir / "anchor_selection_trace.csv", index=False)
    pd.DataFrame(provenance + calibration_provenance).to_csv(output_dir / "preprocessing_provenance.csv", index=False)

    payload = {
        "status": "PASS_V6_2_1_BOUND_REGULARIZATION_TRAIN_ONLY_AUDIT",
        "dataset": dataset, "outer_fold": outer_fold, "anchor": anchor,
        "n_outer_train": len(labels), "n_configs": len(GRID["bounds"]) * len(GRID["correction_penalties"]),
        "anchor_metrics": anchor_metrics,
        "h00_reference_max_abs_difference": reference_max_difference,
        "n_guardrail_feasible_configs": int(config_best.all_guardrails.sum()),
        "selected_config": {
            key: (bool(selected[key]) if key in ("all_guardrails", "calibration_guardrail", "saturation_guardrail", "discrimination_guardrail") else
                  float(selected[key]) if key in ("bound", "correction_penalty", "selected_scale", "AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier", "AUROC_gain", "NLL_delta", "Brier_delta", "correction_saturation_ratio") else
                  str(selected[key]))
            for key in ("config_id", "bound", "correction_penalty", "auxiliary", "selected_scale", "AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier", "AUROC_gain", "NLL_delta", "Brier_delta", "correction_saturation_ratio", "all_guardrails")
        },
        "outer_validation_access": int(access.counts["validation"]),
        "outer_test_access": int(access.counts["test"]),
        "device": str(DEVICE), "runtime_seconds": time.time() - started,
        "code_sha256": code_hash, "grid_sha256": sha256(HERE / "bound_regularization_grid.json"),
        "output_dir": str(output_dir),
    }
    if payload["outer_validation_access"] or payload["outer_test_access"]:
        raise RuntimeError(f"Outer partition access detected: {access.counts}")
    pass_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("ABIDE", "ADHD200"))
    parser.add_argument("--fold", required=True, type=int, choices=range(10))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.dataset, arguments.fold, arguments.resume), indent=2))


if __name__ == "__main__":
    main()
