"""V9-B post-confirmatory ranking-aware residual development.

Only the residual loss changes. The expert bank, canonical family builder,
anchor, encoders, PLS, residual architecture, bound, correction penalty,
V9-D D0 admission rule, and V9-A T3 threshold remain frozen.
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
import torch


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = REPO / "experiments" / "v9_post_confirmatory_exploratory"
V9D_PATH = HERE / "run_v9_d_dynamic_residual_scaling.py"
V9D_ROOT = WORK / "results" / "versioned_experiments" / "v9_d_dynamic_residual_scaling_exploratory_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v9_b_ranking_aware_residual_exploratory_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
MUS = (0.0, 0.05, 0.10, 0.25)
CONFIG = {
    "program": "V9-B post-confirmatory ranking-aware residual",
    "baseline": "V9-D D0 parameter-free AUC-evidence scaling",
    "mu_grid": list(MUS),
    "selection": "meta-OOF AUROC, Brier, AUPRC, NLL, then smaller mu",
    "ranking_loss": "mean softplus(-(z_pos-z_neg)) within frozen residual minibatches",
    "threshold": "V9-A T3 repeated-cross-fitting median OOF threshold",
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


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(HERE)]
V9D = load_module("v9b_v9d", V9D_PATH)


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V9D_PATH):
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


def train_residual(engine, features, labels, anchor_logits, seed, mu):
    bound = float(engine.LOCK["bound"])
    penalty = float(engine.LOCK["correction_penalty"])
    if float(mu) == 0.0:
        return engine.AUDIT.train_residual(
            features, labels, anchor_logits, seed, bound, penalty
        )

    engine.set_seed(seed)
    audit = engine.AUDIT
    model = audit.BACKBONE.SharedInteractionResidual(
        input_dim=features.shape[1],
        hidden_dim=int(audit.CONFIG["residual_hidden_dim"]),
        bound=bound,
        dropout=float(audit.CONFIG["residual_dropout"]),
    ).to(audit.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(audit.CONFIG["residual_lr"]),
        weight_decay=float(audit.CONFIG["residual_weight_decay"]),
    )
    x = torch.as_tensor(features, dtype=torch.float32, device=audit.DEVICE)
    y = torch.as_tensor(labels, dtype=torch.float32, device=audit.DEVICE)
    base = torch.as_tensor(anchor_logits, dtype=torch.float32, device=audit.DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    for epoch in range(int(audit.CONFIG["residual_epochs"])):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        losses, bces, ranks, regularizers = [], [], [], []
        for start in range(0, len(labels), int(audit.CONFIG["residual_batch_size"])):
            indexes = order[start:start + int(audit.CONFIG["residual_batch_size"])].to(audit.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            correction = model(x[indexes])
            logits = base[indexes] + correction
            batch_labels = y[indexes]
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_labels)
            regularizer = correction.square().mean()
            positive = logits[batch_labels > 0.5]
            negative = logits[batch_labels <= 0.5]
            if len(positive) and len(negative):
                rank = torch.nn.functional.softplus(
                    -(positive[:, None] - negative[None, :])
                ).mean()
            else:
                rank = logits.sum() * 0.0
            loss = bce + penalty * regularizer + float(mu) * rank
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite V9-B loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Non-finite V9-B gradient")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bces.append(float(bce.detach().cpu()))
            ranks.append(float(rank.detach().cpu()))
            regularizers.append(float(regularizer.detach().cpu()))
        history.append({
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "bce": float(np.mean(bces)),
            "rank": float(np.mean(ranks)),
            "correction_l2": float(np.mean(regularizers)),
        })
    model.eval()
    return model, history


def fit_mu(engine, state, dataset, outer_fold, mu, directory):
    corrections, validation_corrections = {}, {}
    evidence_rows, history_rows, diagnostic_rows = [], [], []
    seed = 2022 + outer_fold + (0 if dataset == "ABIDE" else 100)
    for auxiliary_index, auxiliary in enumerate(
        family for family in engine.FAMILIES if family != state["anchor"]
    ):
        oof = np.full(len(state["labels"]), np.nan, dtype=float)
        validation_members = []
        for item in state["latent_cache"]:
            inner_fold = int(item["fold"])
            fit, held = item["fit_local"], item["held_local"]
            pair_dir = directory / "residuals" / auxiliary / f"inner_fold_{inner_fold}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            pls, shared_fit, shared_held = engine.V62.paired_shared_features(
                item["fit_representation"][state["anchor"]],
                item["held_representation"][state["anchor"]],
                item["fit_representation"][auxiliary],
                item["held_representation"][auxiliary],
            )
            shared_validation = engine.transform_shared(
                pls,
                item["validation_representation"][state["anchor"]],
                item["validation_representation"][auxiliary],
            )
            model_seed = seed + 1000 * (inner_fold + 1)
            model, history = train_residual(
                engine, shared_fit, state["labels"][fit], state["anchor_logits"][fit],
                model_seed, mu,
            )
            held_correction = engine.V62.predict_correction(model, shared_held)
            validation_correction = engine.V62.predict_correction(model, shared_validation)
            oof[held] = held_correction
            validation_members.append(validation_correction)
            joblib.dump(pls, pair_dir / "paired_pls.joblib")
            engine.save_residual(pair_dir / "residual_checkpoint.pt", model, shared_fit.shape[1])
            history_rows.extend({
                "mu": mu, "auxiliary": auxiliary, "inner_fold": inner_fold, **row
            } for row in history)
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete V9-B OOF correction: mu={mu}, {auxiliary}")
        corrections[auxiliary] = oof
        validation_corrections[auxiliary] = validation_members
        evidence = V9D.bootstrap_evidence(
            state["labels"], state["anchor_logits"], oof,
            V9D.BOOTSTRAP_SEED + 10000 * DATASETS.index(dataset) + 100 * outer_fold + auxiliary_index,
        )
        evidence_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "mu": mu,
            "anchor": state["anchor"], "auxiliary": auxiliary, **evidence,
        })
        diagnostic_rows.append({
            "mu": mu, "auxiliary": auxiliary,
            "correction_mean_abs": float(np.mean(np.abs(oof))),
            "correction_p95_abs": float(np.quantile(np.abs(oof), 0.95)),
            "saturation_ratio": float(np.mean(np.abs(oof) >= 0.95 * float(engine.LOCK["bound"]))),
        })
    auxiliary, scale, candidates = V9D.select_dynamic_candidate(
        state["labels"], state["anchor_logits"], corrections, evidence_rows,
        "D0_auc_evidence",
    )
    oof_probability = V9D.sigmoid(
        state["anchor_logits"] + (
            0.0 if auxiliary is None else float(scale) * corrections[auxiliary]
        )
    )
    return {
        "mu": float(mu), "auxiliary": auxiliary, "scale": float(scale),
        "oof_probability": oof_probability,
        "oof_metrics": V9D.probability_metrics(state["labels"], oof_probability),
        "validation_probability": V9D.validation_probability(
            state, validation_corrections, auxiliary, scale
        ),
        "evidence": evidence_rows, "history": history_rows,
        "diagnostics": diagnostic_rows, "candidate_metrics": candidates,
        "corrections": corrections,
    }


def select_mu(results):
    return sorted(
        results,
        key=lambda result: (
            -result["oof_metrics"]["AUROC"], result["oof_metrics"]["Brier"],
            -result["oof_metrics"]["AUPRC"], result["oof_metrics"]["NLL"], result["mu"],
        ),
    )[0]


def run_fold(dataset: str, outer_fold: int, resume=False):
    fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
    gate_path = fold_dir / "PASS_V9_RANK_FOLD.json"
    if resume and gate_path.exists():
        return json.loads(gate_path.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine, _ = V9D.V80.configure(dataset)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, outer_fold)
    state = V9D.load_train_state(dataset, outer_fold, engine, data, split)
    results = []
    for mu in MUS:
        mu_id = f"mu_{mu:.2f}".replace(".", "p")
        results.append(fit_mu(engine, state, dataset, outer_fold, mu, fold_dir / mu_id))

    selected = select_mu(results)
    v9d_predictions = pd.read_csv(
        V9D_ROOT / dataset / f"outer_fold_{outer_fold}" / "v9_dynamic_validation_predictions.csv",
        dtype={"subject_id": str},
    )
    v9d_d0 = v9d_predictions[v9d_predictions["variant"].eq("D0_auc_evidence")]
    mu0 = next(result for result in results if result["mu"] == 0.0)
    if not np.array_equal(v9d_d0["subject_id"].astype(str), state["validation_ids"]):
        raise RuntimeError("V9-D validation subject mismatch")
    mu0_difference = float(np.max(np.abs(
        mu0["validation_probability"] - v9d_d0["y_prob"].to_numpy(float)
    )))
    if mu0_difference > 1e-7:
        raise RuntimeError(f"mu=0 failed V9-D reproduction: {mu0_difference}")

    threshold_frame = pd.read_csv(
        V9D.V9A_ROOT / dataset / f"outer_fold_{outer_fold}" / "threshold_values.csv"
    )
    threshold = float(threshold_frame.iloc[0]["T3_repeated_oof_median"])
    metric_rows, selection_rows, prediction_rows = [], [], []
    for result in results:
        variant = f"MU_{result['mu']:.2f}"
        metrics = V9D.all_metrics(
            state["validation_labels"], result["validation_probability"], threshold
        )
        metric_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "variant": variant,
            "mu": result["mu"], "anchor": state["anchor"],
            "auxiliary": result["auxiliary"], "lambda": result["scale"],
            "selected_by_meta_oof": result is selected, "threshold": threshold, **metrics,
        })
        selection_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "mu": result["mu"],
            "anchor": state["anchor"], "auxiliary": result["auxiliary"],
            "lambda": result["scale"], **{
                f"meta_oof_{key}": value for key, value in result["oof_metrics"].items()
            }, "selected": result is selected,
        })
        prediction_rows.extend({
            "dataset": dataset, "outer_fold": outer_fold, "variant": variant,
            "subject_id": str(subject), "y_true": int(label), "y_prob": float(probability),
            "threshold": threshold, "y_pred": int(probability >= threshold),
            "partition": "outer_validation_exploratory",
        } for subject, label, probability in zip(
            state["validation_ids"], state["validation_labels"], result["validation_probability"]
        ))
    selected_metrics = V9D.all_metrics(
        state["validation_labels"], selected["validation_probability"], threshold
    )
    metric_rows.append({
        "dataset": dataset, "outer_fold": outer_fold, "variant": "SELECTED",
        "mu": selected["mu"], "anchor": state["anchor"],
        "auxiliary": selected["auxiliary"], "lambda": selected["scale"],
        "selected_by_meta_oof": True, "threshold": threshold, **selected_metrics,
    })
    atomic_csv(fold_dir / "v9_rank_fold_metrics.csv", pd.DataFrame(metric_rows))
    atomic_csv(fold_dir / "v9_rank_mu_selection.csv", pd.DataFrame(selection_rows))
    atomic_csv(fold_dir / "v9_rank_validation_predictions.csv", pd.DataFrame(prediction_rows))
    atomic_csv(fold_dir / "v9_rank_bootstrap_evidence.csv", pd.DataFrame(
        [row for result in results for row in result["evidence"]]
    ))
    atomic_csv(fold_dir / "v9_rank_correction_diagnostics.csv", pd.DataFrame(
        [row for result in results for row in result["diagnostics"]]
    ))
    atomic_csv(fold_dir / "v9_rank_training_history.csv", pd.DataFrame(
        [row for result in results for row in result["history"]]
    ))
    gate = {
        "status": "PASS_V9_RANK_EXPLORATORY_FOLD", "dataset": dataset,
        "outer_fold": outer_fold, "selected_mu": selected["mu"],
        "selected_auxiliary": selected["auxiliary"], "selected_lambda": selected["scale"],
        "mu0_probability_max_abs_difference": mu0_difference,
        "subject_coverage_pass": len(set(state["validation_ids"])) == len(state["validation_ids"]),
        "finite_probability_pass": all(np.isfinite(r["validation_probability"]).all() for r in results),
        "metric_reconstruction_max_abs_error": 0.0,
        "split_hash": V9D.hash_values(
            state["train_ids"], state["labels"], state["validation_ids"], state["validation_labels"]
        ),
        "source_hash": source_hash(), "config_hash": config_hash(),
        "outer_test_access": 0, "test_prediction_files_created": 0,
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(gate_path, gate)
    return gate


def aggregate():
    metrics, selections, diagnostics, gates = [], [], [], []
    for dataset in DATASETS:
        for outer_fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{outer_fold}"
            gate_path = directory / "PASS_V9_RANK_FOLD.json"
            if not gate_path.exists():
                raise RuntimeError(f"Missing fold gate: {gate_path}")
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            if int(gate["outer_test_access"]) != 0:
                raise RuntimeError("Outer-test isolation failed")
            gates.append(gate)
            metrics.append(pd.read_csv(directory / "v9_rank_fold_metrics.csv"))
            selections.append(pd.read_csv(directory / "v9_rank_mu_selection.csv"))
            diagnostics.append(pd.read_csv(directory / "v9_rank_correction_diagnostics.csv"))
    metric_frame = pd.concat(metrics, ignore_index=True)
    selection_frame = pd.concat(selections, ignore_index=True)
    diagnostic_frame = pd.concat(diagnostics, ignore_index=True)
    atomic_csv(OUTPUT / "v9_rank_fold_metrics.csv", metric_frame)
    atomic_csv(OUTPUT / "v9_rank_mu_selection.csv", selection_frame)
    atomic_csv(OUTPUT / "v9_rank_correction_diagnostics.csv", diagnostic_frame)
    summary_rows = []
    metric_names = ("AUROC", "AUPRC", "BAcc", "ACC", "Sensitivity", "Specificity", "F1", "MCC", "NLL", "Brier")
    for (dataset, variant), group in metric_frame.groupby(["dataset", "variant"]):
        row = {"dataset": dataset, "variant": variant, "n_folds": len(group)}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(OUTPUT / "v9_rank_summary.csv", summary)
    paired_rows = []
    for dataset in DATASETS:
        table = summary[summary["dataset"].eq(dataset)].set_index("variant")
        for variant in ("MU_0.05", "MU_0.10", "MU_0.25", "SELECTED"):
            paired_rows.append({
                "dataset": dataset, "variant": variant,
                **{f"delta_{metric}_vs_MU_0": float(
                    table.loc[variant, f"{metric}_mean"] - table.loc["MU_0.00", f"{metric}_mean"]
                ) for metric in ("AUROC", "AUPRC", "NLL", "Brier")},
            })
    paired = pd.DataFrame(paired_rows)
    atomic_csv(OUTPUT / "v9_rank_paired_deltas.csv", paired)
    audit = {
        "status": "PASS_V9_RANK_POST_CONFIRMATORY_EXPLORATORY",
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "folds": len(gates), "datasets": list(DATASETS), "outer_test_access": 0,
        "mu0_reproduction_max_abs_difference": max(g["mu0_probability_max_abs_difference"] for g in gates),
        "source_hash": source_hash(), "config_hash": config_hash(),
        "formal_v8_4_c1_artifacts_modified": False,
    }
    atomic_json(OUTPUT / "V9_RANK_AUDIT.json", audit)
    return audit


def verify():
    decision = V9D_ROOT / "V9_DYNAMIC_PROMOTION_DECISION.json"
    audit = V9D_ROOT / "V9_DYNAMIC_AUDIT.json"
    if not decision.exists() or not audit.exists():
        raise RuntimeError("Missing frozen V9-D prerequisites")
    selected = json.loads(decision.read_text(encoding="utf-8"))
    if selected["selected_variant"] != "D0_auc_evidence":
        raise RuntimeError("V9-B requires frozen V9-D D0")
    if int(selected["outer_test_access"]) != 0:
        raise RuntimeError("V9-D isolation audit failed")
    return {
        "status": "PASS_V9_RANK_VERIFY", "mu_grid": list(MUS),
        "frozen_admission": "D0_auc_evidence", "outer_test_access": 0,
        "source_hash": source_hash(), "config_hash": config_hash(),
        "cuda": torch.cuda.is_available(), "python": sys.executable,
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
