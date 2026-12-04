"""V6.2 strict train-only shared-interaction residual smoke."""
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

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import PLSCanonical
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score


ROOT = Path(str(_SOURCE_ROOT))
HERE = Path(__file__).resolve().parent
V54_DIR = ROOT / "experiments" / "v5_4_1_validation_hpo"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
OUTPUT_ROOT = _WORK_ROOT / CONFIG["output_root"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(V54_DIR), str(HERE)]
V54 = load_module("v62_v54_engine", V54_DIR / "engine.py")
BACKBONE = load_module("v62_backbone", HERE / "backbone.py")
FAMILIES = tuple(V54.FAMILIES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    probability = V54.sigmoid(np.asarray(logits, dtype=np.float64))
    return {
        "AUROC": float(roc_auc_score(labels, probability)),
        "AUPRC": float(average_precision_score(labels, probability)),
        "BAcc_at_0_5": float(balanced_accuracy_score(labels, probability >= 0.5)),
        "NLL": float(log_loss(labels, np.clip(probability, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "Brier": float(brier_score_loss(labels, probability)),
    }


def paired_shared_features(anchor_fit, anchor_held, auxiliary_fit, auxiliary_held):
    components = min(
        int(CONFIG["common_components"]),
        anchor_fit.shape[1], auxiliary_fit.shape[1], len(anchor_fit) - 1,
    )
    model = PLSCanonical(n_components=components, scale=True, max_iter=2000, tol=1e-7)
    model.fit(anchor_fit, auxiliary_fit)
    ca_fit, cb_fit = model.transform(anchor_fit, auxiliary_fit)
    ca_held, cb_held = model.transform(anchor_held, auxiliary_held)

    rotations = np.asarray(model.y_rotations_, dtype=np.float64)
    basis, _ = np.linalg.qr(rotations, mode="reduced")

    def combine(ca, cb, auxiliary):
        values = np.asarray(auxiliary, dtype=np.float64)
        private = values - (values @ basis) @ basis.T
        return np.column_stack(
            (ca, cb, ca * cb, np.abs(ca - cb), private)
        ).astype(np.float32)

    return (
        model,
        combine(ca_fit, cb_fit, auxiliary_fit),
        combine(ca_held, cb_held, auxiliary_held),
    )


def train_residual(features: np.ndarray, labels: np.ndarray, anchor_logits: np.ndarray, seed: int):
    set_seed(seed)
    model = BACKBONE.SharedInteractionResidual(
        input_dim=features.shape[1],
        hidden_dim=int(CONFIG["residual_hidden_dim"]),
        bound=float(CONFIG["residual_bound"]),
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
        losses = []
        for start in range(0, len(labels), int(CONFIG["residual_batch_size"])):
            indexes = order[start:start + int(CONFIG["residual_batch_size"])].to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            correction = model(x[indexes])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(base[indexes] + correction, y[indexes])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite residual loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Non-finite residual gradient")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
    return model, history


@torch.no_grad()
def predict_correction(model, features: np.ndarray) -> np.ndarray:
    model.eval()
    tensor = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    return model(tensor).cpu().numpy()


def crossfit_shared(cache, labels, anchor_logits, anchor, auxiliary, seed, artifact_dir: Path | None = None, shuffle=None):
    output = np.full(len(labels), np.nan, dtype=np.float32)
    histories = []
    for item in cache:
        fold = int(item["fold"])
        fit = np.asarray(item["fit_local"], dtype=int)
        held = np.asarray(item["held_local"], dtype=int)
        anchor_fit = np.asarray(item["fit_representation"][anchor], dtype=np.float64)
        anchor_held = np.asarray(item["held_representation"][anchor], dtype=np.float64)
        auxiliary_fit = np.asarray(item["fit_representation"][auxiliary], dtype=np.float64).copy()
        auxiliary_held = np.asarray(item["held_representation"][auxiliary], dtype=np.float64).copy()
        if shuffle is not None:
            rng = np.random.default_rng(seed + 100_000 * (shuffle + 1) + fold)
            auxiliary_fit = auxiliary_fit[rng.permutation(len(auxiliary_fit))]
            auxiliary_held = auxiliary_held[rng.permutation(len(auxiliary_held))]
        pls, shared_fit, shared_held = paired_shared_features(anchor_fit, anchor_held, auxiliary_fit, auxiliary_held)
        model, history = train_residual(shared_fit, labels[fit], anchor_logits[fit], seed + 1000 * (fold + 1))
        output[held] = predict_correction(model, shared_held)
        histories.extend({"inner_fold": fold, **row} for row in history)
        if artifact_dir is not None:
            fold_dir = artifact_dir / auxiliary / f"inner_fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(pls, fold_dir / "paired_pls.joblib")
            torch.save({
                "state_dict": model.state_dict(), "input_dim": shared_fit.shape[1],
                "hidden_dim": int(CONFIG["residual_hidden_dim"]),
                "bound": float(CONFIG["residual_bound"]), "dropout": float(CONFIG["residual_dropout"]),
            }, fold_dir / "residual_checkpoint.pt")
            np.savez_compressed(fold_dir / "reload_payload.npz", held_local=held, shared_held=shared_held, correction=output[held])
    if not np.isfinite(output).all():
        raise RuntimeError(f"Incomplete V6.2 OOF correction for {auxiliary}")
    return output, histories


def select_scale(labels, anchor_logits, correction):
    rows = []
    for scale in CONFIG["scale_grid"]:
        rows.append({"scale": float(scale), **metrics(labels, anchor_logits + float(scale) * correction)})
    best_auc = max(row["AUROC"] for row in rows)
    eligible = [row for row in rows if best_auc - row["AUROC"] <= float(CONFIG["selection_tolerance"])]
    selected = min(eligible, key=lambda row: row["scale"])
    return selected, rows


def fresh_reload(artifact_dir: Path, auxiliary: str, n_subjects: int) -> float:
    reconstructed = np.full(n_subjects, np.nan, dtype=np.float32)
    for fold_dir in sorted((artifact_dir / auxiliary).glob("inner_fold_*")):
        checkpoint = torch.load(fold_dir / "residual_checkpoint.pt", map_location=DEVICE, weights_only=False)
        model = BACKBONE.SharedInteractionResidual(
            checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["bound"], checkpoint["dropout"]
        ).to(DEVICE)
        model.load_state_dict(checkpoint["state_dict"])
        payload = np.load(fold_dir / "reload_payload.npz")
        reconstructed[payload["held_local"]] = predict_correction(model, payload["shared_held"])
    if not np.isfinite(reconstructed).all():
        raise RuntimeError("Fresh reload produced incomplete correction")
    expected = np.full(n_subjects, np.nan, dtype=np.float32)
    for fold_dir in sorted((artifact_dir / auxiliary).glob("inner_fold_*")):
        payload = np.load(fold_dir / "reload_payload.npz")
        expected[payload["held_local"]] = payload["correction"]
    return float(np.max(np.abs(expected - reconstructed)))


def run(dataset: str, outer_fold: int, permutations: int, resume: bool):
    result_dir = OUTPUT_ROOT / dataset / f"outer_fold_{outer_fold}_train_only"
    pass_path = result_dir / "PASS_V6_2_TRAIN_ONLY.json"
    code_hash = sha256(Path(__file__))
    if resume and pass_path.exists():
        old = json.loads(pass_path.read_text(encoding="utf-8"))
        if old.get("code_sha256") == code_hash:
            return old
    started = time.time()
    result_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = result_dir / "artifacts"
    seed = int(CONFIG["fixed_seed"]) + outer_fold + (0 if dataset == "ABIDE" else 100)
    set_seed(seed)
    data = V54.load_views(dataset)
    split = V54.split_8_1_1(dataset, outer_fold)
    access = V54.TrainOnlyAccess(data, split)
    train_indexes = access.train_indexes()
    labels = np.asarray(data["y"][train_indexes], dtype=int)
    train_ids = np.asarray([V54.normalize_id(data["subject_id"][i]) for i in train_indexes])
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
    anchor_metrics = metrics(labels, anchor_logits)

    candidate_rows, grid_rows, null_rows, all_histories = [], [], [], []
    corrections = {}
    for auxiliary in (family for family in FAMILIES if family != anchor):
        correction, history = crossfit_shared(cache, labels, anchor_logits, anchor, auxiliary, seed, artifact_dir)
        corrections[auxiliary] = correction
        all_histories.extend({"auxiliary": auxiliary, **row} for row in history)
        selected, grid = select_scale(labels, anchor_logits, correction)
        candidate_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "anchor": anchor, "auxiliary": auxiliary,
            "selected_scale": selected["scale"], "gain_over_anchor": selected["AUROC"] - anchor_metrics["AUROC"],
            "correction_mean_abs": float(np.mean(np.abs(correction))),
            "correction_p95_abs": float(np.quantile(np.abs(correction), 0.95)),
            "correction_saturation_ratio": float(np.mean(np.abs(correction) >= 0.95 * float(CONFIG["residual_bound"]))),
            **{key: selected[key] for key in ("AUROC", "AUPRC", "BAcc_at_0_5", "NLL", "Brier")},
        })
        grid_rows.extend({"auxiliary": auxiliary, **row} for row in grid)
        for replicate in range(permutations):
            shuffled, _ = crossfit_shared(cache, labels, anchor_logits, anchor, auxiliary, seed, None, replicate)
            shuffled_selected, _ = select_scale(labels, anchor_logits, shuffled)
            null_rows.append({"auxiliary": auxiliary, "replicate": replicate, **shuffled_selected})

    candidates = pd.DataFrame(candidate_rows)
    best = candidates.sort_values(["AUROC", "gain_over_anchor"], ascending=False).iloc[0]
    if float(best.gain_over_anchor) < float(CONFIG["minimum_auxiliary_gain"]) or float(best.selected_scale) == 0.0:
        selected_auxiliary, selected_scale = None, 0.0
        final_logits = anchor_logits.copy()
    else:
        selected_auxiliary, selected_scale = str(best.auxiliary), float(best.selected_scale)
        final_logits = anchor_logits + selected_scale * corrections[selected_auxiliary]

    null_frame = pd.DataFrame(null_rows)
    null_summary = []
    for auxiliary, group in null_frame.groupby("auxiliary"):
        real = float(candidates.loc[candidates.auxiliary == auxiliary, "AUROC"].iloc[0])
        null_summary.append({
            "auxiliary": auxiliary, "real_AUROC": real, "shuffle_AUROC_mean": float(group.AUROC.mean()),
            "real_minus_shuffle_mean": real - float(group.AUROC.mean()),
            "real_percentile": float(np.mean(real > group.AUROC.to_numpy())),
        })

    reload_difference = 0.0
    for auxiliary in corrections:
        reload_difference = max(reload_difference, fresh_reload(artifact_dir, auxiliary, len(labels)))
    predictions = pd.DataFrame({
        "subject_id": train_ids, "y_true": labels, "inner_fold": assignment,
        "anchor_logit": anchor_logits, "final_logit": final_logits,
        "p_anchor": V54.sigmoid(anchor_logits), "p_final": V54.sigmoid(final_logits),
    })
    for auxiliary, correction in corrections.items():
        predictions[f"delta_{auxiliary}"] = correction
    predictions.to_csv(result_dir / "train_oof_predictions.csv", index=False)
    candidates.to_csv(result_dir / "candidate_metrics.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(result_dir / "scale_grid_metrics.csv", index=False)
    null_frame.to_csv(result_dir / "permutation_null.csv", index=False)
    pd.DataFrame(null_summary).to_csv(result_dir / "permutation_summary.csv", index=False)
    pd.DataFrame(all_histories).to_csv(result_dir / "training_history.csv", index=False)
    pd.DataFrame(selection_trace).to_csv(result_dir / "anchor_selection_trace.csv", index=False)
    pd.DataFrame(provenance + calibration_provenance).to_csv(result_dir / "preprocessing_provenance.csv", index=False)
    pd.DataFrame({"subject_id": train_ids, "inner_fold": assignment}).to_csv(result_dir / "oof_fold_manifest.csv", index=False)

    payload = {
        "status": "PASS_V6_2_SHARED_INTERACTION_RESIDUAL_TRAIN_ONLY",
        "dataset": dataset, "outer_fold": outer_fold, "n_outer_train": len(labels),
        "anchor": anchor, "selected_auxiliary": selected_auxiliary, "selected_scale": selected_scale,
        "anchor_metrics": anchor_metrics, "final_metrics": metrics(labels, final_logits),
        "fresh_reload_max_abs_difference": reload_difference,
        "outer_validation_access": int(access.counts["validation"]),
        "outer_test_access": int(access.counts["test"]),
        "device": str(DEVICE), "runtime_seconds": time.time() - started,
        "code_sha256": code_hash, "config_sha256": sha256(HERE / "config.json"),
        "output_dir": str(result_dir),
    }
    if payload["outer_validation_access"] or payload["outer_test_access"] or reload_difference > 1e-7:
        raise RuntimeError(f"V6.2 fail-closed contract violation: {payload}")
    pass_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("ABIDE", "ADHD200"))
    parser.add_argument("--fold", required=True, type=int, choices=range(10))
    parser.add_argument("--permutations", type=int, default=int(CONFIG["permutations"]))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.dataset, arguments.fold, arguments.permutations, arguments.resume), indent=2))


if __name__ == "__main__":
    main()
