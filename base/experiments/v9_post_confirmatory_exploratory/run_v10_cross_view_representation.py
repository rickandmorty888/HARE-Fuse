"""V10 post-confirmatory cross-view structured representation study.

Projection heads define training-only losses. Downstream PLS and the frozen
V9-D D0 BCE residual continue to consume the original family representation.
No outer-test partition is indexed.
"""
from __future__ import annotations

from copy import deepcopy

import argparse
import hashlib
import importlib.util
import itertools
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = REPO / "experiments" / "v9_post_confirmatory_exploratory"
V9B_PATH = HERE / "run_v9_b_ranking_residual.py"
V9D_ROOT = WORK / "results" / "versioned_experiments" / "v9_d_dynamic_residual_scaling_exploratory_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v10_cross_view_representation_exploratory_v1"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
COEFFICIENTS = (0.02, 0.05, 0.10)
CONFIGS = (
    [("R0_BCE", "R0", 0.0)]
    + [(f"R1_A{value:.2f}", "R1", value) for value in COEFFICIENTS]
    + [(f"R2_K{value:.2f}", "R2", value) for value in COEFFICIENTS]
)
CONFIG = {
    "program": "V10 post-confirmatory cross-view structured representation",
    "projection_dim": 8,
    "R1": "BCE + alpha * same-subject cosine alignment",
    "R2": "BCE + kappa * (same-subject alignment + class prototype loss)",
    "coefficient_grid": [0.0, 0.02, 0.05, 0.10],
    "projection_inference": "discarded",
    "downstream": "frozen V9-D D0 with original BCE residual",
    "selection": "meta-OOF final AUROC, Brier, AUPRC, NLL, then simpler config",
    "outer_test_access": 0,
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(HERE)]
V9B = load_module("v10_v9b", V9B_PATH)
V9D = V9B.V9D


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def source_hash():
    digest = hashlib.sha256()
    for path in (Path(__file__), V9B_PATH, V9B.V9D_PATH):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def config_hash():
    return hashlib.sha256(canonical_json(CONFIG)).hexdigest()


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim=16, output_dim=8):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, values):
        return nn.functional.normalize(self.linear(values), dim=1, eps=1e-8)


def joint_train(engine, arrays, labels, family_models, heads, mode, coefficient, seed,
                *, validation_arrays=None, validation_labels=None, patience=0):
    device = engine.V54.DEVICE
    parameters = list(itertools.chain.from_iterable(model.parameters() for model in family_models.values()))
    parameters += list(itertools.chain.from_iterable(head.parameters() for head in heads.values()))
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(engine.V54.CONFIG.get("encoder_lr", engine.V54.CONFIG["learning_rate"])),
        weight_decay=float(engine.V54.CONFIG["weight_decay"]),
    )
    values = {
        family: torch.as_tensor(
            engine.V54.family_values(family, arrays), dtype=torch.float32, device=device
        ) for family in engine.FAMILIES
    }
    labels_tensor = torch.as_tensor(labels, dtype=torch.float32, device=device)
    dataset = TensorDataset(torch.arange(len(labels), dtype=torch.long))
    history = []
    if patience < 0:
        raise ValueError("Validation patience must be nonnegative")
    if patience:
        if validation_arrays is None or validation_labels is None or len(validation_labels) == 0:
            raise ValueError("Early stopping requires a nonempty development-validation split")
        validation_values = {
            family: torch.as_tensor(
                engine.V54.family_values(family, validation_arrays),
                dtype=torch.float32, device=device,
            )
            for family in engine.FAMILIES
        }
        validation_y = torch.as_tensor(validation_labels, dtype=torch.float32, device=device)
        best_loss, best_epoch = float("inf"), -1
        best_models, best_heads = None, None
    for epoch in range(int(engine.V54.CONFIG["encoder_epochs"])):
        if patience:
            for model in family_models.values():
                model.train()
        loader = DataLoader(
            dataset, batch_size=int(engine.V54.CONFIG["batch_size"]), shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        losses, bces, alignments, prototypes = [], [], [], []
        for (cpu_indexes,) in loader:
            indexes = cpu_indexes.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = {family: family_models[family](values[family][indexes]) for family in engine.FAMILIES}
            bce = torch.stack([
                nn.functional.binary_cross_entropy_with_logits(
                    outputs[family]["logit"], labels_tensor[indexes]
                ) for family in engine.FAMILIES
            ]).mean()
            projected = {family: heads[family](outputs[family]["representation"]) for family in engine.FAMILIES}
            pair_losses = [
                (1.0 - (projected[a] * projected[b]).sum(dim=1)).mean()
                for a, b in itertools.combinations(engine.FAMILIES, 2)
            ]
            alignment = torch.stack(pair_losses).mean() if pair_losses else bce * 0.0
            prototype = bce * 0.0
            if mode == "R2":
                shared = torch.stack(list(projected.values()), dim=0).mean(dim=0)
                batch_labels = labels_tensor[indexes].long()
                if (batch_labels == 0).any() and (batch_labels == 1).any():
                    centers = torch.stack([
                        shared[batch_labels == class_index].mean(dim=0) for class_index in (0, 1)
                    ])
                    distance_logits = -torch.cdist(shared, centers).square()
                    prototype = nn.functional.cross_entropy(distance_logits, batch_labels)
            loss = bce + float(coefficient) * (
                alignment if mode == "R1" else alignment + prototype
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite V10 representation loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(parameters, 5.0)
            if not torch.isfinite(norm):
                raise RuntimeError("Non-finite V10 representation gradient")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bces.append(float(bce.detach().cpu()))
            alignments.append(float(alignment.detach().cpu()))
            prototypes.append(float(prototype.detach().cpu()))
        history.append({
            "epoch": epoch + 1, "loss": float(np.mean(losses)),
            "bce": float(np.mean(bces)), "alignment": float(np.mean(alignments)),
            "prototype": float(np.mean(prototypes)),
        })
        if patience:
            for model in family_models.values():
                model.eval()
            with torch.no_grad():
                validation_loss = float(torch.stack([
                    nn.functional.binary_cross_entropy_with_logits(
                        family_models[family](validation_values[family])["logit"],
                        validation_y,
                    )
                    for family in engine.FAMILIES
                ]).mean())
            if not np.isfinite(validation_loss):
                raise RuntimeError("Non-finite development-validation loss")
            history[-1]["validation_bce"] = validation_loss
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_models = {key: deepcopy(model.state_dict()) for key, model in family_models.items()}
                best_heads = {key: deepcopy(head.state_dict()) for key, head in heads.items()}
            if epoch - best_epoch >= patience:
                break
    if patience:
        if best_models is None:
            raise RuntimeError("No finite development-validation checkpoint")
        for key, model in family_models.items():
            model.load_state_dict(best_models[key])
        for key, head in heads.items():
            head.load_state_dict(best_heads[key])
        for epoch, record in enumerate(history):
            record["selected"] = epoch == best_epoch
    for model in family_models.values():
        model.eval()
    for head in heads.values():
        head.eval()
    return history


@torch.no_grad()
def encode_with_projection(engine, model, head, values):
    device = engine.V54.DEVICE
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    output = model(tensor)
    return output["representation"].cpu().numpy(), head(output["representation"]).cpu().numpy()


def alignment_metrics(projected, labels):
    families = list(projected)
    same, different = [], []
    for a, b in itertools.combinations(families, 2):
        same.extend(np.sum(projected[a] * projected[b], axis=1).tolist())
        different.extend(np.sum(projected[a] * np.roll(projected[b], 1, axis=0), axis=1).tolist())
    shared = np.mean(np.stack([projected[f] for f in families], axis=0), axis=0)
    within, between = [], []
    for i in range(len(shared)):
        distances = np.linalg.norm(shared[i] - shared, axis=1)
        same_class = (labels == labels[i]) & (np.arange(len(labels)) != i)
        other_class = labels != labels[i]
        if same_class.any():
            within.append(float(np.mean(distances[same_class])))
        if other_class.any():
            between.append(float(np.mean(distances[other_class])))
    return {
        "same_subject_cosine": float(np.mean(same)) if same else np.nan,
        "different_subject_cosine": float(np.mean(different)) if different else np.nan,
        "within_between_distance_ratio": float(np.mean(within) / max(np.mean(between), 1e-8)),
    }


def build_structured_cache(engine, data, state, mode, coefficient, directory, seed):
    cache, alignment_rows, history_rows = [], [], []
    for inner_fold in range(int(engine.V54.CONFIG["inner_folds"])):
        fit_local = np.where(state["assignment"] != inner_fold)[0]
        held_local = np.where(state["assignment"] == inner_fold)[0]
        fit_global = state["train_indexes"][fit_local]
        held_global = state["train_indexes"][held_local]
        member_dir = directory / "shared_latent" / f"inner_fold_{inner_fold}"
        member_dir.mkdir(parents=True, exist_ok=True)
        preprocessor = engine.V54.fit_preprocessor(data, fit_global, seed + inner_fold)
        joblib.dump(preprocessor, member_dir / "preprocessor.joblib")
        fit_arrays = engine.V54.transform(preprocessor, data, fit_global)
        held_arrays = engine.V54.transform(preprocessor, data, held_global)
        validation_arrays = engine.V54.transform(preprocessor, data, state["validation_indexes"])
        models, heads = {}, {}
        for family_index, family in enumerate(engine.FAMILIES):
            values = engine.V54.family_values(family, fit_arrays)
            models[family] = engine.V54.make_encoder(
                family, values, seed + 1000 + inner_fold * 100 + family_index
            )
            torch.manual_seed(seed + 50000 + inner_fold * 100 + family_index)
            heads[family] = ProjectionHead(
                int(engine.V54.CONFIG["embedding_dim"]), int(CONFIG["projection_dim"])
            ).to(engine.V54.DEVICE)
        history = joint_train(
            engine, fit_arrays, state["labels"][fit_local], models, heads,
            mode, coefficient, seed + 70000 + inner_fold * 100,
            validation_arrays=validation_arrays, validation_labels=state["validation_labels"],
            patience=int(_environ.get("HARE_VALIDATION_PATIENCE", "0")),
        )
        history_rows.extend({"inner_fold": inner_fold, **row} for row in history)
        fit_rep, held_rep, validation_rep, held_projected = {}, {}, {}, {}
        (member_dir / "encoders").mkdir(parents=True, exist_ok=True)
        (member_dir / "projection_heads").mkdir(parents=True, exist_ok=True)
        for family in engine.FAMILIES:
            fit_rep[family], _ = encode_with_projection(
                engine, models[family], heads[family], engine.V54.family_values(family, fit_arrays)
            )
            held_rep[family], held_projected[family] = encode_with_projection(
                engine, models[family], heads[family], engine.V54.family_values(family, held_arrays)
            )
            validation_rep[family], _ = encode_with_projection(
                engine, models[family], heads[family], engine.V54.family_values(family, validation_arrays)
            )
            engine.save_encoder(member_dir / "encoders" / f"{family}.pt", models[family], family,
                                engine.V54.family_values(family, fit_arrays).shape[1])
            torch.save(heads[family].state_dict(), member_dir / "projection_heads" / f"{family}.pt")
        alignment_rows.append({
            "inner_fold": inner_fold, **alignment_metrics(
                held_projected, state["labels"][held_local]
            )
        })
        cache.append({
            "fold": inner_fold, "fit_local": fit_local, "held_local": held_local,
            "fit_representation": fit_rep, "held_representation": held_rep,
            "validation_representation": validation_rep,
        })
    return cache, alignment_rows, history_rows


def select_config(results):
    order = {name: index for index, (name, _, _) in enumerate(CONFIGS)}
    return sorted(results, key=lambda result: (
        -result["oof_metrics"]["AUROC"], result["oof_metrics"]["Brier"],
        -result["oof_metrics"]["AUPRC"], result["oof_metrics"]["NLL"], order[result["name"]]
    ))[0]


def run_fold(dataset, outer_fold, resume=False):
    fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
    gate_path = fold_dir / "PASS_V10_REPRESENTATION_FOLD.json"
    if resume and gate_path.exists():
        return json.loads(gate_path.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine, _ = V9D.V80.configure(dataset)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, outer_fold)
    state = V9D.load_train_state(dataset, outer_fold, engine, data, split)
    seed = 2022 + outer_fold + (0 if dataset == "ABIDE" else 100)
    results, all_alignment, all_history = [], [], []
    for name, mode, coefficient in CONFIGS:
        directory = fold_dir / name
        if mode == "R0":
            cache = state["latent_cache"]
            alignment_rows, history_rows = [], []
        else:
            cache, alignment_rows, history_rows = build_structured_cache(
                engine, data, state, mode, coefficient, directory, seed
            )
        modified_state = dict(state)
        modified_state["latent_cache"] = cache
        result = V9B.fit_mu(engine, modified_state, dataset, outer_fold, 0.0, directory)
        result.update({"name": name, "mode": mode, "coefficient": coefficient})
        results.append(result)
        all_alignment.extend({"config": name, "mode": mode, "coefficient": coefficient, **row}
                             for row in alignment_rows)
        all_history.extend({"config": name, "mode": mode, "coefficient": coefficient, **row}
                           for row in history_rows)
    selected = select_config(results)
    baseline = next(result for result in results if result["name"] == "R0_BCE")
    v9d_predictions = pd.read_csv(
        V9D_ROOT / dataset / f"outer_fold_{outer_fold}" / "v9_dynamic_validation_predictions.csv",
        dtype={"subject_id": str},
    )
    v9d_d0 = v9d_predictions[v9d_predictions["variant"].eq("D0_auc_evidence")]
    baseline_difference = float(np.max(np.abs(
        baseline["validation_probability"] - v9d_d0["y_prob"].to_numpy(float)
    )))
    if baseline_difference > 1e-7:
        raise RuntimeError(f"V10 R0 failed V9-D reproduction: {baseline_difference}")
    threshold = float(pd.read_csv(
        V9D.V9A_ROOT / dataset / f"outer_fold_{outer_fold}" / "threshold_values.csv"
    ).iloc[0]["T3_repeated_oof_median"])
    metric_rows, selection_rows = [], []
    for result in results:
        metrics = V9D.all_metrics(state["validation_labels"], result["validation_probability"], threshold)
        metric_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "config": result["name"],
            "mode": result["mode"], "coefficient": result["coefficient"],
            "anchor": state["anchor"], "auxiliary": result["auxiliary"],
            "lambda": result["scale"], "selected": result is selected, **metrics,
        })
        selection_rows.append({
            "dataset": dataset, "outer_fold": outer_fold, "config": result["name"],
            "mode": result["mode"], "coefficient": result["coefficient"],
            "auxiliary": result["auxiliary"], "lambda": result["scale"],
            **{f"meta_oof_{key}": value for key, value in result["oof_metrics"].items()},
            "selected": result is selected,
        })
    atomic_csv(fold_dir / "v10_representation_fold_metrics.csv", pd.DataFrame(metric_rows))
    atomic_csv(fold_dir / "v10_loss_selection.csv", pd.DataFrame(selection_rows))
    atomic_csv(fold_dir / "v10_alignment_metrics.csv", pd.DataFrame(all_alignment))
    atomic_csv(fold_dir / "v10_training_history.csv", pd.DataFrame(all_history))
    gate = {
        "status": "PASS_V10_REPRESENTATION_EXPLORATORY_FOLD", "dataset": dataset,
        "outer_fold": outer_fold, "selected_config": selected["name"],
        "selected_auxiliary": selected["auxiliary"], "selected_lambda": selected["scale"],
        "R0_probability_max_abs_difference": baseline_difference,
        "subject_coverage_pass": len(set(state["validation_ids"])) == len(state["validation_ids"]),
        "finite_probability_pass": all(np.isfinite(r["validation_probability"]).all() for r in results),
        "split_hash": V9D.hash_values(state["train_ids"], state["labels"],
                                        state["validation_ids"], state["validation_labels"]),
        "source_hash": source_hash(), "config_hash": config_hash(),
        "outer_test_access": 0, "test_prediction_files_created": 0,
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(gate_path, gate)
    return gate


def aggregate():
    metrics, selections, alignments, gates = [], [], [], []
    for dataset in DATASETS:
        for outer_fold in range(10):
            directory = OUTPUT / dataset / f"outer_fold_{outer_fold}"
            gate = json.loads((directory / "PASS_V10_REPRESENTATION_FOLD.json").read_text())
            if int(gate["outer_test_access"]) != 0:
                raise RuntimeError("Outer-test isolation failed")
            gates.append(gate)
            metrics.append(pd.read_csv(directory / "v10_representation_fold_metrics.csv"))
            selections.append(pd.read_csv(directory / "v10_loss_selection.csv"))
            path = directory / "v10_alignment_metrics.csv"
            if path.stat().st_size:
                alignments.append(pd.read_csv(path))
    metric_frame = pd.concat(metrics, ignore_index=True)
    selection_frame = pd.concat(selections, ignore_index=True)
    atomic_csv(OUTPUT / "v10_representation_fold_metrics.csv", metric_frame)
    atomic_csv(OUTPUT / "v10_loss_selection.csv", selection_frame)
    if alignments:
        atomic_csv(OUTPUT / "v10_alignment_metrics.csv", pd.concat(alignments, ignore_index=True))
    summary_rows = []
    for (dataset, config), group in metric_frame.groupby(["dataset", "config"]):
        row = {"dataset": dataset, "config": config, "n_folds": len(group)}
        for metric in ("AUROC", "AUPRC", "BAcc", "NLL", "Brier"):
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sample_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(OUTPUT / "v10_representation_summary.csv", summary)
    paired_rows = []
    for dataset in DATASETS:
        table = summary[summary["dataset"].eq(dataset)].set_index("config")
        for config in table.index:
            if config == "R0_BCE":
                continue
            paired_rows.append({
                "dataset": dataset, "config": config,
                **{f"delta_{metric}_vs_R0": float(table.loc[config, f"{metric}_mean"] -
                    table.loc["R0_BCE", f"{metric}_mean"])
                   for metric in ("AUROC", "AUPRC", "NLL", "Brier")},
            })
    atomic_csv(OUTPUT / "v10_paired_deltas.csv", pd.DataFrame(paired_rows))
    audit = {
        "status": "PASS_V10_REPRESENTATION_POST_CONFIRMATORY_EXPLORATORY",
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "folds": len(gates), "datasets": list(DATASETS), "outer_test_access": 0,
        "R0_reproduction_max_abs_difference": max(g["R0_probability_max_abs_difference"] for g in gates),
        "source_hash": source_hash(), "config_hash": config_hash(),
        "formal_v8_4_c1_artifacts_modified": False,
    }
    atomic_json(OUTPUT / "V10_REPRESENTATION_AUDIT.json", audit)
    return audit


def verify():
    decision = V9D_ROOT / "V9_DYNAMIC_PROMOTION_DECISION.json"
    rank_decision = WORK / "results" / "versioned_experiments" / "v9_b_ranking_aware_residual_exploratory_v1" / "V9_RANK_PROMOTION_DECISION.json"
    if not decision.exists() or not rank_decision.exists():
        raise RuntimeError("Missing frozen V9 decisions")
    if json.loads(decision.read_text())["selected_variant"] != "D0_auc_evidence":
        raise RuntimeError("V10 requires frozen V9-D D0")
    if not json.loads(rank_decision.read_text())["status"].startswith("DO_NOT_PROMOTE"):
        raise RuntimeError("V10 requires completed V9-B decision")
    return {
        "status": "PASS_V10_REPRESENTATION_VERIFY", "configs": [row[0] for row in CONFIGS],
        "projection_inference": "discarded", "downstream": CONFIG["downstream"],
        "outer_test_access": 0, "source_hash": source_hash(), "config_hash": config_hash(),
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
