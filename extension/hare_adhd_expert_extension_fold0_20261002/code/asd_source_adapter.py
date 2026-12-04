from __future__ import annotations

import argparse
import json
import math
import random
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


SEEDS = [2022, 2023, 2024, 2025, 2026]
METHOD = "ASD_DiagNet_ABIDE_CC200_architecture_adapted_canonical_v1"
DATASET = "ABIDE"
INPUT_PATH = Path(
    str(_DATA_ROOT / 'experiments_unified_framework_v2/external_baselines/C://Users//98376//fMRI_CLS_work//results//derived//abide_cc200_qc1007_canonical_v1.npz')
)
RESULTS = Path(str(_WORK_ROOT / 'results'))
PRED_DIR = RESULTS / "predictions" / DATASET / "ASD_DiagNet_canonical_abide_v1"
TABLES = RESULTS / "tables"
REPORTS = Path(str(_WORK_ROOT / 'reports'))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def lower_triangle_features(mats: np.ndarray) -> np.ndarray:
    tril = np.tril_indices(mats.shape[1], k=-1)
    return mats[:, tril[0], tril[1]].astype(np.float32)


def select_regions_train_only(x_train: np.ndarray, regnum: int) -> np.ndarray:
    avg = np.mean(x_train, axis=0)
    highs = avg.argsort()[-regnum:][::-1]
    lows = avg.argsort()[:regnum][::-1]
    return np.concatenate([highs, lows]).astype(np.int64)


def eig_data_for_mats(mats: np.ndarray) -> dict[int, dict[str, object]]:
    out: dict[int, dict[str, object]] = {}
    for i, mat in enumerate(mats):
        vals, vecs = np.linalg.eigh(mat.astype(np.float64))
        order = np.argsort(np.abs(vals))[::-1]
        vals = np.abs(vals[order])
        vecs = vecs[:, order].T
        denom = vals.sum() if vals.sum() else 1.0
        out[i] = {"norm_eigvals": vals / denom, "eigvecs": vecs}
    return out


def eros_similarity(a: np.ndarray, b: np.ndarray, weights: np.ndarray, lim: int = 2) -> float:
    w = weights[:lim].copy()
    denom = w.sum()
    if denom == 0:
        return 0.0
    w /= denom
    return float(sum(w[i] * np.inner(a[i], b[i]) for i in range(len(w))))


class ASDDiagNetDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        regions: np.ndarray,
        *,
        augmentation: bool,
        aug_factor: int,
        num_neighbors: int,
        eig_data: dict[int, dict[str, object]] | None,
        seed: int,
    ):
        self.x = x
        self.y = y.astype(np.float32)
        self.indices = np.array(indices, dtype=np.int64)
        self.regions = regions
        self.augmentation = augmentation
        self.aug_factor = aug_factor
        self.rng = np.random.default_rng(seed)
        self.neighbors: dict[int, list[int]] = {}
        self.num_data = len(self.indices) * aug_factor if augmentation else len(self.indices)

        if augmentation:
            if eig_data is None:
                raise ValueError("augmentation requires eig_data")
            weights = np.zeros_like(eig_data[int(self.indices[0])]["norm_eigvals"], dtype=np.float64)
            for idx in self.indices:
                weights += eig_data[int(idx)]["norm_eigvals"]
            for idx in self.indices:
                same = [int(j) for j in self.indices if self.y[j] == self.y[idx] and int(j) != int(idx)]
                scored = [
                    (
                        eros_similarity(
                            eig_data[int(idx)]["eigvecs"],
                            eig_data[int(j)]["eigvecs"],
                            weights,
                            lim=2,
                        ),
                        int(j),
                    )
                    for j in same
                ]
                scored.sort(reverse=True)
                self.neighbors[int(idx)] = [j for _score, j in scored[:num_neighbors]]

    def __len__(self) -> int:
        return self.num_data

    def __getitem__(self, item: int):
        base_pos = item % len(self.indices)
        idx = int(self.indices[base_pos])
        label = self.y[idx]
        x1 = self.x[idx, self.regions].copy()
        if self.augmentation and item >= len(self.indices):
            candidates = self.neighbors.get(idx, [])
            if candidates:
                other = int(self.rng.choice(candidates))
                x2 = self.x[other, self.regions]
                r = float(self.rng.uniform(0.0, 1.0))
                x1 = r * x1 + (1.0 - r) * x2
        return torch.from_numpy(x1.astype(np.float32)), torch.tensor([label], dtype=torch.float32), torch.tensor(idx, dtype=torch.int64)


class MTAutoEncoder(nn.Module):
    def __init__(self, num_inputs: int, num_latent: int, tied: bool = True, use_dropout: bool = False):
        super().__init__()
        self.tied = tied
        self.fc_encoder = nn.Linear(num_inputs, num_latent)
        if not tied:
            self.fc_decoder = nn.Linear(num_latent, num_inputs)
        self.classifier = nn.Sequential(*(([nn.Dropout(p=0.5)] if use_dropout else []) + [nn.Linear(num_latent, 1)]))

    def forward(self, x: torch.Tensor, eval_classifier: bool = False):
        z = torch.tanh(self.fc_encoder(x))
        logits = self.classifier(z) if eval_classifier else None
        rec = F.linear(z, self.fc_encoder.weight.t()) if self.tied else self.fc_decoder(z)
        return rec, logits


def make_loader(dataset: ASDDiagNetDataset, batch_size: int, shuffle: bool, seed: int, drop_last: bool) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen, drop_last=drop_last, num_workers=0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion_ae: nn.Module,
    criterion_clf: nn.Module,
    device: torch.device,
    mode: str,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if mode in {"both", "ae"}:
            rec, _ = model(x, eval_classifier=False)
            loss_ae = criterion_ae(rec, x) / len(x)
        else:
            loss_ae = torch.tensor(0.0, device=device)
        if mode in {"both", "clf"}:
            _rec, logits = model(x, eval_classifier=True)
            loss_clf = criterion_clf(logits, y)
        else:
            loss_clf = torch.tensor(0.0, device=device)
        loss = loss_ae + loss_clf if mode == "both" else (loss_ae if mode == "ae" else loss_clf)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu()) * len(x)
        count += len(x)
    return total / max(count, 1)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels, probs, indices = [], [], []
    for x, y, idx in loader:
        x = x.to(device)
        _rec, logits = model(x, eval_classifier=True)
        prob = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        labels.extend(y.numpy().reshape(-1).astype(int).tolist())
        probs.extend(prob.tolist())
        indices.extend(idx.numpy().reshape(-1).astype(int).tolist())
    return np.array(labels, dtype=int), np.array(probs, dtype=float), np.array(indices, dtype=int)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else math.nan


def metric_row(seed: int, y: np.ndarray, p: np.ndarray, pred: np.ndarray, pred_csv: Path) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "dataset": DATASET,
        "method": METHOD,
        "seed": seed,
        "AUROC": safe_auc(y, p),
        "AUPRC": average_precision_score(y, p),
        "Accuracy": accuracy_score(y, pred),
        "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "Sensitivity": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision/PPV": precision_score(y, pred, zero_division=0),
        "NPV": tn / (tn + fn) if (tn + fn) else 0.0,
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred) if len(np.unique(pred)) > 1 else 0.0,
        "Brier": brier_score_loss(y, p),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "prediction_csv": str(pred_csv),
    }


def summarize(rows: list[dict[str, object]], seed_out: Path, mean_out: Path) -> pd.DataFrame:
    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(seed_out, index=False)
    summary = []
    for (dataset, method), group in seed_df.groupby(["dataset", "method"]):
        row: dict[str, object] = {"dataset": dataset, "method": method, "n_seeds": group["seed"].nunique()}
        for metric in [
            "AUROC",
            "AUPRC",
            "Accuracy",
            "Balanced Accuracy",
            "Sensitivity",
            "Specificity",
            "Precision/PPV",
            "NPV",
            "F1",
            "MCC",
            "Brier",
            "TP",
            "FP",
            "TN",
            "FN",
        ]:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else 0.0
        summary.append(row)
    mean_df = pd.DataFrame(summary)
    mean_df.to_csv(mean_out, index=False)
    return mean_df


def run_seed(seed: int, z, x_vec: np.ndarray, eig_data: dict[int, dict[str, object]] | None, args) -> dict[str, object]:
    set_seed(seed)
    device = torch.device(args.device)
    y = z["y"].astype(np.int64)
    subject_id = z["subject_id"].astype(str)
    train_idx = z[f"seed_{seed}_train_idx"].astype(np.int64)
    val_idx = z[f"seed_{seed}_val_idx"].astype(np.int64)
    test_idx = z[f"seed_{seed}_test_idx"].astype(np.int64)

    regions = select_regions_train_only(x_vec[train_idx], x_vec.shape[1] // 4)
    n_inputs = len(regions)
    n_latent = n_inputs // 2
    train_ds = ASDDiagNetDataset(
        x_vec,
        y,
        train_idx,
        regions,
        augmentation=args.augmentation,
        aug_factor=args.aug_factor,
        num_neighbors=args.num_neighbors,
        eig_data=eig_data,
        seed=seed,
    )
    val_ds = ASDDiagNetDataset(x_vec, y, val_idx, regions, augmentation=False, aug_factor=1, num_neighbors=0, eig_data=None, seed=seed)
    test_ds = ASDDiagNetDataset(x_vec, y, test_idx, regions, augmentation=False, aug_factor=1, num_neighbors=0, eig_data=None, seed=seed)
    train_loader = make_loader(train_ds, args.batch_size, True, seed, drop_last=True)
    val_loader = make_loader(val_ds, args.batch_size, False, seed, drop_last=False)
    test_loader = make_loader(test_ds, args.batch_size, False, seed, drop_last=False)

    model = MTAutoEncoder(n_inputs, n_latent, tied=True, use_dropout=False).to(device)
    criterion_ae = nn.MSELoss(reduction="sum")
    criterion_clf = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(
        [
            {"params": model.fc_encoder.parameters(), "lr": args.lr_ae},
            {"params": model.classifier.parameters(), "lr": args.lr_clf},
        ],
        momentum=0.9,
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        mode = "both" if epoch <= args.ae_clf_epochs else "clf"
        loss = train_one_epoch(model, train_loader, optimizer, criterion_ae, criterion_clf, device, mode)
        if epoch == args.epochs or epoch % args.log_every == 0:
            y_val, p_val, _ = predict(model, val_loader, device)
            history.append({"epoch": epoch, "train_loss": loss, "val_AUROC": safe_auc(y_val, p_val)})
            print(f"seed={seed} epoch={epoch} loss={loss:.6f} val_AUROC={history[-1]['val_AUROC']:.4f}", flush=True)

    y_test, p_test, idx_test = predict(model, test_loader, device)
    pred = (p_test >= 0.5).astype(int)
    pred_csv = PRED_DIR / f"seed_{seed}.csv"
    if pred_csv.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing prediction CSV: {pred_csv}")
    pred_df = pd.DataFrame(
        {
            "dataset": DATASET,
            "method": METHOD,
            "seed": seed,
            "fold": 0,
            "subject_id": subject_id[idx_test],
            "y_true": y_test,
            "y_prob": p_test,
            "y_pred": pred,
            "threshold": 0.5,
            "threshold_source": "default_0.5_fixed_no_test_tuning",
            "modality": "static_fc_cc200",
            "split_protocol": "prepared_abide_cc200_qc1009_seed_train_val_test_indices",
            "preprocessing": "CC200 FC lower triangle; ASD-DiagNet train-only high/low mean feature selection; fixed 25 epoch schedule",
            "input_paths": str(INPUT_PATH),
        }
    )
    pred_df.to_csv(pred_csv, index=False)

    row = metric_row(seed, y_test, p_test, pred, pred_csv)
    row["val_history_json"] = json.dumps(history)
    row["augmentation"] = bool(args.augmentation)
    row["n_selected_features"] = int(n_inputs)
    row["n_latent"] = int(n_latent)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--ae-clf-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-ae", type=float, default=1e-4)
    parser.add_argument("--lr-clf", type=float, default=1e-4)
    parser.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aug-factor", type=int, default=2)
    parser.add_argument("--num-neighbors", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    z = np.load(args.input, allow_pickle=True)
    x_mat = z["X_fc_matrix"].astype(np.float32)
    x_vec = lower_triangle_features(x_mat)
    eig_data = eig_data_for_mats(x_mat) if args.augmentation else None

    rows = []
    for seed in args.seeds:
        rows.append(run_seed(seed, z, x_vec, eig_data, args))

    seed_out = TABLES / "asd_diag_net_abide_canonical_v1_metrics_seed_level.csv"
    mean_out = TABLES / "asd_diag_net_abide_canonical_v1_metrics_mean_std.csv"
    mean_df = summarize(rows, seed_out, mean_out)

    report = REPORTS / "asd_diag_net_abide_canonical_v1_report.md"
    report.write_text(
        "\n".join(
            [
                "# ASD-DiagNet ABIDE External Exact Run Report",
                "",
                f"Method: `{METHOD}`",
                f"Input: `{args.input}`",
                f"Seeds: `{', '.join(map(str, args.seeds))}`",
                f"Epochs: `{args.epochs}`; first `{args.ae_clf_epochs}` epochs train AE+classifier, then classifier only.",
                f"Augmentation: `{args.augmentation}`; train fold only.",
                "Threshold: fixed `0.5`; no test-set threshold tuning.",
                "",
                "Prediction CSVs:",
                f"- `{PRED_DIR}`",
                "",
                "Seed-Level Metrics:",
                "",
                pd.DataFrame(rows)[["seed", "AUROC", "AUPRC", "Balanced Accuracy", "Accuracy", "F1", "MCC", "Brier"]].to_markdown(index=False),
                "",
                "Mean +/- std source:",
                f"- `{mean_out}`",
                "",
                "Caveat: official source is GPL-3.0 and notebook-based; this exact local run uses an adapter to enforce the project split and prediction schema.",
            ]
        ),
        encoding="utf-8",
    )

    print(mean_df.to_string(index=False))
    print(f"Wrote {seed_out}")
    print(f"Wrote {mean_out}")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
