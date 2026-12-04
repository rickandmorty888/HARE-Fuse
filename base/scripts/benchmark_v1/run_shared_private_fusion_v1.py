"""Shared-private multi-view fusion under the frozen ordinary 10-fold benchmark.

This is an isolated prospective V3-Lite experiment. It never reads historical
predictions and never overwrites the V1 benchmark. Each outer fold uses eight
folds for fitting, one fold for checkpoint/threshold selection, and one frozen
test fold.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
PROJECT = Path(str(_DATA_ROOT))
OUTROOT = WORK / "results" / "shared_private_fusion_v1"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(PROJECT)]

from benchmark_v1.data_registry import load_views  # noqa: E402
from benchmark_v1.fold_registry import split_8_1_1  # noqa: E402
from benchmark_v1.metrics import metrics, threshold_from_validation  # noqa: E402


FAMILIES = ("static_fc", "temporal_bold", "dynamic_fc", "smri")
INIT_SEEDS = (3101, 3102, 3103)
LOSS_WEIGHTS = {
    "auxiliary": 0.10,
    "shared_alignment": 0.05,
    "shared_variance": 0.05,
    "shared_covariance": 0.01,
    "shared_private_orthogonality": 0.01,
    "branch_reconstruction": 0.02,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_index(all_ids: np.ndarray, part: pd.DataFrame) -> np.ndarray:
    index = {str(subject): i for i, subject in enumerate(all_ids)}
    return np.asarray([index[str(subject)] for subject in part.subject_id], dtype=int)


def dynamic_mean_std(bold: np.ndarray, window: int = 12) -> np.ndarray:
    """Build fixed, label-free dynamic-FC mean/std features per subject."""
    _, regions, time = bold.shape
    triangle = np.triu_indices(regions, 1)
    output = []
    for subject in bold:
        windows = []
        for start in range(0, time - window + 1, window):
            corr = np.corrcoef(subject[:, start : start + window])
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            windows.append(np.arctanh(np.clip(corr[triangle], -0.999999, 0.999999)))
        stacked = np.asarray(windows, dtype=np.float32)
        output.append(np.concatenate([stacked.mean(0), stacked.std(0)]))
    return np.asarray(output, dtype=np.float32)


class TrainOnlyPreprocessor:
    def __init__(self, components: int = 32, random_state: int = 2022) -> None:
        self.components = components
        self.random_state = random_state

    def _pca(self, x: np.ndarray) -> Pipeline:
        n_components = min(self.components, len(x) - 1, x.shape[1])
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=self.random_state)),
            ]
        ).fit(x)

    def fit(self, fc: np.ndarray, dynamic: np.ndarray, smri: np.ndarray, bold: np.ndarray):
        self.fc = self._pca(fc)
        self.dynamic = self._pca(dynamic)
        self.smri = Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        ).fit(smri)
        # Per-ROI temporal normalization fitted on outer-train subjects/time points.
        self.bold_mean = bold.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.bold_std = np.maximum(bold.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
        return self

    def transform(self, fc: np.ndarray, dynamic: np.ndarray, smri: np.ndarray, bold: np.ndarray):
        return (
            self.fc.transform(fc).astype(np.float32),
            ((bold - self.bold_mean) / self.bold_std).astype(np.float32),
            self.dynamic.transform(dynamic).astype(np.float32),
            self.smri.transform(smri).astype(np.float32),
        )


class Branch(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 48, latent: int = 16) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.10)
        )
        self.shared = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent))
        self.private = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent))
        self.decoder = nn.Linear(latent * 2, hidden)
        self.auxiliary = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        hidden = self.backbone(x)
        shared = self.shared(hidden)
        private = self.private(hidden)
        reconstruction = self.decoder(torch.cat([shared, private], dim=1))
        return hidden, shared, private, reconstruction, self.auxiliary(hidden).squeeze(1)


class TemporalBranch(nn.Module):
    def __init__(self, n_roi: int, hidden: int = 48, latent: int = 16) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(n_roi, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(hidden),
        )
        self.shared = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent))
        self.private = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent))
        self.decoder = nn.Linear(latent * 2, hidden)
        self.auxiliary = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        hidden = self.temporal(x)
        shared = self.shared(hidden)
        private = self.private(hidden)
        reconstruction = self.decoder(torch.cat([shared, private], dim=1))
        return hidden, shared, private, reconstruction, self.auxiliary(hidden).squeeze(1)


class SharedPrivateFusion(nn.Module):
    def __init__(self, fc_dim: int, dynamic_dim: int, smri_dim: int, n_roi: int) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                Branch(fc_dim),
                TemporalBranch(n_roi),
                Branch(dynamic_dim),
                Branch(smri_dim),
            ]
        )
        # Common tokens are pooled with subject-specific, family-normalized attention.
        self.common_gate = nn.Sequential(nn.Linear(16, 12), nn.GELU(), nn.Linear(12, 1))
        self.fc_interaction = nn.Linear(16, 16, bias=False)
        self.smri_interaction = nn.Linear(16, 16, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(16 + 4 * 16 + 16, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, fc, bold, dynamic, smri):
        results = [branch(x) for branch, x in zip(self.branches, (fc, bold, dynamic, smri))]
        hidden = torch.stack([result[0] for result in results], dim=1)
        shared = torch.stack([result[1] for result in results], dim=1)
        private = torch.stack([result[2] for result in results], dim=1)
        reconstruction = torch.stack([result[3] for result in results], dim=1)
        auxiliary = torch.stack([result[4] for result in results], dim=1)
        common_weights = torch.softmax(self.common_gate(shared).squeeze(-1), dim=1)
        common = (common_weights.unsqueeze(-1) * shared).sum(dim=1)
        interaction = self.fc_interaction(shared[:, 0]) * self.smri_interaction(shared[:, 3])
        fused = torch.cat([common, private.flatten(1), interaction], dim=1)
        logits = self.classifier(fused).squeeze(1)
        return {
            "logits": logits,
            "hidden": hidden,
            "shared": shared,
            "private": private,
            "reconstruction": reconstruction,
            "auxiliary": auxiliary,
            "common_weights": common_weights,
            "interaction": interaction,
        }


def off_diagonal_covariance_penalty(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(0, keepdim=True)
    cov = x.T @ x / max(len(x) - 1, 1)
    return (cov - torch.diag(torch.diagonal(cov))).pow(2).mean()


def representation_losses(output: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    shared = output["shared"]
    private = output["private"]
    hidden = output["hidden"]
    reconstruction = output["reconstruction"]
    pairwise = []
    for left in range(4):
        for right in range(left + 1, 4):
            pairwise.append((shared[:, left] - shared[:, right]).pow(2).mean())
    alignment = torch.stack(pairwise).mean()
    std = torch.sqrt(shared.var(dim=0, unbiased=False) + 1e-4)
    variance = torch.relu(1.0 - std).mean()
    covariance = torch.stack(
        [off_diagonal_covariance_penalty(shared[:, family]) for family in range(4)]
    ).mean()
    centered_shared = shared - shared.mean(0, keepdim=True)
    centered_private = private - private.mean(0, keepdim=True)
    orthogonality = torch.stack(
        [
            ((centered_shared[:, family].T @ centered_private[:, family]) / max(len(shared) - 1, 1))
            .pow(2)
            .mean()
            for family in range(4)
        ]
    ).mean()
    reconstruction_loss = (reconstruction - hidden).pow(2).mean()
    return {
        "shared_alignment": alignment,
        "shared_variance": variance,
        "shared_covariance": covariance,
        "shared_private_orthogonality": orthogonality,
        "branch_reconstruction": reconstruction_loss,
    }


def objective(output: dict[str, torch.Tensor], y: torch.Tensor):
    bce = nn.functional.binary_cross_entropy_with_logits(output["logits"], y)
    auxiliary = sum(
        nn.functional.binary_cross_entropy_with_logits(output["auxiliary"][:, i], y)
        for i in range(4)
    ) / 4.0
    penalties = representation_losses(output)
    total = bce + LOSS_WEIGHTS["auxiliary"] * auxiliary
    for name, value in penalties.items():
        total = total + LOSS_WEIGHTS[name] * value
    return total, {"classification": bce, "auxiliary": auxiliary, **penalties}


def predict(model: nn.Module, arrays, device: torch.device):
    model.eval()
    tensors = [torch.as_tensor(array, dtype=torch.float32, device=device) for array in arrays]
    with torch.no_grad():
        output = model(*tensors)
        probability = torch.sigmoid(output["logits"]).cpu().numpy()
    return probability, output["common_weights"].cpu().numpy(), output["interaction"].cpu().numpy()


def train_seed(arrays_train, y_train, arrays_validation, y_validation, seed, output_dir):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SharedPrivateFusion(
        arrays_train[0].shape[1], arrays_train[2].shape[1], arrays_train[3].shape[1], arrays_train[1].shape[1]
    ).to(device)
    dataset = TensorDataset(
        *[torch.as_tensor(array, dtype=torch.float32) for array in arrays_train],
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    validation_tensors = [torch.as_tensor(array, dtype=torch.float32, device=device) for array in arrays_validation]
    validation_y = torch.as_tensor(y_validation, dtype=torch.float32, device=device)
    for epoch in range(1, 201):
        model.train()
        train_loss = []
        for batch in loader:
            *features, y = [part.to(device) for part in batch]
            optimizer.zero_grad()
            output = model(*features)
            loss, _ = objective(output, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_output = model(*validation_tensors)
            validation_loss = float(
                nn.functional.binary_cross_entropy_with_logits(validation_output["logits"], validation_y).cpu()
            )
        history.append({"epoch": epoch, "train_objective": np.mean(train_loss), "validation_bce": validation_loss})
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 20:
            break
    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected")
    model.load_state_dict(best_state)
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "seed": seed,
            "best_epoch": best_epoch,
            "validation_bce": best_loss,
            "dimensions": {
                "fc": arrays_train[0].shape[1],
                "dynamic": arrays_train[2].shape[1],
                "smri": arrays_train[3].shape[1],
                "n_roi": arrays_train[1].shape[1],
            },
        },
        output_dir / "checkpoint.pt",
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    validation_probability, _, _ = predict(model, arrays_validation, device)
    return model, validation_probability, best_epoch, best_loss


def reload_model(checkpoint: Path, device: torch.device):
    try:
        artifact = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        # PyTorch <2.0 has no weights_only keyword. These are trusted local
        # checkpoints produced by this runner in the same execution chain.
        artifact = torch.load(checkpoint, map_location=device)
    dimensions = artifact["dimensions"]
    model = SharedPrivateFusion(
        dimensions["fc"], dimensions["dynamic"], dimensions["smri"], dimensions["n_roi"]
    ).to(device)
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    return model


def run(dataset: str, fold: int) -> None:
    output = OUTROOT / dataset / f"fold_{fold}"
    if (output / "PASS.json").exists():
        print((output / "PASS.json").read_text())
        return
    output.mkdir(parents=True, exist_ok=True)
    data = load_views(dataset)
    split = split_8_1_1(dataset, fold)
    train = ids_index(data["subject_id"], split["train"])
    validation = ids_index(data["subject_id"], split["validation"])
    test = ids_index(data["subject_id"], split["test"])
    dynamic = dynamic_mean_std(data["bold"])
    preprocessor = TrainOnlyPreprocessor(random_state=2022 + fold).fit(
        data["fc"][train], dynamic[train], data["smri"][train], data["bold"][train]
    )
    joblib.dump(preprocessor, output / "preprocessing.joblib")
    arrays_train = preprocessor.transform(
        data["fc"][train], dynamic[train], data["smri"][train], data["bold"][train]
    )
    arrays_validation = preprocessor.transform(
        data["fc"][validation], dynamic[validation], data["smri"][validation], data["bold"][validation]
    )
    split_audit = {
        "dataset": dataset,
        "fold": fold,
        "protocol": "fixed_stratified_10fold_8train_1validation_1test",
        "n_train": len(train),
        "n_validation": len(validation),
        "n_test": len(test),
        "train_validation_overlap": len(set(train) & set(validation)),
        "train_test_overlap": len(set(train) & set(test)),
        "validation_test_overlap": len(set(validation) & set(test)),
        "preprocessing_fit_scope": "outer_train_only",
    }
    (output / "split_audit.json").write_text(json.dumps(split_audit, indent=2))
    validation_probabilities = []
    seed_rows = []
    for init_seed in INIT_SEEDS:
        seed_dir = output / f"seed_{init_seed}"
        checkpoint = seed_dir / "checkpoint.pt"
        if checkpoint.exists() and (seed_dir / "training_history.csv").exists():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = reload_model(checkpoint, device)
            probability, _, _ = predict(model, arrays_validation, device)
            try:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            except TypeError:
                saved = torch.load(checkpoint, map_location="cpu")
            best_epoch = int(saved["best_epoch"])
            validation_bce = float(saved["validation_bce"])
        else:
            model, probability, best_epoch, validation_bce = train_seed(
                arrays_train,
                data["y"][train],
                arrays_validation,
                data["y"][validation],
                init_seed + fold,
                seed_dir,
            )
        validation_probabilities.append(probability)
        seed_rows.append(
            {"seed": init_seed, "best_epoch": best_epoch, "validation_bce": validation_bce}
        )
    validation_probability = np.mean(validation_probabilities, axis=0)
    threshold = float(threshold_from_validation(data["y"][validation], validation_probability))
    pd.DataFrame(seed_rows).to_csv(output / "seed_checkpoint_summary.csv", index=False)
    pd.DataFrame(
        {
            "dataset": dataset,
            "method": "SharedPrivateFusion_v1",
            "fold": fold,
            "subject_id": data["subject_id"][validation],
            "y_true": data["y"][validation],
            "y_prob": validation_probability,
            "y_pred": (validation_probability >= threshold).astype(int),
            "threshold": threshold,
            "threshold_source": "validation_ensemble_only",
        }
    ).to_csv(output / "validation_predictions.csv", index=False)
    (output / "ensemble_threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "source": "validation_ensemble_only",
                "rule": "maximum validation BAcc; nearest 0.5 then larger tie-break",
                "seeds": list(INIT_SEEDS),
            },
            indent=2,
        )
    )
    # The frozen outer-test is accessed only after checkpoints and threshold exist.
    arrays_test = preprocessor.transform(
        data["fc"][test], dynamic[test], data["smri"][test], data["bold"][test]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_probabilities = []
    common_weights = []
    interactions = []
    reload_differences = []
    for init_seed in INIT_SEEDS:
        checkpoint = output / f"seed_{init_seed}" / "checkpoint.pt"
        model = reload_model(checkpoint, device)
        probability, weights, interaction = predict(model, arrays_test, device)
        model_again = reload_model(checkpoint, device)
        probability_again, _, _ = predict(model_again, arrays_test, device)
        reload_differences.append(float(np.max(np.abs(probability - probability_again))))
        test_probabilities.append(probability)
        common_weights.append(weights)
        interactions.append(interaction)
    test_probability = np.mean(test_probabilities, axis=0)
    test_prediction = (test_probability >= threshold).astype(int)
    test_metrics = metrics(data["y"][test], test_probability, test_prediction)
    test_frame = pd.DataFrame(
        {
            "dataset": dataset,
            "method": "SharedPrivateFusion_v1",
            "fold": fold,
            "subject_id": data["subject_id"][test],
            "y_true": data["y"][test],
            "y_prob": test_probability,
            "y_pred": test_prediction,
            "threshold": threshold,
            "threshold_source": "validation_ensemble_only",
            "split_protocol": "fixed_stratified_10fold_8train_1validation_1test",
        }
    )
    test_frame.to_csv(output / "test_predictions.csv", index=False)
    mean_weights = np.mean(common_weights, axis=0)
    pd.DataFrame(
        {"subject_id": data["subject_id"][test], **{f"common_weight_{name}": mean_weights[:, i] for i, name in enumerate(FAMILIES)}}
    ).to_csv(output / "test_common_weights.csv", index=False)
    (output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    config = {
        "model": "SharedPrivateFusion_v1",
        "status": "prospective_fold0_smoke" if fold == 0 else "exploratory_outer_fold",
        "dataset": dataset,
        "fold": fold,
        "families": list(FAMILIES),
        "latent_dimensions": {"shared": 16, "private": 16},
        "loss_weights": LOSS_WEIGHTS,
        "training": {
            "init_seeds": list(INIT_SEEDS),
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 32,
            "max_epochs": 200,
            "patience": 20,
            "checkpoint": "validation BCE",
            "threshold": "validation BAcc",
        },
        "input_paths": data["paths"],
        "input_hashes": {name: sha256(Path(path)) for name, path in data["paths"].items()},
        "runner_sha256": sha256(Path(__file__)),
        "device": str(device),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    reload_status = {
        "status": "PASS" if max(reload_differences) <= 1e-7 else "FAIL",
        "max_probability_difference": max(reload_differences),
        "per_seed": reload_differences,
    }
    (output / "reload_audit.json").write_text(json.dumps(reload_status, indent=2))
    if reload_status["status"] != "PASS":
        raise RuntimeError(f"Fresh reload mismatch: {reload_status}")
    passed = {
        "status": "PASS_SHARED_PRIVATE_FUSION_FOLD0_SMOKE" if fold == 0 else "PASS_SHARED_PRIVATE_FUSION_FOLD",
        "dataset": dataset,
        "fold": fold,
        "metrics": test_metrics,
        "threshold": threshold,
        "reload_max_probability_difference": max(reload_differences),
        "output": str(output),
    }
    (output / "PASS.json").write_text(json.dumps(passed, indent=2))
    print(json.dumps(passed, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ABIDE", "ADHD200"], required=True)
    parser.add_argument("--fold", type=int, default=0)
    arguments = parser.parse_args()
    run(arguments.dataset, arguments.fold)
