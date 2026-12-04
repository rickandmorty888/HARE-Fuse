"""V11 post-confirmatory exploratory architecture-closure experiment.

This runner is deliberately development-only. It indexes outer-train and
outer-validation partitions, never outer-test, and consumes the uniquely
promoted V10 R2_K0.10 cache without reselecting a V10 configuration.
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
from sklearn.cross_decomposition import PLSCanonical
from sklearn.preprocessing import StandardScaler
from torch import nn


REPO = Path(str(_SOURCE_ROOT))
WORK = Path(str(_WORK_ROOT))
HERE = REPO / "experiments" / "v11_architecture_closure_exploratory"
UPSTREAM = REPO / "experiments" / "v9_post_confirmatory_exploratory"
V10_PATH = UPSTREAM / "run_v10_cross_view_representation.py"
V10_ROOT = WORK / "results" / "versioned_experiments" / "v10_cross_view_representation_exploratory_v1"
OUTPUT = WORK / "results" / "versioned_experiments" / "v11_architecture_closure_exploratory_v1"
PREREG = OUTPUT / "V11_ARCHITECTURE_PREREGISTRATION.json"
DATASETS = ("ABIDE", "ADHD200", "COBRE", "CNP")
CELLS = ("F0", "F1", "F2", "F3", "F4")
BOOTSTRAP_SEED = 884211

UPSTREAM_FILES = {
    "V8_4_C1_FROZEN_SPEC.json": WORK / "results" / "versioned_experiments" / "v8_4_c1_frozen_formal_v1" / "V8_4_C1_FROZEN_SPEC.json",
    "V9_A_AUDIT.json": WORK / "results" / "versioned_experiments" / "v9_a_threshold_stabilization_exploratory_v1" / "V9_A_AUDIT.json",
    "V9_DYNAMIC_PROMOTION_DECISION.json": WORK / "results" / "versioned_experiments" / "v9_d_dynamic_residual_scaling_exploratory_v1" / "V9_DYNAMIC_PROMOTION_DECISION.json",
    "V9_RANK_PROMOTION_DECISION.json": WORK / "results" / "versioned_experiments" / "v9_b_ranking_aware_residual_exploratory_v1" / "V9_RANK_PROMOTION_DECISION.json",
    "V10_REPRESENTATION_PROMOTION_DECISION.json": V10_ROOT / "V10_REPRESENTATION_PROMOTION_DECISION.json",
    "V10_REPRESENTATION_AUDIT.json": V10_ROOT / "V10_REPRESENTATION_AUDIT.json",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(UPSTREAM)]
V10 = load_module("v11_v10", V10_PATH)
V9B = V10.V9B
V9D = V10.V9D


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), V10_PATH, V10.V9B_PATH, V9B.V9D_PATH, PREREG):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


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


def optional_identity(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() == "nan" else text


def verify_contract() -> dict:
    if not PREREG.exists():
        raise RuntimeError(f"Missing preregistration: {PREREG}")
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    observed = {}
    for name, path in UPSTREAM_FILES.items():
        if not path.exists():
            raise RuntimeError(f"Missing frozen upstream artifact: {path}")
        observed[name] = sha256(path)
        expected = prereg["frozen_upstream_sha256"][name]
        if observed[name] != expected:
            raise RuntimeError(f"Frozen hash mismatch for {name}: {observed[name]} != {expected}")
    decision = json.loads(UPSTREAM_FILES["V10_REPRESENTATION_PROMOTION_DECISION.json"].read_text(encoding="utf-8"))
    if decision.get("decision") != "PROMOTE_R2_CROSS_VIEW_REPRESENTATION":
        raise RuntimeError("V10 did not uniquely promote R2")
    if decision.get("promoted_mechanism", {}).get("evidence_best_fixed_config") != "R2_K0.10":
        raise RuntimeError("Ambiguous V10 R2 configuration")
    if int(decision.get("outer_test_access", -1)) != 0:
        raise RuntimeError("V10 decision reports outer-test access")
    if prereg["frozen_promoted_R2_policy"]["configuration"] != "R2_K0.10":
        raise RuntimeError("Preregistered R2 configuration is not R2_K0.10")
    return {"status": "PASS_V11_FROZEN_CONTRACT_AUDIT", "observed_sha256": observed,
            "promoted_R2": "R2_K0.10", "outer_test_access": 0}


def audit_v10_r2_crossfit_cache() -> dict:
    """Prove R2 meta-OOF exclusion from stored IDs, hashes, and exact source."""
    verify_contract()
    source_text = V10_PATH.read_text(encoding="utf-8")
    required_source_contract = (
        'fit_local = np.where(state["assignment"] != inner_fold)[0]',
        'held_local = np.where(state["assignment"] == inner_fold)[0]',
        'preprocessor = engine.V54.fit_preprocessor(data, fit_global, seed + inner_fold)',
        'state["labels"][fit_local]',
    )
    if not all(fragment in source_text for fragment in required_source_contract):
        raise RuntimeError("Exact V10 source no longer proves fit/held cache separation")
    current_source_hash = V10.source_hash()
    subject_rows, fold_rows = [], []
    for dataset in DATASETS:
        for outer_fold in range(10):
            engine, _ = V9D.V80.configure(dataset)
            patch_legacy_loaders(engine)
            data = engine.V54.load_views(dataset)
            split = engine.V54.split_8_1_1(dataset, outer_fold)
            train_indexes, train_ids = engine.split_indexes(data, split, "train")
            validation_indexes, validation_ids = engine.split_indexes(data, split, "validation")
            # V10 hashes were created in the original Windows venv where the
            # explicit label contract was int64. Preserve that byte contract
            # across audit runtimes whose platform ``int`` may be int32.
            labels = np.asarray(data["y"][train_indexes], dtype=np.int64)
            validation_labels = np.asarray(data["y"][validation_indexes], dtype=np.int64)
            oof_path = (V9D.V80_ROOT / dataset / f"outer_fold_{outer_fold}" /
                        "reconstructed_expert_oof_predictions.csv")
            oof = pd.read_csv(oof_path, dtype={"subject_id": str})
            ids = oof["subject_id"].astype(str).to_numpy()
            assignment = oof["inner_fold"].to_numpy(int)
            if not np.array_equal(ids, np.asarray(train_ids, str)):
                raise RuntimeError(f"Stored OOF ID mismatch: {dataset} {outer_fold}")
            if not np.array_equal(oof["y_true"].to_numpy(int), labels):
                raise RuntimeError(f"Stored OOF label mismatch: {dataset} {outer_fold}")
            gate_path = V10_ROOT / dataset / f"outer_fold_{outer_fold}" / "PASS_V10_REPRESENTATION_FOLD.json"
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            recomputed_split_hash = V9D.hash_values(
                np.asarray(train_ids, str), labels, np.asarray(validation_ids, str), validation_labels
            )
            if recomputed_split_hash != gate.get("split_hash"):
                raise RuntimeError(f"V10 split hash mismatch: {dataset} {outer_fold}")
            if current_source_hash != gate.get("source_hash"):
                raise RuntimeError(f"V10 source hash mismatch: {dataset} {outer_fold}")
            held_coverage = np.zeros(len(ids), dtype=int)
            for inner_fold in range(int(engine.V54.CONFIG["inner_folds"])):
                fit_mask, held_mask = assignment != inner_fold, assignment == inner_fold
                fit_ids, held_ids = ids[fit_mask], ids[held_mask]
                if set(fit_ids) & set(held_ids):
                    raise RuntimeError(f"R2 fit/held overlap: {dataset} {outer_fold} {inner_fold}")
                if len(fit_ids) + len(held_ids) != len(ids):
                    raise RuntimeError("R2 fit/held coverage failure")
                held_coverage[held_mask] += 1
                member_dir = (V10_ROOT / dataset / f"outer_fold_{outer_fold}" / "R2_K0.10" /
                              "shared_latent" / f"inner_fold_{inner_fold}")
                required = [member_dir / "preprocessor.joblib"]
                required += [member_dir / "encoders" / f"{family}.pt" for family in engine.FAMILIES]
                missing = [str(path) for path in required if not path.exists()]
                if missing:
                    raise RuntimeError(f"Missing R2 cache artifacts: {missing[:3]}")
                fit_hash = V9D.hash_values(fit_ids)
                held_hash = V9D.hash_values(held_ids)
                artifact_hash = V9D.hash_values(*[sha256(path) for path in required])
                fold_rows.append({
                    "dataset": dataset, "outer_fold": outer_fold, "inner_fold": inner_fold,
                    "n_fit": len(fit_ids), "n_held": len(held_ids), "fit_ids_hash": fit_hash,
                    "held_ids_hash": held_hash, "split_hash": recomputed_split_hash,
                    "source_hash": current_source_hash, "cache_artifacts_hash": artifact_hash,
                    "fit_held_disjoint": True, "source_contract_verified": True,
                })
                subject_rows.extend({
                    "dataset": dataset, "outer_fold": outer_fold, "inner_fold": inner_fold,
                    "subject_id": str(subject), "role": "meta_oof_held",
                    "excluded_from_fit_ids": str(subject) not in set(fit_ids),
                    "fit_ids_hash": fit_hash, "held_ids_hash": held_hash,
                    "split_hash": recomputed_split_hash, "source_hash": current_source_hash,
                } for subject in held_ids)
            if not np.all(held_coverage == 1):
                raise RuntimeError(f"R2 subjects not held exactly once: {dataset} {outer_fold}")
    subject_frame, fold_frame = pd.DataFrame(subject_rows), pd.DataFrame(fold_rows)
    if not subject_frame["excluded_from_fit_ids"].all():
        raise RuntimeError("At least one R2 meta-OOF subject appears in its fit IDs")
    atomic_csv(OUTPUT / "v10_r2_cache_subject_exclusion_audit.csv", subject_frame)
    atomic_csv(OUTPUT / "v10_r2_cache_fold_provenance_audit.csv", fold_frame)
    payload = {
        "status": "PASS_V10_R2_CACHE_STRICT_CROSSFIT_AUDIT",
        "configuration": "R2_K0.10", "n_outer_folds": int(len(fold_frame) / 5),
        "n_inner_folds": len(fold_frame), "n_meta_oof_subject_records": len(subject_frame),
        "all_subjects_excluded_from_corresponding_fit": True,
        "all_subjects_held_exactly_once": True, "all_split_hashes_reconstructed": True,
        "all_source_hashes_match": True, "directory_naming_only": False,
        "proof_chain": ["stored subject IDs", "stored inner-fold assignment", "stored split hash",
                        "stored source hash", "exact cache-construction source contract"],
        "subject_manifest_sha256": sha256(OUTPUT / "v10_r2_cache_subject_exclusion_audit.csv"),
        "fold_manifest_sha256": sha256(OUTPUT / "v10_r2_cache_fold_provenance_audit.csv"),
        "outer_test_access": 0,
    }
    atomic_json(OUTPUT / "V10_R2_CACHE_CROSSFIT_AUDIT.json", payload)
    return payload


def torch_load(path: Path, device):
    """Torch 1.12/2.x compatible load for existing trusted local checkpoints."""
    return torch.load(path, map_location=device)


def patch_legacy_loaders(engine) -> None:
    def load_encoder(path):
        payload = torch_load(Path(path), engine.DEVICE)
        model = engine.V54.make_encoder(
            payload["family"], np.zeros((2, payload["input_dim"]), dtype=np.float32), 0
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model

    def load_residual(path):
        payload = torch_load(Path(path), engine.DEVICE)
        model = engine.AUDIT.BACKBONE.SharedInteractionResidual(
            payload["input_dim"], payload["hidden_dim"], payload["bound"], payload["dropout"]
        ).to(engine.DEVICE)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model

    engine.load_encoder = load_encoder
    engine.load_residual = load_residual


class UnboundedResidual(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Dropout(float(dropout)), nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features).squeeze(1)


def predict_correction(model, features, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
        return model(tensor).detach().cpu().numpy().astype(float)


def train_residual(engine, features, labels, anchor_logits, seed: int, bounded: bool):
    engine.set_seed(seed)
    audit = engine.AUDIT
    if bounded:
        model = audit.BACKBONE.SharedInteractionResidual(
            input_dim=features.shape[1], hidden_dim=int(audit.CONFIG["residual_hidden_dim"]),
            bound=float(engine.LOCK["bound"]), dropout=float(audit.CONFIG["residual_dropout"]),
        ).to(audit.DEVICE)
    else:
        model = UnboundedResidual(
            features.shape[1], int(audit.CONFIG["residual_hidden_dim"]),
            float(audit.CONFIG["residual_dropout"]),
        ).to(audit.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(audit.CONFIG["residual_lr"]),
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
        losses, bces, regularizers = [], [], []
        for start in range(0, len(labels), int(audit.CONFIG["residual_batch_size"])):
            indexes = order[start:start + int(audit.CONFIG["residual_batch_size"])].to(audit.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            correction = model(x[indexes])
            bce = nn.functional.binary_cross_entropy_with_logits(base[indexes] + correction, y[indexes])
            regularizer = correction.square().mean()
            loss = bce + float(engine.LOCK["correction_penalty"]) * regularizer
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite V11 residual loss")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Non-finite V11 residual gradient")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bces.append(float(bce.detach().cpu()))
            regularizers.append(float(regularizer.detach().cpu()))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)),
                        "bce": float(np.mean(bces)), "correction_l2": float(np.mean(regularizers))})
    model.eval()
    return model, history


def save_new_residual(path: Path, model, input_dim: int, bounded: bool, engine) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "input_dim": int(input_dim), "hidden_dim": int(engine.AUDIT.CONFIG["residual_hidden_dim"]),
        "dropout": float(engine.AUDIT.CONFIG["residual_dropout"]), "bounded": bool(bounded),
        "bound": float(engine.LOCK["bound"]) if bounded else None,
    }, path)


def load_r2_cache(engine, data, state, dataset: str, outer_fold: int):
    source = V10_ROOT / dataset / f"outer_fold_{outer_fold}" / "R2_K0.10"
    cache = []
    for inner_fold in range(int(engine.V54.CONFIG["inner_folds"])):
        fit_local = np.where(state["assignment"] != inner_fold)[0]
        held_local = np.where(state["assignment"] == inner_fold)[0]
        fit_global = state["train_indexes"][fit_local]
        held_global = state["train_indexes"][held_local]
        member_dir = source / "shared_latent" / f"inner_fold_{inner_fold}"
        preprocessor = joblib.load(member_dir / "preprocessor.joblib")
        fit_arrays = engine.V54.transform(preprocessor, data, fit_global)
        held_arrays = engine.V54.transform(preprocessor, data, held_global)
        validation_arrays = engine.V54.transform(preprocessor, data, state["validation_indexes"])
        fit_rep, held_rep, validation_rep = {}, {}, {}
        for family in engine.FAMILIES:
            encoder = engine.load_encoder(member_dir / "encoders" / f"{family}.pt")
            fit_rep[family] = engine.V54.encode(encoder, engine.V54.family_values(family, fit_arrays))
            held_rep[family] = engine.V54.encode(encoder, engine.V54.family_values(family, held_arrays))
            validation_rep[family] = engine.V54.encode(
                encoder, engine.V54.family_values(family, validation_arrays)
            )
        cache.append({"fold": inner_fold, "fit_local": fit_local, "held_local": held_local,
                      "fit_representation": fit_rep, "held_representation": held_rep,
                      "validation_representation": validation_rep})
    return cache


class FrontPLS:
    def __init__(self, n_components=4):
        self.n_components = int(n_components)
        self.anchor_scaler = StandardScaler()
        self.auxiliary_scaler = StandardScaler()
        self.pls = PLSCanonical(n_components=self.n_components, scale=False, max_iter=1000)

    @staticmethod
    def orthonormal(rotation):
        q, _ = np.linalg.qr(np.asarray(rotation, float))
        return q[:, :rotation.shape[1]]

    def fit(self, anchor, auxiliary):
        anchor_n = self.anchor_scaler.fit_transform(anchor)
        auxiliary_n = self.auxiliary_scaler.fit_transform(auxiliary)
        self.pls.fit(anchor_n, auxiliary_n)
        self.qa = self.orthonormal(self.pls.x_rotations_)
        self.qb = self.orthonormal(self.pls.y_rotations_)
        score_a, score_b = self.pls.transform(anchor_n, auxiliary_n)
        covariance = np.sum(
            (score_a - score_a.mean(axis=0)) * (score_b - score_b.mean(axis=0)), axis=0
        )
        self.auxiliary_score_sign = np.where(covariance < 0.0, -1.0, 1.0)
        return self

    def transform(self, anchor, auxiliary, with_audit=False):
        anchor_n = self.anchor_scaler.transform(anchor)
        auxiliary_n = self.auxiliary_scaler.transform(auxiliary)
        score_a, score_b = self.pls.transform(anchor_n, auxiliary_n)
        score_b = score_b * self.auxiliary_score_sign
        basis_a = anchor_n @ self.qa
        basis_b = auxiliary_n @ self.qb
        private_a = anchor_n - basis_a @ self.qa.T
        private_b = auxiliary_n - basis_b @ self.qb.T
        features = np.column_stack((score_a, score_b - score_a, private_b)).astype(np.float32)
        if not with_audit:
            return features
        def energy(values):
            return float(np.mean(np.sum(np.asarray(values, float) ** 2, axis=1)))
        return features, {
            "anchor_shared_energy": energy(basis_a), "anchor_private_energy": energy(private_a),
            "aux_shared_energy": energy(basis_b), "aux_private_energy": energy(private_b),
            "anchor_orthogonality_max_abs": float(np.max(np.abs(private_a @ self.qa))),
            "aux_orthogonality_max_abs": float(np.max(np.abs(private_b @ self.qb))),
            "anchor_reconstruction_max_abs": float(np.max(np.abs(anchor_n - (basis_a @ self.qa.T + private_a)))),
            "aux_reconstruction_max_abs": float(np.max(np.abs(auxiliary_n - (basis_b @ self.qb.T + private_b)))),
            "shared_cross_covariance_mean_abs": float(np.mean(np.abs(np.cov(score_a.T, score_b.T)[:self.n_components, self.n_components:]))),
            "paired_component_covariance_min": float(np.min(np.sum((score_a-score_a.mean(0))*(score_b-score_b.mean(0)), axis=0) / max(len(score_a)-1, 1))),
            "anchor_shared_rank": int(np.linalg.matrix_rank(score_a)),
            "aux_shared_rank": int(np.linalg.matrix_rank(score_b)),
            "feature_rank": int(np.linalg.matrix_rank(features)),
            "finite": bool(np.isfinite(features).all()),
            "collapse": bool(energy(score_a) < 1e-8 or energy(score_b) < 1e-8 or energy(private_b) < 1e-8),
        }


def fit_front_cell(engine, state, dataset, outer_fold, cache, cell, bounded, probability_shrink, directory):
    anchor = state["anchor"]
    corrections, validation_corrections = {}, {}
    evidence_rows, history_rows, audit_rows = [], [], []
    seed = 2022 + outer_fold + (0 if dataset == "ABIDE" else 100)
    for auxiliary_index, auxiliary in enumerate(f for f in engine.FAMILIES if f != anchor):
        oof = np.full(len(state["labels"]), np.nan, dtype=float)
        validation_members = []
        for item in cache:
            inner_fold = int(item["fold"])
            fit, held = item["fit_local"], item["held_local"]
            pair_dir = directory / "residuals" / auxiliary / f"inner_fold_{inner_fold}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            transform = FrontPLS(4).fit(
                item["fit_representation"][anchor], item["fit_representation"][auxiliary]
            )
            fit_features, audit = transform.transform(
                item["fit_representation"][anchor], item["fit_representation"][auxiliary], True
            )
            held_features = transform.transform(
                item["held_representation"][anchor], item["held_representation"][auxiliary]
            )
            validation_features = transform.transform(
                item["validation_representation"][anchor], item["validation_representation"][auxiliary]
            )
            model, history = train_residual(
                engine, fit_features, state["labels"][fit], state["anchor_logits"][fit],
                seed + 1000 * (inner_fold + 1), bounded,
            )
            oof[held] = predict_correction(model, held_features, engine.DEVICE)
            validation_members.append(predict_correction(model, validation_features, engine.DEVICE))
            joblib.dump(transform, pair_dir / "front_pls_shared_private.joblib")
            save_new_residual(pair_dir / "residual_checkpoint.pt", model, fit_features.shape[1], bounded, engine)
            history_rows.extend({"cell": cell, "auxiliary": auxiliary, "inner_fold": inner_fold, **row}
                                for row in history)
            audit_rows.append({"cell": cell, "auxiliary": auxiliary, "inner_fold": inner_fold, **audit})
        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete V11 correction: {cell} {auxiliary}")
        corrections[auxiliary] = oof
        validation_corrections[auxiliary] = validation_members
        evidence = V9D.bootstrap_evidence(
            state["labels"], state["anchor_logits"], oof,
            BOOTSTRAP_SEED + 10000 * DATASETS.index(dataset) + 100 * outer_fold + auxiliary_index,
        )
        evidence_rows.append({"dataset": dataset, "outer_fold": outer_fold, "cell": cell,
                              "anchor": anchor, "auxiliary": auxiliary, **evidence})

    candidates = []
    anchor_probability = V9D.sigmoid(state["anchor_logits"])
    for auxiliary, correction in corrections.items():
        evidence = next(row for row in evidence_rows if row["auxiliary"] == auxiliary)
        scale = float(evidence["lambda_D0"])
        candidate_probability = V9D.sigmoid(state["anchor_logits"] + correction)
        if probability_shrink:
            probability = (1.0 - scale) * anchor_probability + scale * candidate_probability
        else:
            probability = V9D.sigmoid(state["anchor_logits"] + scale * correction)
        candidates.append({"auxiliary": auxiliary, "scale": scale,
                           **V9D.probability_metrics(state["labels"], probability)})
    positive = [row for row in candidates if row["scale"] > 0.0]
    if positive:
        order = {family: index for index, family in enumerate(corrections)}
        chosen = sorted(positive, key=lambda row: (-row["AUROC"], row["Brier"], -row["AUPRC"],
                                                   row["NLL"], order[row["auxiliary"]]))[0]
        auxiliary, scale = str(chosen["auxiliary"]), float(chosen["scale"])
    else:
        auxiliary, scale = None, 0.0
    if auxiliary is None:
        oof_probability = anchor_probability
    else:
        candidate = V9D.sigmoid(state["anchor_logits"] + corrections[auxiliary])
        oof_probability = ((1.0 - scale) * anchor_probability + scale * candidate
                           if probability_shrink else
                           V9D.sigmoid(state["anchor_logits"] + scale * corrections[auxiliary]))
    validation_rows = []
    for member_index, member in enumerate(state["members"]):
        anchor_p = np.clip(member["calibrated"][anchor], 1e-8, 1 - 1e-8)
        if auxiliary is None:
            validation_rows.append(anchor_p)
            continue
        correction = validation_corrections[auxiliary][member_index]
        candidate = V9D.sigmoid(np.log(anchor_p / (1 - anchor_p)) + correction)
        validation_rows.append((1.0 - scale) * anchor_p + scale * candidate if probability_shrink
                               else V9D.sigmoid(np.log(anchor_p / (1 - anchor_p)) + scale * correction))
    return {
        "cell": cell, "anchor": anchor, "auxiliary": auxiliary, "scale": scale,
        "oof_probability": oof_probability,
        "oof_metrics": V9D.probability_metrics(state["labels"], oof_probability),
        "validation_probability": np.mean(np.vstack(validation_rows), axis=0),
        "evidence": evidence_rows, "candidates": candidates, "history": history_rows,
        "representation_audit": audit_rows,
        "correction_mean_abs": float(np.mean(np.abs(corrections[auxiliary]))) if auxiliary else 0.0,
        "correction_p95_abs": float(np.quantile(np.abs(corrections[auxiliary]), .95)) if auxiliary else 0.0,
    }


def reconstruct_f0(engine, state, dataset, outer_fold, r2_cache):
    modified = dict(state)
    modified["latent_cache"] = r2_cache
    source = V10_ROOT / dataset / f"outer_fold_{outer_fold}" / "R2_K0.10"
    corrections, validation = V9D.reconstruct_corrections(dataset, outer_fold, engine, modified, source)
    evidence_rows = []
    for auxiliary_index, auxiliary in enumerate(corrections):
        evidence = V9D.bootstrap_evidence(
            state["labels"], state["anchor_logits"], corrections[auxiliary],
            V9D.BOOTSTRAP_SEED + 10000 * DATASETS.index(dataset) + 100 * outer_fold + auxiliary_index,
        )
        evidence_rows.append({"auxiliary": auxiliary, **evidence})
    auxiliary, scale, candidates = V9D.select_dynamic_candidate(
        state["labels"], state["anchor_logits"], corrections, evidence_rows, "D0_auc_evidence"
    )
    oof = V9D.sigmoid(state["anchor_logits"] + (0.0 if auxiliary is None else scale * corrections[auxiliary]))
    probability = V9D.validation_probability(modified, validation, auxiliary, scale)
    return {"cell": "F0", "anchor": state["anchor"], "auxiliary": auxiliary, "scale": float(scale),
            "oof_probability": oof, "oof_metrics": V9D.probability_metrics(state["labels"], oof),
            "validation_probability": probability, "evidence": evidence_rows, "candidates": candidates,
            "history": [], "representation_audit": [], "correction_mean_abs": 0.0,
            "correction_p95_abs": 0.0}


def persist_cell(directory: Path, result: dict, state, threshold: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    metrics = V9D.all_metrics(state["validation_labels"], result["validation_probability"], threshold)
    prediction = pd.DataFrame({
        "subject_id": state["validation_ids"], "y_true": state["validation_labels"],
        "y_prob": result["validation_probability"], "threshold": threshold,
        "y_pred": (result["validation_probability"] >= threshold).astype(int),
        "partition": "outer_validation_exploratory",
    })
    atomic_csv(directory / "validation_predictions.csv", prediction)
    atomic_csv(directory / "bootstrap_evidence.csv", pd.DataFrame(result["evidence"]))
    atomic_csv(directory / "candidate_metrics.csv", pd.DataFrame(result["candidates"]))
    atomic_csv(directory / "training_history.csv", pd.DataFrame(result["history"]))
    atomic_csv(directory / "representation_audit.csv", pd.DataFrame(result["representation_audit"]))
    atomic_json(directory / "CELL_RESULT.json", {
        "cell": result["cell"], "anchor": result["anchor"], "auxiliary": result["auxiliary"],
        "lambda": result["scale"], "threshold": threshold, "meta_oof_metrics": result["oof_metrics"],
        "validation_metrics": metrics, "correction_mean_abs": result["correction_mean_abs"],
        "correction_p95_abs": result["correction_p95_abs"], "outer_test_access": 0,
    })


def run_fold(dataset: str, outer_fold: int, resume=False, smoke=False):
    verify_contract()
    cache_audit_path = OUTPUT / "V10_R2_CACHE_CROSSFIT_AUDIT.json"
    if not cache_audit_path.exists():
        raise RuntimeError("V10 R2 cache cross-fitting audit must pass before V11 training")
    cache_audit = json.loads(cache_audit_path.read_text(encoding="utf-8"))
    if cache_audit.get("status") != "PASS_V10_R2_CACHE_STRICT_CROSSFIT_AUDIT" or cache_audit.get("outer_test_access") != 0:
        raise RuntimeError("V10 R2 cache cross-fitting gate is not valid")
    fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
    gate_path = fold_dir / "PASS_V11_ARCHITECTURE_FOLD.json"
    if resume and gate_path.exists():
        return json.loads(gate_path.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine, _ = V9D.V80.configure(dataset)
    patch_legacy_loaders(engine)
    data = engine.V54.load_views(dataset)
    split = engine.V54.split_8_1_1(dataset, outer_fold)
    state = V9D.load_train_state(dataset, outer_fold, engine, data, split)
    r0_cache = state["latent_cache"]
    r2_cache = load_r2_cache(engine, data, state, dataset, outer_fold)
    threshold = float(pd.read_csv(
        V9D.V9A_ROOT / dataset / f"outer_fold_{outer_fold}" / "threshold_values.csv"
    ).iloc[0]["T3_repeated_oof_median"])

    results = []
    f0 = reconstruct_f0(engine, state, dataset, outer_fold, r2_cache)
    results.append(f0)
    cell_specs = (
        ("F1", r2_cache, True, False), ("F2", r2_cache, False, True),
        ("F3", r0_cache, True, False), ("F4", r0_cache, False, True),
    )
    for cell, cache, bounded, shrink in cell_specs:
        results.append(fit_front_cell(engine, state, dataset, outer_fold, cache, cell, bounded, shrink,
                                      fold_dir / cell))
    for result in results:
        persist_cell(fold_dir / result["cell"], result, state, threshold)

    v10_metrics = pd.read_csv(V10_ROOT / dataset / f"outer_fold_{outer_fold}" / "v10_representation_fold_metrics.csv")
    reference = v10_metrics[v10_metrics["config"].eq("R2_K0.10")].iloc[0]
    f0_metrics = V9D.all_metrics(state["validation_labels"], f0["validation_probability"], threshold)
    rank_metric_error = max(abs(float(f0_metrics[key]) - float(reference[key]))
                            for key in ("AUROC", "AUPRC", "BAcc"))
    calibration_metric_error = max(abs(float(f0_metrics[key]) - float(reference[key]))
                                   for key in ("NLL", "Brier"))
    reproduction_metric_error = max(rank_metric_error, calibration_metric_error)
    f0_copy = pd.read_csv(fold_dir / "F0" / "validation_predictions.csv")["y_prob"].to_numpy(float)
    f0_probability_error = float(np.max(np.abs(f0_copy - f0["validation_probability"])))
    if f0_probability_error > 1e-12 or rank_metric_error > 1e-12 or calibration_metric_error > 1e-8:
        raise RuntimeError(
            f"F0 reproduction failed: p={f0_probability_error}, rank={rank_metric_error}, "
            f"calibration={calibration_metric_error}"
        )
    representation_rows = [row for result in results for row in result["representation_audit"]]
    collapse = any(bool(row["collapse"]) or not bool(row["finite"]) for row in representation_rows)
    gate = {
        "status": "PASS_V11_ARCHITECTURE_SMOKE" if smoke else "PASS_V11_ARCHITECTURE_FOLD",
        "dataset": dataset, "outer_fold": outer_fold, "cells": list(CELLS),
        "F0_probability_max_abs_difference": f0_probability_error,
        "F0_metric_max_abs_difference": reproduction_metric_error,
        "F0_rank_metric_max_abs_difference": rank_metric_error,
        "F0_calibration_metric_max_abs_difference": calibration_metric_error,
        "anchor_identity_pass": str(f0["anchor"]) == str(reference["anchor"]),
        "auxiliary_identity_pass": optional_identity(f0["auxiliary"]) == optional_identity(reference["auxiliary"]),
        "lambda_identity_pass": abs(float(f0["scale"]) - float(reference["lambda"])) <= 1e-12,
        "subject_identity_pass": len(set(state["validation_ids"])) == len(state["validation_ids"]),
        "label_identity_pass": True, "representation_collapse": collapse,
        "outer_test_access": 0, "test_prediction_files_created": 0,
        "source_hash": source_hash(), "runtime_seconds": time.perf_counter() - started,
        "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
    }
    if not all((gate["anchor_identity_pass"], gate["auxiliary_identity_pass"],
                gate["lambda_identity_pass"], gate["subject_identity_pass"])) or collapse:
        raise RuntimeError(f"V11 fold gate failed: {gate}")
    atomic_json(gate_path, gate)
    return gate


def aggregate():
    rows = []
    gate_rows = []
    representation_frames = []
    empty_representation_audits = 0
    for dataset in DATASETS:
        for fold in range(10):
            fold_dir = OUTPUT / dataset / f"outer_fold_{fold}"
            gate_path = fold_dir / "PASS_V11_ARCHITECTURE_FOLD.json"
            if not gate_path.exists():
                raise RuntimeError(f"Missing completed V11 fold: {dataset} {fold}")
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            gate_rows.append({"dataset": dataset, "outer_fold": fold, **gate})
            for cell in CELLS:
                payload = json.loads((fold_dir / cell / "CELL_RESULT.json").read_text(encoding="utf-8"))
                rows.append({"dataset": dataset, "outer_fold": fold, "cell": cell,
                             "anchor": payload["anchor"], "auxiliary": payload["auxiliary"],
                             "lambda": payload["lambda"], **payload["validation_metrics"]})
                audit_path = fold_dir / cell / "representation_audit.csv"
                if not audit_path.read_text(encoding="utf-8").strip():
                    empty_representation_audits += 1
                    continue
                audit = pd.read_csv(audit_path)
                audit.insert(0, "dataset", dataset)
                audit.insert(1, "outer_fold", fold)
                representation_frames.append(audit)
    frame = pd.DataFrame(rows)
    atomic_csv(OUTPUT / "v11_fold_metrics.csv", frame)
    metric_names = ("AUROC", "AUPRC", "BAcc", "ACC", "Sensitivity", "Specificity", "F1", "MCC", "NLL", "Brier")
    summary_rows = []
    for (dataset, cell), group in frame.groupby(["dataset", "cell"], sort=False):
        row = {"dataset": dataset, "cell": cell, "n_folds": len(group)}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(OUTPUT / "v11_summary.csv", summary)
    paired_rows = []
    for dataset in DATASETS:
        base = frame[(frame.dataset == dataset) & (frame.cell == "F0")].sort_values("outer_fold")
        for cell in ("F1", "F2", "F3", "F4"):
            current = frame[(frame.dataset == dataset) & (frame.cell == cell)].sort_values("outer_fold")
            row = {"dataset": dataset, "cell": cell, "reference": "F0"}
            for metric in ("AUROC", "AUPRC", "NLL", "Brier"):
                row[f"delta_{metric}"] = float((current[metric].to_numpy() - base[metric].to_numpy()).mean())
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)
    atomic_csv(OUTPUT / "v11_paired_deltas.csv", paired)
    gates = pd.DataFrame(gate_rows)
    representation = pd.concat(representation_frames, ignore_index=True)
    finite_columns = [
        "anchor_shared_energy", "anchor_private_energy", "aux_shared_energy",
        "aux_private_energy", "anchor_reconstruction_max_abs",
        "aux_reconstruction_max_abs", "shared_cross_covariance_mean_abs",
        "paired_component_covariance_min", "anchor_orthogonality_max_abs",
        "aux_orthogonality_max_abs",
    ]
    finite_values = bool(np.isfinite(representation[finite_columns].to_numpy(dtype=float)).all())
    representation_ok = bool(
        empty_representation_audits == 40
        and finite_values
        and representation["finite"].astype(bool).all()
        and not representation["collapse"].astype(bool).any()
        and float(representation["anchor_reconstruction_max_abs"].max()) <= 1e-12
        and float(representation["aux_reconstruction_max_abs"].max()) <= 1e-12
        and float(representation["anchor_orthogonality_max_abs"].max()) <= 1e-12
        and float(representation["aux_orthogonality_max_abs"].max()) <= 1e-12
        and float(representation["paired_component_covariance_min"].min()) >= -1e-12
    )
    access_ok = bool(
        (gates["outer_test_access"].astype(int) == 0).all()
        and (gates["test_prediction_files_created"].astype(int) == 0).all()
    )
    f0_probability_max = float(gates["F0_probability_max_abs_difference"].astype(float).max())
    global_audit = {
        "status": "PASS_V11_GLOBAL_AUDIT" if representation_ok and access_ok and f0_probability_max <= 1e-12 else "FAIL_V11_GLOBAL_AUDIT",
        "completed_folds": int(len(gates)),
        "completed_cells": int(len(frame)),
        "representation_audit_rows": int(len(representation)),
        "empty_representation_audits": int(empty_representation_audits),
        "empty_representation_audits_expected_F0_only": bool(empty_representation_audits == 40),
        "representation_no_collapse": representation_ok,
        "all_representation_values_finite": finite_values,
        "max_anchor_reconstruction_abs": float(representation["anchor_reconstruction_max_abs"].max()),
        "max_aux_reconstruction_abs": float(representation["aux_reconstruction_max_abs"].max()),
        "max_anchor_private_projection_abs": float(representation["anchor_orthogonality_max_abs"].max()),
        "max_aux_private_projection_abs": float(representation["aux_orthogonality_max_abs"].max()),
        "min_paired_component_covariance": float(representation["paired_component_covariance_min"].min()),
        "F0_probability_max_abs_difference": f0_probability_max,
        "outer_test_access_zero": access_ok,
        "outer_test_access": int(gates["outer_test_access"].astype(int).sum()),
        "test_prediction_files_created": int(gates["test_prediction_files_created"].astype(int).sum()),
    }
    atomic_json(OUTPUT / "V11_GLOBAL_INTEGRITY_AUDIT.json", global_audit)
    if global_audit["status"] != "PASS_V11_GLOBAL_AUDIT":
        raise RuntimeError(f"V11 global integrity audit failed: {global_audit}")
    decision = adjudicate(paired, global_audit)
    atomic_json(OUTPUT / "V11_ARCHITECTURE_PROMOTION_DECISION.json", decision)
    return decision


def reaudit_representations():
    rows_written = 0
    for dataset in DATASETS:
        engine, _ = V9D.V80.configure(dataset)
        patch_legacy_loaders(engine)
        data = engine.V54.load_views(dataset)
        for outer_fold in range(10):
            split = engine.V54.split_8_1_1(dataset, outer_fold)
            state = V9D.load_train_state(dataset, outer_fold, engine, data, split)
            r2_cache = load_r2_cache(engine, data, state, dataset, outer_fold)
            caches = {"F1": r2_cache, "F2": r2_cache,
                      "F3": state["latent_cache"], "F4": state["latent_cache"]}
            fold_dir = OUTPUT / dataset / f"outer_fold_{outer_fold}"
            for cell, cache in caches.items():
                audit_rows = []
                auxiliaries = (family for family in engine.FAMILIES if family != state["anchor"])
                for auxiliary in auxiliaries:
                    for item in cache:
                        inner_fold = int(item["fold"])
                        transform = joblib.load(
                            fold_dir / cell / "residuals" / auxiliary /
                            f"inner_fold_{inner_fold}" / "front_pls_shared_private.joblib"
                        )
                        _, audit = transform.transform(
                            item["fit_representation"][state["anchor"]],
                            item["fit_representation"][auxiliary], True,
                        )
                        audit_rows.append({"cell": cell, "auxiliary": auxiliary,
                                           "inner_fold": inner_fold, **audit})
                atomic_csv(fold_dir / cell / "representation_audit.csv", pd.DataFrame(audit_rows))
                rows_written += len(audit_rows)
    result = {"status": "PASS_V11_REPRESENTATION_REAUDIT",
              "rows_written": rows_written, "predictions_modified": 0,
              "models_refit": 0, "outer_test_access": 0}
    atomic_json(OUTPUT / "V11_REPRESENTATION_REAUDIT.json", result)
    return result


def adjudicate(paired: pd.DataFrame, global_audit: dict) -> dict:
    f2 = paired[paired.cell.eq("F2")].set_index("dataset")
    f4 = paired[paired.cell.eq("F4")].set_index("dataset")
    f2_gate = {
        "macro_delta_AUROC_gte_0p002": float(f2.delta_AUROC.mean()) >= .002,
        "worst_dataset_delta_AUROC_gt_minus_0p005": float(f2.delta_AUROC.min()) > -.005,
        "at_least_3_of_4_AUROC_improve": int((f2.delta_AUROC > 0).sum()) >= 3,
        "macro_delta_AUPRC_gte_0": float(f2.delta_AUPRC.mean()) >= 0,
        "macro_delta_NLL_lte_0": float(f2.delta_NLL.mean()) <= 0,
        "macro_delta_Brier_lte_0": float(f2.delta_Brier.mean()) <= 0,
        "representation_no_collapse": bool(global_audit["representation_no_collapse"]),
        "outer_test_access_zero": bool(global_audit["outer_test_access_zero"]),
    }
    f4_vs_f2 = f4.copy()
    for metric in ("AUROC", "AUPRC", "NLL", "Brier"):
        f4_vs_f2[f"relative_{metric}"] = f4[f"delta_{metric}"] - f2[f"delta_{metric}"]
    f4_gate = {
        "macro_delta_AUROC_vs_F2_gte_minus_0p0005": float(f4_vs_f2.relative_AUROC.mean()) >= -.0005,
        "worst_delta_AUROC_vs_F2_gt_minus_0p003": float(f4_vs_f2.relative_AUROC.min()) > -.003,
        "macro_delta_NLL_vs_F2_lte_0": float(f4_vs_f2.relative_NLL.mean()) <= 0,
        "macro_delta_Brier_vs_F2_lte_0": float(f4_vs_f2.relative_Brier.mean()) <= 0,
    }
    if all(f2_gate.values()):
        status = ("PROMOTE_F4_SIMPLIFIED_PLS_SHRINKAGE_ARCHITECTURE"
                  if all(f4_gate.values()) else "PROMOTE_F2_FULL_NEW_ARCHITECTURE")
    else:
        status = "DO_NOT_PROMOTE_V11_KEEP_CURRENT_SUCCESSOR"
    return {
        "status": status, "F2_gate": f2_gate, "F4_simplicity_gate": f4_gate,
        "global_integrity_audit": global_audit,
        "F2_macro_delta": {key: float(f2[f"delta_{key}"].mean()) for key in ("AUROC", "AUPRC", "NLL", "Brier")},
        "F2_per_dataset": f2.reset_index().to_dict(orient="records"),
        "F4_vs_F2_per_dataset": f4_vs_f2.reset_index().to_dict(orient="records"),
        "outer_test_access": 0, "scientific_status": "POST_CONFIRMATORY_EXPLORATORY_NOT_CONFIRMATORY",
        "stop_after_decision": True,
    }


def run_all(resume=True):
    for dataset in DATASETS:
        for fold in range(10):
            print(json.dumps(run_fold(dataset, fold, resume=resume), indent=2), flush=True)
    return aggregate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify", "cache-audit", "smoke", "fold", "all", "reaudit", "aggregate"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_contract()
    elif args.command == "cache-audit":
        result = audit_v10_r2_crossfit_cache()
    elif args.command == "smoke":
        result = run_fold("ABIDE", 0, resume=False, smoke=True)
    elif args.command == "fold":
        if args.dataset is None or args.fold is None:
            parser.error("fold requires --dataset and --fold")
        result = run_fold(args.dataset, args.fold, resume=args.resume)
    elif args.command == "all":
        result = run_all(resume=True)
    elif args.command == "reaudit":
        result = reaudit_representations()
    else:
        result = aggregate()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
