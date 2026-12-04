"""Package immutable historical HARE scores/representations; never refit them."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from contracts import ContractError, load_bundle


def logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ContractError("probabilities must be finite and strictly between 0 and 1")
    return np.log(p / (1 - p))


def prepare(dataset: Path, train_oof: Path, valid_hare: Path,
            valid_anchor: Path, member_logits: Path, features: Path | None, lineage: Path,
            output: Path) -> Path:
    if output.exists() or output.with_suffix(".json").exists():
        raise ContractError("output exists; refusing overwrite")
    dataset_manifest_path = dataset.with_suffix(".json")
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("outer_test_data_exported") is not False or dataset_manifest.get("output_sha256") != hashlib.sha256(dataset.read_bytes()).hexdigest():
        raise ContractError("dataset manifest/hash mismatch")
    with np.load(dataset, allow_pickle=False) as data:
        train_ids, train_y = data["train_ids"].astype(str), data["train_y"].astype(int)
        valid_ids, valid_y = data["valid_ids"].astype(str), data["valid_y"].astype(int)
        inner_fold = data["train_inner_fold"].astype(int)
        if features is None:
            train_feature = np.asarray(data["train_fc"], np.float32)
            valid_feature = np.asarray(data["valid_fc"], np.float32)
    oof = pd.read_csv(train_oof, dtype={"subject_id": str})
    if not {"subject_id", "y_true", "inner_fold", "anchor_logit", "final_logit"} <= set(oof):
        raise ContractError("train OOF columns missing")
    if not np.array_equal(oof.subject_id.astype(str).to_numpy(), train_ids):
        raise ContractError("train OOF IDs/order mismatch")
    if not np.array_equal(oof.y_true.to_numpy(dtype=int), train_y) or not np.array_equal(oof.inner_fold.to_numpy(dtype=int), inner_fold):
        raise ContractError("train OOF labels/folds mismatch")

    def validation_csv(path: Path) -> np.ndarray:
        frame = pd.read_csv(path, dtype={"subject_id": str})
        if not {"subject_id", "y_true", "y_prob"} <= set(frame):
            raise ContractError(f"{path}: missing subject_id/y_true/y_prob")
        if not np.array_equal(frame.subject_id.to_numpy(), valid_ids):
            raise ContractError(f"{path}: validation IDs/order mismatch")
        if not np.array_equal(frame.y_true.to_numpy(dtype=int), valid_y):
            raise ContractError(f"{path}: validation labels mismatch")
        return logit(frame.y_prob.to_numpy(float))

    hare_valid = validation_csv(valid_hare)
    anchor_valid = validation_csv(valid_anchor)
    with np.load(member_logits, allow_pickle=False) as members:
        if not np.array_equal(members["valid_ids"].astype(str), valid_ids):
            raise ContractError("historical committee IDs/order mismatch")
        member_values = np.asarray(members["member_logits"], dtype=np.float64)
    if member_values.shape != (5, len(valid_ids)) or not np.isfinite(member_values).all():
        raise ContractError("historical committee must contain five finite logit rows")
    replay = (1 / (1 + np.exp(-np.clip(member_values, -60, 60)))).mean(axis=0)
    if not np.allclose(replay, 1 / (1 + np.exp(-hare_valid)), atol=1e-7, rtol=0):
        raise ContractError("historical five-member replay differs from frozen HARE CSV")
    if features is not None:
        with np.load(features, allow_pickle=False) as rep:
            if not np.array_equal(rep["train_ids"].astype(str), train_ids) or not np.array_equal(rep["valid_ids"].astype(str), valid_ids):
                raise ContractError("frozen representation IDs/order mismatch")
            train_feature = np.asarray(rep["train_features"], np.float32)
            valid_feature = np.asarray(rep["valid_features"], np.float32)
    if train_feature.ndim != 2 or valid_feature.ndim != 2 or train_feature.shape[0] != len(train_ids) or valid_feature.shape[0] != len(valid_ids) or train_feature.shape[1] != valid_feature.shape[1] or not np.isfinite(train_feature).all() or not np.isfinite(valid_feature).all():
        raise ContractError("frozen representation shape/nonfinite failure")
    provenance = json.loads(lineage.read_text(encoding="utf-8"))
    if provenance.get("name") != "frozen_HARE" or provenance.get("family") != "baseline":
        raise ContractError("lineage must identify the immutable historical baseline")
    provenance["anchor_feature_semantics"] = ("canonical_raw_static_FC_train_only_PCA_in_extension"
                                               if features is None else "externally_supplied_frozen_representation")
    provenance["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (dataset, train_oof, valid_hare, valid_anchor, member_logits, lineage)
                                   + (() if features is None else (features,))}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, train_ids=train_ids, train_y=train_y,
                        valid_ids=valid_ids, valid_y=valid_y,
                        train_inner_fold=inner_fold,
                        baseline_hare_train_logit=oof.final_logit.to_numpy(float),
                        baseline_hare_valid_logit=hare_valid,
                        baseline_anchor_train_logit=oof.anchor_logit.to_numpy(float),
                        baseline_anchor_valid_logit=anchor_valid,
                        baseline_hare_valid_member_logits=member_values,
                        baseline_hare_train_features=train_feature,
                        baseline_hare_valid_features=valid_feature)
    provenance["data_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    load_bundle(output, baseline=True)
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--train-oof", type=Path, required=True)
    p.add_argument("--valid-hare", type=Path, required=True)
    p.add_argument("--valid-anchor", type=Path, required=True)
    p.add_argument("--member-logits", type=Path, required=True)
    p.add_argument("--features", type=Path)
    p.add_argument("--lineage", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(prepare(a.dataset, a.train_oof, a.valid_hare,
                  a.valid_anchor, a.member_logits, a.features, a.lineage, a.output))


if __name__ == "__main__":
    main()
