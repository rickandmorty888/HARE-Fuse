"""Fail-closed contracts for the frozen HARE plus new-expert experiment."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ContractError(ValueError):
    pass


def _ids(values, what: str) -> np.ndarray:
    result = np.asarray(values).astype(str).reshape(-1)
    if not len(result) or len(set(result)) != len(result) or any(not x for x in result):
        raise ContractError(f"{what}: empty or duplicate subject IDs")
    return result


def _vector(archive, key: str, n: int) -> np.ndarray:
    if key not in archive:
        raise ContractError(f"missing {key}")
    value = np.asarray(archive[key], dtype=np.float64).reshape(-1)
    if len(value) != n or not np.isfinite(value).all():
        raise ContractError(f"{key}: length/nonfinite failure")
    return value


def _features(archive, key: str, n: int) -> np.ndarray:
    if key not in archive:
        raise ContractError(f"missing {key}")
    value = np.asarray(archive[key], dtype=np.float32)
    if value.ndim != 2 or value.shape[0] != n or value.shape[1] < 1 or not np.isfinite(value).all():
        raise ContractError(f"{key}: shape/nonfinite failure")
    return value


def _check_lineage(manifest: dict, train_ids: np.ndarray, valid_ids: np.ndarray, fold: np.ndarray) -> None:
    if not manifest.get("source") or not manifest.get("source_sha256"):
        raise ContractError("source and source_sha256 must be pinned")
    if len(manifest["source_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in manifest["source_sha256"].lower()):
        raise ContractError("source_sha256 must be a SHA-256 hex digest")
    train_set, valid_set = set(train_ids), set(valid_ids)
    records = manifest.get("oof_folds")
    if not isinstance(records, list) or len(records) != 5:
        raise ContractError("five complete OOF lineage records are required")
    seen = set()
    for record in records:
        k = record.get("fold")
        if not isinstance(k, int) or k not in range(5) or k in seen:
            raise ContractError("invalid/duplicate lineage fold")
        seen.add(k)
        held = set(_ids(record.get("held_ids", []), "held_ids"))
        expected = set(train_ids[fold == k])
        if held != expected:
            raise ContractError(f"fold {k}: held IDs do not match canonical OOF assignment")
        if not held or held & valid_set:
            raise ContractError(f"fold {k}: held/validation overlap")
        for key in ("fit_ids", "checkpoint_ids", "preprocess_fit_ids"):
            values = set(map(str, record.get(key, [])))
            if not values or not values <= train_set - held or values & valid_set:
                raise ContractError(f"fold {k}: {key} contains held/validation or is empty")
    for key in ("validation_fit_ids", "validation_checkpoint_ids", "validation_preprocess_fit_ids"):
        values = set(map(str, manifest.get(key, [])))
        if not values or not values <= train_set or values & valid_set:
            raise ContractError(f"{key} contains validation IDs or is empty")


@dataclass(frozen=True)
class Bundle:
    name: str
    family: str
    train_ids: np.ndarray
    train_y: np.ndarray
    valid_ids: np.ndarray
    valid_y: np.ndarray
    inner_fold: np.ndarray
    train_logit: np.ndarray
    valid_logit: np.ndarray
    train_features: np.ndarray
    valid_features: np.ndarray
    valid_member_logits: np.ndarray | None
    provenance: dict
    data_sha256: str


def load_bundle(path: Path, *, baseline: bool = False) -> Bundle:
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if provenance.get("data_sha256") != digest:
        raise ContractError(f"{path}: data_sha256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        train_ids = _ids(data["train_ids"], "train_ids")
        valid_ids = _ids(data["valid_ids"], "valid_ids")
        n, m = len(train_ids), len(valid_ids)
        if set(train_ids) & set(valid_ids):
            raise ContractError("train/validation subject overlap")
        train_y_raw = _vector(data, "train_y", n)
        valid_y_raw = _vector(data, "valid_y", m)
        train_y = train_y_raw.astype(int)
        valid_y = valid_y_raw.astype(int)
        if not np.array_equal(train_y_raw, train_y) or not np.array_equal(valid_y_raw, valid_y):
            raise ContractError("labels must be exact integers")
        if not np.isin(train_y, [0, 1]).all() or not np.isin(valid_y, [0, 1]).all():
            raise ContractError("labels must be binary")
        fold_raw = _vector(data, "train_inner_fold", n)
        inner_fold = fold_raw.astype(int)
        if not np.array_equal(fold_raw, inner_fold):
            raise ContractError("inner folds must be exact integers")
        if set(inner_fold) != set(range(5)):
            raise ContractError("exactly five canonical inner folds are required")
        for k in range(5):
            if len(set(train_y[inner_fold == k])) != 2:
                raise ContractError(f"fold {k} lacks one label")
        prefix = "baseline_hare" if baseline else "expert"
        train_logit = _vector(data, f"{prefix}_train_logit", n)
        valid_logit = _vector(data, f"{prefix}_valid_logit", m)
        train_features = _features(data, f"{prefix}_train_features", n)
        valid_features = _features(data, f"{prefix}_valid_features", m)
        if baseline:
            _vector(data, "baseline_anchor_train_logit", n)
            _vector(data, "baseline_anchor_valid_logit", m)
            if "baseline_hare_valid_member_logits" not in data:
                raise ContractError("five historical committee logits are required")
            member = np.asarray(data["baseline_hare_valid_member_logits"], dtype=np.float64)
            if member.shape != (5, m) or not np.isfinite(member).all():
                raise ContractError("historical committee logits must be finite 5 x validation_n")
            mean_probability = (1 / (1 + np.exp(-np.clip(member, -60, 60)))).mean(axis=0)
            stored_probability = 1 / (1 + np.exp(-np.clip(valid_logit, -60, 60)))
            if not np.allclose(mean_probability, stored_probability, atol=1e-7, rtol=0):
                raise ContractError("committee mean does not replay frozen HARE probability")
        else:
            member = None
    _check_lineage(provenance, train_ids, valid_ids, inner_fold)
    if provenance.get("outer_validation_used_for_score_model_selection") is not False:
        raise ContractError("score/model validation-use attestation must explicitly be false")
    if provenance.get("outer_test_used") is not False:
        raise ContractError("test-use attestation must explicitly be false")
    if provenance.get("smoke") is True:
        raise ContractError("smoke artifacts cannot enter the extension analysis")
    name = str(provenance.get("name", ""))
    family = str(provenance.get("family", ""))
    if not name or not family:
        raise ContractError("name/family required")
    if baseline and (name != "frozen_HARE" or family != "baseline"):
        raise ContractError("baseline identity must be frozen_HARE/baseline")
    return Bundle(name, family, train_ids, train_y, valid_ids, valid_y,
                  inner_fold, train_logit, valid_logit, train_features,
                  valid_features, member, provenance, digest)


def check_aligned(baseline: Bundle, expert: Bundle) -> None:
    for key in ("train_ids", "train_y", "valid_ids", "valid_y", "inner_fold"):
        if not np.array_equal(getattr(baseline, key), getattr(expert, key)):
            raise ContractError(f"{expert.name}: {key} not aligned with baseline")
    if expert.name == baseline.name:
        raise ContractError("candidate duplicates baseline")
