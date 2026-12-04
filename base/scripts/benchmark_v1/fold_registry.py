"""Frozen ordinary stratified 10-fold protocol for the AI benchmark."""
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()
import pandas as pd

RESULTS = Path(str(_WORK_ROOT / 'results/benchmark_10fold_v1'))

def normalize_id(value):
    return str(value).strip().split('.')[0].zfill(7)

def load_manifest(dataset):
    path = RESULTS / "manifests" / f"{dataset}_outer10fold_manifest.csv"
    frame = pd.read_csv(path, dtype={"subject_id": str})
    frame["subject_id"] = frame["subject_id"].map(normalize_id)
    values = sorted(frame["outer_fold"].astype(int).unique())
    if values == list(range(1, 11)):
        frame["fold0"] = frame["outer_fold"].astype(int) - 1
    elif values == list(range(10)):
        frame["fold0"] = frame["outer_fold"].astype(int)
    else:
        raise RuntimeError(f"Unexpected folds: {values}")
    return frame, path

def split_8_1_1(dataset, test_fold):
    if test_fold not in range(10):
        raise ValueError("test_fold must be 0..9")
    frame, path = load_manifest(dataset)
    validation_fold = (test_fold + 1) % 10
    test = frame.loc[frame.fold0.eq(test_fold)].copy()
    validation = frame.loc[frame.fold0.eq(validation_fold)].copy()
    train = frame.loc[~frame.fold0.isin([test_fold, validation_fold])].copy()
    sets = [set(x.subject_id) for x in (train, validation, test)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("split overlap")
    if set.union(*sets) != set(frame.subject_id) or sum(map(len, sets)) != len(frame):
        raise RuntimeError("split union mismatch")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        if part["label"].nunique() != 2:
            raise RuntimeError(f"{dataset} fold {test_fold} {name} is single-class")
    return {"train": train, "validation": validation, "test": test,
            "test_fold": test_fold, "validation_fold": validation_fold,
            "manifest_path": str(path)}

def assert_no_test(index_subject_ids, test_subject_ids):
    overlap = set(map(normalize_id, index_subject_ids)) & set(map(normalize_id, test_subject_ids))
    if overlap:
        raise RuntimeError(f"OUTER_TEST_ACCESS_DENIED: {len(overlap)} subjects")
