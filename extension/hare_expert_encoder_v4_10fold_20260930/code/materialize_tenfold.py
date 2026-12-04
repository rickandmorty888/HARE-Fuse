"""Reconstruct fold inputs on ROAR from deduplicated, ID-checked source views."""
import hashlib
import json
import shutil
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(str(_EXTENSION_ROOT / 'hare_expert_encoder_v4_10fold_20260930'))
EXPECTED_AUC = [0.6847058823529412, 0.8407843137254902, 0.7099686028257457,
                0.8084772370486656, 0.7295918367346939, 0.7802197802197802,
                0.8383353341336536, 0.7995198079231692, 0.746298519407763,
                0.7623529411764705]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def main():
    manifest = json.loads((ROOT / 'COMPACT_MANIFEST.json').read_text())
    master_path = ROOT / 'MASTER_VIEWS.npz'
    if sha(master_path) != manifest['master_sha256']:
        raise RuntimeError('master source hash mismatch')
    with np.load(master_path, allow_pickle=False) as master:
        ids = master['ids'].astype(str)
        y = master['y'].astype(int)
        bold = master['bold'].astype(np.float32)
        fc = master['fc'].astype(np.float32)
    if len(ids) != 1007 or len(set(ids)) != 1007:
        raise RuntimeError('master subject IDs invalid')
    lookup = {sid: i for i, sid in enumerate(ids)}
    for k in range(1, 10):
        part = ROOT / f'fold_{k}' / 'input'
        thin = part / 'COMPACT_SCORES.npz'
        dataset = part / 'dataset.npz'
        baseline = part / 'frozen_HARE.npz'
        if dataset.exists() or baseline.exists():
            raise RuntimeError(f'refuse to overwrite fold {k} input')
        expected = manifest['folds'][str(k)]
        if sha(thin) != expected['compact_scores_sha256']:
            raise RuntimeError(f'fold {k} compact scores hash mismatch')
        with np.load(thin, allow_pickle=False) as b:
            ti = b['train_ids'].astype(str)
            vi = b['valid_ids'].astype(str)
            ty = b['train_y'].astype(int)
            vy = b['valid_y'].astype(int)
            inner = b['train_inner_fold'].astype(int)
            members = b['baseline_hare_valid_member_logits']
        if (len(ti) != expected['train_n'] or len(vi) != expected['valid_n']
                or len(set(ti)) != len(ti) or len(set(vi)) != len(vi)
                or set(ti) & set(vi) or set(inner) != set(range(5))):
            raise RuntimeError(f'fold {k} ID/fold structure mismatch')
        tindex = np.array([lookup[sid] for sid in ti])
        vindex = np.array([lookup[sid] for sid in vi])
        if not np.array_equal(y[tindex], ty) or not np.array_equal(y[vindex], vy):
            raise RuntimeError(f'fold {k} labels differ from master')
        auc = roc_auc_score(vy, expit(members).mean(0))
        if abs(auc - EXPECTED_AUC[k]) > 1e-12:
            raise RuntimeError(f'fold {k} baseline AUC {auc} differs from paper')
        np.savez_compressed(dataset, train_ids=ti, train_y=ty,
                            valid_ids=vi, valid_y=vy, train_inner_fold=inner,
                            train_bold=bold[tindex], valid_bold=bold[vindex],
                            train_fc=fc[tindex], valid_fc=fc[vindex])
        shutil.copyfile(thin, baseline)
        (part / 'dataset.json').write_text(json.dumps({
            'outer_fold': k, 'train_n': len(ti), 'validation_n': len(vi),
            'test_n_excluded': 1007 - len(ti) - len(vi),
            'outer_test_data_exported': False,
            'output_sha256': sha(dataset),
            'original_local_dataset_sha256': expected['dataset_sha256'],
            'original_local_baseline_sha256': expected['baseline_sha256'],
            'source_master_sha256': manifest['master_sha256'],
            'baseline_validation_AUROC': float(auc)}, indent=2), encoding='utf8')
        print(f'MATERIALIZED fold={k} train={len(ti)} valid={len(vi)} '
              f'auc={auc:.12f} data={dataset.stat().st_size}', flush=True)
    print('TENFOLD_INPUT_READY', flush=True)


if __name__ == '__main__':
    main()
