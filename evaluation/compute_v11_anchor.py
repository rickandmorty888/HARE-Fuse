"""Extract the frozen canonical anchor predictions on the V11 F0 validation
partition (4 datasets x 10 folds).

The v11 F0 run stored only the fused HARE probability per subject; the anchor
(static-FC family committee, calibrated) is recovered from the same frozen
state the v11 runner used (V9D.load_train_state -> members[calibrated][anchor],
mean over 5 members). F0 probabilities come from the stored
validation_predictions.csv.

Output: EVIDENCE_FIGURES/v11_f0_predictions.csv
  (dataset, fold, subject_id, y_true, p_anchor, p_f0, threshold, y_pred_f0)

Also prints per-dataset fold-mean AUROC for the extracted anchor (sanity check
against the manuscript Table 2 anchor row).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

_ORIG = SimpleImputer.transform


def _compat(self, X):
    if not hasattr(self, "_fill_dtype"):
        self._fill_dtype = getattr(self, "_fit_dtype", np.asarray(self.statistics_).dtype)
    return _ORIG(self, X)


SimpleImputer.transform = _compat

HERE = Path(str(_SOURCE_ROOT / "experiments"))
V10_PATH = HERE / "v9_post_confirmatory_exploratory" / "run_v10_cross_view_representation.py"
V11 = Path(str(_WORK_ROOT / 'results/versioned_experiments/v11_architecture_closure_exploratory_v1'))
OUT = Path(str(_WORK_ROOT / "evidence"))
D = ("ABIDE", "ADHD200", "COBRE", "CNP")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


V10 = load_module("v11anchor", V10_PATH)
V9D = V10.V9D
for mod in (V9D, V9D.V84A, V9D.V84A.V83, V9D.V84A.V83.V83A, V9D.V84A.V83.V83A.V81,
            V9D.V84A.V83.V83A.V81.V80, V10, V10.V9B):
    if hasattr(mod, "DATASETS"):
        mod.DATASETS = D


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fold_anchor_auc = []
    for ds in D:
        engine, _ = V9D.V80.configure(ds)
        data = engine.V54.load_views(ds)
        for fold in range(10):
            pred_path = V11 / ds / f"outer_fold_{fold}" / "F0" / "validation_predictions.csv"
            if not pred_path.exists():
                continue
            fp = pd.read_csv(pred_path, dtype={"subject_id": str})
            split = engine.V54.split_8_1_1(ds, fold)
            state = V9D.load_train_state(ds, fold, engine, data, split)
            anchor = state["anchor"]
            cal = np.mean([np.asarray(m["calibrated"][anchor], float)
                           for m in state["members"]], axis=0)
            if len(cal) != len(fp):
                raise RuntimeError(f"{ds} fold {fold}: anchor {len(cal)} vs F0 {len(fp)}")
            for i, r in enumerate(fp.itertuples()):
                rows.append({
                    "dataset": ds, "fold": fold, "subject_id": r.subject_id,
                    "y_true": int(r.y_true), "p_anchor": float(cal[i]),
                    "p_f0": float(r.y_prob), "threshold": float(r.threshold),
                    "y_pred_f0": int(r.y_pred),
                })
            if len(np.unique(fp.y_true)) > 1:
                fold_anchor_auc.append((ds, fold, roc_auc_score(fp.y_true, cal)))
            print(f"[{ds} fold {fold}] anchor extracted ({len(cal)} subjects)", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v11_f0_predictions.csv", index=False)
    print("\n[wrote] v11_f0_predictions.csv", flush=True)

    print("\nanchor fold-mean AUROC per dataset (sanity vs manuscript Table 2):", flush=True)
    aucs = pd.DataFrame(fold_anchor_auc, columns=["dataset", "fold", "auc"])
    for ds in D:
        g = aucs[aucs.dataset.eq(ds)]
        if len(g):
            print(f"  {ds}: mean={g.auc.mean():.4f} sd={g.auc.std(ddof=1):.4f} (n={len(g)})", flush=True)
    print("\npooled anchor AUROC:", flush=True)
    for ds in D:
        g = frame[frame.dataset.eq(ds)]
        print(f"  {ds}: pooled={roc_auc_score(g.y_true, g.p_anchor):.4f} "
              f"F0={roc_auc_score(g.y_true, g.p_f0):.4f}", flush=True)


if __name__ == "__main__":
    main()
