"""Fusion ablation on the frozen V11 F0 identity (aligned with
run_joint_auxiliary.py / run_negative_control_ungated.py).

For every fold and committee member, five prediction variants are produced
from the same frozen components (V10_ROOT R2_K0.10 residuals + paired PLS +
residual head; lambda from v11 bootstrap_evidence.csv lambda_D0):

    anchor   : mean over members of the calibrated anchor probability
    single   : stored F0 validation prediction (selected auxiliary family)
    joint    : z_anchor + sum_b lambda_D0_b * Delta_b   (Delta = 0.35 tanh(r/0.35))
    forced   : z_anchor + sum_b 1.0 * Delta_b           (ungated, lambda=1)
    unbounded: z_anchor + sum_b lambda_D0_b * r_b       (Delta = raw logit, no bound)

Committee averaging is in probability space (sigmoid per member, then mean),
matching the main-text joint result exactly.

Outputs: EVIDENCE_FIGURES/fusion_ablation_predictions.csv
         EVIDENCE_FIGURES/fusion_ablation_metrics.csv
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

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

_ORIG = SimpleImputer.transform


def _compat(self, X):
    if not hasattr(self, "_fill_dtype"):
        self._fill_dtype = getattr(self, "_fit_dtype", np.asarray(self.statistics_).dtype)
    return _ORIG(self, X)


SimpleImputer.transform = _compat

HERE = Path(str(_SOURCE_ROOT / "experiments"))
V10_PATH = HERE / "v9_post_confirmatory_exploratory" / "run_v10_cross_view_representation.py"
V10_ROOT = Path(str(_WORK_ROOT / 'results/versioned_experiments/v10_cross_view_representation_exploratory_v1'))
V11 = Path(str(_WORK_ROOT / 'results/versioned_experiments/v11_architecture_closure_exploratory_v1'))
OUT = Path(str(_WORK_ROOT / "evidence"))
D = ("ABIDE", "ADHD200", "COBRE", "CNP")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


V10 = load_module("fusable", V10_PATH)
V9D = V10.V9D
for mod in (V9D, V9D.V84A, V9D.V84A.V83, V9D.V84A.V83.V83A, V9D.V84A.V83.V83A.V81,
            V9D.V84A.V83.V83A.V81.V80, V10, V10.V9B):
    if hasattr(mod, "DATASETS"):
        mod.DATASETS = D


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def bh_fdr(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    prev = 1.0
    for i in reversed(range(n)):
        prev = min(prev, pvals[order[i]] * n / (i + 1))
        q[order[i]] = prev
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    single = pd.read_csv(OUT / "v11_f0_predictions.csv", dtype={"subject_id": str})
    rows = []

    for ds in D:
        engine, _ = V9D.V80.configure(ds)
        data = engine.V54.load_views(ds)
        for fold in range(10):
            ev_path = V11 / ds / f"outer_fold_{fold}" / "F0" / "bootstrap_evidence.csv"
            if not ev_path.exists():
                continue
            be = pd.read_csv(ev_path)
            candidates = be.loc[be.lambda_D0 > 0]
            split = engine.V54.split_8_1_1(ds, fold)
            val_idx = engine.split_indexes(data, split, "validation")[0]
            state = V9D.load_train_state(ds, fold, engine, data, split)
            anchor = state["anchor"]
            config = V10_ROOT / ds / f"outer_fold_{fold}" / "R2_K0.10"
            lam = {r.auxiliary: float(r.lambda_D0) for r in candidates.itertuples()}
            fams = list(lam.keys())

            sp = single[(single.dataset.eq(ds)) & (single.fold.eq(fold))]
            pa_m, pj_m, pf_m, pu_m = [], [], [], []
            for m in range(5):
                latent = config / "shared_latent" / f"inner_fold_{m}"
                pre = joblib.load(latent / "preprocessor.joblib")
                arrays = engine.V54.transform(pre, data, val_idx)
                enc_a = engine.load_encoder(latent / "encoders" / f"{anchor}.pt")
                anchor_rep = engine.V54.encode(enc_a, engine.V54.family_values(anchor, arrays))
                cal_a = np.asarray(state["members"][m]["calibrated"][anchor], float)
                za = logit(cal_a)
                zj, zu, zub = za.copy(), za.copy(), za.copy()
                for fam in fams:
                    res_dir = config / "residuals" / fam / f"inner_fold_{m}"
                    if not (res_dir / "paired_pls.joblib").exists():
                        continue
                    paired = joblib.load(res_dir / "paired_pls.joblib")
                    residual = engine.load_residual(res_dir / "residual_checkpoint.pt")
                    enc_x = engine.load_encoder(latent / "encoders" / f"{fam}.pt")
                    aux_rep = engine.V54.encode(enc_x, engine.V54.family_values(fam, arrays))
                    comp_a, comp_b = paired.transform(anchor_rep, aux_rep)
                    shared = np.column_stack((comp_a, comp_b, comp_a * comp_b,
                                              np.abs(comp_a - comp_b))).astype(np.float32)
                    delta = engine.V62.predict_correction(residual, shared)
                    zj = zj + lam[fam] * delta
                    zu = zu + 1.0 * delta
                    residual.bound = 1e6  # raw logit (no 0.35 tanh bound)
                    delta_raw = engine.V62.predict_correction(residual, shared)
                    residual.bound = 0.35
                    zub = zub + lam[fam] * delta_raw
                pa_m.append(cal_a)
                pj_m.append(1.0 / (1.0 + np.exp(-zj)))
                pf_m.append(1.0 / (1.0 + np.exp(-zu)))
                pu_m.append(1.0 / (1.0 + np.exp(-zub)))
            p_anchor = np.mean(pa_m, axis=0)
            p_joint = np.mean(pj_m, axis=0)
            p_forced = np.mean(pf_m, axis=0)
            p_unbounded = np.mean(pu_m, axis=0)

            if len(sp) != len(p_anchor):
                raise RuntimeError(f"{ds} f{fold} mismatch {len(sp)} vs {len(p_anchor)}")
            for i, r in enumerate(sp.itertuples()):
                rows.append({"dataset": ds, "fold": fold, "subject_id": r.subject_id,
                             "y_true": r.y_true, "p_anchor": float(p_anchor[i]),
                             "p_single": r.p_f0, "p_joint": float(p_joint[i]),
                             "p_forced": float(p_forced[i]),
                             "p_unbounded": float(p_unbounded[i])})
            print(f"[{ds} f{fold}] done ({len(fams)} candidates: {fams})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fusion_ablation_predictions.csv", index=False)

    print("\n=== fold-mean metrics (anchor / single / joint / forced / unbounded) ===")
    metric_rows = []
    for ds in D:
        g = df[df.dataset.eq(ds)]
        y = g.y_true.to_numpy(int)
        print(f"-- {ds} (n={len(g)})")
        out = {}
        for key in ("p_anchor", "p_single", "p_joint", "p_forced", "p_unbounded"):
            auc_folds, prc_folds, brier_folds, nll_folds = [], [], [], []
            for fold, part in g.groupby("fold"):
                yy = part.y_true.to_numpy(int)
                pp = np.clip(part[key].to_numpy(float), 1e-7, 1 - 1e-7)
                auc_folds.append(roc_auc_score(yy, pp))
                prc_folds.append(average_precision_score(yy, pp))
                brier_folds.append(brier_score_loss(yy, pp))
                nll_folds.append(log_loss(yy, pp, labels=[0, 1]))
            out[key] = (np.mean(auc_folds), np.mean(prc_folds), np.mean(brier_folds), np.mean(nll_folds))
            print("  %-11s AUROC=%.4f  AUPRC=%.4f  Brier=%.4f  NLL=%.4f" % (
                key, *out[key]))
        # pooled AUROC + fold-level paired one-sided t vs anchor (BH-FDR across variants)
        variants = ["p_single", "p_joint", "p_forced", "p_unbounded"]
        ps = []
        for v in variants:
            deltas = []
            for fold, part in g.groupby("fold"):
                deltas.append(roc_auc_score(part.y_true, part[v])
                              - roc_auc_score(part.y_true, part.p_anchor))
            d = np.asarray(deltas)
            ps.append(stats.ttest_1samp(d, 0).pvalue / 2 if d.mean() > 0 else 1.0)
        qs = bh_fdr(np.asarray(ps))
        for v, p, q in zip(variants, ps, qs):
            print("     vs anchor: %-11s p=%.4f q=%.4f%s" % (v, p, q, "*" if q < 0.05 else ""))
            metric_rows.append({"dataset": ds, "variant": v, "p_one_sided": float(p), "q_fdr": float(q)})
    pd.DataFrame(metric_rows).to_csv(OUT / "fusion_ablation_metrics.csv", index=False)
    print("\n[done] fusion_ablation_predictions.csv / fusion_ablation_metrics.csv")


if __name__ == "__main__":
    main()
