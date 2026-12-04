from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


EPS = 1e-6


def upper_triangle(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[-1], k=1)
    return mat[..., iu[0], iu[1]]


def robust_corrcoef(seg: np.ndarray, eps: float = EPS) -> tuple[np.ndarray, dict[str, int]]:
    """Correlation matrix for ROI x T windows without zero-variance warnings."""
    if seg.ndim != 2:
        raise ValueError(f"Expected ROI x T window, got {seg.shape}")
    roi = seg.shape[0]
    before_nan = int(np.isnan(seg).sum())
    before_inf = int(np.isinf(seg).sum())
    clean = np.nan_to_num(seg.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    centered = clean - clean.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=1))
    valid = scale > eps
    invalid_roi_signals = ~valid
    corr = np.zeros((roi, roi), dtype=np.float32)
    if np.any(valid):
        normed = np.zeros_like(centered, dtype=np.float32)
        normed[valid] = centered[valid] / scale[valid, None]
        corr = normed @ normed.T
        corr[~valid, :] = 0.0
        corr[:, ~valid] = 0.0
    np.fill_diagonal(corr, 0.0)
    corr_nan = int(np.isnan(corr).sum())
    corr_inf = int(np.isinf(corr).sum())
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr.astype(np.float32), {
        "zero_variance_rois": int(invalid_roi_signals.sum()),
        "invalid_roi_signals": int(invalid_roi_signals.sum()),
        "invalid_window": int(not np.any(valid)),
        "input_nan": before_nan,
        "input_inf": before_inf,
        "corr_nan_before_cleanup": corr_nan,
        "corr_inf_before_cleanup": corr_inf,
        "corr_nan_after_cleanup": int(np.isnan(corr).sum()),
        "corr_inf_after_cleanup": int(np.isinf(corr).sum()),
    }


class DynamicFCDistributionTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, window_size: int = 10, stride: int | None = None) -> None:
        self.window_size = int(window_size)
        self.stride = stride
        self.diagnostics_: dict[str, int] = {}

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> "DynamicFCDistributionTransformer":
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"DynamicFCDistributionTransformer expects N x ROI x T, got {x.shape}")
        n, roi, t = x.shape
        stride = self.window_size if self.stride is None else int(self.stride)
        skipped_windows = 0
        if t < self.window_size:
            starts = [0]
            skipped_windows = 1
        else:
            starts = list(range(0, t - self.window_size + 1, stride))
        if not starts:
            starts = [0]
        feats = []
        time_axis = np.arange(len(starts), dtype=np.float32)
        time_axis = (time_axis - time_axis.mean()) / max(float(time_axis.std()), EPS)
        affected_subjects: set[int] = set()
        affected_windows = 0
        zero_variance_roi_windows = 0
        invalid_roi_signals = 0
        invalid_windows = 0
        input_nan_before_cleanup = 0
        input_inf_before_cleanup = 0
        corr_nan_before_cleanup = 0
        corr_inf_before_cleanup = 0
        corr_nan_after_cleanup = 0
        corr_inf_after_cleanup = 0
        for subj_idx, subj in enumerate(x.astype(np.float32)):
            edges = []
            for start in starts:
                seg = subj[:, start : start + self.window_size]
                corr, diag = robust_corrcoef(seg)
                if diag["zero_variance_rois"] or diag["input_nan"] or diag["input_inf"] or diag["corr_nan_before_cleanup"] or diag["corr_inf_before_cleanup"]:
                    affected_subjects.add(subj_idx)
                    affected_windows += 1
                zero_variance_roi_windows += diag["zero_variance_rois"]
                invalid_roi_signals += diag["invalid_roi_signals"]
                invalid_windows += diag["invalid_window"]
                input_nan_before_cleanup += diag["input_nan"]
                input_inf_before_cleanup += diag["input_inf"]
                corr_nan_before_cleanup += diag["corr_nan_before_cleanup"]
                corr_inf_before_cleanup += diag["corr_inf_before_cleanup"]
                corr_nan_after_cleanup += diag["corr_nan_after_cleanup"]
                corr_inf_after_cleanup += diag["corr_inf_after_cleanup"]
                edges.append(upper_triangle(corr))
            e = np.stack(edges, axis=0)
            mean = e.mean(axis=0)
            std = e.std(axis=0)
            abs_mean = np.maximum(np.abs(mean), EPS)
            cv = std / abs_mean
            mn = e.min(axis=0)
            mx = e.max(axis=0)
            rg = mx - mn
            if len(starts) > 1:
                slope = (time_axis.reshape(-1, 1) * e).mean(axis=0) / max(float((time_axis**2).mean()), EPS)
                instability = np.abs(np.diff(e, axis=0)).mean(axis=0)
            else:
                slope = np.zeros_like(mean)
                instability = np.zeros_like(mean)
            feats.append(np.concatenate([mean, std, cv, mn, mx, rg, slope, instability]))
        arr = np.asarray(feats, dtype=np.float32)
        self.diagnostics_ = {
            "window_size": self.window_size,
            "stride": stride,
            "n_windows": len(starts),
            "n_dynamic_features": int(arr.shape[1]),
            "affected_subjects": len(affected_subjects),
            "affected_windows": affected_windows,
            "zero_variance_roi_windows": zero_variance_roi_windows,
            "invalid_roi_signals": invalid_roi_signals,
            "invalid_windows": invalid_windows,
            "input_nan_before_cleanup": input_nan_before_cleanup,
            "input_inf_before_cleanup": input_inf_before_cleanup,
            "corr_nan_before_cleanup": corr_nan_before_cleanup,
            "corr_inf_before_cleanup": corr_inf_before_cleanup,
            "corr_nan_after_cleanup": corr_nan_after_cleanup,
            "corr_inf_after_cleanup": corr_inf_after_cleanup,
            "skipped_windows": skipped_windows,
            "output_nan": int(np.isnan(arr).sum()),
            "output_inf": int(np.isinf(arr).sum()),
        }
        return arr


class TemporalStabilityTransformer(BaseEstimator, TransformerMixin):
    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> "TemporalStabilityTransformer":
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"TemporalStabilityTransformer expects N x ROI x T, got {x.shape}")
        x = x.astype(np.float32)
        mean = x.mean(axis=2)
        std = x.std(axis=2)
        var = x.var(axis=2)
        diff = np.diff(x, axis=2)
        amp_var = np.abs(diff).mean(axis=2)
        energy = np.mean(x * x, axis=2)
        cv = std / np.maximum(np.abs(mean), EPS)
        x0 = x[:, :, :-1] - x[:, :, :-1].mean(axis=2, keepdims=True)
        x1 = x[:, :, 1:] - x[:, :, 1:].mean(axis=2, keepdims=True)
        ac = (x0 * x1).sum(axis=2) / np.maximum(np.sqrt((x0**2).sum(axis=2) * (x1**2).sum(axis=2)), EPS)
        if x.shape[2] > 2:
            xlag0 = x[:, :, :-2] - x[:, :, :-2].mean(axis=2, keepdims=True)
            xlag2 = x[:, :, 2:] - x[:, :, 2:].mean(axis=2, keepdims=True)
            ac2 = (xlag0 * xlag2).sum(axis=2) / np.maximum(np.sqrt((xlag0**2).sum(axis=2) * (xlag2**2).sum(axis=2)), EPS)
        else:
            ac2 = np.zeros_like(mean)
        centered_abs = np.abs(x - mean[:, :, None])
        entropy_proxy = np.log1p(std) + np.log1p(centered_abs.mean(axis=2))
        fft = np.abs(np.fft.rfft(x, axis=2))
        split = max(2, fft.shape[2] // 4)
        low = fft[:, :, 1:split].mean(axis=2) if split > 1 else np.zeros_like(mean)
        high = fft[:, :, split:].mean(axis=2) if split < fft.shape[2] else np.zeros_like(mean)
        # Pairwise synchrony stability summarized per subject to avoid huge time-series descriptors.
        sync_std = []
        global_instability = []
        topk_instability = []
        for subj in x:
            roi_instability = np.abs(np.diff(subj, axis=1)).mean(axis=1)
            topk = np.sort(roi_instability)[-min(10, len(roi_instability)) :]
            global_instability.append(
                np.asarray([roi_instability.mean(), roi_instability.std(), np.percentile(roi_instability, 90)], dtype=np.float32)
            )
            topk_instability.append(np.asarray([topk.mean(), topk.std(), topk.max()], dtype=np.float32))
            half = subj.shape[1] // 2
            c1, _ = robust_corrcoef(subj[:, :half])
            c2, _ = robust_corrcoef(subj[:, half:])
            sync_std.append(np.asarray([np.mean(np.abs(c2 - c1)), np.std(c2 - c1)], dtype=np.float32))
        out = np.concatenate(
            [
                mean,
                std,
                var,
                ac,
                ac2,
                amp_var,
                cv,
                entropy_proxy,
                energy,
                low,
                high,
                np.vstack(global_instability),
                np.vstack(topk_instability),
                np.vstack(sync_std),
            ],
            axis=1,
        )
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
