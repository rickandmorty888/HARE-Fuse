from __future__ import annotations

import math

import numpy as np


def infer_n_roi(n_edges: int) -> int:
    n_roi = int((1 + math.sqrt(1 + 8 * n_edges)) / 2)
    if n_roi * (n_roi - 1) // 2 != n_edges:
        raise ValueError(f"Cannot infer ROI count from {n_edges} upper-triangle edges.")
    return n_roi


def fc_vector_to_matrix(fc_vector: np.ndarray, n_roi: int | None = None) -> np.ndarray:
    """Convert upper-triangle FC vectors to symmetric matrices.

    The diagonal is set to zero because self-connectivity is not an observed
    edge in the stored upper-triangle vector.
    """

    x = np.asarray(fc_vector, dtype=np.float32)
    squeeze = False
    if x.ndim == 1:
        x = x.reshape(1, -1)
        squeeze = True
    n_roi = infer_n_roi(x.shape[1]) if n_roi is None else int(n_roi)
    expected = n_roi * (n_roi - 1) // 2
    if x.shape[1] != expected:
        raise ValueError(f"Expected {expected} edges for n_roi={n_roi}, got {x.shape[1]}.")
    out = np.zeros((x.shape[0], n_roi, n_roi), dtype=np.float32)
    iu = np.triu_indices(n_roi, k=1)
    out[:, iu[0], iu[1]] = x
    out[:, iu[1], iu[0]] = x
    return out[0] if squeeze else out
