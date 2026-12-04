from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def infer_n_roi_from_edges(n_edges: int) -> int:
    n = int((1 + math.sqrt(1 + 8 * n_edges)) / 2)
    if n * (n - 1) // 2 != n_edges:
        raise ValueError(f"Cannot infer ROI count from {n_edges} edges.")
    return n


def fc_vector_to_profile_matrix(x: torch.Tensor, n_roi: int | None = None) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError("Expected edge matrix shaped (n_subjects, n_edges).")
    if n_roi is None:
        n_roi = infer_n_roi_from_edges(x.shape[1])
    mats = x.new_zeros((x.shape[0], n_roi, n_roi))
    tri = torch.triu_indices(n_roi, n_roi, offset=1, device=x.device)
    mats[:, tri[0], tri[1]] = x
    mats[:, tri[1], tri[0]] = x
    return mats


def profile_matrix_to_fc_vector(mats: torch.Tensor) -> torch.Tensor:
    if mats.ndim != 3 or mats.shape[1] != mats.shape[2]:
        raise ValueError("Expected FC matrix shaped (n_subjects, n_roi, n_roi).")
    tri = torch.triu_indices(mats.shape[1], mats.shape[2], offset=1, device=mats.device)
    return mats[:, tri[0], tri[1]]


def masked_roi_reconstruction_batch(x: torch.Tensor, mask_rate: float, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    mats = fc_vector_to_profile_matrix(x)
    b, n_roi, _ = mats.shape
    roi_mask = torch.rand((b, n_roi), device=x.device, generator=generator) < mask_rate
    empty = ~roi_mask.any(dim=1)
    if empty.any():
        fallback = torch.randint(0, n_roi, (int(empty.sum()),), device=x.device, generator=generator)
        roi_mask[empty, fallback] = True
    edge_mask_matrix = roi_mask[:, :, None] | roi_mask[:, None, :]
    edge_mask = profile_matrix_to_fc_vector(edge_mask_matrix.float()).bool()
    x_masked = x.masked_fill(edge_mask, 0.0)
    return x_masked, edge_mask


def augment_edges(x: torch.Tensor, edge_dropout: float = 0.15, edge_noise: float = 0.03, roi_dropout: float = 0.05) -> torch.Tensor:
    out = x.clone()
    if edge_dropout > 0:
        keep = torch.rand_like(out) > edge_dropout
        out = out * keep.float()
    if edge_noise > 0:
        out = out + torch.randn_like(out) * edge_noise
    if roi_dropout > 0:
        mats = fc_vector_to_profile_matrix(out)
        b, n_roi, _ = mats.shape
        roi_mask = torch.rand((b, n_roi), device=out.device) < roi_dropout
        block = roi_mask[:, :, None] | roi_mask[:, None, :]
        mats = mats.masked_fill(block, 0.0)
        out = profile_matrix_to_fc_vector(mats)
    return out


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
