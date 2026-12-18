"""Adaptive-manifold leave-one-out Gamma-Poisson conjugate Empirical-Bayes count denoiser."""
from __future__ import annotations

import math
import warnings
from typing import Iterator
import numpy as np
import scipy.sparse as sp
import torch

from ._doublet import gpu_batched_knn


def _build_loo_transition_operator(
    Z_emb: np.ndarray,
    device: torch.device,
) -> tuple[sp.csr_matrix, int]:
    """Build 1-step leave-one-out Gaussian manifold transition matrix P_1 (IVF-Flat above 50k)."""
    N = Z_emb.shape[0]
    if N <= 1:
        return sp.eye(N, format="csr", dtype=np.float32), 1
    Z_t = torch.as_tensor(Z_emb, dtype=torch.float32, device=device)
    k_den = max(min(15, N - 1), min(50, int(round(math.sqrt(N) * 0.35))))
    self_pos = torch.arange(N, dtype=torch.long, device=device)
    dists, nbrs = gpu_batched_knn(Z_t, Z_t, k=k_den, self_ref_pos=self_pos)
    sig_col = min(k_den - 1, max(4, k_den // 3))
    sig = dists[:, sig_col : sig_col + 1].clamp(min=1e-4)
    W = torch.exp(-0.5 * (dists / sig) ** 2)
    W = W / W.sum(dim=1, keepdim=True).clamp(min=1e-12)

    rows_k = np.repeat(np.arange(N, dtype=np.int32), k_den)
    cols_k = nbrs.detach().cpu().numpy().astype(np.int32).ravel()
    vals_k = W.detach().cpu().numpy().astype(np.float32).ravel()
    P_1 = sp.csr_matrix((vals_k, (rows_k, cols_k)), shape=(N, N), dtype=np.float32)
    return P_1, k_den


def _two_step_self_return(P_1: sp.csr_matrix) -> np.ndarray:
    """Exact 2-step self-return probability d_i^(2) = (P_1^2)_ii = sum_j (P_1)_ij (P_1)_ji in O(nnz(P_1))."""
    return np.asarray(P_1.multiply(P_1.T).sum(axis=1)).ravel().astype(np.float64)


def _prepare_effective_counts(
    X_csr: sp.csr_matrix,
    batch_idx: np.ndarray,
    phi_b: np.ndarray | None,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    N = X_csr.shape[0]
    if phi_b is not None:
        phi_cell = np.maximum(phi_b[batch_idx].astype(np.float64), 1.0)
        X_eff_csr = sp.diags(1.0 / phi_cell) @ X_csr
    else:
        phi_cell = np.ones(N, dtype=np.float64)
        X_eff_csr = X_csr
    L = np.asarray(X_eff_csr.sum(axis=1)).ravel().astype(np.float64)
    return X_eff_csr.tocsr(), phi_cell, L


def _to_device_csr(P_1: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    N = P_1.shape[0]
    crow = torch.as_tensor(P_1.indptr, dtype=torch.int32, device=device)
    col_p = torch.as_tensor(P_1.indices, dtype=torch.int32, device=device)
    val_p = torch.as_tensor(P_1.data, dtype=torch.float32, device=device)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return torch.sparse_csr_tensor(crow, col_p, val_p, size=(N, N), device=device)


def denoise_adaptive_manifold_eb_gene_iter(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    gene_indices: np.ndarray | None = None,
    chunk_genes: int | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Fast GPU/CPU two-step lazy streaming exact-LOO EB denoiser yielding (g0, g1, mu_eb_block).

    Applies P_1 twice on device and subtracts the exact 2-step self-return diagonal
    d2_i = sum_j (P_1)_ij (P_1)_ji without materializing P_2 = P_1 @ P_1 or dense (N, G).
    """
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    P_1, _ = _build_loo_transition_operator(Z_emb, device)
    d2 = _two_step_self_return(P_1)
    X_eff_csr, phi_cell, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
    L_safe = np.maximum(L, 1.0)
    L1 = np.maximum(P_1 @ L_safe, 1.0)
    L_nbr2 = P_1 @ (P_1 @ L_safe) - d2 * L_safe
    has_2hop = L_nbr2 > 1e-6
    L_nbr = np.where(has_2hop, L_nbr2, L1)
    L_nbr = np.maximum(L_nbr, 1e-6)

    if gene_indices is not None:
        g_idx = np.asarray(gene_indices, dtype=np.int64)
        X_sub_csc = X_eff_csr[:, g_idx].tocsc()
        th_all = np.maximum(theta_g[g_idx].astype(np.float64), 1.0)
    else:
        X_sub_csc = X_eff_csr.tocsc()
        th_all = np.maximum(theta_g.astype(np.float64), 1.0)

    G_sub = X_sub_csc.shape[1]
    if chunk_genes is None:
        chunk_genes = max(16, min(512, int(64_000_000 // max(N, 1))))

    use_gpu = (device.type == "cuda") and (P_1.nnz < (1 << 31))
    P1_dev = _to_device_csr(P_1, device) if use_gpu else None
    L_safe_t = torch.as_tensor(L_safe, dtype=torch.float32, device=device) if use_gpu else None
    L_nbr_t = torch.as_tensor(L_nbr, dtype=torch.float32, device=device) if use_gpu else None
    d2_t = torch.as_tensor(d2, dtype=torch.float32, device=device)[:, None] if use_gpu else None
    has_2hop_t = torch.as_tensor(has_2hop, dtype=torch.bool, device=device)[:, None] if use_gpu else None
    phi_t = torch.as_tensor(phi_cell, dtype=torch.float32, device=device) if use_gpu else None
    all_2hop = bool(np.all(has_2hop))

    for g0 in range(0, G_sub, chunk_genes):
        g1 = min(G_sub, g0 + chunk_genes)
        Xg_np = X_sub_csc[:, g0:g1].toarray()
        if use_gpu and P1_dev is not None:
            Xg_t = torch.as_tensor(Xg_np, dtype=torch.float32, device=device)
            P1_X_t = torch.matmul(P1_dev, Xg_t)
            X_nbr2_t = (torch.matmul(P1_dev, P1_X_t) - d2_t * Xg_t).clamp(min=0.0)
            X_nbr_t = X_nbr2_t if all_2hop else torch.where(has_2hop_t, X_nbr2_t, P1_X_t)
            mu_p = (X_nbr_t / L_nbr_t[:, None]) * L_safe_t[:, None]
            th_t = torch.as_tensor(th_all[g0:g1], dtype=torch.float32, device=device)[None, :]
            mu_c = ((mu_p * (th_t + Xg_t) / (th_t + mu_p).clamp(min=1e-12)) * phi_t[:, None]).detach().cpu().numpy().astype(np.float32)
        else:
            Xg_f = Xg_np.astype(np.float64)
            P1_X = P_1 @ Xg_f
            X_nbr2 = np.maximum(P_1 @ P1_X - d2[:, None] * Xg_f, 0.0)
            X_nbr = X_nbr2 if all_2hop else np.where(has_2hop[:, None], X_nbr2, P1_X)
            mu_p = (X_nbr / L_nbr[:, None]) * L_safe[:, None]
            th_c = th_all[g0:g1][None, :]
            mu_c = ((mu_p * (th_c + Xg_f) / np.maximum(th_c + mu_p, 1e-12)) * phi_cell[:, None]).astype(np.float32)
        yield g0, g1, mu_c


def denoise_adaptive_manifold_eb_iter(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    gene_indices: np.ndarray | None = None,
    chunk_rows: int = 2048,
    axis: str = "cells",
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Streaming exact leave-one-out two-step adaptive-manifold EB denoiser."""
    if axis == "genes":
        yield from denoise_adaptive_manifold_eb_gene_iter(
            X_csr, Z_emb, theta_g, batch_idx, device,
            phi_b=phi_b, gene_indices=gene_indices, chunk_genes=chunk_rows if chunk_rows <= 1024 else None,
        )
        return

    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    P_1, _ = _build_loo_transition_operator(Z_emb, device)
    d2 = _two_step_self_return(P_1)
    X_eff_csr, phi_cell, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
    L_safe = np.maximum(L, 1.0)
    L1 = np.maximum(P_1 @ L_safe, 1.0)
    L_nbr2 = P_1 @ (P_1 @ L_safe) - d2 * L_safe
    has_2hop = L_nbr2 > 1e-6
    L_nbr = np.maximum(np.where(has_2hop, L_nbr2, L1), 1e-6)

    if gene_indices is not None:
        g_idx = np.asarray(gene_indices, dtype=np.int64)
        X_sub = X_eff_csr[:, g_idx].tocsr()
        th = np.maximum(theta_g[g_idx].astype(np.float64), 1.0)[None, :]
    else:
        X_sub = X_eff_csr
        th = np.maximum(theta_g.astype(np.float64), 1.0)[None, :]

    for s0 in range(0, N, chunk_rows):
        e0 = min(N, s0 + chunk_rows)
        P1_chunk = P_1[s0:e0]
        P2_chunk = P1_chunk @ P_1
        nz_cols = np.unique(P2_chunk.indices)
        if nz_cols.size > 0:
            X_nbr_c = (P2_chunk[:, nz_cols] @ X_sub[nz_cols]).toarray().astype(np.float64)
        else:
            X_nbr_c = np.zeros((e0 - s0, X_sub.shape[1]), dtype=np.float64)
        X_arr_c = X_sub[s0:e0].toarray().astype(np.float64)
        X_nbr2 = np.maximum(X_nbr_c - d2[s0:e0, None] * X_arr_c, 0.0)
        h2_c = has_2hop[s0:e0]
        if not np.all(h2_c):
            P1_X_c = (P1_chunk @ X_sub).toarray().astype(np.float64)
            X_nbr2 = np.where(h2_c[:, None], X_nbr2, P1_X_c)
        p_prior_c = X_nbr2 / L_nbr[s0:e0, None]
        mu_prior_c = p_prior_c * L_safe[s0:e0, None]
        mu_c = ((mu_prior_c * (th + X_arr_c) / np.maximum(th + mu_prior_c, 1e-12)) * phi_cell[s0:e0, None]).astype(np.float32)
        yield s0, e0, mu_c


def denoise_adaptive_manifold_eb(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    return_sparse_operator: bool = False,
    gene_indices: np.ndarray | None = None,
    chunk_rows: int = 2048,
) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
    """Compute exact local-manifold leave-one-out Gamma-Poisson conjugate EB denoised expression rates."""
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    if return_sparse_operator:
        P_1, _ = _build_loo_transition_operator(Z_emb, device)
        _, _, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
        if N <= 100_000:
            P_2 = (P_1 @ P_1).tocsr()
            P_out = (P_2 - sp.diags(P_2.diagonal(), format="csr")).tocsr()
            P_out.eliminate_zeros()
            rs = np.asarray(P_out.sum(axis=1)).ravel()
            deg = rs <= 1e-6
            if np.any(deg):
                # Fallback to 1-hop LOO for degenerate rows with zero 2-hop off-diagonal weight
                mask_2 = sp.diags((~deg).astype(np.float32))
                mask_1 = sp.diags(deg.astype(np.float32))
                P_out = (mask_2 @ P_out + mask_1 @ P_1).tocsr()
        else:
            P_out = P_1
        return P_out, L.astype(np.float32)

    G_out = int(len(gene_indices)) if gene_indices is not None else G
    mu_eb = np.empty((N, G_out), dtype=np.float32)
    for g0, g1, mu_g in denoise_adaptive_manifold_eb_gene_iter(
        X_csr,
        Z_emb,
        theta_g,
        batch_idx,
        device,
        phi_b=phi_b,
        gene_indices=gene_indices,
    ):
        mu_eb[:, g0:g1] = mu_g
    return mu_eb
