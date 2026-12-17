"""Outlier-proof Q98 k-means++ micro-states & Entropy-Normalized GPU Block-Coordinate Z_orig Ridge-Intercept alignment."""
from __future__ import annotations

import math
import torch

from ._matrix import safe_quantile, safe_multinomial


def fast_kmeans_anchors(Z: torch.Tensor, M_target: int, seed: int = 0, n_tries: int = 3, n_lloyd: int = 10) -> torch.Tensor:
    """Unified best-of-n_tries k-means++ on Q98 norm-clipped Z with Lloyd refinement (>16.78M-safe)."""
    device = Z.device
    N = Z.shape[0]
    M = max(1, min(M_target, max(1, N // 25)))
    if M == 1:
        return torch.zeros(N, dtype=torch.long, device=device)
    Zc = Z - Z.mean(dim=0, keepdim=True)
    norms = Zc.norm(dim=1).clamp(min=1e-6)
    q98 = safe_quantile(norms, 0.98)
    Zr = Zc * (q98 / norms).clamp(max=1.0)[:, None]

    best_assign = None
    best_inertia = float("inf")
    for t in range(n_tries):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 13 + 97 * t)
        c_idx = torch.empty(M, dtype=torch.long, device=device)
        if t == 0:
            c_idx[0] = torch.argmin((Zr**2).sum(dim=1))
        else:
            c_idx[0] = torch.randint(0, N, (1,), device=device, generator=gen).item()
        min_d2 = ((Zr - Zr[c_idx[0]]) ** 2).sum(dim=1).clamp(min=0.0)
        for m in range(1, M):
            ps = float(min_d2.sum().item())
            if ps <= 1e-12:
                c_idx[m] = torch.randint(0, N, (1,), device=device, generator=gen).item()
            else:
                c_idx[m] = int(safe_multinomial(min_d2 / ps, 1, generator=gen).item())
            d2_new = ((Zr - Zr[c_idx[m]]) ** 2).sum(dim=1).clamp(min=0.0)
            min_d2 = torch.minimum(min_d2, d2_new)

        C = Zr[c_idx].clone()
        for _ in range(n_lloyd):
            assign = torch.empty(N, dtype=torch.long, device=device)
            c_norm2 = (C**2).sum(dim=1)[None, :]
            for s0 in range(0, N, 65536):
                e0 = min(N, s0 + 65536)
                d2 = ((Zr[s0:e0] ** 2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * (Zr[s0:e0] @ C.T)).clamp(min=0.0)
                assign[s0:e0] = torch.argmin(d2, dim=1)
            new_C = torch.zeros_like(C)
            cnts = torch.bincount(assign, minlength=M).float()
            new_C.index_add_(0, assign, Zr)
            ne = cnts > 0
            C[ne] = new_C[ne] / cnts[ne, None]

        iner = 0.0
        for s0 in range(0, N, 131072):
            e0 = min(N, s0 + 131072)
            iner += float(((Zr[s0:e0] - C[assign[s0:e0]]) ** 2).sum().item())
        if iner < best_inertia:
            best_inertia = iner
            best_assign = assign
    return best_assign


def batch_unique_safe_align(
    Z_orig: torch.Tensor,
    batch_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    B: int,
    n_rounds: int = 10,
    seed: int = 0,
) -> torch.Tensor:
    """GPU Block-Coordinate Z_orig Ridge-Intercept alignment with batch-entropy normalization.

    Uses contiguous O(N) batch grouping (zero O(B * N) mask scans) and continuous adaptive
    anchor capacity scaling smoothly above 40k cells up to 256 anchors for million-cell atlases.
    """
    device = Z_orig.device
    N, K = Z_orig.shape
    if B <= 1 or N < 2:
        return Z_orig

    # Continuous monotone anchor capacity: identical to min(100, N/30) for N <= 40k,
    # scaling smoothly as 0.5*sqrt(N) up to 256 for 1M-10M whole-organism atlases.
    cap_al = min(256, max(100, int(round(math.sqrt(N) * 0.5))))
    M_al = max(1, min(cap_al, max(2, int(round(N / 30.0))), N))
    batch_counts = torch.bincount(batch_idx, minlength=B).float().clamp(min=1.0)
    batch_priors = batch_counts / batch_counts.sum()
    lam_b = (0.2 * batch_counts / float(M_al)).clamp(min=1.0)[:, None]
    theta = 2.0 / max(math.log2(float(B)), 1.0)

    # Pre-group cell indices contiguously by batch ONCE -> O(N) instead of O(B * N) per round!
    b_ord = torch.argsort(batch_idx, stable=True)
    b_cnt = torch.bincount(batch_idx, minlength=B).cpu().numpy()
    b_starts = [0]
    for c in b_cnt:
        b_starts.append(b_starts[-1] + int(c))
    Z_ord = Z_orig[b_ord]
    w_ord = singlet_w[b_ord]
    b_idx_ord = batch_idx[b_ord]

    Z_cur = Z_ord.clone()
    sigma = 0.1
    n_blocks = 20
    block_size = max(1, (N + n_blocks - 1) // n_blocks)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 41)

    Z_unit = Z_cur / Z_cur.norm(dim=1, keepdim=True).clamp(min=1e-6)
    c_idx = torch.empty(M_al, dtype=torch.long, device=device)
    c_idx[0] = torch.randint(0, N, (1,), device=device, generator=gen).item()
    min_d = (1.0 - (Z_unit @ Z_unit[c_idx[0]])).clamp(min=0.0)
    for j in range(1, M_al):
        c_idx[j] = torch.argmax(min_d)
        d_new = (1.0 - (Z_unit @ Z_unit[c_idx[j]])).clamp(min=0.0)
        min_d = torch.minimum(min_d, d_new)
    Y = Z_unit[c_idx].clone()
    R = torch.empty((N, M_al), dtype=torch.float32, device=device)
    for s0 in range(0, N, 65536):
        e0 = min(N, s0 + 65536)
        R[s0:e0] = torch.softmax(-2.0 * (1.0 - (Z_unit[s0:e0] @ Y.T)) / sigma, dim=1)

    for rd in range(n_rounds):
        Z_unit = Z_cur / Z_cur.norm(dim=1, keepdim=True).clamp(min=1e-6)
        Y_sum = torch.zeros((M_al, K), dtype=torch.float32, device=device)
        O_bm = torch.zeros((B, M_al), dtype=torch.float32, device=device)
        for s0 in range(0, N, 65536):
            e0 = min(N, s0 + 65536)
            Rw_c = R[s0:e0] * w_ord[s0:e0, None]
            Y_sum += Rw_c.T @ Z_unit[s0:e0]
            O_bm.index_add_(0, b_idx_ord[s0:e0], Rw_c)

        perm = torch.randperm(N, device=device, generator=gen)
        for _ in range(4):
            for s0 in range(0, N, block_size):
                blk = perm[s0 : s0 + block_size]
                b_blk = b_idx_ord[blk]
                w_blk = w_ord[blk]
                Z_blk = Z_unit[blk]

                Rw_old = R[blk] * w_blk[:, None]
                O_bm.index_add_(0, b_blk, -Rw_old)
                O_bm.clamp_(min=0.0)
                Y_sum = Y_sum - (Rw_old.T @ Z_blk)
                Y_blk = Y_sum / Y_sum.norm(dim=1, keepdim=True).clamp(min=1e-6)

                N_m = O_bm.sum(dim=0).clamp(min=1e-4)
                E_bm = batch_priors[:, None] * N_m[None, :]
                div_pen = theta * torch.log(((E_bm + 1.0) / (O_bm + 1.0)).clamp(min=1e-4))

                R_new = torch.softmax(-2.0 * (1.0 - (Z_blk @ Y_blk.T)) / sigma + div_pen[b_blk], dim=1)
                R[blk] = R_new
                Rw_new = R_new * w_blk[:, None]
                O_bm.index_add_(0, b_blk, Rw_new)
                Y_sum = Y_sum + (Rw_new.T @ Z_blk)

        O_bm = torch.zeros((B, M_al), dtype=torch.float32, device=device)
        Z_sum_bm = torch.zeros((B, M_al, K), dtype=torch.float32, device=device)
        for b in range(B):
            bs0, be0 = b_starts[b], b_starts[b + 1]
            if be0 <= bs0:
                continue
            Rw_b = R[bs0:be0] * w_ord[bs0:be0, None]
            O_bm[b] = Rw_b.sum(dim=0)
            Z_sum_bm[b] = Rw_b.T @ Z_ord[bs0:be0]

        w_bm = O_bm / (O_bm + lam_b)
        bar_z = Z_sum_bm / O_bm.clamp(min=1e-6)[:, :, None]
        mu_m = (w_bm[:, :, None] * bar_z).sum(dim=0) / w_bm.sum(dim=0).clamp(min=1e-6)[:, None]
        beta_bm = w_bm[:, :, None] * (bar_z - mu_m[None, :, :])

        Z_next = torch.empty_like(Z_ord)
        for b in range(B):
            bs0, be0 = b_starts[b], b_starts[b + 1]
            if be0 <= bs0:
                continue
            Z_next[bs0:be0] = Z_ord[bs0:be0] - (R[bs0:be0] @ beta_bm[b])

        if rd >= 2:
            rel_chg = float((Z_next - Z_cur).norm().item() / max(float(Z_cur.norm().item()), 1e-6))
            Z_cur = Z_next
            if rel_chg < 1e-3:
                break
        else:
            Z_cur = Z_next

    Z_out = torch.empty_like(Z_orig)
    Z_out[b_ord] = Z_cur
    return Z_out
