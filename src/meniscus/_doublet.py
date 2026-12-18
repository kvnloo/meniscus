"""Count-physics PU doublet detector with local-depth, gene-richness, 2-lineage LLR, and in-support Blanchard-Lee-Scott mixture-proportion calibration."""
from __future__ import annotations

import math
import numpy as np
import torch

from ._alignment import fast_kmeans_anchors
from ._ambient import merge_states_by_chi2_jsd
from ._matrix import RowBlockMatrix, safe_multinomial
from ._spectral import project_anscombe_nb_frozen


def _gpu_batched_knn_exact(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
):
    """Exact batched L2 k-NN with dynamic slab cap and optional self-match masking."""
    device = X_query.device
    Nq = X_query.shape[0]
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)
    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)
    ref_norm2 = (X_ref**2).sum(dim=1)[None, :]
    ref_T = X_ref.T
    eff_batch = min(batch_size, max(64, 64_000_000 // max(Nr, 1)))

    for s0 in range(0, Nq, eff_batch):
        e0 = min(Nq, s0 + eff_batch)
        q = X_query[s0:e0]
        q_norm2 = (q**2).sum(dim=1, keepdim=True)
        d2 = (q_norm2 + ref_norm2 - 2.0 * (q @ ref_T)).clamp(min=0.0)
        if self_ref_pos is not None:
            pos = self_ref_pos[s0:e0]
            valid = (pos >= 0) & (pos < Nr)
            if valid.any():
                local_rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                d2[local_rows, pos[valid]] = float("inf")
        vals, inds = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
        dists_out[s0:e0] = torch.sqrt(vals.clamp(min=0.0))
        idx_out[s0:e0] = inds
    return dists_out, idx_out


def build_ivf_index(X_ref: torch.Tensor, seed: int = 0) -> dict:
    """Build reusable centroid-partitioned IVF-Flat index on X_ref for repeated fast k-NN queries."""
    device = X_ref.device
    Nr, K = X_ref.shape
    n_list = min(1024, max(64, int(round(math.sqrt(Nr)))))
    assign = fast_kmeans_anchors(X_ref, n_list, seed=seed, n_tries=1, n_lloyd=8)
    n_list_eff = int(assign.max().item()) + 1
    cnts = torch.bincount(assign, minlength=n_list_eff)
    ne = cnts > 0
    if not bool(ne.all().item()):
        remap = torch.full((n_list_eff,), -1, dtype=torch.long, device=device)
        remap[ne] = torch.arange(int(ne.sum().item()), dtype=torch.long, device=device)
        assign = remap[assign]
        cnts = cnts[ne]
        n_list_eff = int(cnts.numel())
    centroids = torch.zeros((n_list_eff, K), dtype=torch.float32, device=device)
    centroids.index_add_(0, assign, X_ref)
    centroids = centroids / cnts.float()[:, None].clamp(min=1.0)
    ref_ord = torch.argsort(assign, stable=True)
    list_cnt = cnts.cpu().numpy()
    list_starts = np.zeros(n_list_eff + 1, dtype=np.int64)
    list_starts[1:] = np.cumsum(list_cnt)
    return {
        "centroids": centroids,
        "ref_ord": ref_ord,
        "X_ref_ord": X_ref[ref_ord],
        "list_starts": list_starts,
    }


def _gpu_batched_knn_ivf(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    seed: int = 0,
    ivf_index: dict | None = None,
):
    """Centroid-partitioned IVF-Flat k-NN runtime scaling path for Nr > 50,000 (O(Nq * sqrt(Nr)))."""
    device = X_query.device
    Nq, K = X_query.shape
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)

    if ivf_index is None:
        ivf_index = build_ivf_index(X_ref, seed=seed)
    centroids = ivf_index["centroids"]
    ref_ord = ivf_index["ref_ord"]
    X_ref_ord = ivf_index.get("X_ref_ord")
    if X_ref_ord is None:
        X_ref_ord = X_ref[ref_ord]
        ivf_index["X_ref_ord"] = X_ref_ord
    list_starts = ivf_index["list_starts"]
    n_list_eff = int(centroids.shape[0])
    n_probe = max(12, min(32, max(n_list_eff, 64) // 6))

    # Probe nearest n_probe centroids for every query, grouped by primary centroid for batched GPU matmuls!
    p_eff = min(n_probe, n_list_eff)
    _, q_probes = _gpu_batched_knn_exact(X_query, centroids, k=p_eff)
    q_primary = q_probes[:, 0]
    q_ord = torch.argsort(q_primary, stable=True)
    q_cnt = torch.bincount(q_primary, minlength=n_list_eff).cpu().numpy()
    q_starts = np.zeros(n_list_eff + 1, dtype=np.int64)
    q_starts[1:] = np.cumsum(q_cnt)

    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)

    for c_id in range(n_list_eff):
        qs, qe = int(q_starts[c_id]), int(q_starts[c_id + 1])
        if qe <= qs:
            continue
        q_idx = q_ord[qs:qe]
        # Union of top-p_eff centroids for this query group (capped cleanly at <= 48 lists for bounded candidates)
        cand_lists = torch.unique(q_probes[q_idx]).cpu().numpy()
        if len(cand_lists) > 48:
            # Take the 48 centroids closest to centroid c_id
            dc = ((centroids - centroids[c_id]) ** 2).sum(dim=1)
            cand_lists = torch.topk(dc, k=min(48, n_list_eff), largest=False).indices.cpu().numpy()
        slices = []
        ref_orig_slices = []
        for l_id in cand_lists:
            ls, le = int(list_starts[l_id]), int(list_starts[l_id + 1])
            if le > ls:
                slices.append(X_ref_ord[ls:le])
                ref_orig_slices.append(ref_ord[ls:le])
        if not slices:
            d_c, i_c = _gpu_batched_knn_exact(
                X_query[q_idx], X_ref, k=k_eff,
                self_ref_pos=(self_ref_pos[q_idx] if self_ref_pos is not None else None),
            )
            dists_out[q_idx] = d_c
            idx_out[q_idx] = i_c
            continue
        X_cand = torch.cat(slices, dim=0)
        ref_orig = torch.cat(ref_orig_slices, dim=0)
        if X_cand.shape[0] < k_eff:
            # Rare fallback if tiny lists had < k_eff candidates: probe all
            d_c, i_c = _gpu_batched_knn_exact(
                X_query[q_idx], X_ref, k=k_eff,
                self_ref_pos=(self_ref_pos[q_idx] if self_ref_pos is not None else None),
            )
            dists_out[q_idx] = d_c
            idx_out[q_idx] = i_c
            continue

        # Map self_ref_pos into candidate indices if needed
        self_loc = None
        if self_ref_pos is not None:
            sp_q = self_ref_pos[q_idx]
            if (sp_q >= 0).any():
                # Fast lookup via searchsorted on sorted ref_orig
                ro_sort, ro_perm = torch.sort(ref_orig)
                pos_s = torch.searchsorted(ro_sort, sp_q.clamp(min=0))
                in_b = (sp_q >= 0) & (pos_s < ro_sort.numel())
                matched = torch.zeros_like(in_b)
                if in_b.any():
                    matched[in_b] = ro_sort[pos_s[in_b]] == sp_q[in_b]
                self_loc = torch.full_like(sp_q, -1)
                if matched.any():
                    self_loc[matched] = ro_perm[pos_s[matched]]

        d_c, i_loc = _gpu_batched_knn_exact(X_query[q_idx], X_cand, k=k_eff, self_ref_pos=self_loc)
        dists_out[q_idx] = d_c
        idx_out[q_idx] = ref_orig[i_loc]

    return dists_out, idx_out


def gpu_batched_knn(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
    use_ivf_above: int = 50_000,
    ivf_index: dict | None = None,
):
    """Batched L2 k-NN with exact slab cap (<= 50k ref) and IVF-Flat runtime scaling (> 50k ref)."""
    if X_ref.shape[0] > use_ivf_above and X_query.shape[0] > 512:
        return _gpu_batched_knn_ivf(X_query, X_ref, k=k, self_ref_pos=self_ref_pos, ivf_index=ivf_index)
    return _gpu_batched_knn_exact(X_query, X_ref, k=k, self_ref_pos=self_ref_pos, batch_size=batch_size)


def _build_synthetic_doublet_coo_from_sample(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    p1_loc: torch.Tensor,
    p2_loc: torch.Tensor,
    n_syn: int,
    G: int,
):
    """Form exact physical droplet sums X_{p1} + X_{p2} inside one capture channel in O(nnz_sample)."""
    device = mat.device
    Nb = sample_end - sample_start
    # If sample fits in a single shard (<= 60M nnz), gather directly from contiguous sample range;
    # otherwise gather only the sampled parent rows from mat (constant VRAM even at 10M cells!).
    if len(mat._blocks) == 1:
        r_parts, c_parts, v_parts = [], [], []
        for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
            if rl.numel() > 0:
                r_parts.append((rl.long() + (r0 - sample_start)).to(torch.int32))
                c_parts.append(cl)
                v_parts.append(vl / phi_val)
        if not r_parts:
            return (
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
            )
        row_s = torch.cat(r_parts).long() if len(r_parts) > 1 else r_parts[0].long()
        col_s = torch.cat(c_parts) if len(c_parts) > 1 else c_parts[0]
        val_s = torch.cat(v_parts) if len(v_parts) > 1 else v_parts[0]
        counts = torch.bincount(row_s, minlength=Nb)
        starts = torch.zeros(Nb + 1, dtype=torch.long, device=device)
        starts[1:] = torch.cumsum(counts, dim=0)

        def gather_p(parents: torch.Tensor):
            c_p = counts[parents]
            tot = int(c_p.sum().item())
            if tot == 0:
                return (
                    torch.empty(0, dtype=torch.int32, device=device),
                    torch.empty(0, dtype=torch.int32, device=device),
                    torch.empty(0, dtype=torch.float32, device=device),
                )
            p_starts = starts[parents]
            syn_id = torch.repeat_interleave(torch.arange(n_syn, dtype=torch.int32, device=device), c_p)
            cum_c = torch.cumsum(c_p, dim=0)
            group_offsets = torch.repeat_interleave(cum_c - c_p, c_p)
            within = torch.arange(tot, dtype=torch.long, device=device) - group_offsets
            src_pos = torch.repeat_interleave(p_starts, c_p) + within
            return syn_id, col_s[src_pos], val_s[src_pos]

        r1, c1, v1 = gather_p(p1_loc)
        r2, c2, v2 = gather_p(p2_loc)
    else:
        # Multi-shard / out-of-core: fetch ONLY the 2*n_syn parent rows (constant VRAM!)
        p1_glob = p1_loc.detach().cpu().numpy().astype(np.int64) + sample_start
        p2_glob = p2_loc.detach().cpu().numpy().astype(np.int64) + sample_start
        r1, c1, v1 = mat.fetch_rows_device_coo(p1_glob)
        r2, c2, v2 = mat.fetch_rows_device_coo(p2_glob)
        v1 = v1 / phi_val
        v2 = v2 / phi_val

    r_all = torch.cat([r1, r2])
    c_all = torch.cat([c1, c2])
    v_all = torch.cat([v1, v2])
    if r_all.numel() == 0:
        return r_all, c_all, v_all

    keys = r_all.long() * int(G) + c_all.long()
    ord_k = torch.argsort(keys, stable=True)
    keys_s = keys[ord_k]
    v_ord = v_all[ord_k]
    uniq_keys, inv = torch.unique_consecutive(keys_s, return_inverse=True)
    v_sum = torch.zeros(uniq_keys.numel(), dtype=torch.float32, device=device)
    v_sum.scatter_add_(0, inv, v_ord)
    r_out = (uniq_keys // int(G)).to(torch.int32)
    c_out = (uniq_keys % int(G)).to(torch.int32)
    return r_out, c_out, v_sum


def _binomial_thin_synthetic_coo(
    r_syn: torch.Tensor,
    c_syn: torch.Tensor,
    v_syn: torch.Tensor,
    n_syn: int,
    L_obs: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Binomial-thin synthetic doublet counts to match empirical L_obs depth, cancelling 2x Poisson variance contraction."""
    device = v_syn.device
    if r_syn.numel() == 0:
        return r_syn, c_syn, v_syn
    L_syn = torch.zeros(n_syn, dtype=torch.float32, device=device)
    L_syn.scatter_add_(0, r_syn.long(), v_syn)
    idx_t = torch.randint(0, int(L_obs.shape[0]), (n_syn,), device=device, generator=gen)
    p_thin = (L_obs[idx_t] / L_syn.clamp(min=1.0)).clamp(0.0, 1.0)
    pe = p_thin[r_syn.long()]
    v_int = torch.floor(v_syn)
    v_frac = (v_syn - v_int).clamp(0.0, 1.0)
    vt_int = torch.binomial(v_int, pe, generator=gen)
    u = torch.rand(v_frac.shape, dtype=v_frac.dtype, device=device, generator=gen)
    v_out = vt_int + (u < (v_frac * pe)).float()
    keep = v_out > 0.0
    return r_syn[keep], c_syn[keep], v_out[keep]


def _orth_unit_sphere(Z: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Orthogonalize Z against span{1, sqrt(L), log(L)} via rank-aware float64 SVD and project onto S^{K-1}."""
    N = Z.shape[0]
    L64 = L.to(dtype=torch.float64).clamp(min=1.0)
    ones = torch.ones((N, 1), dtype=torch.float64, device=Z.device)
    sL = torch.sqrt(L64)[:, None]
    lL = torch.log(L64)[:, None]
    B = torch.cat(
        [
            ones,
            (sL - sL.mean()) / sL.std().clamp(min=1e-4),
            (lL - lL.mean()) / lL.std().clamp(min=1e-4),
        ],
        dim=1,
    )
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    Ur = U[:, S > (1e-10 * S[0].clamp(min=1.0))]
    Z64 = Z.to(dtype=torch.float64)
    Zo = (Z64 - Ur @ (Ur.T @ Z64)).to(dtype=Z.dtype)
    return Zo / Zo.norm(dim=1, keepdim=True).clamp(min=1e-6)


def _knn_log_density_ratio(
    U_query: torch.Tensor,
    U_obs_ref: torch.Tensor,
    U_syn: torch.Tensor,
    k_comb: int,
    self_ref_pos: torch.Tensor | None,
) -> torch.Tensor:
    """Adaptive-bandwidth Gaussian k-NN log density ratio log(p_syn(u) / p_obs(u))."""
    n_ref_obs = U_obs_ref.shape[0]
    n_syn = U_syn.shape[0]
    U_all = torch.cat([U_obs_ref, U_syn], dim=0)
    dists, nbrs = _gpu_batched_knn_exact(U_query, U_all, k=k_comb, self_ref_pos=self_ref_pos)
    sig = dists[:, k_comb // 2 : k_comb // 2 + 1].clamp(min=1e-4)
    kw = torch.exp(-0.5 * (dists / sig) ** 2)
    is_syn = (nbrs >= n_ref_obs).float()
    eps_obs = 0.5 * (float(n_ref_obs) / float(n_syn))
    p_d = ((kw * is_syn).sum(dim=1) + 0.5) / (kw.sum(dim=1) + 0.5 + eps_obs)
    r = (p_d / (1.0 - p_d).clamp(min=1e-6)) * (float(n_ref_obs) / float(n_syn))
    return torch.log(r.clamp(min=1e-6, max=1e6))


def _compute_two_lineage_mixture_llr(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    Z_b: torch.Tensor,
    L_b: torch.Tensor,
    G: int,
    seed: int = 0,
) -> torch.Tensor:
    """Positive 2-lineage Poisson mixture log-likelihood ratio log1p(max(0, LL2 - LL1) / sqrt(L))."""
    device = Z_b.device
    Nb = sample_end - sample_start
    if Nb < 25:
        return torch.zeros(Nb, dtype=torch.float32, device=device)
    M_raw = max(2, min(32, int(round(math.sqrt(Nb) * 0.5))))
    st = fast_kmeans_anchors(Z_b, M_raw, seed=seed)
    M_st = int(st.max().item()) + 1

    # Accumulate Y_st in float64 strictly over [sample_start, sample_end)
    Y_st = torch.zeros((M_st, G), dtype=torch.float64, device=device)
    has_nz = False
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        has_nz = True
        r_loc = rl.long() + (r0 - sample_start)
        Y_st.view(-1).scatter_add_(0, st[r_loc] * G + cl.long(), vl.double() / float(phi_val))
    if not has_nz:
        return torch.zeros(Nb, dtype=torch.float32, device=device)

    from ._ambient import _merge_from_counts_matrix
    lin, M_lin = _merge_from_counts_matrix(Y_st, st, M_st)
    if M_lin < 2:
        return torch.zeros(Nb, dtype=torch.float32, device=device)

    Y_mg = torch.zeros((M_lin, G), dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        r_loc = rl.long() + (r0 - sample_start)
        Y_mg.view(-1).scatter_add_(0, lin[r_loc] * G + cl.long(), vl.double() / float(phi_val))

    p_bulk = (Y_mg.sum(dim=0) / Y_mg.sum().clamp(min=1.0)).float()
    P_mg = ((Y_mg.float() + 10.0 * p_bulk[None, :]) / (Y_mg.sum(dim=1, keepdim=True).float() + 10.0)).clamp(min=1e-9)
    logP1 = torch.log(P_mg)
    pair_i, pair_j, pairs = [], [], []
    for c1 in range(M_lin):
        for c2 in range(c1 + 1, M_lin):
            pair_i.append(c1)
            pair_j.append(c2)
            pairs.append(torch.log((0.5 * P_mg[c1] + 0.5 * P_mg[c2]).clamp(min=1e-9)))
    logP2 = torch.stack(pairs, dim=0)
    pair_i_t = torch.tensor(pair_i, dtype=torch.long, device=device)
    pair_j_t = torch.tensor(pair_j, dtype=torch.long, device=device)

    b1 = torch.zeros(Nb, dtype=torch.float32, device=device)
    b2 = torch.zeros(Nb, dtype=torch.float32, device=device)
    cell_blk = 16_384
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        n_sh = r1 - r0
        ve = vl / phi_val
        cnts = torch.bincount(rl.long(), minlength=n_sh)
        starts = torch.zeros(n_sh + 1, dtype=torch.long, device=device)
        starts[1:] = torch.cumsum(cnts, dim=0)
        for c0 in range(0, n_sh, cell_blk):
            c1_e = min(n_sh, c0 + cell_blk)
            p0 = int(starts[c0].item())
            p1_e = int(starts[c1_e].item())
            g0 = (r0 - sample_start) + c0
            g1 = (r0 - sample_start) + c1_e
            if p1_e <= p0:
                continue
            n_c = c1_e - c0
            rc = rl[p0:p1_e].long() - c0
            cc = cl[p0:p1_e].long()
            vc = ve[p0:p1_e]
            Xt = torch.sparse_coo_tensor(
                torch.stack([rc, cc], dim=0), vc, size=(n_c, G), device=device
            ).coalesce()
            b1[g0:g1] = torch.sparse.mm(Xt, logP1.T).max(dim=1).values
            cur_v = torch.full((n_c,), -1e30, dtype=torch.float32, device=device)
            cur_i = torch.zeros(n_c, dtype=torch.long, device=device)
            for s0 in range(0, logP2.shape[0], 64):
                s1 = min(logP2.shape[0], s0 + 64)
                vv, vi = torch.sparse.mm(Xt, logP2[s0:s1].T).max(dim=1)
                better = vv > cur_v
                cur_v = torch.where(better, vv, cur_v)
                cur_i = torch.where(better, vi + s0, cur_i)

            # Exact profile-alpha refinement on top-1 candidate pair (strictly concave 1D Newton, 4 steps)
            c1_cell = pair_i_t[cur_i]
            c2_cell = pair_j_t[cur_i]
            p1_nz = P_mg[c1_cell[rc], cc]
            p2_nz = P_mg[c2_cell[rc], cc]
            dp_nz = p2_nz - p1_nz
            alpha = torch.full((n_c,), 0.5, dtype=torch.float32, device=device)
            for _ in range(4):
                pmix = (p1_nz + alpha[rc] * dp_nz).clamp(min=1e-9)
                ratio = dp_nz / pmix
                grad = torch.zeros(n_c, dtype=torch.float32, device=device)
                hess = torch.zeros(n_c, dtype=torch.float32, device=device)
                grad.scatter_add_(0, rc, vc * ratio)
                hess.scatter_add_(0, rc, vc * ratio * ratio)
                alpha = (alpha + (grad / hess.clamp(min=1e-6)).clamp(-0.3, 0.3)).clamp(0.05, 0.95)
            ll2_prof = torch.zeros(n_c, dtype=torch.float32, device=device)
            ll2_prof.scatter_add_(0, rc, vc * torch.log((p1_nz + alpha[rc] * dp_nz).clamp(min=1e-9)))
            b2[g0:g1] = torch.maximum(ll2_prof, cur_v)

    return torch.log1p(((b2 - b1).clamp(min=0.0)) / torch.sqrt(L_b.clamp(min=1.0)))


def _calibrate_bls_in_support(
    r_obs_raw: np.ndarray,
    r_syn_raw: np.ndarray,
    r_post: np.ndarray,
    c_sup: float,
    sep_sp: float,
):
    """In-support Blanchard-Lee-Scott (2010) PU mixture proportion calibration.

    Under p_obs = (1 - pi) * p_0 + pi * p_1, for every threshold t on the observed support:
      P_obs(r >= t) / P_{syn|in}(r >= t) = pi + (1 - pi) * P_0(r >= t) / P_{syn|in}(r >= t) >= pi,
    where P_{syn|in}(r >= t) = (P_syn(r >= t) - (1 - c_sup)) / c_sup removes the off-support
    empty-space mass (1 - c_sup) sitting above supp(p_obs). Unlike fixed-point iteration on
    LLR-multiplied ratios, this exact tail-ratio infimum cannot run away on homogeneous single-
    lineage libraries (e.g., purified T cells or neurons) or wide-depth NB noise.
    """
    no = len(r_obs_raw)
    ns = len(r_syn_raw)
    if no < 3 or ns < 3:
        return np.zeros(no, dtype=np.float32), 0.0
    ro_s = np.sort(r_obs_raw.astype(np.float64))
    rs_s = np.sort(r_syn_raw.astype(np.float64))
    k_min = max(10, int(round(0.05 * no)))
    k_max = max(k_min + 1, int(round(0.50 * no)))
    if k_min >= no:
        pi_bls = 0.0
    else:
        ks = np.unique(np.linspace(k_min, min(k_max, no - 1), 60).astype(int))
        ts = ro_s[no - ks]
        m_ge = ns - np.searchsorted(rs_s, ts, side="left")
        p_obs_raw = ks / float(no)
        # Ramaswamy-Scott-Tewari (2016) +1 SE finite-sample correction for infimum downward bias
        p_obs_ge = p_obs_raw + np.sqrt(p_obs_raw * (1.0 - p_obs_raw) / float(no))
        p_syn_ge = m_ge / float(ns)
        p_syn_in = (p_syn_ge - (1.0 - float(c_sup))) / max(float(c_sup), 0.25)
        valid = p_syn_in >= 0.05
        pi_bls = float(np.clip(np.min(p_obs_ge[valid] / p_syn_in[valid]), 0.0, 0.45)) if np.any(valid) else 0.0

    sep_pos = max(0.0, float(sep_sp))
    w_sep = (sep_pos**4) / (sep_pos**4 + 0.26**4)
    pi_eff = w_sep * pi_bls
    prob = np.clip(pi_eff * r_post.astype(np.float64), 0.0, 1.0).astype(np.float32)
    return prob, float(pi_eff)


def score_doublets_nb_pu(
    mat: RowBlockMatrix,
    phi_s: torch.Tensor,
    spec_state: dict,
    sample_starts: np.ndarray,
    n_samples: int,
    G: int,
    n_passes: int = 2,
    seed: int = 0,
):
    """Per-capture-channel count-physics PU doublet scoring in strictly O(nnz)."""
    device = mat.device
    Z_obs_all = spec_state["Z"]
    L_obs_all = spec_state["L"]
    N = Z_obs_all.shape[0]

    dbl_prob_all = torch.zeros(N, dtype=torch.float32, device=device)
    log_bf_all = torch.zeros(N, dtype=torch.float32, device=device)
    pi_d_sample = torch.zeros(n_samples, dtype=torch.float32, device=device)

    # Precompute per-cell detected gene counts (>= 0.5 effective molecules; identical to >0 on integer UMI,
    # robust against fractional multi-mapping EM counts from quantifiers such as VERNIER or alevin-fry)
    ng_all = torch.zeros(N, dtype=torch.float32, device=device)
    for s_i in range(n_samples):
        st_i, en_i = int(sample_starts[s_i]), int(sample_starts[s_i + 1])
        thr_i = 0.5 * float(phi_s[s_i].item())
        for r0, r1, rl, cl, vl in mat.iter_row_range(st_i, en_i):
            if rl.numel() > 0:
                det = (vl >= thr_i).float()
                ng_all[r0:r1].scatter_add_(0, rl.long(), det)
    ng_all = ng_all.clamp(min=1.0)

    for s in range(n_samples):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        Nb = en - st
        if Nb < 3:
            continue

        phi_val = float(phi_s[s].item())
        Z_b = Z_obs_all[st:en]
        L_b = L_obs_all[st:en]
        ng_b = ng_all[st:en]
        n_syn = min(Nb * 2, 40_000)
        k_nn = max(15, min(60, int(round(math.sqrt(Nb))))) if Nb >= 16 else max(3, Nb - 1)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 19 + 37 * s)

        llr_o = _compute_two_lineage_mixture_llr(mat, phi_val, st, en, Z_b, L_b, G, seed=seed + 37 * s)

        Z_c = Z_b - Z_b.mean(dim=0, keepdim=True)
        var_d = (Z_c**2).mean(dim=0)
        tot_v = float(var_d.sum().item())
        pr = (tot_v * tot_v) / max(float((var_d**2).sum().item()), 1e-8)
        sigma_1axis = math.sqrt(max(tot_v / max(pr, 1.0), 1e-6))

        ls_obs = torch.log(L_b.clamp(min=1.0))

        # GPU memory cap: subsample observed reference to 40,000 when Nb > 40,000
        if Nb > 40_000:
            ref_sub = torch.randperm(Nb, device=device, generator=gen)[:40_000]
            Z_b_ref = Z_b[ref_sub]
            ls_ref = ls_obs[ref_sub]
            self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
            self_pos[ref_sub] = torch.arange(ref_sub.numel(), dtype=torch.long, device=device)
        else:
            ref_sub = None
            Z_b_ref = Z_b
            ls_ref = ls_obs
            self_pos = torch.arange(Nb, dtype=torch.long, device=device)
        n_ref = Z_b_ref.shape[0]

        _, nb_lo = _gpu_batched_knn_exact(Z_b, Z_b_ref, k=min(k_nn, n_ref))
        dL_obs = ls_obs - ls_ref[nb_lo].median(dim=1).values
        dL_mad = float((torch.median(torch.abs(dL_obs - torch.median(dL_obs))) * 1.4826).clamp(min=0.15).item())
        size_scale = 0.5 * sigma_1axis / dL_mad

        X_dm = torch.stack([torch.ones_like(ls_obs), ls_obs, ls_obs * ls_obs], dim=1)
        coef_rich = torch.linalg.lstsq(X_dm, torch.log(ng_b)[:, None]).solution[:, 0]
        rich_obs = torch.log(ng_b) - (coef_rich[0] + coef_rich[1] * ls_obs + coef_rich[2] * ls_obs * ls_obs)
        r_mad = float((torch.median(torch.abs(rich_obs - torch.median(rich_obs))) * 1.4826).clamp(min=0.05).item())
        rich_scale = 0.35 * sigma_1axis / r_mad

        U_obs_j = torch.cat([Z_b, (dL_obs * size_scale)[:, None], (rich_obs * rich_scale)[:, None]], dim=1)
        U_ref_j = U_obs_j[ref_sub] if ref_sub is not None else U_obs_j

        singlet_w_b = torch.ones(Nb, dtype=torch.float32, device=device)
        score_obs = torch.zeros(Nb, dtype=torch.float32, device=device)
        prob_b = np.zeros(Nb, dtype=np.float32)
        pi_hat = 0.0

        kc = min(k_nn, n_ref + n_syn - 1)
        kc_sp = min(k_nn * 3, max(3, (n_ref + n_syn) // 2), n_ref + n_syn - 1)
        n_s_eval = min(n_syn, 4000)
        syn_self = torch.arange(n_ref, n_ref + n_s_eval, dtype=torch.long, device=device)

        for _ in range(n_passes):
            p_w = singlet_w_b / singlet_w_b.sum().clamp(min=1e-8)
            p1_loc = safe_multinomial(p_w, n_syn, generator=gen)
            p2_loc = safe_multinomial(p_w, n_syn, generator=gen)
            p2_loc = torch.where(p2_loc == p1_loc, (p2_loc + 1) % Nb, p2_loc)

            r_syn, c_syn, v_syn = _build_synthetic_doublet_coo_from_sample(
                mat, phi_val, st, en, p1_loc, p2_loc, n_syn, G
            )
            Z_syn_full, L_syn_full = project_anscombe_nb_frozen(r_syn, c_syn, v_syn, n_syn, spec_state)

            # Evaluate unit-sphere separation on depth-matched binomial-thinned synthetics so 2x Poisson
            # variance contraction of X_1 + X_2 cannot inflate sep_sp on homogeneous 1-lineage libraries.
            r_th, c_th, v_th = _binomial_thin_synthetic_coo(r_syn, c_syn, v_syn, n_syn, L_b, gen)
            Z_syn_thin, L_syn_thin = project_anscombe_nb_frozen(r_th, c_th, v_th, n_syn, spec_state)
            del r_th, c_th, v_th

            Z_sp_all = _orth_unit_sphere(
                torch.cat([Z_b_ref, Z_syn_thin], dim=0),
                torch.cat([L_b[ref_sub] if ref_sub is not None else L_b, L_syn_thin], dim=0),
            )
            Zo_sp = Z_sp_all[:n_ref]
            Zs_sp = Z_sp_all[n_ref:]
            sp_self_o = torch.arange(n_ref, dtype=torch.long, device=device)
            sp_o = _knn_log_density_ratio(Zo_sp, Zo_sp, Zs_sp, kc_sp, sp_self_o)
            sp_s = _knn_log_density_ratio(Zs_sp[:n_s_eval], Zo_sp, Zs_sp, kc_sp, syn_self)
            sep_sp = float((torch.median(sp_s) - torch.median(sp_o)).item())

            ls_syn = torch.log(L_syn_full.clamp(min=1.0))
            _, nb_ls = _gpu_batched_knn_exact(Z_syn_full, Z_b_ref, k=min(k_nn, n_ref))
            dL_syn = ls_syn - ls_ref[nb_ls].median(dim=1).values
            ng_syn = torch.bincount(r_syn[v_syn >= 0.5].long(), minlength=n_syn).float().clamp(min=1.0)
            rich_syn = torch.log(ng_syn) - (coef_rich[0] + coef_rich[1] * ls_syn + coef_rich[2] * ls_syn * ls_syn)
            U_syn_j = torch.cat([Z_syn_full, (dL_syn * size_scale)[:, None], (rich_syn * rich_scale)[:, None]], dim=1)

            sc_comp_o = _knn_log_density_ratio(Z_b, Z_b_ref, Z_syn_full, kc, self_pos)
            sc_comp_s = _knn_log_density_ratio(Z_syn_full[:n_s_eval], Z_b_ref, Z_syn_full, kc, syn_self)
            sc_joint_o = _knn_log_density_ratio(U_obs_j, U_ref_j, U_syn_j, kc, self_pos)
            sc_joint_s = _knn_log_density_ratio(U_syn_j[:n_s_eval], U_ref_j, U_syn_j, kc, syn_self)
            r_comp = torch.exp(sc_comp_o.clamp(-15.0, 15.0))
            r_comp_s = torch.exp(sc_comp_s.clamp(-15.0, 15.0))
            r_joint = torch.exp(sc_joint_o.clamp(-15.0, 15.0))
            r_joint_s = torch.exp(sc_joint_s.clamp(-15.0, 15.0))
            c_sup = min(1.0, max(float(r_comp.mean().item()), 0.25))
            r_raw_o = 0.5 * r_comp + 0.5 * r_joint
            r_raw_s = 0.5 * r_comp_s + 0.5 * r_joint_s
            r_post = (r_raw_o / c_sup) * torch.exp(llr_o.clamp(0.0, 15.0))
            score_obs = torch.log(r_post.clamp(min=1e-6, max=1e6))

            prob_b, pi_hat = _calibrate_bls_in_support(
                r_raw_o.detach().cpu().numpy(),
                r_raw_s.detach().cpu().numpy(),
                r_post.detach().cpu().numpy(),
                c_sup,
                sep_sp,
            )
            singlet_w_b = torch.as_tensor(1.0 - prob_b, dtype=torch.float32, device=device).clamp(min=0.05)

        dbl_prob_all[st:en] = torch.as_tensor(prob_b, dtype=torch.float32, device=device)
        log_bf_all[st:en] = score_obs.detach()
        pi_d_sample[s] = float(pi_hat)

    return {
        "doublet_prob": dbl_prob_all,
        "log_bf": log_bf_all,
        "pi_d_batch": pi_d_sample,
    }
