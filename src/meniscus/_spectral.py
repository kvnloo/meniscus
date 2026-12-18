"""Spectral count-physics core for Meniscus v0.7.0.

Implements:
  1. Per-sample technical PCR-amplification factor phi_s >= 1.0 using low-mean Fano
     initialization followed by unconditional within-cluster occupied-strata Bessel-corrected
     Fano refinement, separating technical PCR amplification from biological DE.
  2. Row-block streamed Anscombe-Bartlett Negative Binomial Variance-Stabilizing Rate
     Transform (strictly O(nnz), 0 -> 0 identically, < 2^31 nnz per shard, constant VRAM).
  3. Strictly-positive smooth continuous excess-dispersion gene weighting above the
     physical concave NB noise-variance curve v_noise(cm) = cm / (a + b * cm).
  4. Self-stopping block randomized SVD (expanding up to K_max = 128) with symmetric
     convergence-stopped power iterations and 3-draw exact Gamma-Poisson NB parallel null.
  5. Exact occupied-strata Bessel-corrected conditional Empirical-Bayes NB dispersion.
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import scipy.sparse as sp
import torch

from ._matrix import RowBlockMatrix


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def csr_to_coo_tensors(X_csr: sp.csr_matrix, device: torch.device):
    """Convert CSR to compact int32 (row, col) + float32 val tensors (12 bytes/nnz)."""
    X_coo = X_csr.tocoo()
    row = torch.as_tensor(np.array(X_coo.row, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    col = torch.as_tensor(np.array(X_coo.col, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    val = torch.as_tensor(np.array(X_coo.data, dtype=np.float32, copy=True), dtype=torch.float32, device=device)
    return row, col, val


def _chunked_scatter_add_1d(out: torch.Tensor, idx_i32: torch.Tensor, src: torch.Tensor, chunk: int = 16_000_000):
    n = idx_i32.numel()
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        out.scatter_add_(0, idx_i32[s0:e0].long(), src[s0:e0])


def _build_int32_csr_pair(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_f32: torch.Tensor,
    N: int,
    G: int,
    assume_row_sorted: bool = False,
):
    """Build compact int32 CSR (N x G) and transposed CSR (G x N) for a single shard (< 2^31 nnz)."""
    device = val_f32.device
    if row_i32.numel() >= (1 << 31):
        raise ValueError(f"Single shard nnz ({row_i32.numel()}) exceeds int32 CSR limit; reduce max_block_nnz.")
    if not assume_row_sorted and row_i32.numel() > 1 and not bool(torch.all(row_i32[:-1] <= row_i32[1:]).item()):
        order = torch.argsort(row_i32, stable=True)
        row_i32 = row_i32[order]
        col_i32 = col_i32[order]
        val_f32 = val_f32[order]
    counts_r = torch.bincount(row_i32.long(), minlength=N)
    crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
    crow[1:] = torch.cumsum(counts_r, dim=0).to(torch.int32)

    col_order = torch.argsort(col_i32, stable=not assume_row_sorted)
    col_sorted = col_i32[col_order]
    row_by_col = row_i32[col_order]
    val_by_col = val_f32[col_order]
    counts_c = torch.bincount(col_sorted.long(), minlength=G)
    ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
    ccol[1:] = torch.cumsum(counts_c, dim=0).to(torch.int32)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        D_csr = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)
        D_csr_T = torch.sparse_csr_tensor(ccol, row_by_col, val_by_col, size=(G, N), device=device)
    return D_csr, D_csr_T


def _build_int32_csr_forward(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_f32: torch.Tensor,
    N: int,
    G: int,
):
    """Build forward-only int32 CSR (N x G) for a shard (< 2^31 nnz), avoiding transpose sort."""
    device = val_f32.device
    counts_r = torch.bincount(row_i32.long(), minlength=N)
    crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
    crow[1:] = torch.cumsum(counts_r, dim=0).to(torch.int32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)


def estimate_batch_pcr_factor(
    mat_or_row,
    col_or_starts,
    val_or_S,
    batch_or_G,
    n_batches: int | None = None,
    N: int | None = None,
    G: int | None = None,
) -> torch.Tensor:
    """Estimate per-sample technical PCR amplification factor phi_s >= 1.0 in O(nnz).

    Uses the 25th-percentile residual Fano factor among the lowest-mean 25% of expressed
    genes (where biological mean^2 overdispersion vanishes cleanly, yielding ~1.00 on UMI).
    Accepts either (RowBlockMatrix, sample_starts_np, S, G) or legacy COO tensors.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat: RowBlockMatrix = mat_or_row
        sample_starts = col_or_starts
        S = int(val_or_S)
        G_use = int(batch_or_G)
        device = mat.device
        phi_s = torch.ones(S, dtype=torch.float32, device=device)
        for s in range(S):
            st, en = int(sample_starts[s]), int(sample_starts[s + 1])
            n_s = en - st
            if n_s < 2:
                continue
            L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
            s_x = torch.zeros(G_use, dtype=torch.float64, device=device)
            s_x2 = torch.zeros(G_use, dtype=torch.float64, device=device)
            # Pass 1 on sample slice [st, en): L_s, s_x, s_x2
            for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
                if rl.numel() == 0:
                    continue
                vd = vl.double()
                L_s.scatter_add_(0, (rl.long() + (r0 - st)), vd)
                c_l = cl.long()
                s_x.scatter_add_(0, c_l, vd)
                s_x2.scatter_add_(0, c_l, vd * vd)
            tot_L = float(L_s.sum().item())
            if tot_L <= 0.0:
                continue
            s_xl = torch.zeros(G_use, dtype=torch.float64, device=device)
            for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
                if rl.numel() == 0:
                    continue
                s_xl.scatter_add_(0, cl.long(), vl.double() * L_s[rl.long() + (r0 - st)])
            p_g = s_x / tot_L
            sum_L2 = float((L_s * L_s).sum().item())
            ss_res = (s_x2 - 2.0 * p_g * s_xl + (p_g * p_g) * sum_L2).clamp(min=0.0)
            valid = s_x >= 20.0
            n_val = int(valid.sum().item())
            if n_val > 0:
                fano = (ss_res[valid] / s_x[valid]).float()
                mean_g = (s_x[valid] / float(n_s)).float()
                if n_val >= 16:
                    m_q25 = torch.quantile(mean_g, 0.25)
                    fano_lo = fano[mean_g <= m_q25]
                    phi_raw = max(1.0, float(torch.quantile(fano_lo, 0.25).item())) if fano_lo.numel() > 0 else max(1.0, float(torch.quantile(fano, 0.25).item()))
                else:
                    phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
                w_conf = (float(n_s) / (float(n_s) + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
                phi_s[s] = math.exp(w_conf * math.log(phi_raw))
        return phi_s

    # Legacy COO signature (kept for backward compatibility)
    row, col, val, batch_idx = mat_or_row, col_or_starts, val_or_S, batch_or_G
    assert n_batches is not None and N is not None and G is not None
    device = val.device
    L = torch.zeros(N, dtype=torch.float64, device=device)
    _chunked_scatter_add_1d(L, row, val.double())
    phi_b = torch.ones(n_batches, dtype=torch.float32, device=device)
    nnz = row.numel()
    chunk = 12_000_000
    for b in range(n_batches):
        mb_cell = (batch_idx == b)
        n_b = int(mb_cell.sum().item())
        if n_b < 2:
            continue
        L_b = L[mb_cell]
        tot_L = float(L_b.sum().item())
        if tot_L <= 0.0:
            continue
        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        s_xl = torch.zeros(G, dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb_s = (batch_idx[r_s] == b)
            if not mb_s.any():
                continue
            c_s = col[s0:e0][mb_s].long()
            v_s = val[s0:e0][mb_s].double()
            l_s = L[r_s[mb_s]]
            s_x.scatter_add_(0, c_s, v_s)
            s_x2.scatter_add_(0, c_s, v_s * v_s)
            s_xl.scatter_add_(0, c_s, v_s * l_s)
        p_g = s_x / tot_L
        sum_L2 = float((L_b * L_b).sum().item())
        ss_res = (s_x2 - 2.0 * p_g * s_xl + (p_g * p_g) * sum_L2).clamp(min=0.0)
        valid = s_x >= 20.0
        n_val = int(valid.sum().item())
        if n_val > 0:
            fano = (ss_res[valid] / s_x[valid]).float()
            mean_g = (s_x[valid] / float(n_b)).float()
            if n_val >= 16:
                m_q25 = torch.quantile(mean_g, 0.25)
                fano_lo = fano[mean_g <= m_q25]
                phi_raw = max(1.0, float(torch.quantile(fano_lo, 0.25).item())) if fano_lo.numel() > 0 else max(1.0, float(torch.quantile(fano, 0.25).item()))
            else:
                phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
            w_conf = (float(n_b) / (float(n_b) + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
            phi_b[b] = math.exp(w_conf * math.log(phi_raw))
    return phi_b


def refine_conditional_sample_pcr_factor(
    mat: RowBlockMatrix,
    state_idx: torch.Tensor,
    sample_starts: np.ndarray,
    M: int,
    S: int,
    G: int,
) -> torch.Tensor:
    """Unconditional within-cluster occupied-strata Bessel-corrected PCR factor refinement in O(nnz).

    Conditions on pass-1 micro-states inside each physical capture channel so biological
    differential expression across cell types cannot inflate phi_s on UMI protocols, while
    recovering true read-amplification factors on Smart-seq2/Fluidigm/amplified libraries.
    """
    device = mat.device
    phi_s = torch.ones(S, dtype=torch.float32, device=device)
    for s in range(S):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        n_s = en - st
        if n_s < 2:
            continue
        st_s = state_idx[st:en]
        L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
        Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_loc = rl.long() + (r0 - st)
            vd = vl.double()
            L_s.scatter_add_(0, r_loc, vd)
            Y_mg.view(-1).scatter_add_(0, st_s[r_loc] * G + cl.long(), vd)

        L_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L_sm.scatter_add_(0, st_s, L_s)
        n_occ = float(torch.count_nonzero(L_sm).item())
        if n_occ == 0.0:
            continue
        L2_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L2_sm.scatter_add_(0, st_s, L_s * L_s)
        P_mg = Y_mg / L_sm.clamp(min=1.0)[:, None]
        sum_mu2 = ((P_mg * P_mg) * L2_sm[:, None]).sum(dim=0)

        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        sum_xmu = torch.zeros(G, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_loc = rl.long() + (r0 - st)
            c_l = cl.long()
            vd = vl.double()
            mu = L_s[r_loc] * P_mg[st_s[r_loc], c_l]
            s_x.scatter_add_(0, c_l, vd)
            s_x2.scatter_add_(0, c_l, vd * vd)
            sum_xmu.scatter_add_(0, c_l, vd * mu)

        # Exact unequal-depth Kish Bessel expectation: E[sum_i (X_ig - L_i P_mg)^2] = phi * sum_m P_mg * (L_m - L2_m / L_m)
        e1_sm = (L_sm - L2_sm / L_sm.clamp(min=1.0)).clamp(min=0.0)
        eff_sx = (P_mg * e1_sm[:, None]).sum(dim=0)
        df_res = max(float(n_s) - n_occ, 1.0)
        ss_res = (s_x2 - 2.0 * sum_xmu + sum_mu2).clamp(min=0.0)
        valid = (s_x >= 20.0) & (eff_sx >= 1.0)
        n_val = int(valid.sum().item())
        if n_val > 0:
            fano = (ss_res[valid] / eff_sx[valid]).float()
            phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
            w_conf = (df_res / (df_res + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
            phi_s[s] = math.exp(w_conf * math.log(phi_raw))
    return phi_s


def _anscombe_nb_stats_streamed(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    theta_scalar: float,
    L_ref: float | None = None,
):
    """Streamed O(nnz) Anscombe-NB summary stats with float64 accumulators (zero full-corpus t_nz)."""
    device = mat.device
    N, G = mat.n_obs, mat.n_vars
    L = torch.zeros(N, dtype=torch.float64, device=device)
    p_glob = torch.zeros(G, dtype=torch.float64, device=device)
    nz_c = torch.zeros(G, dtype=torch.long, device=device)
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0:
            continue
        r_g = rl.long() + r0
        ve = vl.double() / phi_cell[r_g].double()
        L.scatter_add_(0, r_g, ve)
        c_l = cl.long()
        p_glob.scatter_add_(0, c_l, ve)
        nz_c.scatter_add_(0, c_l, torch.ones_like(c_l))

    L_safe = L.clamp(min=1.0).float()
    if L_ref is None:
        L_ref = float(torch.median(L_safe).item())
    sc_i = (L_ref / L_safe)
    p_glob = (p_glob / L.clamp(min=1.0).sum().clamp(min=1.0)).float()

    sum_t = torch.zeros(G, dtype=torch.float64, device=device)
    sum_t2 = torch.zeros(G, dtype=torch.float64, device=device)
    use_b = (batch_idx is not None) and (n_batches > 1)
    sum_tb = torch.zeros((n_batches, G), dtype=torch.float64, device=device) if use_b else None
    inv_th = 1.0 / max(float(theta_scalar), 1.0)
    c_th = 2.0 * math.sqrt(max(float(theta_scalar), 1.0))

    # Cache t_nz ONLY when the entire matrix fits in a single shard (zero extra pass on <= 60M nnz!)
    single_shard = len(mat._blocks) == 1
    t_nz_single: torch.Tensor | None = None
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0:
            continue
        r_g = rl.long() + r0
        cs = cl.long()
        ve = vl / phi_cell[r_g]
        ts = c_th * torch.asinh(torch.sqrt((ve * sc_i[r_g] * inv_th).clamp(min=0.0)))
        if single_shard:
            t_nz_single = ts
        td = ts.double()
        sum_t.scatter_add_(0, cs, td)
        sum_t2.scatter_add_(0, cs, td * td)
        if use_b:
            sum_tb.view(-1).scatter_add_(0, batch_idx[r_g] * G + cs, td)

    cm = (sum_t / float(max(N, 1))).float()
    v_tot = ((sum_t2 - (sum_t * sum_t) / float(max(N, 1))) / float(max(N, 1))).clamp(min=1e-6).float()
    if use_b:
        Nb = torch.bincount(batch_idx, minlength=n_batches).double().clamp(min=1.0)
        ss_between = ((sum_tb * sum_tb) / Nb[:, None]).sum(dim=0)
        v_win = ((sum_t2 - ss_between) / float(max(N, 1))).clamp(min=0.0).float()
    else:
        v_win = v_tot

    return t_nz_single, cm, v_tot, v_win, L_safe, L_ref, p_glob, nz_c


def _anscombe_nb_stats_coo(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    N: int,
    G: int,
    theta_scalar: float,
    L_ref: float,
):
    """Fast single-shard Anscombe-NB stats for exact null draws (<= 15k cells)."""
    device = val_eff.device
    L = torch.zeros(N, dtype=torch.float64, device=device)
    _chunked_scatter_add_1d(L, row, val_eff.double())
    L_safe = L.clamp(min=1.0).float()
    sc_i = L_ref / L_safe
    nnz = row.numel()
    t_nz = torch.empty(nnz, dtype=torch.float32, device=device)
    sum_t = torch.zeros(G, dtype=torch.float64, device=device)
    sum_t2 = torch.zeros(G, dtype=torch.float64, device=device)
    inv_th = 1.0 / max(float(theta_scalar), 1.0)
    c_th = 2.0 * math.sqrt(max(float(theta_scalar), 1.0))
    for s0 in range(0, nnz, 16_000_000):
        e0 = min(nnz, s0 + 16_000_000)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        ts = c_th * torch.asinh(torch.sqrt((val_eff[s0:e0] * sc_i[rs] * inv_th).clamp(min=0.0)))
        t_nz[s0:e0] = ts
        td = ts.double()
        sum_t.scatter_add_(0, cs, td)
        sum_t2.scatter_add_(0, cs, td * td)
    cm = (sum_t / float(max(N, 1))).float()
    v_tot = ((sum_t2 - (sum_t * sum_t) / float(max(N, 1))) / float(max(N, 1))).clamp(min=1e-6).float()
    return t_nz, cm, v_tot


def _wiener_gene_weights(
    cm: torch.Tensor,
    v_win: torch.Tensor,
    v_tot: torch.Tensor,
    nz_c: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Strictly-positive smooth excess-dispersion weights above the concave NB noise curve."""
    G = cm.shape[0]
    pos = (nz_c >= 3) & (v_win > 1e-6) & (cm > 1e-6) & (v_tot > 1e-6)
    if int(pos.sum().item()) < 4:
        act = (nz_c > 0) & (v_tot > 1e-6)
        return act.float() / torch.sqrt(v_tot.clamp(min=1e-6)), max(1, int(act.sum().item()))

    cm_p = cm[pos]
    v_p = v_win[pos]
    y_inv = (cm_p / v_p).clamp(min=1e-4, max=1e4)
    med_cm = torch.median(cm_p)
    lo_m = cm_p <= med_cm
    hi_m = cm_p > med_cm
    if lo_m.any() and hi_m.any():
        x_lo = float(torch.median(cm_p[lo_m]).item())
        y_lo = float(torch.quantile(y_inv[lo_m], 0.65).item())
        x_hi = float(torch.median(cm_p[hi_m]).item())
        y_hi = float(torch.quantile(y_inv[hi_m], 0.65).item())
        slope_b = max(0.0, (y_hi - y_lo) / max(x_hi - x_lo, 1e-6))
        inter_a = max(1e-4, y_lo - slope_b * x_lo)
    else:
        slope_b = 0.0
        inter_a = max(1e-4, float(torch.quantile(y_inv, 0.65).item()))

    v_pred_p = cm_p / (inter_a + slope_b * cm_p).clamp(min=1e-6)
    res_p = torch.log((v_p / v_pred_p.clamp(min=1e-8)).clamp(min=1e-6))
    resid = torch.full((G,), -10.0, dtype=torch.float32, device=cm.device)
    resid[pos] = res_p
    r_base = torch.quantile(res_p, 0.35)
    below = res_p[res_p <= r_base]
    rmad = (torch.median(r_base - below) * 1.4826).clamp(min=0.1) if below.numel() >= 2 else torch.tensor(0.1, device=cm.device)
    z_disp = (resid - r_base) / rmad

    wiener = torch.sigmoid(2.5 * (z_disp - 1.5)) * pos.float()
    w_g = wiener / torch.sqrt(v_tot.clamp(min=1e-6))
    return w_g, max(1, int(round(float(wiener.sum().item()))))


def _converged_power_svd(mv, mvt, G: int, r_sub: int, device: torch.device, gen: torch.Generator, min_iter: int = 3, max_iter: int = 6, tol: float = 2e-3):
    """Symmetric convergence-stopped randomized SVD (checks leading non-oversampled singular values)."""
    Omega = torch.randn((G, r_sub), dtype=torch.float32, device=device, generator=gen)
    Q, _ = torch.linalg.qr(mv(Omega), mode="reduced")
    k_chk = max(1, r_sub - 14) if r_sub > 16 else r_sub
    prev_s: torch.Tensor | None = None
    for it in range(max_iter):
        B_t = mvt(Q)
        Qz, R_z = torch.linalg.qr(B_t, mode="reduced")
        Q, _ = torch.linalg.qr(mv(Qz), mode="reduced")
        if it + 1 >= min_iter:
            cur_s = torch.linalg.svdvals(R_z)[:k_chk]
            if prev_s is not None and prev_s.shape == cur_s.shape:
                rel = float(((cur_s - prev_s).abs() / prev_s.clamp(min=1e-6)).max().item())
                if rel < tol:
                    break
            prev_s = cur_s
    B_mat = mvt(Q).T
    U_b, S_vals, Vh = torch.linalg.svd(B_mat, full_matrices=False)
    return Q @ U_b, S_vals, Vh.T


def _fused_block_krylov_ata_svd(
    ata,
    G: int,
    k_target: int,
    device: torch.device,
    gen: torch.Generator,
    V_prev: torch.Tensor | None = None,
    AV_prev: torch.Tensor | None = None,
    k_prev_checked: int = 0,
    q_min: int = 4,
    q_max: int = 12,
    oversample: int = 10,
    tol: float = 2e-3,
):
    """Self-stopping fused single-pass block-Krylov SVD (Musco & Musco 2015) with full Ritz recycling.

    Computes right singular vectors and singular values of A via float64 Rayleigh-Ritz on
    the CGS2-orthonormalized block-Krylov subspace of A^T A, checking convergence of the top
    k_target Ritz values against ``tol`` starting at step ``q_min`` (up to ``q_max``).
    """
    k_prev = 0 if V_prev is None else int(V_prev.shape[1])
    rem_dim = G - k_prev
    if rem_dim <= 0 and V_prev is not None and AV_prev is not None:
        T_mat = 0.5 * (V_prev.T @ AV_prev + AV_prev.T @ V_prev)
        ev, ec = torch.linalg.eigh(T_mat)
        idx = torch.argsort(ev, descending=True)
        return torch.sqrt(ev[idx].clamp(min=0.0)), V_prev @ ec[:, idx], AV_prev @ ec[:, idx]

    k_add = max(1, k_target - k_prev_checked)
    b = min(k_add + oversample, rem_dim)
    Omega = torch.randn((G, b), dtype=torch.float32, device=device, generator=gen).double()
    if V_prev is not None and k_prev > 0:
        Omega = Omega - V_prev @ (V_prev.T @ Omega)
        Omega = Omega - V_prev @ (V_prev.T @ Omega)
    V_cur, R0 = torch.linalg.qr(Omega, mode="reduced")
    keep0 = R0.diagonal().abs() > 1e-10 * R0.diagonal().abs().max().clamp(min=1e-12)
    V_cur = V_cur[:, keep0]
    if V_cur.shape[1] == 0 and V_prev is not None and AV_prev is not None:
        T_mat = 0.5 * (V_prev.T @ AV_prev + AV_prev.T @ V_prev)
        ev, ec = torch.linalg.eigh(T_mat)
        idx = torch.argsort(ev, descending=True)
        return torch.sqrt(ev[idx].clamp(min=0.0)), V_prev @ ec[:, idx], AV_prev @ ec[:, idx]

    Vs: list[torch.Tensor] = []
    AVs: list[torch.Tensor] = []
    total_dim = k_prev
    prev_s: torch.Tensor | None = None
    for t in range(q_max):
        W = ata(V_cur.float()).double()
        Vs.append(V_cur)
        AVs.append(W)
        total_dim += int(V_cur.shape[1])

        if (t + 1) >= q_min or total_dim >= G or (t + 1) == q_max:
            Q_tmp = torch.cat([V_prev] + Vs, dim=1) if (V_prev is not None and k_prev > 0) else torch.cat(Vs, dim=1)
            AQ_tmp = torch.cat([AV_prev] + AVs, dim=1) if (AV_prev is not None and k_prev > 0) else torch.cat(AVs, dim=1)
            T_tmp = 0.5 * (Q_tmp.T @ AQ_tmp + AQ_tmp.T @ Q_tmp)
            ev_tmp = torch.linalg.eigvalsh(T_tmp)
            s_desc = torch.sqrt(torch.flip(ev_tmp, dims=[0]).clamp(min=0.0))
            k_chk = min(k_target, int(s_desc.numel()))
            cur_s = s_desc[:k_chk]
            if prev_s is not None and prev_s.shape == cur_s.shape and (t + 1) >= q_min:
                rel = float(((cur_s - prev_s).abs() / prev_s.clamp(min=1e-6)).max().item())
                if rel < tol:
                    break
            prev_s = cur_s
        if (t + 1) >= q_max or total_dim >= G:
            break

        Z = W.clone()
        if V_prev is not None and k_prev > 0:
            Z = Z - V_prev @ (V_prev.T @ Z)
            Z = Z - V_prev @ (V_prev.T @ Z)
        for V_j in Vs:
            Z = Z - V_j @ (V_j.T @ Z)
        for V_j in Vs:
            Z = Z - V_j @ (V_j.T @ Z)
        V_next, R_next = torch.linalg.qr(Z, mode="reduced")
        rmax = R_next.diagonal().abs().max().clamp(min=1e-12)
        keep = R_next.diagonal().abs() > 1e-10 * rmax
        if not bool(keep.any().item()):
            break
        V_cur = V_next[:, keep]
        if total_dim + int(V_cur.shape[1]) > G:
            V_cur = V_cur[:, : G - total_dim]
        if V_cur.shape[1] == 0:
            break

    if V_prev is not None and AV_prev is not None and k_prev > 0:
        Q_basis = torch.cat([V_prev] + Vs, dim=1)
        AQ_basis = torch.cat([AV_prev] + AVs, dim=1)
    else:
        Q_basis = torch.cat(Vs, dim=1)
        AQ_basis = torch.cat(AVs, dim=1)

    T_mat = 0.5 * (Q_basis.T @ AQ_basis + AQ_basis.T @ Q_basis)
    eigvals, eigvecs = torch.linalg.eigh(T_mat)
    idx = torch.argsort(eigvals, descending=True)
    S_all = torch.sqrt(eigvals[idx].clamp(min=0.0))
    V_all = Q_basis @ eigvecs[:, idx]
    AV_all = AQ_basis @ eigvecs[:, idx]
    return S_all, V_all, AV_all

def _sample_exact_nb_null_edges(
    L_safe: torch.Tensor,
    p_glob: torch.Tensor,
    theta_g: torch.Tensor,
    wiener_data: torch.Tensor,
    theta_scalar: float,
    L_ref: float,
    N: int,
    G: int,
    n_draws: int = 3,
    seed: int = 0,
):
    """Compute exact Gamma-Poisson NB parallel-analysis null edges (max over 3 draws)."""
    device = L_safe.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 77)
    n_null = min(N, 15_000)
    act_g = torch.nonzero(p_glob > 0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return None

    s0_norm_max = 0.0
    s1_norm_max = 0.0
    ch = max(1, min(act_g.numel(), int(6_000_000 // max(n_null, 1))))

    for _ in range(n_draws):
        if n_null < N:
            sub = torch.randperm(N, device=device, generator=gen)[:n_null]
            L_n = L_safe[sub]
        else:
            L_n = L_safe

        rl, cl, vl = [], [], []
        for s in range(0, act_g.numel(), ch):
            gs = act_g[s : s + ch]
            mu_ch = L_n[:, None] * p_glob[gs][None, :]
            th_ch = theta_g[gs][None, :].clamp(min=1.0, max=500.0)
            gam = torch._standard_gamma(th_ch.expand_as(mu_ch), generator=gen) / th_ch
            cnt = torch.poisson((mu_ch * gam).clamp(min=0.0, max=1e6), generator=gen)
            nz = torch.nonzero(cnt > 0, as_tuple=False)
            if nz.numel() > 0:
                rl.append(nz[:, 0].to(torch.int32))
                cl.append(gs[nz[:, 1]].to(torch.int32))
                vl.append(cnt[nz[:, 0], nz[:, 1]])
        if len(rl) == 0:
            continue
        rn = torch.cat(rl)
        cn = torch.cat(cl)
        vn = torch.cat(vl)
        tn_nz, cm_n, v_n = _anscombe_nb_stats_coo(rn, cn, vn, n_null, G, theta_scalar, L_ref=L_ref)
        # Apply the data's OWN gene variance weights wiener_data so every column of the null matrix
        # has the exact same noise variance wiener_data_g^2 as the data matrix (eliminating bulk mismatch!)
        act_n = v_n > 1e-6
        wn_g = torch.where(act_n, wiener_data / torch.sqrt(v_n.clamp(min=1e-6)), torch.zeros_like(wiener_data))
        Dn_csr, Dn_csr_T = _build_int32_csr_pair(rn, cn, tn_nz * wn_g[cn.long()], n_null, G)
        cm_nw = cm_n * wn_g
        if n_null > G and G >= 4:
            cm_nw64 = cm_nw.double()

            def ata_n(V):
                H = torch.matmul(Dn_csr, V) - (cm_nw @ V)[None, :]
                return torch.matmul(Dn_csr_T, H).double() - cm_nw64[:, None] * H.sum(dim=0, keepdim=True, dtype=torch.float64)

            Sn_rec, _, _ = _fused_block_krylov_ata_svd(
                ata_n, G, min(2, G), device, gen, q_min=4, q_max=12, oversample=10, tol=2e-3
            )
            Sn = Sn_rec.float()
        else:
            r_n = min(16, max(2, min(n_null, G) - 1))

            def mv_n(V):
                return torch.matmul(Dn_csr, V) - (cm_nw @ V)[None, :]

            def mvt_n(U):
                return torch.matmul(Dn_csr_T, U) - cm_nw[:, None] * U.sum(dim=0, keepdim=True)

            _, Sn, _ = _converged_power_svd(mv_n, mvt_n, G, r_n, device, gen, min_iter=3, max_iter=12, tol=2e-3)
        wiener_null = torch.where(act_n, wiener_data, torch.zeros_like(wiener_data))
        c_max_n = max(float(wiener_null.max().item()), 1e-6)
        e_null = max(float((wiener_null ** 2).sum().item()), 1e-12)
        # Rank-1 depth spike Sn[0] scales as c_max * sqrt(n_null), whereas bulk edge Sn[1] follows MP c_max*sqrt(n_null) + sqrt(e_null)
        denom_bulk = c_max_n * math.sqrt(float(n_null)) + math.sqrt(e_null)
        denom_r1 = c_max_n * math.sqrt(float(n_null))
        s0_norm_max = max(s0_norm_max, float(Sn[0].item()) / max(denom_r1, 1e-12))
        s1_val = float(Sn[1].item()) if Sn.numel() >= 2 else float(Sn[0].item())
        s1_norm_max = max(s1_norm_max, s1_val / denom_bulk)
        del Dn_csr, Dn_csr_T, rn, cn, vn, tn_nz

    if s0_norm_max <= 0.0:
        return None
    return s0_norm_max, s1_norm_max


def anscombe_nb_svd(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    theta_g: torch.Tensor | None = None,
    K_fixed: int | None = None,
    compute_null: bool = True,
    seed: int = 0,
):
    """Row-block streamed Anscombe-NB SVD with adaptive self-stopping rank (up to K_max=128)."""
    device = mat.device
    N, G = mat.n_obs, mat.n_vars
    if theta_g is None:
        th_med = 10.0
        theta_use = torch.full((G,), 10.0, dtype=torch.float32, device=device)
    else:
        th_med = float(torch.median(theta_g.clamp(min=1.0, max=500.0)).clamp(min=2.0, max=50.0).item())
        theta_use = theta_g

    t_nz_single, cm, v_tot, v_win, L_safe, L_ref, p_glob, nz_c = _anscombe_nb_stats_streamed(
        mat, phi_cell, batch_idx, n_batches, th_med, L_ref=None
    )
    w_g, n_sel = _wiener_gene_weights(cm, v_win, v_tot, nz_c)
    cm_w = cm * w_g
    sc_i = L_ref / L_safe
    inv_th = 1.0 / max(float(th_med), 1.0)
    c_th = 2.0 * math.sqrt(max(float(th_med), 1.0))

    # Build matvec operators: fast cached single-shard CSR pair when nnz <= max_block_nnz,
    # otherwise constant-VRAM row-block streamed forward CSR + per-shard cuSPARSE D_blk_T!
    single_shard = (len(mat._blocks) == 1) and (t_nz_single is not None)
    D_csr = D_csr_T = None
    if single_shard:
        r0, r1, rl, cl, _ = next(mat.iter_blocks())
        D_csr, D_csr_T = _build_int32_csr_pair(rl, cl, t_nz_single * w_g[cl.long()], N, G, assume_row_sorted=True)
        del t_nz_single

        def mv(V: torch.Tensor) -> torch.Tensor:
            return torch.matmul(D_csr, V) - (cm_w @ V)[None, :]

        def mvt(U: torch.Tensor) -> torch.Tensor:
            return torch.matmul(D_csr_T, U) - cm_w[:, None] * U.sum(dim=0, keepdim=True)
    else:
        def mv(V: torch.Tensor) -> torch.Tensor:
            out = torch.empty((N, V.shape[1]), dtype=torch.float32, device=device)
            shift = (cm_w @ V)[None, :]
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                if rl.numel() == 0:
                    out[r0:r1] = -shift
                    continue
                r_g = rl.long() + r0
                cs = cl.long()
                ve = vl / phi_cell[r_g]
                vals_w = c_th * torch.asinh(torch.sqrt((ve * sc_i[r_g] * inv_th).clamp(min=0.0))) * w_g[cs]
                D_blk = _build_int32_csr_forward(rl, cl, vals_w, n_b, G)
                out[r0:r1] = torch.matmul(D_blk, V) - shift
            return out

        def mvt(U: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((G, U.shape[1]), dtype=torch.float32, device=device)
            u_sum = U.sum(dim=0, keepdim=True)
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                if rl.numel() == 0:
                    continue
                r_g = rl.long() + r0
                cs = cl.long()
                ve = vl / phi_cell[r_g]
                vals_w = c_th * torch.asinh(torch.sqrt((ve * sc_i[r_g] * inv_th).clamp(min=0.0))) * w_g[cs]
                # Fast per-shard cuSPARSE transpose matmul (only <=60M nnz transient, ~1.4 GB VRAM, 50x faster than index_add_!)
                col_ord = torch.argsort(cl, stable=False)
                col_s = cl[col_ord]
                row_bc = rl[col_ord]
                val_bc = vals_w[col_ord]
                ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
                ccol[1:] = torch.cumsum(torch.bincount(col_s.long(), minlength=G), dim=0).to(torch.int32)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    D_blk_T = torch.sparse_csr_tensor(ccol, row_bc, val_bc, size=(G, n_b), device=device)
                out += torch.matmul(D_blk_T, U[r0:r1])
                del D_blk_T, col_ord, col_s, row_bc, val_bc
            return out - cm_w[:, None] * u_sum

    K_max = min(128, max(2, min(N, G) - 2))
    tau_null = 0.0
    s0_edge = s1_edge = None
    if K_fixed is None and compute_null:
        wiener_data = (w_g * torch.sqrt(v_tot.clamp(min=1e-6))).clamp(min=0.0)
        edges = _sample_exact_nb_null_edges(L_safe, p_glob, theta_use, wiener_data, th_med, L_ref, N, G, n_draws=3, seed=seed)
        if edges is not None:
            s0_norm, s1_norm = edges
            c_max_d = max(float(wiener_data.max().item()), 1e-6)
            e_data = max(float((wiener_data ** 2).sum().item()), 1e-12)
            scale_d = c_max_d * math.sqrt(float(N)) + math.sqrt(e_data)
            scale_r1 = c_max_d * math.sqrt(float(N))
            s0_edge = max(s0_norm * scale_r1, s1_norm * scale_d)
            s1_edge = s1_norm * scale_d
            tau_null = s1_edge

    # Self-stopping block SVD: start at 50 (or K_fixed), expand adaptively up to K_max if null not crossed!
    if K_fixed is not None:
        k_schedule = [min(K_fixed, K_max)]
    else:
        k_schedule = [k for k in (50, 128) if k < K_max] + [K_max]
        # Deduplicate while preserving order
        seen = set()
        k_schedule = [k for k in k_schedule if not (k in seen or seen.add(k))]

    U_full = S_vals = V_full = None
    K_raw = k_schedule[0]
    use_fused_krylov = (N > G) and (G >= 4)
    if use_fused_krylov:
        def ata(V: torch.Tensor) -> torch.Tensor:
            if single_shard and D_csr is not None and D_csr_T is not None:
                H = torch.matmul(D_csr, V) - (cm_w @ V)[None, :]
                return torch.matmul(D_csr_T, H).double() - cm_w.double()[:, None] * H.sum(dim=0, keepdim=True, dtype=torch.float64)
            Y = torch.zeros((G, V.shape[1]), dtype=torch.float64, device=device)
            shift = (cm_w @ V)[None, :]
            h_sum = torch.zeros((1, V.shape[1]), dtype=torch.float64, device=device)
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                if rl.numel() == 0:
                    h_sum -= shift.double() * float(n_b)
                    continue
                r_g = rl.long() + r0
                cs = cl.long()
                ve = vl / phi_cell[r_g]
                vals_w = c_th * torch.asinh(torch.sqrt((ve * sc_i[r_g] * inv_th).clamp(min=0.0))) * w_g[cs]
                D_blk, D_blk_T = _build_int32_csr_pair(rl, cl, vals_w, n_b, G, assume_row_sorted=True)
                H_b = torch.matmul(D_blk, V) - shift
                Y += torch.matmul(D_blk_T, H_b).double()
                h_sum += H_b.sum(dim=0, keepdim=True, dtype=torch.float64)
                del D_blk, D_blk_T, H_b
            return Y - cm_w.double()[:, None] * h_sum

        V_rec = AV_rec = None
        k_prev_chk = 0
        for step_i, k_try in enumerate(k_schedule):
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31 + 101 * step_i)
            q_min_s = 3 if K_fixed is not None else (4 if step_i == 0 else 2)
            S_rec, V_rec, AV_rec = _fused_block_krylov_ata_svd(
                ata, G, k_try, device, gen,
                V_prev=V_rec, AV_prev=AV_rec, k_prev_checked=k_prev_chk,
                q_min=q_min_s, q_max=12, oversample=10, tol=2e-3,
            )
            S_vals = S_rec.float()
            V_full = V_rec.float()
            if K_fixed is not None or s1_edge is None:
                K_raw = min(k_try, S_vals.numel())
                break
            m_cmp = min(k_try, S_vals.numel())
            tau_vec = torch.full((m_cmp,), s1_edge, dtype=S_vals.dtype, device=device)
            tau_vec[0] = s0_edge
            K_raw = int((S_vals[:m_cmp] > 1.08 * tau_vec).sum().item())
            if K_raw < m_cmp or k_try >= K_max:
                break
            # Recycle full orthonormal Ritz basis (capped at 512 cols to bound Gram size) on expansion
            k_prev_chk = m_cmp
            keep_r = min(int(V_rec.shape[1]), 512)
            V_rec = V_rec[:, :keep_r]
            AV_rec = AV_rec[:, :keep_r]
    else:
        for k_try in k_schedule:
            r_sub = min(k_try + 14, max(2, min(N, G) - 1))
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31)
            U_full, S_vals, V_full = _converged_power_svd(mv, mvt, G, r_sub, device, gen, min_iter=3, max_iter=6, tol=2e-3)
            if K_fixed is not None or s1_edge is None:
                K_raw = min(k_try, S_vals.numel())
                break
            m_cmp = min(k_try, S_vals.numel())
            tau_vec = torch.full((m_cmp,), s1_edge, dtype=S_vals.dtype, device=device)
            tau_vec[0] = s0_edge
            K_raw = int((S_vals[:m_cmp] > 1.08 * tau_vec).sum().item())
            if K_raw < m_cmp or k_try >= K_max:
                break

    assert S_vals is not None and V_full is not None
    if K_fixed is not None:
        K_star = min(K_fixed, S_vals.numel())
    elif s1_edge is not None:
        K_star = max(2, min(K_max, K_raw))
    else:
        K_star = min(K_max, S_vals.numel())

    K_star = min(K_star, S_vals.numel())
    S_k = S_vals[:K_star]
    V_k = V_full[:, :K_star]
    if U_full is None:
        # Single final forward projection pass for fused block-Krylov path
        Z = mv(V_k)
        U_k = Z / S_k.clamp(min=1e-12)[None, :]
    else:
        U_k = U_full[:, :K_star]
        Z = U_k * S_k[None, :]
    if D_csr is not None:
        del D_csr, D_csr_T

    return {
        "Z": Z,
        "U": U_k,
        "S": S_k,
        "V": V_k,
        "cm_w": cm_w,
        "w_g": w_g,
        "th_med": th_med,
        "L_ref": L_ref,
        "L": L_safe,
        "K_star": K_star,
        "K_raw": K_raw,
        "tau_null": tau_null,
        "n_selected_genes": n_sel,
    }


def project_anscombe_nb_frozen(
    mat_or_row,
    col_or_spec,
    val_eff_q: torch.Tensor | None = None,
    N_q: int | None = None,
    spec_state: dict | None = None,
    recenter_cohort: bool = False,
):
    """Exact O(nnz * K*) frozen linear projection onto the Anscombe-NB basis.

    Supports both RowBlockMatrix (streamed, constant VRAM) and legacy COO tensors.
    Note: any uniform multiplicative PCR scale cancels identically inside X_ig / L_i.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat_q: RowBlockMatrix = mat_or_row
        st = col_or_spec
        device = mat_q.device
        V = st["V"]
        K = V.shape[1]
        cm_w = st["cm_w"]
        w_g = st["w_g"]
        th_med = float(st["th_med"])
        L_ref = float(st["L_ref"])
        N_use = mat_q.n_obs

        L_q = torch.zeros(N_use, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat_q.iter_blocks():
            if rl.numel() > 0:
                L_q.scatter_add_(0, rl.long() + r0, vl.double())
        L_qs = L_q.clamp(min=1.0).float()
        sc_q = L_ref / L_qs
        inv_th = 1.0 / max(th_med, 1.0)
        c_th = 2.0 * math.sqrt(max(th_med, 1.0))

        Z_q = torch.zeros((N_use, K), dtype=torch.float32, device=device)
        for r0, r1, rl, cl, vl in mat_q.iter_blocks():
            nnz_b = rl.numel()
            for s0 in range(0, nnz_b, 8_000_000):
                e0 = min(nnz_b, s0 + 8_000_000)
                rs = rl[s0:e0].long() + r0
                cs = cl[s0:e0].long()
                vs = vl[s0:e0]
                ts = c_th * torch.asinh(torch.sqrt((vs * sc_q[rs] * inv_th).clamp(min=0.0))) * w_g[cs]
                Z_q.index_add_(0, rs, V[cs] * ts[:, None])
        Z_q = Z_q - (cm_w @ V)[None, :]
        if recenter_cohort and N_use >= 2:
            Z_q = Z_q - Z_q.mean(dim=0, keepdim=True)
        return Z_q, L_qs

    # Legacy COO signature (used by synthetic doublets in _doublet.py)
    row_q, col_q = mat_or_row, col_or_spec
    assert val_eff_q is not None and N_q is not None and spec_state is not None
    device = val_eff_q.device
    V = spec_state["V"]
    K = V.shape[1]
    cm_w = spec_state["cm_w"]
    w_g = spec_state["w_g"]
    th_med = float(spec_state["th_med"])
    L_ref = float(spec_state["L_ref"])

    L_q = torch.zeros(N_q, dtype=torch.float64, device=device)
    _chunked_scatter_add_1d(L_q, row_q, val_eff_q.double())
    L_qs = L_q.clamp(min=1.0).float()
    sc_q = L_ref / L_qs
    inv_th = 1.0 / max(th_med, 1.0)
    c_th = 2.0 * math.sqrt(max(th_med, 1.0))

    Z_q = torch.zeros((N_q, K), dtype=torch.float32, device=device)
    nnz_q = row_q.numel()
    for s0 in range(0, nnz_q, 8_000_000):
        e0 = min(nnz_q, s0 + 8_000_000)
        rs = row_q[s0:e0].long()
        cs = col_q[s0:e0].long()
        vs = val_eff_q[s0:e0]
        ts = c_th * torch.asinh(torch.sqrt((vs * sc_q[rs] * inv_th).clamp(min=0.0))) * w_g[cs]
        Z_q.index_add_(0, rs, V[cs] * ts[:, None])
    Z_q = Z_q - (cm_w @ V)[None, :]
    if recenter_cohort and N_q >= 2:
        Z_q = Z_q - Z_q.mean(dim=0, keepdim=True)
    return Z_q, L_qs


def _finalize_eb_dispersion(
    s_x: torch.Tensor,
    s_x2: torch.Tensor,
    sum_mu2: torch.Tensor,
    sum_xmu: torch.Tensor,
    eff_sx: torch.Tensor,
    eff_mu2: torch.Tensor,
) -> torch.Tensor:
    ss_res = (s_x2 - 2.0 * sum_xmu + sum_mu2).clamp(min=0.0)
    alpha_raw = ((ss_res - eff_sx) / eff_mu2.clamp(min=1e-6)).float()
    valid = (s_x >= 20.0) & (eff_sx >= 1.0) & (eff_mu2 > 1e-3) & (alpha_raw > 1e-4) & (alpha_raw < 50.0)
    n_val = int(valid.sum().item())
    w_hp = float(n_val) / (float(n_val) + 10.0)
    if n_val > 0:
        log_a = torch.log(alpha_raw[valid])
        mu_emp = float(torch.median(log_a).clamp(-5.0, 2.0).item())
        mad = float((torch.median(torch.abs(log_a - mu_emp)) * 1.4826).item())
        tau2_emp = max(0.05, min(1.5, mad * mad))
    else:
        mu_emp, tau2_emp = -2.3, 0.5
    mu_prior = w_hp * mu_emp + (1.0 - w_hp) * (-2.3)
    tau2 = w_hp * tau2_emp + (1.0 - w_hp) * 0.5
    var_est = (2.0 / s_x.clamp(min=2.0)).float()
    w = tau2 / (tau2 + var_est)
    log_a_raw = torch.log(alpha_raw.clamp(min=1e-4, max=50.0))
    alpha_eb = torch.exp(w * log_a_raw + (1.0 - w) * mu_prior)
    return (1.0 / alpha_eb.clamp(min=1e-3, max=1.0)).clamp(min=1.0, max=1000.0)


def estimate_conditional_eb_dispersion_streamed(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    state_idx: torch.Tensor,
    group_starts: np.ndarray,
    M: int,
    S: int,
    G_use: int,
) -> torch.Tensor:
    """Streamed O(nnz) Conditional EB NB overdispersion theta_g with occupied-strata Bessel correction."""
    device = mat.device

    s_x = torch.zeros(G_use, dtype=torch.float64, device=device)
    s_x2 = torch.zeros(G_use, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros(G_use, dtype=torch.float64, device=device)
    sum_xmu = torch.zeros(G_use, dtype=torch.float64, device=device)
    eff_sx = torch.zeros(G_use, dtype=torch.float64, device=device)
    eff_mu2 = torch.zeros(G_use, dtype=torch.float64, device=device)

    for s in range(S):
        st, en = int(group_starts[s]), int(group_starts[s + 1])
        n_s = en - st
        if n_s == 0:
            continue
        st_s = state_idx[st:en]
        L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
        Y_mg = torch.zeros((M, G_use), dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            ve = vl.double() / phi_cell[r_g].double()
            L_s.scatter_add_(0, r_loc, ve)
            Y_mg.view(-1).scatter_add_(0, st_s[r_loc] * G_use + cl.long(), ve)

        L_s_safe = L_s.clamp(min=1.0)
        L_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L_sm.scatter_add_(0, st_s, L_s_safe)
        L2_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L2_sm.scatter_add_(0, st_s, L_s_safe * L_s_safe)
        L3_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L3_sm.scatter_add_(0, st_s, L_s_safe * L_s_safe * L_s_safe)

        L_sm_c = L_sm.clamp(min=1.0)
        P_mg = Y_mg / L_sm_c[:, None]
        sum_mu2 += ((P_mg * P_mg) * L2_sm[:, None]).sum(dim=0)
        e1_sm = (L_sm - L2_sm / L_sm_c).clamp(min=0.0)
        e2_sm = (L2_sm + (L2_sm * L2_sm) / (L_sm_c * L_sm_c) - 2.0 * L3_sm / L_sm_c).clamp(min=0.0)
        eff_sx += (P_mg * e1_sm[:, None]).sum(dim=0)
        eff_mu2 += ((P_mg * P_mg) * e2_sm[:, None]).sum(dim=0)

        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            c_l = cl.long()
            ve = vl.double() / phi_cell[r_g].double()
            mu = L_s_safe[r_loc] * P_mg[st_s[r_loc], c_l]
            s_x.scatter_add_(0, c_l, ve)
            s_x2.scatter_add_(0, c_l, ve * ve)
            sum_xmu.scatter_add_(0, c_l, ve * mu)

    return _finalize_eb_dispersion(s_x, s_x2, sum_mu2, sum_xmu, eff_sx, eff_mu2)



def estimate_conditional_eb_dispersion_from_clusters(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    M: int,
    B: int,
    G: int,
) -> torch.Tensor:
    """Conditional Empirical-Bayes NB overdispersion theta_g with occupied-strata Bessel correction."""
    device = val_eff.device
    sb = batch_idx * M + state_idx
    SB = B * M
    L_sb = torch.zeros(SB, dtype=torch.float64, device=device)
    L_sb.scatter_add_(0, sb, L_eff.double())
    L2_sb = torch.zeros(SB, dtype=torch.float64, device=device)
    L2_sb.scatter_add_(0, sb, L_eff.double() ** 2)
    L3_sb = torch.zeros(SB, dtype=torch.float64, device=device)
    L3_sb.scatter_add_(0, sb, L_eff.double() ** 3)

    nnz = row.numel()
    chunk = 16_000_000
    s_x = torch.zeros(G, dtype=torch.float64, device=device)
    s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros(G, dtype=torch.float64, device=device)
    sum_xmu = torch.zeros(G, dtype=torch.float64, device=device)
    eff_sx = torch.zeros(G, dtype=torch.float64, device=device)
    eff_mu2 = torch.zeros(G, dtype=torch.float64, device=device)

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue
        Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            Y_mg.view(-1).scatter_add_(0, state_idx[r_b] * G + c_b, val_eff[s0:e0][mb].double())

        L_bm_raw = L_sb[b * M : (b + 1) * M]
        L_bm = L_bm_raw.clamp(min=1.0)
        L2_bm = L2_sb[b * M : (b + 1) * M]
        L3_bm = L3_sb[b * M : (b + 1) * M]
        P_mg = Y_mg / L_bm[:, None]
        sum_mu2 += ((P_mg * P_mg) * L2_bm[:, None]).sum(dim=0)
        e1_bm = (L_bm_raw - L2_bm / L_bm).clamp(min=0.0)
        e2_bm = (L2_bm + (L2_bm * L2_bm) / (L_bm * L_bm) - 2.0 * L3_bm / L_bm).clamp(min=0.0)
        eff_sx += (P_mg * e1_bm[:, None]).sum(dim=0)
        eff_mu2 += ((P_mg * P_mg) * e2_bm[:, None]).sum(dim=0)

        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            v_b = val_eff[s0:e0][mb].double()
            mu_b = L_eff[r_b].double() * P_mg[state_idx[r_b], c_b]
            s_x.scatter_add_(0, c_b, v_b)
            s_x2.scatter_add_(0, c_b, v_b * v_b)
            sum_xmu.scatter_add_(0, c_b, v_b * mu_b)

    return _finalize_eb_dispersion(s_x, s_x2, sum_mu2, sum_xmu, eff_sx, eff_mu2)
