"""Continuous Empirical-Bayes Hurdle-NB Spike-and-Slab sparse ambient RNA decontamination."""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
import torch

from ._matrix import RowBlockMatrix


def _merge_from_counts_matrix(Y_mg_f64: torch.Tensor, state_idx: torch.Tensor, M: int) -> tuple[torch.Tensor, int]:
    """Cached O(M^2 * G) merge via exact unequal-depth harmonic JSD null + 0.025 nats floor."""
    device = state_idx.device
    g_tot = Y_mg_f64.sum(dim=0)
    act_g = torch.nonzero(g_tot >= 5.0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return torch.zeros_like(state_idx), 1
    Y_sub = Y_mg_f64[:, act_g].cpu().numpy().astype(np.float64)
    totals = Y_sub.sum(axis=1)
    active = [m for m in range(M) if totals[m] > 1.0]
    if len(active) <= 1:
        return torch.zeros_like(state_idx), 1

    groups = [[m] for m in active]
    g_counts = [Y_sub[m].copy() for m in active]
    n_g = len(groups)

    def excess_jsd(c1: np.ndarray, c2: np.ndarray) -> float:
        L1 = float(c1.sum())
        L2 = float(c2.sum())
        p1 = (c1 + 1e-6) / (L1 + 1e-6 * len(c1))
        p2 = (c2 + 1e-6) / (L2 + 1e-6 * len(c2))
        mid = 0.5 * (p1 + p2)
        d = float(0.5 * (np.sum(p1 * np.log(p1 / mid)) + np.sum(p2 * np.log(p2 / mid))))
        df = max(float(np.sum((c1 + c2) >= 5.0)) - 1.0, 1.0)
        # Exact finite-sample null for equal-weight JSD at unequal cluster depths L1, L2:
        #   E[JSD] = (df / 8) * (1/L1 + 1/L2),  SD[JSD] = (sqrt(2*df) / 8) * (1/L1 + 1/L2)
        harm = (1.0 / max(L1, 1.0) + 1.0 / max(L2, 1.0)) / 8.0
        jsd_null = (df + 3.0 * math.sqrt(2.0 * df)) * harm
        return d if d < (jsd_null + 0.025) else float("inf")

    # Precompute symmetric (n_g, n_g) pairwise excess JSD once -> O(M^2 * G) total!
    ex_mat = np.full((n_g, n_g), np.inf, dtype=np.float64)
    for i in range(n_g):
        for j in range(i + 1, n_g):
            v = excess_jsd(g_counts[i], g_counts[j])
            ex_mat[i, j] = v
            ex_mat[j, i] = v

    alive = np.ones(n_g, dtype=bool)
    n_alive = n_g
    while n_alive > 1:
        flat_idx = int(np.argmin(ex_mat))
        i, j = divmod(flat_idx, n_g)
        best_ex = float(ex_mat[i, j])
        if (not math.isfinite(best_ex)) or not (alive[i] and alive[j]) or i == j:
            break
        if i > j:
            i, j = j, i
        groups[i] = groups[i] + groups[j]
        g_counts[i] = g_counts[i] + g_counts[j]
        alive[j] = False
        n_alive -= 1
        ex_mat[j, :] = np.inf
        ex_mat[:, j] = np.inf
        for k in range(n_g):
            if alive[k] and k != i:
                v = excess_jsd(g_counts[i], g_counts[k])
                ex_mat[i, k] = v
                ex_mat[k, i] = v

    map_arr = np.zeros(M, dtype=np.int64)
    new_id = 0
    for idx_g in range(n_g):
        if alive[idx_g]:
            for m in groups[idx_g]:
                map_arr[m] = new_id
            new_id += 1
    map_t = torch.as_tensor(map_arr, dtype=torch.long, device=device)
    return map_t[state_idx], new_id


def merge_states_by_chi2_jsd(
    mat_or_row,
    col_or_phi,
    val_or_state,
    state_or_sw,
    sw_or_M,
    M_or_G: int,
    G: int | None = None,
):
    """Merge micro-states via cached O(M^2*G) exact unequal-depth harmonic JSD null + 0.025 nats floor.

    Supports both RowBlockMatrix (streamed, float64) and legacy COO tensor arguments.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat: RowBlockMatrix = mat_or_row
        phi_cell: torch.Tensor = col_or_phi
        state_idx: torch.Tensor = val_or_state
        singlet_w: torch.Tensor = state_or_sw
        M = int(sw_or_M)
        G_use = int(M_or_G)
        Y_mg = torch.zeros((M, G_use), dtype=torch.float64, device=mat.device)
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            ve = (vl.double() / phi_cell[r_g].double()) * singlet_w[r_g].double()
            Y_mg.view(-1).scatter_add_(0, state_idx[r_g] * G_use + cl.long(), ve)
        return _merge_from_counts_matrix(Y_mg, state_idx, M)

    row, col, val_eff, state_idx, singlet_w = mat_or_row, col_or_phi, val_or_state, state_or_sw, sw_or_M
    M = int(M_or_G)
    assert G is not None
    device = val_eff.device
    nnz = row.numel()
    chunk = 16_000_000
    Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        Y_mg.view(-1).scatter_add_(0, state_idx[r_s] * G + c_s, val_eff[s0:e0].double() * singlet_w[r_s].double())
    return _merge_from_counts_matrix(Y_mg, state_idx, M)


# Backward-compatible alias
merge_states_by_bic_jsd = merge_states_by_chi2_jsd


def _solve_sample_ambient_em(
    Y_cg_f64: torch.Tensor,
    D_cg_f64: torch.Tensor,
    N_bc: torch.Tensor,
    L_bc: torch.Tensor,
    p_amb_init: torch.Tensor,
    p_emp_s: torch.Tensor | None,
    theta_g: torch.Tensor,
    phi_val: float,
    n_em: int,
):
    """Core Hurdle-NB Spike-and-Slab EM for one physical capture channel (float64 sums -> float32 EM)."""
    device = theta_g.device
    M_lin, G = Y_cg_f64.shape
    has_empty = p_emp_s is not None
    Y_cg = Y_cg_f64.float()
    D_cg = D_cg_f64.float()
    present_c = N_bc > 0.0
    M_present = int(present_c.sum().item())
    w_lin = N_bc / (N_bc + 10.0)

    P_raw = (Y_cg_f64 / L_bc.double().clamp(min=1.0)[:, None]).float()
    g_tot_b = Y_cg_f64.sum(dim=0).float()
    w_gene = g_tot_b / (g_tot_b + 15.0)
    p_amb_b = p_amb_init.clone()
    mean_L_c = (L_bc.double() / N_bc.double().clamp(min=1.0)).float()
    d_hat = (D_cg_f64 / N_bc.double().clamp(min=1.0)[:, None]).clamp(1e-7, 1.0 - 1e-7).float()

    # Dimensionless fractional depletion f_dep = max(0, 1 - P_raw / p_amb) in [0, 1]
    # eliminates arbitrary ratio half-points while suppressing small fold shifts on bulk genes.
    f_dep = (1.0 - P_raw / p_amb_b[None, :].clamp(min=1e-10)).clamp(0.0, 1.0)
    pi_sil_raw = (f_dep * f_dep * f_dep) * w_gene[None, :]
    pi_sil_cl = pi_sil_raw.clamp(1e-6, 1.0 - 1e-6)
    log_prior_odds = torch.log(pi_sil_cl / (1.0 - pi_sil_cl))

    w_init = pi_sil_raw * pi_sil_raw
    init_num = (w_init * Y_cg).sum(dim=1)
    init_den = (w_init * N_bc[:, None] * p_amb_b[None, :]).sum(dim=1)
    a_bar_c = torch.minimum((init_num / (init_den + 0.05)).clamp(min=0.0), 0.85 * mean_L_c)

    bic_pen = 0.5 * torch.log(N_bc.clamp(min=2.0) + 1.0)[:, None]
    q_sil = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
    th_row = theta_g[None, :].clamp(min=1.0)

    for _ in range(n_em):
        lam_amb = (a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=1e-8)
        q_amb = (1.0 - torch.exp(-lam_amb)).clamp(1e-7, 1.0 - 1e-7)
        ll_det = torch.where(
            d_hat > q_amb,
            D_cg * torch.log(d_hat / q_amb)
            + (N_bc[:, None] - D_cg).clamp(min=0.0) * torch.log((1.0 - d_hat) / (1.0 - q_amb)),
            torch.zeros_like(D_cg),
        )
        mu_amb_cg = (N_bc[:, None] * lam_amb).clamp(min=1e-8)
        eff_th = (N_bc[:, None] * torch.minimum(th_row, torch.full_like(th_row, 2.0))).clamp(min=2.0)
        ll_cnt = torch.where(
            Y_cg > mu_amb_cg,
            Y_cg * torch.log((Y_cg / mu_amb_cg).clamp(min=1.0))
            - (Y_cg + eff_th) * torch.log(((Y_cg + eff_th) / (mu_amb_cg + eff_th)).clamp(min=1.0)),
            torch.zeros_like(Y_cg),
        )
        ll_gain = ll_det + (q_amb * q_amb) * ll_cnt
        q_sil = torch.sigmoid((log_prior_odds + bic_pen - ll_gain).clamp(-20.0, 20.0)) * f_dep
        q_sil = q_sil * present_c[:, None].float()

        num_c = (q_sil * Y_cg).sum(dim=1)
        den_c = (N_bc[:, None] * q_sil * p_amb_b[None, :]).sum(dim=1)
        a_mle = num_c / (den_c + 1.0)
        w_sh = den_c / (den_c + 5.0)
        # Library-weighted geometric mean matches the hierarchical log-normal prior on ambient depth
        # and stays robust against outlier small/low-UMI damaged subclusters.
        w_pool = w_lin * L_bc.clamp(min=0.0)
        a_shared = float(torch.expm1((w_pool * torch.log1p(a_mle.clamp(min=0.0))).sum() / w_pool.sum().clamp(min=1e-6)).item())
        a_bar_c = torch.minimum((w_sh * a_mle + (1.0 - w_sh) * a_shared).clamp(min=0.0), 0.85 * mean_L_c)

        if M_present >= 2:
            y_amb_g = (q_sil * Y_cg).sum(dim=0)
            if float(y_amb_g.sum().item()) > 1e-3:
                Y_endo_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0) * (1.0 - q_sil)
                P_endo = Y_endo_cg / Y_endo_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
                w_sil_g = q_sil.max(dim=0).values * w_gene
                E_raw = ((N_bc * a_bar_c)[:, None] * q_sil).sum(dim=0)
                E_g = E_raw.clamp(min=1e-6)
                y_w = y_amb_g * w_sil_g
                E_w = E_g * w_sil_g
                # Dirichlet prior weighted by observed silent-gene count mass toward library-weighted bulk composition prevents
                # a single high-mitochondrial/damaged cluster from capturing the entire lysis simplex.
                omega0 = L_bc.clamp(min=0.0) / L_bc.sum().clamp(min=1.0)
                omega = omega0.clone()
                ys_tot = float(y_w.sum().item())
                for _ in range(10):
                    mix = (omega @ P_endo).clamp(min=1e-12)
                    omega = (omega * (P_endo @ (y_w / mix)) + ys_tot * omega0) / ((P_endo @ E_w).clamp(min=1e-8) + ys_tot)
                    omega = omega / omega.sum().clamp(min=1e-12)
                p_lysis = (omega @ P_endo).clamp(min=1e-10)
                p_lysis = p_lysis / p_lysis.sum()

                if has_empty and p_emp_s is not None:
                    mu_e = (E_w * p_emp_s).clamp(min=1e-10)
                    mu_l = (E_w * p_lysis).clamp(min=1e-10)
                    ys = y_w.sum().clamp(min=1e-8)
                    mu_e = mu_e * (ys / mu_e.sum().clamp(min=1e-8))
                    mu_l = mu_l * (ys / mu_l.sum().clamp(min=1e-8))
                    nz_y = y_w > 1e-8
                    dev_e = float((2.0 * (torch.where(nz_y, y_w * torch.log((y_w / mu_e).clamp(min=1e-12)), torch.zeros_like(y_w)) - (y_w - mu_e))).sum().item())
                    dev_l = float((2.0 * (torch.where(nz_y, y_w * torch.log((y_w / mu_l).clamp(min=1e-12)), torch.zeros_like(y_w)) - (y_w - mu_l))).sum().item())
                    n_eff_g = max(float(w_sil_g.sum().item()), 2.0)
                    phi_sil = max(1.0, dev_l / max(n_eff_g - float(M_present), 1.0))
                    delta_bic = (dev_e - dev_l) / phi_sil - float(max(M_present - 1, 1)) * math.log(max(float(ys.item()), 2.0))
                    w_data = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 0.5 * delta_bic))))
                    p_prior = (1.0 - w_data) * p_emp_s + w_data * p_lysis
                    p_prior = p_prior / p_prior.sum().clamp(min=1e-12)

                    # Mass-conserving conjugate Gamma-Poisson EB update anchored to the independent
                    # empty-droplet/lysis prior (non-circular: corrects gene-level empty-droplet skew
                    # without feedback amplification on de novo homogeneous libraries).
                    n_sil_frac = (q_sil * N_bc[:, None]).sum(dim=0) / N_bc.sum().clamp(min=1.0)
                    g_trust = n_sil_frac / (n_sil_frac + 1.0 / float(M_present))
                    mu_g = E_raw * p_prior
                    w_k = w_sil_g * g_trust * (mu_g > 0.5).float()
                    nz_a = y_amb_g > 1e-8
                    mu_c = mu_g.clamp(min=1e-8)
                    dev_g = 2.0 * (
                        torch.where(nz_a, y_amb_g * torch.log((y_amb_g / mu_c).clamp(min=1e-12)), torch.zeros_like(y_amb_g))
                        - (y_amb_g - mu_c)
                    )
                    kappa = float(((w_k * mu_g).sum() / (w_k * (dev_g - 1.0)).sum().clamp(min=1e-8)).clamp(min=1.0, max=1e6).item())
                    p_eb = p_prior * ((kappa + y_amb_g) / (kappa + mu_g).clamp(min=1e-8))
                    m_prior = (g_trust * p_prior).sum().clamp(min=1e-12)
                    m_eb = (g_trust * p_eb).sum().clamp(min=1e-12)
                    p_new = (1.0 - g_trust) * p_prior + g_trust * p_eb * (m_prior / m_eb) + 1e-10
                    p_amb_b = p_new / p_new.sum().clamp(min=1e-12)
                else:
                    p_amb_b = p_lysis

        f_dep = (1.0 - P_raw / p_amb_b[None, :].clamp(min=1e-10)).clamp(0.0, 1.0)
        pi_sil_raw = (f_dep * f_dep * f_dep) * w_gene[None, :]
        pi_sil_cl = pi_sil_raw.clamp(1e-6, 1.0 - 1e-6)
        log_prior_odds = torch.log(pi_sil_cl / (1.0 - pi_sil_cl))

    Y_slab_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0) * (1.0 - q_sil)
    P_slab_cg = Y_slab_cg / Y_slab_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
    return p_amb_b, q_sil, a_bar_c, P_slab_cg


def _solve_cell_ambient_map(
    obs_sil_b: torch.Tensor,
    mass_sil_i: torch.Tensor,
    cb: torch.Tensor,
    wb: torch.Tensor,
    Lb: torch.Tensor,
    L_act_b: torch.Tensor,
    N_bc: torch.Tensor,
    a_bar_c: torch.Tensor,
    M_lin: int,
):
    device = Lb.device
    log_L_b = torch.log(Lb.clamp(min=1.0))
    mu_logL_c = torch.zeros(M_lin, dtype=torch.float32, device=device)
    mu_logL_c.scatter_add_(0, cb, wb * log_L_b)
    mu_logL_c = mu_logL_c / N_bc.clamp(min=1.0)
    d_logL = log_L_b - mu_logL_c[cb]

    w_cell_reg = (obs_sil_b / (obs_sil_b + 1.0)) * (mass_sil_i / (mass_sil_i + 1e-3))
    log_a_emp = torch.log((obs_sil_b / mass_sil_i.clamp(min=1e-6)).clamp(min=0.5))
    w_sum = w_cell_reg.sum().clamp(min=1e-6)
    ds_mean = (w_cell_reg * d_logL).sum() / w_sum
    la_mean = (w_cell_reg * log_a_emp).sum() / w_sum
    ss_ds = (w_cell_reg * (d_logL - ds_mean) ** 2).sum()
    sp_ds = (w_cell_reg * (d_logL - ds_mean) * (log_a_emp - la_mean)).sum()
    beta_e = float(((sp_ds + 5.0 * 0.5) / (ss_ds + 5.0)).clamp(0.0, 1.0).item())

    prior_log_a = torch.log(a_bar_c[cb].clamp(min=1e-4)) + beta_e * d_logL
    u = prior_log_a.clone()
    u_max = torch.log((0.85 * Lb).clamp(min=1.0))
    for _ in range(4):
        eu = torch.exp(u).clamp(max=1e7)
        g_u = obs_sil_b - eu * mass_sil_i - (u - prior_log_a) * 2.0
        h_u = -(eu * mass_sil_i + 2.0)
        u = torch.minimum((u - g_u / h_u).clamp(min=-10.0), u_max)
    a_b = torch.exp(u)
    s_b = (Lb - a_b).clamp(min=1.0)
    zero_cell = L_act_b <= 0.0
    if zero_cell.any():
        a_b[zero_cell] = 0.0
        s_b[zero_cell] = 0.0
    return a_b, s_b


def _posterior_clean_fraction(
    ve: torch.Tensor,
    mu_e: torch.Tensor,
    mu_a: torch.Tensor,
    q_c: torch.Tensor,
    th_g: torch.Tensor,
    pen_c: torch.Tensor,
    mu_soup_max: torch.Tensor | None = None,
) -> torch.Tensor:
    """Spike-and-slab endogenous clean fraction with EBIC rare-cell outlier guard.

    Compares each observation ``ve`` against both the cluster-assigned model mean
    ``(1 - q_c) * mu_e + mu_a`` and, when provided, the 100%-ambient-soup ceiling
    ``mu_soup_max = L_eff * p_amb`` so genuinely contaminated droplets cannot trip
    the rare-cell guard while true unclustered rare cells (exceeding soup) remain protected.
    """
    frac_cl = (1.0 - q_c) * (mu_e / (mu_e + mu_a).clamp(min=1e-12))
    mt = ((1.0 - q_c) * mu_e + mu_a).clamp(min=1e-8)
    if mu_soup_max is not None:
        mt = torch.maximum(mt, mu_soup_max.clamp(min=1e-8))
    th = th_g.clamp(min=1.0)
    ve_p = ve.clamp(min=1e-8)
    half_d = (ve_p * torch.log(ve_p / mt) - (ve_p + th) * torch.log((ve_p + th) / (mt + th))).clamp(min=0.0)
    hi = ve > mt
    p_out = torch.where(hi, torch.sigmoid((half_d - pen_c).clamp(-30.0, 30.0)), torch.zeros_like(ve))
    frac_out = ((ve - mu_a) / ve_p).clamp(0.0, 1.0)
    return ((1.0 - p_out) * frac_cl + p_out * frac_out).clamp(0.0, 1.0)

def decontaminate_ambient_spike_slab_streamed(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    sample_starts: np.ndarray,
    L_eff: torch.Tensor,
    theta_g: torch.Tensor,
    M: int,
    S: int,
    G_act: int,
    G_full: int,
    active_idx_np: np.ndarray,
    empty_profile: np.ndarray | None = None,
    empty_sd_frac: np.ndarray | None = None,
    phi_s: torch.Tensor | None = None,
    n_em: int = 6,
    materialize_clean: bool = True,
):
    """Streamed O(nnz) Hurdle-NB Spike-and-Slab decontamination per physical sample channel.

    Uses float64 count accumulators, contiguous sample slices (zero O(S*nnz) scans),
    exact unequal-depth harmonic JSD merging, and computes ambient_fraction directly
    from the actual removed count mass (L_raw - L_clean) / L_raw.
    """
    device = mat.device
    empty_sd_t = torch.as_tensor(empty_sd_frac, dtype=torch.float32, device=device) if empty_sd_frac is not None else None
    N = mat.n_obs
    has_empty = empty_profile is not None

    if has_empty:
        ep = np.asarray(empty_profile, dtype=np.float64)
        if ep.ndim == 1:
            ep = np.broadcast_to(ep[None, :], (S, G_act)).copy()
        ep = np.maximum(ep, 0.0)
        p_emp_all = torch.as_tensor(
            ep / np.maximum(ep.sum(axis=1, keepdims=True), 1e-12), dtype=torch.float32, device=device
        )
        p_emp_all = p_emp_all + 1e-10
        p_emp_all = p_emp_all / p_emp_all.sum(dim=1, keepdim=True)
    else:
        p_emp_all = None

    lin_idx, M_lin = merge_states_by_chi2_jsd(mat, phi_cell, state_idx, torch.ones_like(singlet_w), M, G_act)

    a = torch.zeros(N, dtype=torch.float32, device=device)
    s_vec = L_eff.clone().clamp(min=1.0)
    rho_actual = torch.zeros(N, dtype=torch.float32, device=device)
    p_amb = torch.zeros((S, G_act), dtype=torch.float32, device=device)

    clean_blocks: list[sp.csr_matrix] = []
    for s in range(S):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        n_s = en - st
        if n_s == 0:
            if p_emp_all is not None:
                p_amb[s] = p_emp_all[s]
            continue
        cb = lin_idx[st:en]
        wb = singlet_w[st:en].clamp(min=1e-4)
        Lb = L_eff[st:en]
        phi_val = float(phi_s[s].item()) if phi_s is not None else 1.0

        N_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        N_bc.scatter_add_(0, cb, wb)
        L_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        L_bc.scatter_add_(0, cb, wb * Lb)

        Y_cg = torch.zeros((M_lin, G_act), dtype=torch.float64, device=device)
        D_cg = torch.zeros((M_lin, G_act), dtype=torch.float64, device=device)
        p_bulk_s = torch.zeros(G_act, dtype=torch.float64, device=device)
        L_act_s = torch.zeros(n_s, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            c_l = cl.long()
            ve = vl.double() / phi_cell[r_g].double()
            sw_b = singlet_w[r_g].double()
            flat = lin_idx[r_g] * G_act + c_l
            Y_cg.view(-1).scatter_add_(0, flat, ve * sw_b)
            D_cg.view(-1).scatter_add_(0, flat, (ve >= 0.5).double() * sw_b)
            p_bulk_s.scatter_add_(0, c_l, ve)
            L_act_s.scatter_add_(0, r_loc, ve)

        if p_emp_all is not None:
            p_init = p_emp_all[s]
            p_emp_s = p_emp_all[s]
        else:
            pb = (p_bulk_s / p_bulk_s.sum().clamp(min=1.0)).float() + 1e-10
            p_init = pb / pb.sum()
            p_emp_s = None

        p_amb_b, q_sil, a_bar_c, P_slab_cg = _solve_sample_ambient_em(
            Y_cg, D_cg, N_bc, L_bc, p_init, p_emp_s, theta_g, phi_val, n_em
        )
        p_amb[s] = p_amb_b

        obs_sil_s = torch.zeros(n_s, dtype=torch.float32, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            ve = vl / phi_cell[r_g]
            obs_sil_s.scatter_add_(0, r_loc, ve * q_sil[lin_idx[r_g], cl.long()])
        mass_sil_i = (q_sil * p_amb_b[None, :]).sum(dim=1)[cb]

        a_b, s_b = _solve_cell_ambient_map(
            obs_sil_s, mass_sil_i, cb, wb, Lb, L_act_s.float(), N_bc, a_bar_c, M_lin
        )
        a[st:en] = a_b
        s_vec[st:en] = s_b

        # Stream exact Law-of-Total-Expectation posterior thinning shard-by-shard & measure true removed fraction!
        pen_c = torch.log(N_bc.clamp(min=1.0) * float(max(G_act, 2)))
        p_soup_hi_b = p_amb_b if empty_sd_t is None else (p_amb_b + empty_sd_t).clamp(max=1.0)
        L_raw_orig = torch.zeros(n_s, dtype=torch.float64, device=device)
        L_cln_orig = torch.zeros(n_s, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
            n_blk = r1 - r0
            if rl.numel() == 0:
                if materialize_clean:
                    clean_blocks.append(sp.csr_matrix((n_blk, G_full), dtype=np.float32))
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            c_l = cl.long()
            lb_c = lin_idx[r_g]
            ve = vl / phi_cell[r_g]
            mu_e = s_vec[r_g] * P_slab_cg[lb_c, c_l]
            mu_a = a[r_g] * p_amb_b[c_l]
            frac = _posterior_clean_fraction(ve, mu_e, mu_a, q_sil[lb_c, c_l], torch.ones_like(ve), pen_c[lb_c], mu_soup_max=L_eff[r_g] * p_soup_hi_b[c_l])
            v_clean = vl * frac
            L_raw_orig.scatter_add_(0, r_loc, vl.double())
            L_cln_orig.scatter_add_(0, r_loc, v_clean.double())
            if materialize_clean:
                keep = v_clean > 0.0
                if keep.any():
                    r_np = rl[keep].cpu().numpy().astype(np.int32)
                    c_np = active_idx_np[cl[keep].cpu().numpy()].astype(np.int32)
                    v_np = v_clean[keep].detach().cpu().numpy().astype(np.float32)
                    counts = np.bincount(r_np, minlength=n_blk).astype(np.int64)
                    indptr = np.zeros(n_blk + 1, dtype=np.int64 if len(v_np) >= (1 << 31) else np.int32)
                    indptr[1:] = np.cumsum(counts)
                    clean_blocks.append(sp.csr_matrix((v_np, c_np, indptr), shape=(n_blk, G_full)))
                else:
                    clean_blocks.append(sp.csr_matrix((n_blk, G_full), dtype=np.float32))

        nz_r = L_raw_orig > 0.0
        rho_s = torch.zeros(n_s, dtype=torch.float32, device=device)
        rho_s[nz_r] = ((L_raw_orig[nz_r] - L_cln_orig[nz_r]) / L_raw_orig[nz_r]).clamp(0.0, 1.0).float()
        rho_actual[st:en] = rho_s

    X_clean = sp.vstack(clean_blocks, format="csr") if (materialize_clean and len(clean_blocks) > 0) else None
    return {
        "X_clean": X_clean,
        "a": a,
        "s": s_vec,
        "ambient_fraction": rho_actual,
        "p_amb": p_amb,
        "M_lin": M_lin,
    }


def decontaminate_ambient_spike_slab(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    theta_g: torch.Tensor,
    M: int,
    B: int,
    G: int,
    empty_profile: np.ndarray | None = None,
    empty_sd_frac: np.ndarray | None = None,
    phi_b: torch.Tensor | None = None,
    n_em: int = 6,
):
    """Legacy COO entrypoint for direct unit-test compatibility (uses exact harmonic JSD null + float64 sums)."""
    device = val_eff.device
    empty_sd_t = torch.as_tensor(empty_sd_frac, dtype=torch.float32, device=device) if empty_sd_frac is not None else None
    N = L_eff.shape[0]
    nnz = row.numel()
    chunk = 16_000_000
    has_empty = empty_profile is not None

    p_bulk = torch.zeros((B, G), dtype=torch.float64, device=device)
    L_actual = torch.zeros(N, dtype=torch.float64, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        v_s = val_eff[s0:e0].double()
        p_bulk.view(-1).scatter_add_(0, batch_idx[r_s] * G + c_s, v_s)
        L_actual.scatter_add_(0, r_s, v_s)
    p_bulk_f = (p_bulk / p_bulk.sum(dim=1, keepdim=True).clamp(min=1.0)).float()

    if has_empty:
        ep = np.asarray(empty_profile, dtype=np.float64)
        if ep.ndim == 1:
            ep = np.broadcast_to(ep[None, :], (B, G)).copy()
        ep = np.maximum(ep, 0.0)
        p_emp_all = torch.as_tensor(
            ep / np.maximum(ep.sum(axis=1, keepdims=True), 1e-12), dtype=torch.float32, device=device
        )
        p_emp_all = p_emp_all + 1e-10
        p_emp_all = p_emp_all / p_emp_all.sum(dim=1, keepdim=True)
        p_amb = p_emp_all.clone()
    else:
        p_emp_all = None
        p_amb = p_bulk_f + 1e-10
        p_amb = p_amb / p_amb.sum(dim=1, keepdim=True)

    lin_idx, M_lin = merge_states_by_chi2_jsd(row, col, val_eff, state_idx, torch.ones_like(singlet_w), M, G)
    a = torch.zeros(N, dtype=torch.float32, device=device)
    s = L_eff.clone().clamp(min=1.0)
    x_cell_nz = val_eff.clone()

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue
        cb = lin_idx[idx_b]
        wb = singlet_w[idx_b].clamp(min=1e-4)
        Lb = L_eff[idx_b]
        phi_val = float(phi_b[b].item()) if phi_b is not None else 1.0

        N_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        N_bc.scatter_add_(0, cb, wb)
        L_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        L_bc.scatter_add_(0, cb, wb * Lb)
        Y_cg = torch.zeros((M_lin, G), dtype=torch.float64, device=device)
        D_cg = torch.zeros((M_lin, G), dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            sw_b = singlet_w[r_b].double()
            flat = lin_idx[r_b] * G + c_b
            ve_b = val_eff[s0:e0][mb].double()
            Y_cg.view(-1).scatter_add_(0, flat, ve_b * sw_b)
            D_cg.view(-1).scatter_add_(0, flat, (ve_b >= 0.5).double() * sw_b)

        p_emp_s = p_emp_all[b] if p_emp_all is not None else None
        p_amb_b, q_sil, a_bar_c, P_slab_cg = _solve_sample_ambient_em(
            Y_cg, D_cg, N_bc, L_bc, p_amb[b], p_emp_s, theta_g, phi_val, n_em
        )
        p_amb[b] = p_amb_b

        obs_sil_glob = torch.zeros(N, dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            obs_sil_glob.scatter_add_(0, r_b, val_eff[s0:e0][mb] * q_sil[lin_idx[r_b], c_b])
        obs_sil_b = obs_sil_glob[idx_b]
        mass_sil_i = (q_sil * p_amb_b[None, :]).sum(dim=1)[cb]

        a_b, s_b = _solve_cell_ambient_map(obs_sil_b, mass_sil_i, cb, wb, Lb, L_actual[idx_b].float(), N_bc, a_bar_c, M_lin)
        a[idx_b] = a_b
        s[idx_b] = s_b

        pen_c = torch.log(N_bc.clamp(min=1.0) * float(max(G, 2)))
        p_soup_hi_b = p_amb_b if empty_sd_t is None else (p_amb_b + empty_sd_t).clamp(max=1.0)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            lb_c = lin_idx[r_b]
            ve_b = val_eff[s0:e0][mb]
            mu_e = s[r_b] * P_slab_cg[lb_c, c_b]
            mu_a = a[r_b] * p_amb_b[c_b]
            frac = _posterior_clean_fraction(ve_b, mu_e, mu_a, q_sil[lb_c, c_b], torch.ones_like(ve_b), pen_c[lb_c], mu_soup_max=L_eff[r_b] * p_soup_hi_b[c_b])
            x_cell_nz[s0:e0][mb] = ve_b * frac

    return {"x_cell_nz": x_cell_nz, "a": a, "s": s, "p_amb": p_amb, "M_lin": M_lin}
