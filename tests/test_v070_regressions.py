"""Regression tests for Meniscus v0.7.0 exact-physics, doublet, ambient, IVF-cache, and LOO fixes."""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import KNeighborsClassifier

from meniscus import Meniscus
from meniscus._ambient import decontaminate_ambient_spike_slab
from meniscus._denoising import denoise_adaptive_manifold_eb
from meniscus._doublet import _binomial_thin_synthetic_coo, build_ivf_index, gpu_batched_knn
from meniscus._matrix import RowBlockMatrix
from meniscus._spectral import estimate_conditional_eb_dispersion_from_clusters, refine_conditional_sample_pcr_factor


def test_denoise_two_step_exact_loo_zero_self_leakage():
    """Reversible co-neighbor LOMO operator has zero diagonal on return_sparse_operator and exact dense-twin output."""
    rng = np.random.default_rng(11)
    N, G = 80, 20
    Z = rng.normal(size=(N, 4)).astype(np.float32)
    X = sp.csr_matrix(rng.poisson(5.0, size=(N, G)).astype(np.float32))
    theta_g = np.full(G, 10.0, dtype=np.float32)
    b = np.zeros(N, dtype=np.int64)

    K_loo, L_op = denoise_adaptive_manifold_eb(
        X, Z, theta_g, b, torch.device("cpu"), return_sparse_operator=True
    )
    assert np.max(np.abs(K_loo.diagonal())) == 0.0, "Leave-self-out operator leaked self-weight on diagonal"
    # Verify shipped denoiser output matches an independent exact dense float64 LOMO twin (guards d*delta self-exclusion!)
    from meniscus._denoising import _build_loo_transition_operator, _build_reversible_factors
    P_1, _ = _build_loo_transition_operator(Z, torch.device("cpu"))
    B_sp, C_sp, d = _build_reversible_factors(P_1, np.maximum(L_op.astype(np.float64), 1.0))
    K_full = (B_sp @ C_sp).toarray()
    X_d = X.toarray().astype(np.float64)
    KX = K_full @ X_d
    delta = np.minimum(X_d, 1.0)
    Ng = X_d.sum(axis=0, keepdims=True)
    denom = np.maximum(Ng - delta, 1e-12)
    pK = np.maximum(KX - d[:, None] * delta, 0.0) / denom
    pOwn = np.maximum(X_d - delta, 0.0) / denom
    grid = np.linspace(0.0, 1.0, 201)
    Y_twin = np.empty_like(X_d)
    for g in range(G):
        m = (X_d[:, g] > 0) & ((pK[:, g] + pOwn[:, g]) > 1e-15)
        best_w = grid[int(np.argmax([(X_d[m, g] * np.log(np.maximum(w * pK[m, g] + (1.0 - w) * pOwn[m, g], 1e-30))).sum() for w in grid]))]
        Y_twin[:, g] = best_w * KX[:, g] + (1.0 - best_w) * X_d[:, g]
    Y_ship = denoise_adaptive_manifold_eb(X, Z, theta_g, b, torch.device("cpu"))
    assert np.max(np.abs(Y_ship - Y_twin)) / max(float(np.max(Y_twin)), 1.0) < 5e-3


def test_kish_ess_bessel_unbiased_under_skewed_depths():
    """Kish ESS Bessel denominator keeps phi_s ~ 1.0 on pure Poisson counts even with 20:1 skewed depths."""
    rng = np.random.default_rng(23)
    N, G = 200, 120
    p = rng.dirichlet(np.ones(G) * 1.0)
    # One cell per 10-cell cluster holds 20x the UMIs of the other 9 cells
    L = np.where(np.arange(N) % 10 == 0, 20_000.0, 1_000.0)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[None, :]).astype(np.float32))
    dev = torch.device("cpu")
    mat = RowBlockMatrix(X, device=dev)
    state_idx = torch.as_tensor(np.arange(N) // 10, dtype=torch.long, device=dev)
    starts = np.array([0, N], dtype=np.int64)
    phi_s = refine_conditional_sample_pcr_factor(mat, state_idx, starts, M=20, S=1, G=G)
    assert 1.0 <= float(phi_s[0].item()) <= 1.25, f"Skewed-depth Poisson inflated phi_s to {phi_s[0].item():.3f}"


def test_ivf_index_reuse_and_save_load_roundtrip(tmp_path):
    """Reusable IVF index matches fresh IVF k-NN exactly and persists cleanly via save/load."""
    rng = np.random.default_rng(31)
    X_ref = torch.tensor(rng.normal(size=(5000, 8)).astype(np.float32))
    X_q = torch.tensor(rng.normal(size=(600, 8)).astype(np.float32))
    idx = build_ivf_index(X_ref, seed=0)
    d1, i1 = gpu_batched_knn(X_q, X_ref, k=10, use_ivf_above=1000, ivf_index=idx)
    d2, i2 = gpu_batched_knn(X_q, X_ref, k=10, use_ivf_above=1000, ivf_index=None)
    torch.testing.assert_close(d1, d2, rtol=1e-6, atol=1e-6)
    assert torch.equal(i1, i2)

    # Verify Meniscus save/load preserves optional cached IVF attributes cleanly
    p = np.full((3, 60), 0.1)
    p[0, :20] = 5.0
    p[1, 20:40] = 5.0
    p[2, 40:60] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    Xc = sp.csr_matrix(rng.poisson(300.0 * p[rng.integers(0, 3, size=300)]).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(Xc)
    m._ivf_z_ref_ = build_ivf_index(m.Z_ref_, seed=0)
    save_path = m.save(tmp_path / "ref_ivf.npz")
    m2 = Meniscus.load(save_path, device="cpu")
    assert m2._ivf_z_ref_ is not None
    torch.testing.assert_close(m._ivf_z_ref_["centroids"], m2._ivf_z_ref_["centroids"])


def test_transform_unseen_batch_single_type_no_origin_collapse():
    """transform(X_new, unseen_batch=True) on a single-cell-type query must not collapse to the origin."""
    rng = np.random.default_rng(41)
    N, G = 900, 240
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 60 : (t + 1) * 60] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X_ref = sp.csr_matrix(rng.poisson(1000.0 * p[types]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X_ref)
    knn = KNeighborsClassifier(n_neighbors=15).fit(out["Z"], types)

    X_q = sp.csr_matrix(rng.poisson(1000.0 * p[np.zeros(120, dtype=int)]).astype(np.float32))
    q_out = m.transform(X_q, unseen_batch=True)
    acc = float((knn.predict(q_out["Z"]) == 0).mean())
    assert acc >= 0.95, f"unseen_batch=True single-type query collapsed: acc={acc:.3f}"


def test_ambient_fractional_em_and_pcr_detection_scale_invariance():
    """Tiny fractional EM counts (<0.5) must not inflate detection D_cg, and 40x PCR keeps q_amb molecule-scale."""
    rng = np.random.default_rng(53)
    N, G = 400, 100
    types = np.array([0] * 200 + [1] * 200)
    p = np.zeros((2, G))
    p[0, :50] = 1.0 / 50
    p[1, 50:] = 1.0 / 50
    p_amb = p.mean(axis=0)
    X_endo = rng.poisson(900.0 * p[types]).astype(np.float32)
    X_amb = rng.poisson(np.broadcast_to(100.0 * p_amb[None, :], (N, G))).astype(np.float32)
    X_umi = sp.csr_matrix(X_endo + X_amb)
    X_pcr = sp.csr_matrix((X_endo + X_amb) * 40.0)
    # Add tiny sub-molecule EM noise (0.01) to silent entries in X_em
    X_em = X_umi.toarray().copy()
    X_em[(X_em == 0) & (rng.random(X_em.shape) < 0.25)] = 0.01
    X_em = sp.csr_matrix(X_em)

    o_umi = Meniscus(device="cpu", seed=0).fit_transform(X_umi, empty_profile=p_amb * 10000.0)
    o_pcr = Meniscus(device="cpu", seed=0).fit_transform(X_pcr, empty_profile=p_amb * 10000.0)
    o_em = Meniscus(device="cpu", seed=0).fit_transform(X_em, empty_profile=p_amb * 10000.0)

    # Ambient fraction on 40x PCR and fractional-EM matrices must remain consistent with UMI
    rho_umi = float(np.median(o_umi["ambient_fraction"]))
    rho_pcr = float(np.median(o_pcr["ambient_fraction"]))
    rho_em = float(np.median(o_em["ambient_fraction"]))
    assert abs(rho_pcr - rho_umi) < 0.03, f"40x PCR ambient fraction drifted: {rho_pcr:.4f} vs {rho_umi:.4f}"
    assert abs(rho_em - rho_umi) < 0.03, f"Fractional EM ambient fraction drifted: {rho_em:.4f} vs {rho_umi:.4f}"


def test_binomial_thinning_deterministic_and_preserves_target_depth():
    """Seeded _binomial_thin_synthetic_coo is deterministic and shrinks 2x depth toward L_obs."""
    dev = torch.device("cpu")
    r = torch.arange(200, dtype=torch.int32).repeat_interleave(10)
    c = torch.arange(10, dtype=torch.int32).repeat(200)
    v = torch.full((2000,), 4.0, dtype=torch.float32)  # L_syn = 40
    L_obs = torch.full((200,), 20.0, dtype=torch.float32)

    g1 = torch.Generator(device=dev); g1.manual_seed(7)
    g2 = torch.Generator(device=dev); g2.manual_seed(7)
    r1, c1, v1 = _binomial_thin_synthetic_coo(r, c, v, 200, L_obs, g1)
    r2, c2, v2 = _binomial_thin_synthetic_coo(r, c, v, 200, L_obs, g2)
    assert torch.equal(r1, r2) and torch.equal(c1, c2) and torch.equal(v1, v2)
    L_th = torch.zeros(200); L_th.scatter_add_(0, r1.long(), v1)
    assert 17.0 <= float(L_th.mean().item()) <= 23.0
