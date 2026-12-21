"""Regression tests for row-block streaming, sample/batch separation, persistence, and exact statistical nulls."""
import warnings
import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._ambient import _merge_from_counts_matrix
from meniscus._doublet import _calibrate_bls_in_support, _gpu_batched_knn_exact, _gpu_batched_knn_ivf
from meniscus._matrix import RowBlockMatrix, safe_multinomial, safe_quantile
from meniscus._spectral import anscombe_nb_svd


def _make_multitype_counts(seed=0, N=600, G=200, n_types=3, depth=800.0):
    rng = np.random.default_rng(seed)
    types = rng.integers(0, n_types, size=N)
    p = np.full((n_types, G), 0.05)
    blk = G // (n_types + 1)
    for t in range(n_types):
        p[t, t * blk : (t + 1) * blk] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(depth), 0.2, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))
    return X, types


def test_row_block_matrix_multi_shard_exact_parity():
    """Multi-shard RowBlockMatrix (simulating >2^31-safe sharding) matches single-shard SVD & stats."""
    X, _ = _make_multitype_counts(seed=1, N=500, G=160)
    dev = torch.device("cpu")
    phi_cell = torch.ones(X.shape[0], dtype=torch.float32, device=dev)
    b_idx = torch.zeros(X.shape[0], dtype=torch.long, device=dev)

    mat_single = RowBlockMatrix(X, device=dev, max_block_nnz=10_000_000)
    mat_multi = RowBlockMatrix(X, device=dev, max_block_nnz=5_000)
    assert len(mat_single._blocks) == 1
    assert len(mat_multi._blocks) > 4

    s1 = anscombe_nb_svd(mat_single, phi_cell, b_idx, 1, None, K_fixed=10, compute_null=False, seed=0)
    s2 = anscombe_nb_svd(mat_multi, phi_cell, b_idx, 1, None, K_fixed=10, compute_null=False, seed=0)
    np.testing.assert_allclose(s1["S"].numpy(), s2["S"].numpy(), rtol=1e-4, atol=1e-4)
    # Left singular vectors match up to column sign
    for k in range(5):
        corr = abs(float(np.corrcoef(s1["Z"][:, k].numpy(), s2["Z"][:, k].numpy())[0, 1]))
        assert corr > 0.9999, f"Axis {k} multi-shard correlation dropped to {corr:.6f}"


def test_backed_anndata_out_of_core_fit_and_transform(tmp_path):
    """Backed AnnData (read_h5ad(..., backed='r')) must run end-to-end and match in-memory results."""
    X, types = _make_multitype_counts(seed=2, N=450, G=150)
    a_mem = ad.AnnData(X=X)
    a_mem.obs["batch"] = np.array(["b0"] * 225 + ["b1"] * 225)
    p_h5 = tmp_path / "backed_test.h5ad"
    a_mem.write_h5ad(p_h5)

    m_mem = Meniscus(device="cpu", seed=0)
    o_mem = m_mem.fit_transform(a_mem, batch_key="batch", copy=True)

    a_bk = ad.read_h5ad(p_h5, backed="r")
    try:
        m_bk = Meniscus(device="cpu", seed=0)
        o_bk = m_bk.fit_transform(a_bk, batch_key="batch", materialize_clean=False)
        assert o_bk["Z"].shape == o_mem.obsm["X_meniscus"].shape
        np.testing.assert_allclose(o_bk["ambient_fraction"], o_mem.obs["meniscus_ambient_fraction"].to_numpy(), atol=1e-4)
        np.testing.assert_allclose(o_bk["doublet_prob"], o_mem.obs["meniscus_doublet_prob"].to_numpy(), atol=1e-4)
        q_bk = m_bk.transform(a_bk)
        assert q_bk["Z"].shape == o_bk["Z"].shape
        assert np.all(np.isfinite(q_bk["Z"]))
    finally:
        a_bk.file.close()


def test_sample_key_vs_batch_key_multiplexed_doublets_and_ambient():
    """Separating sample_key (capture lane) from batch_key (donor) detects cross-donor multiplexed doublets."""
    rng = np.random.default_rng(31)
    G = 350
    # 4 cell types across 2 donors pooled in ONE capture lane ('lane0'):
    # Donor 0 has {0, 1, 2}, Donor 1 has {1, 2, 3} -> Type 0 + Type 3 doublets are strictly cross-donor!
    p = np.full((4, G), 0.05)
    for k in range(4):
        p[k, k * 50 : (k + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L_d0 = rng.lognormal(np.log(1000.0), 0.2, size=450)
    t_d0 = rng.choice([0, 1, 2], size=450)
    L_d1 = rng.lognormal(np.log(1000.0), 0.2, size=450)
    t_d1 = rng.choice([1, 2, 3], size=450)
    n_dbl = 72
    L_dbl = rng.lognormal(np.log(1000.0), 0.2, size=n_dbl)
    # Physical mass-action doublet loading across the pooled lane (including cross-donor 0+3 pairs!)
    all_t = np.concatenate([t_d0, t_d1])
    i1 = rng.integers(0, 900, size=n_dbl)
    i2 = rng.integers(0, 900, size=n_dbl)
    # Keep strictly heterotypic pairs and guarantee >= 10 cross-donor (0+3) pairs
    t1 = all_t[i1]
    t2 = all_t[i2]
    same = t1 == t2
    t2[same] = (t1[same] + 1) % 4
    t1[:12] = 0
    t2[:12] = 3
    X = sp.csr_matrix(
        np.vstack([
            rng.poisson(L_d0[:, None] * p[t_d0]),
            rng.poisson(L_d1[:, None] * p[t_d1]),
            rng.poisson(L_dbl[:, None] * (p[t1] + p[t2])),
        ]).astype(np.float32)
    )
    a = ad.AnnData(X=X)
    a.obs["donor"] = np.array(["d0"] * 450 + ["d1"] * 450 + ["d0"] * 40 + ["d1"] * 32)
    a.obs["lane"] = np.array(["lane0"] * (900 + n_dbl))

    out_sep = Meniscus(device="cpu", seed=0).fit_transform(a, batch_key="donor", sample_key="lane", copy=True)
    dbl_sep = out_sep.obs["meniscus_doublet_prob"].to_numpy()
    sc_sep = out_sep.obs["meniscus_doublet_score"].to_numpy()
    out_conflated = Meniscus(device="cpu", seed=0).fit_transform(a, batch_key="donor", copy=True)
    dbl_conf = out_conflated.obs["meniscus_doublet_prob"].to_numpy()
    assert float(dbl_sep[900:].mean()) > 0.50, f"Pooled-lane doublets missed: {dbl_sep[900:].mean():.3f}"
    assert float(dbl_sep[900:912].mean()) > 0.20, f"Cross-donor 0+3 doublets missed: {dbl_sep[900:912].mean():.3f}"
    assert float(dbl_sep[900:912].mean()) > 3.0 * max(float(dbl_conf[900:912].mean()), 0.01)
    assert float(dbl_sep[:900].mean()) < 0.15
    assert float(sc_sep[900:912].mean()) > float(sc_sep[:900].mean()) + 2.0
    assert len(out_sep.uns["meniscus"]["phi_s"]) == 1 and len(out_sep.uns["meniscus"]["phi_b"]) == 2


def test_save_and_load_zero_drift_roundtrip(tmp_path):
    """save() and Meniscus.load() must preserve exact transform() outputs with allow_pickle=False."""
    X, _ = _make_multitype_counts(seed=5, N=400, G=140)
    a = ad.AnnData(X=X)
    a.obs["batch"] = np.array(["b0"] * 200 + ["b1"] * 200)
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(a, batch_key="batch", copy=False)

    q_before = m.transform(a[:50], copy=True)
    ckpt = m.save(tmp_path / "meniscus_ref.npz")
    m_loaded = Meniscus.load(ckpt, device="cpu")
    q_after = m_loaded.transform(a[:50], copy=True)

    np.testing.assert_allclose(q_before.obsm["X_meniscus"], q_after.obsm["X_meniscus"], atol=1e-6)
    np.testing.assert_allclose(q_before.obs["meniscus_ood_distance"].to_numpy(), q_after.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)
    assert m_loaded.K_star_ == m.K_star_
    assert np.array_equal(m_loaded.var_names_, m.var_names_)


def test_bls_in_support_mixture_proportion_estimator_accuracy_and_no_runaway():
    """In-support BLS MPE recovers true pi on mixtures and prevents runaway on homogeneous continuous clouds."""
    rng = np.random.default_rng(7)
    # 10% true mixture: 90% singlets ~ U(0.1, 0.6), 10% doublets ~ U(5.0, 15.0); syn ~ U(5.0, 15.0)
    r_obs = np.concatenate([rng.uniform(0.1, 0.6, 1800), rng.uniform(5.0, 15.0, 200)])
    r_syn = rng.uniform(5.0, 15.0, 2000)
    prob, pi_hat = _calibrate_bls_in_support(r_obs, r_syn, r_obs, c_sup=1.0, sep_sp=3.0)
    assert 0.07 <= pi_hat <= 0.13, f"Expected pi_hat ~ 0.10, got {pi_hat:.4f}"
    # Exact unclipped Bayes posterior at pi=0.10, lr~10 gives 0.1*10 / (0.9 + 1.0) = 0.526 (no hard clip at 1.0)
    assert float(prob[1800:].mean()) > 0.45 and float(prob[:1800].mean()) < 0.08 and float(prob.max()) < 1.0
    # Zero two-tier fallback cliff when off-support mass exceeds p_syn_ge (returns 0.0 cleanly)
    _, pi_empty = _calibrate_bls_in_support(np.ones(200), np.full(200, 0.1), np.ones(200), c_sup=0.25, sep_sp=3.0)
    assert pi_empty == 0.0

    # Homogeneous single-lineage continuous cloud with wide UMI spread -> must NOT run away to 30-50%!
    G = 800
    N = 1500
    p0 = rng.dirichlet(np.ones(G) * 0.6)
    # Smooth activation gradient (single lineage, zero doublets) with wide lognormal depth (sigma=0.6)
    g_act = rng.normal(0.0, 1.0, size=N)
    shift = np.zeros(G)
    shift[:80] = 0.5
    rates = np.exp(np.log(p0 + 1e-8)[None, :] + 0.3 * g_act[:, None] * shift[None, :])
    rates /= rates.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(2000.0), 0.6, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * rates * rng.gamma(5.0, 0.2, size=(N, G))).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert float(out["predicted_doublet"].mean()) <= 0.12, (
        f"Homogeneous continuous-lineage runaway: {out['predicted_doublet'].mean():.3f}"
    )


def test_harmonic_unequal_depth_jsd_null_merges_unequal_same_distribution():
    """Exact harmonic JSD null df*(1/L1 + 1/L2)/8 must merge two samples of the same distribution at 1000x depth ratio."""
    rng = np.random.default_rng(42)
    G = 2000
    p = rng.dirichlet(np.ones(G) * 0.5)
    c_small = rng.multinomial(10_000, p).astype(np.float64)
    c_large = rng.multinomial(10_000_000, p).astype(np.float64)
    Y = torch.tensor(np.vstack([c_small, c_large]), dtype=torch.float64)
    st = torch.tensor([0] * 10 + [1] * 100, dtype=torch.long)
    lin, M_lin = _merge_from_counts_matrix(Y, st, M=2)
    assert M_lin == 1, f"Same-distribution unequal-depth clusters failed to merge (M_lin={M_lin})"


def test_ambient_fraction_equals_actual_removed_umi_fraction():
    """Reported ambient_fraction must equal the exact per-cell removed count fraction (L_raw - L_clean) / L_raw."""
    rng = np.random.default_rng(14)
    N, G = 600, 300
    types = np.array([0] * 300 + [1] * 300)
    p = np.zeros((2, G))
    p[0, :150] = 1.0 / 150.0
    p[1, 150:] = 1.0 / 150.0
    p_amb = 0.5 * p[0] + 0.5 * p[1]
    X = sp.csr_matrix(rng.poisson(900.0 * p[types] + 100.0 * p_amb[None, :]).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p_amb * 50000)
    L_raw = np.asarray(X.sum(axis=1)).ravel()
    L_cln = np.asarray(out["X_clean"].sum(axis=1)).ravel()
    expected_rho = (L_raw - L_cln) / np.maximum(L_raw, 1.0)
    np.testing.assert_allclose(out["ambient_fraction"], expected_rho, atol=1e-5)


def test_unconditional_conditional_phi_eliminates_de_inflation_and_preserves_40x_pcr():
    """Unconditional within-cluster phi_s must stay ~1.0 on high-DE Poisson UMI and >25 on 40x PCR."""
    rng = np.random.default_rng(7)
    N, G = 400, 120
    types = np.array([0] * 100 + [1] * 100 + [0] * 100 + [1] * 100)
    batches = np.array([0] * 200 + [1] * 200)
    p = np.full((2, G), 0.01)
    p[0, 0:45] = 5.0
    p[1, 45:90] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_u = rng.poisson(600.0 * p[types[:200]])
    X_p = rng.poisson(600.0 * p[types[200:]]) * 40.0
    X_mix = sp.csr_matrix(np.vstack([X_u, X_p]).astype(np.float32))

    out = Meniscus(device="cpu", seed=0).fit_transform(X_mix, batch_idx=batches)
    assert out["phi_b"][0] < 1.35, f"UMI phi_b still inflated by DE: {out['phi_b'][0]:.3f}"
    assert out["phi_b"][1] > 20.0, f"40x PCR phi_b lost: {out['phi_b'][1]:.3f}"


def test_denoise_iter_and_gene_subset_exact_parity():
    """Streaming denoise_iter() and gene-subset denoise(genes=...) must match full denoise() identically."""
    X, _ = _make_multitype_counts(seed=9, N=300, G=80)
    a = ad.AnnData(X=X)
    a.var_names = [f"G{i}" for i in range(80)]
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(a, copy=False)

    full = m.denoise(a)
    chunks = [arr for _, _, arr in m.denoise_iter(a, chunk_rows=110)]
    streamed = np.vstack(chunks)
    np.testing.assert_allclose(streamed, full, rtol=1e-5, atol=1e-5)
    g_chunks = [arr for _, _, arr in m.denoise_iter(a, axis="genes", chunk_rows=32)]
    np.testing.assert_allclose(np.hstack(g_chunks), full, rtol=1e-5, atol=1e-5)

    sub_names = ["G3", "G17", "G42"]
    sub = m.denoise(a, genes=sub_names)
    np.testing.assert_allclose(sub, full[:, [3, 17, 42]], rtol=1e-6, atol=1e-6)


def test_ivf_flat_knn_high_recall_and_non_integer_warning():
    """IVF-Flat k-NN achieves high recall against exact k-NN, and log-normalized input warns cleanly."""
    torch.manual_seed(0)
    X_ref = torch.randn((4000, 12), dtype=torch.float32)
    # Create 4 well-separated clusters + query subset
    for c in range(4):
        X_ref[c * 1000 : (c + 1) * 1000, c] += 5.0
    X_q = X_ref[:300]
    _, i_ex = _gpu_batched_knn_exact(X_q, X_ref, k=15, self_ref_pos=torch.arange(300))
    _, i_ivf = _gpu_batched_knn_ivf(X_q, X_ref, k=15, self_ref_pos=torch.arange(300))
    recalls = [len(set(a.tolist()) & set(b.tolist())) / 15.0 for a, b in zip(i_ex, i_ivf)]
    assert float(np.mean(recalls)) >= 0.98, f"IVF recall too low: {np.mean(recalls):.4f}"
    # Zero self-leaks
    assert not bool((i_ivf == torch.arange(300)[:, None]).any().item())

    # Safe quantile & multinomial sanity
    v = torch.arange(1000, dtype=torch.float32)
    assert abs(safe_quantile(v, 0.5, max_exact=500) - 500.0) <= 5.0
    s_idx = safe_multinomial(torch.ones(100), 50)
    assert s_idx.shape == (50,)

    # Non-integer log-normalized matrix emits clear UserWarning
    X_log = sp.csr_matrix(np.log1p(np.abs(np.random.default_rng(0).normal(size=(100, 50)))).astype(np.float32))
    with pytest.warns(UserWarning, match="non-integer"):
        Meniscus(device="cpu", seed=0).fit_transform(X_log)


def test_small_batch_nb_noise_no_doublet_saturation():
    """Small batches (Nb < 500) must keep 2:1 synthetic ratio and avoid false-doublet saturation (PR #5)."""
    rng = np.random.default_rng(77)
    Nb, G = 120, 400
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L = rng.lognormal(np.log(1000.0), 0.3, size=Nb)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p0[None, :] * rng.gamma(5.0, 0.2, size=(Nb, G))).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert float(out["predicted_doublet"].mean()) <= 0.02, f"Small-batch noise false doublets: {out['predicted_doublet'].mean():.3f}"


def test_structured_multitype_rank_self_stops_and_zero_false_doublets():
    """Data-weighted NB parallel-analysis null must stop near true rank (not K_max) with ~0% false doublets."""
    rng = np.random.default_rng(123)
    N, G, nt = 2400, 1000, 8
    t = rng.integers(0, nt, size=N)
    p = np.ones((nt, G), dtype=np.float64)
    for k in range(nt):
        p[k, k * 30 : (k + 1) * 30] = 3.5
    p /= p.sum(axis=1, keepdims=True)
    # 8-type NB(theta=8) with zero doublets: true rank = 7!
    mu = 2000.0 * p[t] * rng.gamma(8.0, 1.0 / 8.0, size=(N, G))
    X = sp.csr_matrix(rng.poisson(mu).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert 5 <= out["K_raw"] <= 10, f"Expected self-stopping rank near 7, got K_raw={out['K_raw']}"
    assert float(out["predicted_doublet"].mean()) <= 0.02, (
        f"False doublets on zero-doublet 8-type NB: {out['predicted_doublet'].mean():.3f}"
    )
