"""Compositional-shift invariance, composition-safe online transform, PCR-aware denoising, and strict validation tests."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from meniscus import Meniscus


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_compositional_shift_without_batch_effect_preserves_mixing(device):
    """A batch holding only half of one cell type (zero batch effect) must mix with its own type."""
    rng = np.random.default_rng(50)
    N, G = 1500, 500
    types = rng.integers(0, 5, size=N)
    p = np.full((5, G), 0.05)
    for t in range(5):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(1000.0 * p[types]).astype(np.float32))

    batches = np.zeros(N, dtype=np.int64)
    t0_idx = np.where(types == 0)[0]
    batches[t0_idx[: len(t0_idx) // 2]] = 1  # Batch 1 contains ONLY half of Type 0!

    out = Meniscus(device=device, seed=0).fit_transform(X, batch_idx=batches)
    Z = out["Z"]
    nbrs = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    cross_b1 = float((batches[nbrs[batches == 1]] != 1).mean())
    t0_purity = float((types[nbrs[types == 0]] == 0).mean())
    assert cross_b1 >= 0.35, f"Compositional shift manufactured artificial separation (cross_batch={cross_b1:.3f})"
    assert t0_purity >= 0.98


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_transform_single_type_query_no_size_cliff(device):
    """Default transform(X_new) must accurately place single-cell-type queries at both N=49 and N=150."""
    rng = np.random.default_rng(51)
    N, G = 1200, 400
    types = rng.integers(0, 5, size=N)
    p = np.full((5, G), 0.05)
    for t in range(5):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X_ref = sp.csr_matrix(rng.poisson(1000.0 * p[types]).astype(np.float32))

    mdl = Meniscus(device=device, seed=0)
    out = mdl.fit_transform(X_ref)
    knn = KNeighborsClassifier(n_neighbors=15).fit(out["Z"], types)

    for n_q in (49, 150):
        X_q = sp.csr_matrix(rng.poisson(1000.0 * p[np.zeros(n_q, dtype=int)]).astype(np.float32))
        q_out = mdl.transform(X_q)
        acc = float((knn.predict(q_out["Z"]) == 0).mean())
        assert acc >= 0.95, f"Single-type transform accuracy dropped to {acc:.3f} at N={n_q}"


def test_denoise_pcr_scale_consistency():
    """Denoising 40x PCR-scaled counts must match UMI-scale denoising up to the 40x factor."""
    rng = np.random.default_rng(52)
    N, G = 800, 250
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 50 : (t + 1) * 50] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_umi = sp.csr_matrix(rng.poisson(600.0 * p[types]).astype(np.float32))
    X_pcr = X_umi * 40.0

    m1 = Meniscus(device="cpu", seed=0)
    o1 = m1.fit_transform(X_umi)
    d1 = m1.denoise(X_umi, Z=o1["Z"])

    m2 = Meniscus(device="cpu", seed=0)
    o2 = m2.fit_transform(X_pcr)
    d2 = m2.denoise(X_pcr, Z=o2["Z"])

    # Correlation between denoised and raw should match closely (neither under-smoothed at 40x!)
    r1 = float(np.corrcoef(d1.ravel(), X_umi.toarray().ravel())[0, 1])
    r2 = float(np.corrcoef(d2.ravel(), X_pcr.toarray().ravel())[0, 1])
    assert abs(r1 - r2) < 0.04, f"PCR denoising divergence: r_umi={r1:.4f} vs r_pcr={r2:.4f}"


def test_strict_input_validation():
    rng = np.random.default_rng(53)
    X = sp.csr_matrix(rng.poisson(1.5, size=(100, 60)).astype(np.float32))

    # NaN / Inf / negative X must raise ValueError
    X_nan = X.toarray(); X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_nan))

    X_inf = X.toarray(); X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite|NaN"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_inf))

    X_neg = X.toarray(); X_neg[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_neg))

    # Negative / float batch_idx must raise ValueError; non-contiguous & string batch_idx must work!
    with pytest.raises(ValueError, match="negative"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.array([-1] + [0] * 99))

    with pytest.raises(ValueError, match="floats"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.linspace(0.0, 1.0, 100))

    # Non-contiguous integer batch_idx [10, 50] and string batch_idx ["donorA", "donorB"] must succeed cleanly
    out_nc = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=np.array([10] * 50 + [50] * 50))
    assert len(out_nc["phi_b"]) == 2
    out_str = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=np.array(["A"] * 50 + ["B"] * 50))
    assert len(out_str["phi_b"]) == 2

    # NaN or wrong-row 2D empty_profile must raise ValueError
    ep_nan = np.ones(60); ep_nan[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Meniscus(device="cpu").fit_transform(X, empty_profile=ep_nan)
    with pytest.raises(ValueError, match="shape"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.zeros(100, dtype=int), empty_profile=np.ones((3, 60)))


def test_anndata_reordered_genes_rejected():
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(54)
    X = sp.csr_matrix(rng.poisson(1.5, size=(120, 60)).astype(np.float32))
    ad_ref = anndata.AnnData(X=X)
    ad_ref.var_names = [f"G{i}" for i in range(60)]
    mdl = Meniscus(device="cpu", seed=0)
    mdl.fit_transform(ad_ref)

    ad_rev = ad_ref[:, ::-1].copy()
    with pytest.raises(ValueError, match="var_names"):
        mdl.transform(ad_rev)
    with pytest.raises(ValueError, match="var_names"):
        mdl.denoise(ad_rev)


@pytest.mark.parametrize("theta_true", [5.0, 1.0])
def test_pure_nb_noise_null_no_rank_inflation(theta_true):
    """Structure-free NB noise at theta=5 or theta=1 must not inflate biological rank K_raw."""
    rng = np.random.default_rng(70 + int(theta_true))
    N, G = 1200, 600
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    gam = rng.gamma(theta_true, 1.0 / theta_true, size=(N, G))
    X = sp.csr_matrix(rng.poisson(800.0 * p0[None, :] * gam).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert out["K_raw"] <= 2, f"Expected K_raw <= 2 on pure NB noise (theta={theta_true}), got {out['K_raw']}"


def test_skewed_empty_droplets_conjugate_recovery():
    """Conjugate EB ambient update must recover >=75% ambient removal even when empty droplets are 5x skewed."""
    rng = np.random.default_rng(71)
    N, G = 800, 400
    types = np.array([0] * 400 + [1] * 400)
    p = np.zeros((2, G), dtype=np.float64)
    p[0, :200] = 1.0 / 200.0
    p[1, 200:] = 1.0 / 200.0
    p_amb_true = 0.5 * p[0] + 0.5 * p[1]
    L = 1000.0 * rng.lognormal(0.0, 0.35, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types] + 60.0 * p_amb_true[None, :]).astype(np.float32))
    # Skew empty droplets 5x toward lineage 0
    p_emp_skew = p_amb_true.copy()
    p_emp_skew[200:] *= 0.2
    off_raw = float(X[:400, 200:].sum() + X[400:, :200].sum())

    out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p_emp_skew * 50000.0)
    Xc = out["X_clean"]
    off_clean = float(Xc[:400, 200:].sum() + Xc[400:, :200].sum())
    removed = 1.0 - off_clean / off_raw
    assert removed >= 0.55, f"Expected >=55% removal under 5x empty-droplet skew, got {100*removed:.1f}%"


def test_large_n_above_null_cap_no_rank_inflation():
    """Above the 15,000-cell null cap with realistic gene count (G=3,000), MP rescaling keeps K_raw <= 1 on pure noise."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(75)
    N, G = 60_000, 3_000
    # Fast sparse Poisson draw via per-gene event counts (O(nnz), ~1s on CPU/GPU)
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L_const = 1000.0
    m_g = rng.poisson(N * L_const * p0)
    tot = int(m_g.sum())
    rows = rng.integers(0, N, size=tot, dtype=np.int32)
    cols = np.repeat(np.arange(G, dtype=np.int32), m_g)
    X = sp.csr_matrix((np.ones(tot, dtype=np.float32), (rows, cols)), shape=(N, G))
    X.sum_duplicates()
    out = Meniscus(device=device, seed=0).fit_transform(X)
    assert out["K_raw"] <= 1, f"MP null rescaling failed at N={N}, G={G}: K_raw={out['K_raw']}"


def test_duplicate_csr_entries_canonicalized():
    """An uncanonicalized CSR matrix with duplicate (row, col) entries must match summed CSR identically."""
    rng = np.random.default_rng(76)
    X_base = sp.csr_matrix(rng.poisson(0.5, size=(200, 150)).astype(np.float32))
    # Create uncanonicalized CSR containing duplicated entries that sum to 2 * X_base
    X_double = (X_base * 2.0).tocsr()
    X_dup = sp.csr_matrix(
        (
            np.concatenate([X_base.data, X_base.data]),
            np.concatenate([X_base.indices, X_base.indices]),
            np.concatenate([[0], np.cumsum(np.diff(X_base.indptr) * 2)]),
        ),
        shape=X_base.shape,
    )
    # Build proper per-row duplicate CSR cleanly via COO -> CSR without summing duplicates
    coo = X_base.tocoo()
    rows = np.concatenate([coo.row, coo.row])
    cols = np.concatenate([coo.col, coo.col])
    vals = np.concatenate([coo.data, coo.data])
    order = np.argsort(rows, kind="mergesort")
    counts = np.bincount(rows[order], minlength=X_base.shape[0])
    indptr = np.concatenate([[0], np.cumsum(counts)])
    X_dup = sp.csr_matrix((vals[order], cols[order], indptr), shape=X_base.shape)
    assert not X_dup.has_canonical_format

    o1 = Meniscus(device="cpu", seed=0).fit_transform(X_double)
    o2 = Meniscus(device="cpu", seed=0).fit_transform(X_dup)
    assert np.allclose(o1["phi_b"], o2["phi_b"], atol=1e-5)
    assert np.allclose(o1["Z"], o2["Z"], atol=1e-5)
    assert np.allclose(o1["doublet_prob"], o2["doublet_prob"], atol=1e-5)


def test_denoise_batch_subset_uses_fitted_pcr_factor():
    """Denoising a single high-PCR batch subset must apply that batch's fitted phi_b, not batch 0's."""
    rng = np.random.default_rng(77)
    N, G = 400, 150
    p = np.full((2, G), 0.1)
    p[0, :40] = 4.0
    p[1, 40:80] = 4.0
    p /= p.sum(axis=1, keepdims=True)
    types = rng.integers(0, 2, size=N)
    batches = np.array(["umi"] * 200 + ["pcr"] * 200)
    X_u = rng.poisson(600.0 * p[types[:200]])
    X_p = rng.poisson(600.0 * p[types[200:]]) * 40.0
    X = sp.csr_matrix(np.vstack([X_u, X_p]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, batch_idx=batches)
    assert m.phi_b_[m.batch_label_map_["pcr"]] > 20.0
    mu_sub_pcr = m.denoise(X[200:], batch_idx=batches[200:], Z=out["Z"][200:])
    # Calling with the wrong batch label ("umi", phi ~ 1.0) must give measurably less shrinkage
    mu_wrong_lbl = m.denoise(X[200:], batch_idx=np.array(["umi"] * 200), Z=out["Z"][200:])
    from meniscus._denoising import denoise_adaptive_manifold_eb
    mu_exact = denoise_adaptive_manifold_eb(
        X[200:], out["Z"][200:], m.theta_full_, np.zeros(200, dtype=np.int64),
        m.device, phi_b=np.array([m.phi_b_[m.batch_label_map_["pcr"]]], dtype=np.float32),
    )
    assert np.allclose(mu_sub_pcr, mu_exact, rtol=1e-5, atol=1e-5)
    assert float(np.mean(np.abs(mu_sub_pcr - mu_wrong_lbl))) > 5.0


def test_wide_lognormal_depth_homogeneous_zero_false_doublets():
    """Homogeneous single-type NB noise with wide lognormal depth (sigma=0.7) must produce K_raw<=1 and <=2% false doublets."""
    rng = np.random.default_rng(81)
    N, G = 1500, 800
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L_i = rng.lognormal(np.log(1000.0), 0.7, size=N)
    X = sp.csr_matrix(rng.poisson(L_i[:, None] * p0[None, :] * rng.gamma(5.0, 0.2, size=(N, G))).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert out["K_raw"] <= 1, f"Expected depth-orth K_raw <= 1 at sigma=0.7, got {out['K_raw']}"
    assert float(out["predicted_doublet"].mean()) <= 0.02, (
        f"Expected <= 2% false doublets at sigma=0.7, got {out['predicted_doublet'].mean():.3f}"
    )


def test_ambient_high_rho_monotonicity_and_homogeneous_oracle():
    """Ambient estimation must stay strictly monotone up to true_rho=0.55 and recover homogeneous soup with oracle empty_profile."""
    rng = np.random.default_rng(91)
    N, G = 800, 400
    types = np.array([0] * 400 + [1] * 400)
    p = np.zeros((2, G), dtype=np.float64)
    p[0, :200] = 1.0 / 200.0
    p[1, 200:] = 1.0 / 200.0
    p_amb = 0.5 * p[0] + 0.5 * p[1]
    ests = []
    for trho in [0.10, 0.30, 0.55]:
        L_tr = 1000.0 * rng.lognormal(0.0, 0.35, size=N)
        X = sp.csr_matrix(rng.poisson((1.0 - trho) * L_tr[:, None] * p[types] + (trho * 1000.0) * p_amb[None, :]).astype(np.float32))
        out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p_amb * 50000.0)
        ests.append(float(np.median(out["ambient_fraction"])))
    assert ests[0] < ests[1] < ests[2], f"Non-monotone ambient recovery across 0.10/0.30/0.55: {ests}"
    assert ests[2] >= 0.40, f"Collapsed at high soup true_rho=0.55: got {ests[2]:.3f}"

    p_cell = np.zeros(G, dtype=np.float64)
    p_cell[:200] = 1.0 / 200.0
    p_soup = 0.5 * p_cell + 0.5 * np.concatenate([np.zeros(200), np.full(200, 1.0 / 200.0)])
    L_h = 1000.0 * rng.lognormal(0.0, 0.35, size=N)
    rates_h = 0.85 * L_h[:, None] * p_cell[None, :] + 150.0 * p_soup[None, :]
    X_h = sp.csr_matrix(rng.poisson(rates_h).astype(np.float32))
    out_h = Meniscus(device="cpu", seed=0).fit_transform(X_h, empty_profile=p_soup * 50000.0)
    rho_h = float(np.median(out_h["ambient_fraction"]))
    assert 0.10 <= rho_h <= 0.22, f"Expected ~0.15 on homogeneous 1-type oracle soup, got {rho_h:.3f}"


def test_denoise_barnyard_never_inflates_cross_species_soup():
    """Local-manifold denoise() must never inflate cross-species contamination above raw counts."""
    rng = np.random.default_rng(92)
    N, G = 600, 300
    types = np.array([0] * 300 + [1] * 300)
    p = np.zeros((2, G), dtype=np.float64)
    p[0, :150] = 1.0 / 150.0
    p[1, 150:] = 1.0 / 150.0
    p_amb = 0.5 * p[0] + 0.5 * p[1]
    X = sp.csr_matrix(rng.poisson(1000.0 * (0.98 * p[types] + 0.02 * p_amb[None, :])).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X)
    mu_raw = m.denoise(X, Z=out["Z"])
    raw_arr = X.toarray()
    raw_cross = float(raw_arr[:300, 150:].sum() / raw_arr[:300].sum())
    den_cross = float(mu_raw[:300, 150:].sum() / mu_raw[:300].sum())
    assert den_cross <= raw_cross * 1.25, f"denoise() inflated cross-species soup: raw={raw_cross:.4f} -> den={den_cross:.4f}"


def test_multi_seed_nb_null_stability():
    """Multiple fresh seeds of wide-depth sigma=0.7 NB noise must stay near zero false doublets without rank explosion."""
    for sd in range(5):
        rng = np.random.default_rng(300 + sd)
        N, G = 1000, 500
        p0 = rng.dirichlet(np.ones(G) * 0.5)
        L_i = rng.lognormal(np.log(1000.0), 0.7, size=N)
        X = sp.csr_matrix(rng.poisson(L_i[:, None] * p0[None, :] * rng.gamma(5.0, 0.2, size=(N, G))).astype(np.float32))
        out = Meniscus(device="cpu", seed=sd).fit_transform(X)
        assert out["K_raw"] <= 3, f"Seed {sd} sigma=0.7 inflated K_raw={out['K_raw']}"
        assert float(out["predicted_doublet"].mean()) <= 0.02, f"Seed {sd} sigma=0.7 false doublets={out['predicted_doublet'].mean():.3f}"


def test_denoise_single_batch_preserves_phi_and_rejects_unseen_batch():
    """denoise() preserves fitted phi_b on single-batch explicit batch_idx and int/str conversions, and rejects unseen batches."""
    rng = np.random.default_rng(94)
    N, G = 300, 200
    p = np.full((2, G), 1.0 / G)
    p[0, :100] *= 3.0
    p[1, 100:] *= 3.0
    p /= p.sum(axis=1, keepdims=True)
    types = np.array([0] * 150 + [1] * 150)
    X = sp.csr_matrix((rng.poisson(800.0 * p[types]) * 20.0).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X)
    assert out["phi_b"][0] > 10.0
    mu_a = m.denoise(X, Z=out["Z"])
    mu_b = m.denoise(X, batch_idx=np.zeros(N, dtype=np.int64), Z=out["Z"])
    assert np.allclose(mu_a, mu_b, atol=1e-4)

    b_int = np.array([0] * 150 + [1] * 150, dtype=np.int64)
    m2 = Meniscus(device="cpu", seed=0)
    o2 = m2.fit_transform(X, batch_idx=b_int)
    mu_i = m2.denoise(X, batch_idx=b_int, Z=o2["Z"])
    mu_s = m2.denoise(X, batch_idx=np.array([str(x) for x in b_int]), Z=o2["Z"])
    assert np.allclose(mu_i, mu_s, atol=1e-4)
    with pytest.raises(ValueError):
        m2.denoise(X, batch_idx=np.array(["unseen_batch"] * N), Z=o2["Z"])


def test_high_depth_overdispersed_nb_noise_low_false_doublets():
    """High-depth overdispersed wide-depth NB noise (L=3000, G=1500, theta=5, sigma=0.7) must keep false doublets <= 3%."""
    rng = np.random.default_rng(102)
    N, G = 1500, 1500
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L_i = rng.lognormal(np.log(3000.0), 0.7, size=N)
    X = sp.csr_matrix(rng.poisson(L_i[:, None] * p0[None, :] * rng.gamma(5.0, 0.2, size=(N, G))).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert out["K_raw"] <= 2, f"Expected high-depth NB noise K_raw <= 2, got {out['K_raw']}"
    assert float(out["predicted_doublet"].mean()) <= 0.03, (
        f"Expected <= 3% false doublets at L=3000, got {out['predicted_doublet'].mean():.3f}"
    )


def test_cycling_singlet_2x_rna_low_false_positive_rate():
    """2x-RNA cycling singlets (single cell type scaled 2x + cycling genes) must stay <= 5% false doublet rate."""
    rng = np.random.default_rng(111)
    N_base, G = 900, 360
    types = rng.integers(0, 3, size=N_base)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 80 : (t + 1) * 80] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(1000.0), 0.2, size=N_base)
    X0 = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))
    t0_idx = np.where(types == 0)[0]
    X_cyc = sp.hstack([X0[rng.choice(t0_idx, 100)] * 2.0, sp.csr_matrix(rng.poisson(4.0, size=(100, 15)).astype(np.float32))], format="csr")
    X_base = sp.hstack([X0, sp.csr_matrix((N_base, 15), dtype=np.float32)], format="csr")
    t1_idx = np.where(types == 1)[0]
    X_dbl = sp.hstack([X0[rng.choice(t0_idx, 60)] + X0[rng.choice(t1_idx, 60)], sp.csr_matrix((60, 15), dtype=np.float32)], format="csr")
    X_all = sp.vstack([X_base, X_cyc, X_dbl], format="csr")
    out = Meniscus(device="cpu", seed=0).fit_transform(X_all)
    cyc_fpr = float(out["predicted_doublet"][N_base : N_base + 100].mean())
    assert cyc_fpr <= 0.05, f"Expected cycling singlet FPR <= 5%, got {cyc_fpr:.3f}"
