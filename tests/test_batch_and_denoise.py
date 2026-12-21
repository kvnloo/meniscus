"""Batch integration, batch-unique cell-type preservation, and binomial-thinning denoising tests."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from meniscus import Meniscus


def test_batch_mixing_preserves_batch_unique_lineage():
    rng = np.random.default_rng(30)
    N, G = 1200, 600
    # Types 0, 1, 2, 3 shared across batches 0 & 1 (1000 cells); Type 4 (200 cells) exists ONLY in batch 0!
    types = np.array([0] * 250 + [1] * 250 + [2] * 250 + [3] * 250 + [4] * 200)
    batches = np.concatenate([
        rng.integers(0, 2, size=1000),
        np.zeros(200, dtype=np.int64),
    ])
    p = np.full((5, G), 0.05)
    for t in range(5):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    b_mult = np.ones((2, G))
    b_mult[1] = np.exp(rng.normal(0.0, 0.55, size=G))
    L = rng.lognormal(np.log(1200.0), 0.2, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types] * b_mult[batches]).astype(np.float32))

    # Compare unintegrated (no batch_idx) vs batch-aware Meniscus
    out_un = Meniscus(device="cpu", seed=0).fit_transform(X)
    out = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batches)

    shared = types < 4
    nbrs_un = NearestNeighbors(n_neighbors=16).fit(out_un["Z"]).kneighbors(out_un["Z"], return_distance=False)[:, 1:]
    cross_un = float((batches[nbrs_un[shared]] != batches[shared, None]).mean())

    nbrs = NearestNeighbors(n_neighbors=16).fit(out["Z"]).kneighbors(out["Z"], return_distance=False)[:, 1:]
    # 1. Batch-unique Type 4 must retain >=95% cell-type purity (NOT over-merged!)
    t4_purity = float((types[nbrs[types == 4]] == 4).mean())
    assert t4_purity >= 0.95, f"Batch-unique lineage purity dropped to {t4_purity:.3f}"

    # 2. Shared Types 0..3 must achieve near-optimal mixing (max 0.50 for 2 balanced batches) and improve over unintegrated
    cross_batch = float((batches[nbrs[shared]] != batches[shared, None]).mean())
    assert cross_batch >= 0.45 and cross_batch > cross_un, (
        f"Shared lineages failed to mix across batches (aligned={cross_batch:.3f} vs unintegrated={cross_un:.3f})"
    )


def test_binomial_thinning_denoising_beats_raw():
    # Realistic sparse scRNA count regime (L ~ 600 UMIs across G = 1500 genes -> ~0.4 UMI/entry)
    rng = np.random.default_rng(31)
    N, G = 600, 1500
    types = rng.integers(0, 4, size=N)
    p = np.full((4, G), 0.05)
    for t in range(4):
        p[t, t * 80 : (t + 1) * 80] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_full = sp.csr_matrix(rng.poisson(600.0 * p[types]).astype(np.float32))
    tr_d = rng.binomial(X_full.data.astype(np.int64), 0.5).astype(np.float32)
    te_d = X_full.data - tr_d
    X_tr = sp.csr_matrix((tr_d, X_full.indices.copy(), X_full.indptr.copy()), shape=X_full.shape)
    X_te = sp.csr_matrix((te_d, X_full.indices.copy(), X_full.indptr.copy()), shape=X_full.shape)
    X_tr.eliminate_zeros()
    X_te.eliminate_zeros()

    mdl = Meniscus(device="cpu", seed=0)
    out = mdl.fit_transform(X_tr)
    mu_den = mdl.denoise(X_tr, Z=out["Z"]).astype(np.float64)

    X_te_arr = X_te.toarray().astype(np.float64)
    L_te = X_te_arr.sum(axis=1)

    def pois_dev(pred):
        m = np.maximum(pred, 1e-8)
        m = m * (L_te / np.maximum(m.sum(axis=1), 1e-12))[:, None]
        nz = X_te_arr > 0
        return float(2.0 * (np.sum(X_te_arr[nz] * np.log(X_te_arr[nz] / m[nz])) - np.sum(X_te_arr - m)) / X_te_arr.size)

    dev_raw = pois_dev(X_tr.toarray().astype(np.float64) + 1e-6)
    dev_den = pois_dev(mu_den)
    assert dev_den < 0.5 * dev_raw, f"Expected denoised deviance << raw ({dev_den:.4f} vs {dev_raw:.4f})"


def test_deterministic_seeding_and_validation_errors():
    rng = np.random.default_rng(32)
    X = sp.csr_matrix(rng.poisson(1.5, size=(120, 80)).astype(np.float32))
    out1 = Meniscus(device="cpu", seed=42).fit_transform(X)
    out2 = Meniscus(device="cpu", seed=42).fit_transform(X)
    np.testing.assert_allclose(out1["Z"], out2["Z"], atol=1e-4)
    np.testing.assert_allclose(out1["doublet_prob"], out2["doublet_prob"], atol=1e-4)

    m = Meniscus(device="cpu")
    with pytest.raises(RuntimeError):
        m.transform(X)
    m.fit_transform(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :40])
