"""Core count-physics, AnnData API, PCR unification, and zero-drift transform tests."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus


def _make_synthetic_dataset(
    n_cells=600,
    n_genes=400,
    n_types=4,
    n_batches=2,
    ambient_frac=0.05,
    doublet_frac=0.06,
    pcr_factor_batch1=1.0,
    seed=0,
):
    rng = np.random.default_rng(seed)
    types = rng.integers(0, n_types, size=n_cells)
    batches = rng.integers(0, n_batches, size=n_cells)
    base_p = np.full((n_types, n_genes), 0.05, dtype=np.float64)
    block = min(40, n_genes // (n_types + 1))
    for t in range(n_types):
        base_p[t, t * block : (t + 1) * block] = 6.0
    base_p /= base_p.sum(axis=1, keepdims=True)
    p_amb = base_p.mean(axis=0)
    batch_mult = np.ones((n_batches, n_genes), dtype=np.float64)
    if n_batches > 1:
        batch_mult[1] = np.exp(rng.normal(0.0, 0.35, size=n_genes))

    L_endo = rng.lognormal(mean=np.log(800.0), sigma=0.25, size=n_cells)
    a_load = L_endo * (ambient_frac / max(1.0 - ambient_frac, 1e-6))
    rates = L_endo[:, None] * base_p[types] * batch_mult[batches] + a_load[:, None] * p_amb[None, :]

    n_dbl = int(round(n_cells * doublet_frac))
    is_dbl = np.zeros(n_cells, dtype=bool)
    if n_dbl > 0:
        is_dbl[:n_dbl] = True
        t1 = rng.integers(0, n_types, size=n_dbl)
        t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
        rates[:n_dbl] = (
            L_endo[:n_dbl, None] * (base_p[t1] + base_p[t2]) * batch_mult[batches[:n_dbl]]
            + a_load[:n_dbl, None] * p_amb[None, :]
        )

    X_counts = rng.poisson(rates).astype(np.float32)
    if pcr_factor_batch1 > 1.0 and n_batches > 1:
        # Simulate PCR read amplification on batch 1 (compound Poisson / read scaling)
        m1 = batches == 1
        X_counts[m1] = X_counts[m1] * pcr_factor_batch1
    return sp.csr_matrix(X_counts), types, batches, is_dbl, p_amb


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_sparse_fit_transform_and_zero_drift(device):
    X, types, batches, is_dbl, p_amb = _make_synthetic_dataset(n_cells=600, n_genes=350, n_types=4, n_batches=2, seed=1)
    model = Meniscus(device=device, seed=0)
    out = model.fit_transform(X, batch_idx=batches, empty_profile=p_amb * 10000.0)

    assert out["Z"].shape[0] == X.shape[0]
    assert 2 <= out["K_star"] <= 12
    assert out["X_clean"].shape == X.shape
    assert np.all(np.isfinite(out["Z"]))
    assert np.all((out["doublet_prob"] >= 0.0) & (out["doublet_prob"] <= 1.0))
    assert np.all((out["ambient_fraction"] >= 0.0) & (out["ambient_fraction"] <= 1.0))

    # Verify exact zero reference drift after online transform(X_new)
    Z_ref_before = model.Z_ref_.detach().cpu().numpy().copy()
    V_before = model.spec_state_["V"].detach().cpu().numpy().copy()
    q = model.transform(X[:80])
    assert q["Z"].shape == (80, out["K_star"])
    assert np.all(np.isfinite(q["Z"]))
    assert np.max(np.abs(model.Z_ref_.detach().cpu().numpy() - Z_ref_before)) == 0.0
    assert np.max(np.abs(model.spec_state_["V"].detach().cpu().numpy() - V_before)) == 0.0


def test_anndata_dropin_api_and_zero_genes():
    anndata = pytest.importorskip("anndata")
    X, types, batches, _, p_amb = _make_synthetic_dataset(n_cells=400, n_genes=300, n_types=3, n_batches=2, seed=2)
    # Add 25 strictly all-zero genes to verify full gene dimension preservation
    X_pad = sp.hstack([X, sp.csr_matrix((X.shape[0], 25), dtype=np.float32)], format="csr")
    p_amb_pad = np.concatenate([p_amb, np.zeros(25)])
    adata = anndata.AnnData(X=X_pad)
    adata.obs["batch"] = [f"b{b}" for b in batches]
    adata.obs["cell_type"] = [f"t{t}" for t in types]

    model = Meniscus(device="cpu", seed=0)
    out_ad = model.fit_transform(adata, batch_key="batch", empty_profile=p_amb_pad * 5000.0, copy=True)

    assert "X_meniscus" in out_ad.obsm
    assert "meniscus_clean" in out_ad.layers
    assert out_ad.layers["meniscus_clean"].shape == adata.shape
    assert "meniscus_ambient_fraction" in out_ad.obs
    assert "meniscus_doublet_prob" in out_ad.obs
    assert "meniscus_predicted_doublet" in out_ad.obs
    assert "meniscus_theta" in out_ad.var
    assert "meniscus" in out_ad.uns

    # Online transform on AnnData query
    q_ad = model.transform(adata[:50], copy=True)
    assert q_ad.obsm["X_meniscus"].shape == (50, out_ad.obsm["X_meniscus"].shape[1])
    assert "meniscus_ood_distance" in q_ad.obs

    # Denoise via AnnData
    X_den = model.denoise(out_ad, batch_key="batch")
    assert X_den.shape == adata.shape
    assert np.all(np.isfinite(X_den))


def test_pcr_amplification_unification():
    # Batch 0 is UMI (phi ~ 1), Batch 1 is 40x PCR-amplified reads (phi ~ 40)
    X, _, batches, _, _ = _make_synthetic_dataset(
        n_cells=600, n_genes=350, n_types=3, n_batches=2, pcr_factor_batch1=40.0, seed=3
    )
    out = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batches)
    phi_b = out["phi_b"]
    assert phi_b[0] < 3.0
    assert phi_b[1] > 20.0
    # Cleaned counts must stay in original scale per batch
    L_in = np.asarray(X.sum(axis=1)).ravel()
    L_out = np.asarray(out["X_clean"].sum(axis=1)).ravel()
    assert np.median(L_out[batches == 1]) > 15.0 * np.median(L_out[batches == 0])
    assert np.all(L_out <= L_in + 1e-3)


def test_conditional_eb_dispersion_bessel_counts_occupied_strata_only():
    """Empty batch-state combinations must not consume Bessel degrees of freedom."""
    import torch
    from meniscus._spectral import estimate_conditional_eb_dispersion_from_clusters

    strata = torch.arange(4).repeat_interleave(3)
    X = torch.tensor([[9.0, 1.0], [5.0, 5.0], [1.0, 9.0]] * 4, dtype=torch.float32)
    row, col = X.nonzero(as_tuple=False).T
    val = X[row, col]
    L_eff = X.sum(dim=1)
    batch_idx = strata // 2

    theta_sparse_occ = estimate_conditional_eb_dispersion_from_clusters(
        row, col, val, strata, batch_idx, L_eff, M=4, B=2, G=2
    )
    theta_dense_occ = estimate_conditional_eb_dispersion_from_clusters(
        row, col, val, strata % 2, batch_idx, L_eff, M=2, B=2, G=2
    )
    assert torch.allclose(theta_sparse_occ, theta_dense_occ, rtol=1e-6, atol=1e-6)
