"""Regression and invariant tests for Meniscus v0.8.3."""

import warnings
import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus, __version__
from meniscus._ambient import decontaminate_ambient_spike_slab, decontaminate_ambient_spike_slab_streamed
from meniscus._denoising import denoise_adaptive_manifold_eb, denoise_adaptive_manifold_eb_gene_iter
from meniscus._matrix import RowBlockMatrix
import meniscus._spectral as spm
from meniscus._spectral import (
    _sample_exact_nb_null_edges,
    estimate_conditional_eb_dispersion_from_clusters,
    estimate_conditional_eb_dispersion_streamed,
)


def _make_synthetic_counts(n_cells: int = 360, n_genes: int = 160, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(n_genes) * 0.8)
    rates = np.tile(base, (3, 1))
    rates[0, :35] *= 8.0
    rates[1, 35:70] *= 8.0
    rates[2, 70:105] *= 8.0
    rates /= rates.sum(axis=1, keepdims=True)
    y = np.repeat([0, 1, 2], n_cells // 3)
    L = rng.lognormal(np.log(1200.0), 0.35, size=y.shape[0])
    return sp.csr_matrix(rng.poisson(L[:, None] * rates[y]).astype(np.float32))


def test_version_v083():
    assert tuple(int(x) for x in __version__.split(".")[:3]) >= (0, 8, 3)


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_t1_contiguous_slice_denoise_exact_parity(dev_str: str):
    """Contiguous CSC/slice dense denoise() matches gene_iter across all_nz and leading/interior/trailing zero columns."""
    dev = torch.device(dev_str)
    rng = np.random.default_rng(11)
    X_all = _make_synthetic_counts(240, 120, seed=11)
    X_all = X_all[:, np.asarray(X_all.sum(0)).ravel() > 0].tocsr()
    G_all = X_all.shape[1]
    scale_g = np.ones(G_all, dtype=np.float32)
    scale_g[G_all // 2 :] = 3.0
    X_all = (X_all @ sp.diags(scale_g)).tocsr()
    Z = rng.standard_normal((X_all.shape[0], 8)).astype(np.float32)
    th = np.ones(G_all, dtype=np.float32)
    bi = np.zeros(X_all.shape[0], dtype=np.int64)
    rho = rng.uniform(0.0, 0.25, size=X_all.shape[0]).astype(np.float64)

    Y_fast = denoise_adaptive_manifold_eb(X_all, Z, th, bi, dev, ambient_fraction=rho)
    Y_ref = np.zeros_like(Y_fast)
    for g0, g1, blk in denoise_adaptive_manifold_eb_gene_iter(X_all, Z, th, bi, dev, chunk_genes=32, ambient_fraction=rho):
        Y_ref[:, g0:g1] = blk
    if dev_str == "cpu":
        assert float(np.max(np.abs(Y_fast - Y_ref))) == 0.0
    else:
        np.testing.assert_allclose(Y_fast, Y_ref, rtol=1e-5, atol=1e-5)

    z_lead = sp.csr_matrix((X_all.shape[0], 7), dtype=np.float32)
    z_mid = sp.csr_matrix((X_all.shape[0], 9), dtype=np.float32)
    z_tail = sp.csr_matrix((X_all.shape[0], 6), dtype=np.float32)
    mid_i = G_all // 2
    X_sp = sp.hstack([z_lead, X_all[:, :mid_i], z_mid, X_all[:, mid_i:], z_tail], format="csr")
    th_sp = np.ones(X_sp.shape[1], dtype=np.float32)
    Y_sp = denoise_adaptive_manifold_eb(X_sp, Z, th_sp, bi, dev, ambient_fraction=rho)
    nz_pos = np.r_[np.arange(7, 7 + mid_i), np.arange(7 + mid_i + 9, 7 + G_all + 9)]
    z_pos = np.r_[np.arange(0, 7), np.arange(7 + mid_i, 7 + mid_i + 9), np.arange(7 + G_all + 9, X_sp.shape[1])]
    if dev_str == "cpu":
        assert float(np.max(np.abs(Y_sp[:, nz_pos] - Y_fast))) == 0.0
    else:
        np.testing.assert_allclose(Y_sp[:, nz_pos], Y_fast, rtol=1e-5, atol=1e-5)
    assert float(np.max(np.abs(Y_sp[:, z_pos]))) == 0.0


def test_denoiser_true_multi_chunk_all_nz_column_alignment():
    """Force >= 2 chunks (G_out = 4,160 > max chunk_genes = 4,096) in all_nz path to kill wrong-chunk slice mutants."""
    rng = np.random.default_rng(19)
    N, G = 48, 4160
    rows = np.arange(G, dtype=np.int32) % N
    cols = np.arange(G, dtype=np.int32)
    vals = np.where(cols < 4096, 2.0, 11.0).astype(np.float32)
    X_all = sp.csr_matrix((vals, (rows, cols)), shape=(N, G), dtype=np.float32)
    Z = rng.standard_normal((N, 4)).astype(np.float32)
    th = np.ones(G, dtype=np.float32)
    bi = np.zeros(N, dtype=np.int64)

    Y_fast = denoise_adaptive_manifold_eb(X_all, Z, th, bi, torch.device("cpu"))
    Y_ref = np.zeros_like(Y_fast)
    for g0, g1, blk in denoise_adaptive_manifold_eb_gene_iter(X_all, Z, th, bi, torch.device("cpu"), chunk_genes=512):
        Y_ref[:, g0:g1] = blk
    assert float(np.max(np.abs(Y_fast - Y_ref))) == 0.0
    assert float(Y_fast[:, 4096:].mean()) > 4.0 * float(Y_fast[:, :4096].mean())


def test_ambient_and_dispersion_coo_shims_interleaved_batches_and_empty_batch():
    """Both COO shims match streamed functions under interleaved batches and empty-batch uniform fallback."""
    X = _make_synthetic_counts(240, 120, seed=17)
    rng = np.random.default_rng(17)
    b_inter = np.tile([0, 1], 120).astype(np.int64)
    perm = rng.permutation(240)
    X_p = X[perm].tocsr()
    st_p = np.repeat([0, 1, 2], 80)[perm]
    b_p = b_inter[perm]
    X_coo = X_p.tocoo()
    dev = torch.device("cpu")
    N, G = X_p.shape
    row = torch.as_tensor(X_coo.row, dtype=torch.int32, device=dev)
    col = torch.as_tensor(X_coo.col, dtype=torch.int32, device=dev)
    val = torch.as_tensor(X_coo.data, dtype=torch.float32, device=dev)
    st = torch.as_tensor(st_p, dtype=torch.long, device=dev)
    sw = torch.ones(N, dtype=torch.float32, device=dev)
    bi = torch.as_tensor(b_p, dtype=torch.long, device=dev)
    L = torch.as_tensor(np.asarray(X_p.sum(1)).ravel(), dtype=torch.float32, device=dev)
    th = torch.full((G,), 10.0, dtype=torch.float32, device=dev)

    r_shim = decontaminate_ambient_spike_slab(row, col, val, st, sw, bi, L, th, 3, 3, G)
    ord_np = np.argsort(b_p, kind="stable")
    inv_ord = np.empty(N, dtype=np.int64); inv_ord[ord_np] = np.arange(N)
    b_cnt = np.bincount(b_p, minlength=3); gs = np.zeros(4, dtype=np.int64); np.cumsum(b_cnt, out=gs[1:])
    mat_o = RowBlockMatrix(X_p[ord_np], device=dev)
    r_str = decontaminate_ambient_spike_slab_streamed(
        mat_o, torch.ones(N), st[ord_np], sw[ord_np], gs, L[ord_np], th, 3, 3, G, G, np.arange(G, dtype=np.int64), materialize_clean=True
    )
    assert float(torch.max(torch.abs(r_shim["a"] - r_str["a"][inv_ord])).item()) <= 1e-6
    assert float(torch.max(torch.abs(r_shim["s"] - r_str["s"][inv_ord])).item()) <= 1e-6
    assert float(torch.max(torch.abs(r_shim["p_amb"][:2] - r_str["p_amb"][:2])).item()) <= 1e-6
    assert float(torch.max(torch.abs(r_shim["p_amb"][2] - (1.0 / float(G)))).item()) <= 1e-6
    xc_ref = np.asarray(r_str["X_clean"][inv_ord[X_coo.row], X_coo.col], dtype=np.float32).ravel()
    assert float(np.max(np.abs(r_shim["x_cell_nz"].numpy() - xc_ref))) <= 1e-6

    th_shim = estimate_conditional_eb_dispersion_from_clusters(row, col, val, st, bi, L, 3, 2, G)
    gs2 = np.array([0, int((b_p == 0).sum()), N], dtype=np.int64)
    th_str = estimate_conditional_eb_dispersion_streamed(mat_o, torch.ones(N), st[ord_np], gs2, 3, 2, G)
    assert float(torch.max(torch.abs(th_shim - th_str)).item()) <= 1e-6


def test_matching_null_svd_solver_triggers_krylov_when_N_gt_G_gt_15000(monkeypatch):
    """When N > G > 15,000 (n_null = 15,000 < G < N), null edge uses _fused_block_krylov_ata_svd matching data SVD."""
    calls = {"krylov": 0, "power": 0}
    orig_p = spm._converged_power_svd

    def spy_k(*args, **kwargs):
        calls["krylov"] += 1
        return torch.tensor([2.0, 1.5], dtype=torch.float64), None, None

    def spy_p(*args, **kwargs):
        calls["power"] += 1
        return orig_p(*args, **kwargs)

    monkeypatch.setattr(spm, "_fused_block_krylov_ata_svd", spy_k)
    monkeypatch.setattr(spm, "_converged_power_svd", spy_p)
    N, G = 16_000, 15_050
    L_s = torch.full((N,), 50.0, dtype=torch.float32)
    p_g = torch.zeros(G, dtype=torch.float32)
    p_g[:4] = 0.25
    th_g = torch.full((G,), 10.0, dtype=torch.float32)
    w_d = torch.ones(G, dtype=torch.float32)
    edges = _sample_exact_nb_null_edges(L_s, p_g, th_g, w_d, 10.0, N=N, G=G, n_draws=1, seed=0)
    assert edges is not None
    assert calls["krylov"] == 1 and calls["power"] == 0


def test_non_flat_stepdown_rank_preserves_weak_multi_cluster_structure(monkeypatch):
    """When S_0 sits between s1_edge and s0_edge while S_1..S_k beat 1.08*s1_edge, anscombe_nb_svd keeps K_raw > 0."""
    X = _make_synthetic_counts(240, 120, seed=55)
    dev = torch.device("cpu")
    mat = RowBlockMatrix(X, device=dev)
    phi = torch.ones(X.shape[0], dtype=torch.float32, device=dev)
    monkeypatch.setattr(spm, "_sample_exact_nb_null_edges", lambda *a, **kw: (1e6, 1.0))
    res = spm.anscombe_nb_svd(mat, phi, None, 1, seed=0)
    assert res["K_raw"] >= 1 and res["K_star"] >= 1


def test_all_three_user_warnings_and_x_clean_zero_warn_parity(tmp_path):
    """All 3 v0.8.3 UserWarnings fire on bad inputs; fit-order denoise(X_clean) & load().denoise(X_clean) emit 0 warnings."""
    X = _make_synthetic_counts(240, 120, seed=23)
    adata = ad.AnnData(X=X.copy())
    adata.var_names = [f"G{i}" for i in range(X.shape[1])]
    rng = np.random.default_rng(24)
    X_emp_ok = sp.csr_matrix(rng.poisson(0.15, size=(100, X.shape[1])).astype(np.float32))
    ad_emp_ok = ad.AnnData(X=X_emp_ok); ad_emp_ok.var_names = adata.var_names.copy()

    m_ok = Meniscus(device="cpu", seed=0)
    m_csr = Meniscus(device="cpu", seed=0)
    with warnings.catch_warnings(record=True) as w_clean:
        warnings.simplefilter("always")
        ad_fit = adata.copy()
        m_ok.fit_transform(ad_fit, empty_adata=ad_emp_ok, copy=False)
        _ = m_ok.denoise(X)
        _ = m_ok.denoise(ad_fit)
        out_csr = m_csr.fit_transform(X, materialize_clean=True)
        Y_cln_0 = m_csr.denoise(out_csr["X_clean"])
        ck_p = tmp_path / "ckpt_clean_fp.npz"
        m_csr.save(ck_p)
        m_ld = Meniscus.load(ck_p, device="cpu")
        Y_cln_1 = m_ld.denoise(out_csr["X_clean"])
    assert len([w for w in w_clean if issubclass(w.category, UserWarning)]) == 0
    assert float(np.max(np.abs(Y_cln_0 - Y_cln_1))) == 0.0

    ad_emp_sp = ad.AnnData(X=(X[:40] * 2.0).tocsr()); ad_emp_sp.var_names = adata.var_names.copy()
    with pytest.warns(UserWarning, match="falling back to all barcodes"):
        Meniscus(device="cpu", seed=0).fit_transform(adata.copy(), empty_adata=ad_emp_sp, copy=False)
    ad_emp_dn = ad.AnnData(X=(X[:40] * 2.0).toarray()); ad_emp_dn.var_names = adata.var_names.copy()
    with pytest.warns(UserWarning, match="falling back to all barcodes"):
        Meniscus(device="cpu", seed=0).fit_transform(adata.copy(), empty_adata=ad_emp_dn, copy=False)
    bk_p = tmp_path / "emp_hi_backed.h5ad"
    ad_emp_sp.write_h5ad(bk_p)
    ad_emp_bk = ad.read_h5ad(bk_p, backed="r")
    try:
        with pytest.warns(UserWarning, match="falling back to all barcodes"):
            Meniscus(device="cpu", seed=0).fit_transform(adata.copy(), empty_adata=ad_emp_bk, copy=False)
    finally:
        ad_emp_bk.file.close()

    with pytest.warns(UserWarning, match="non-AnnData input"):
        Meniscus(device="cpu", seed=0).fit_transform(X, empty_adata=ad_emp_ok)

    perm = np.random.default_rng(9).permutation(X.shape[0])
    with pytest.warns(UserWarning, match="Raw matrix row-order fingerprint does not match"):
        _ = m_ok.denoise(X[perm])
    with pytest.warns(UserWarning, match="Raw matrix row-order fingerprint does not match"):
        _ = m_csr.denoise(out_csr["X_clean"][perm])
    ad_no_col = ad_fit[perm].copy()
    del ad_no_col.obs["meniscus_ambient_fraction"]
    with pytest.warns(UserWarning, match="AnnData lacks obs"):
        _ = m_ok.denoise(ad_no_col)


def test_v082_checkpoint_backwards_compat_save_load(tmp_path):
    """v0.8.3 loads a v0.8.2 checkpoint cleanly (without fit_clean_fp) and produces exact transform() and denoise()."""
    X = _make_synthetic_counts(240, 120, seed=41)
    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, materialize_clean=False)
    Y0 = m.denoise(X)
    ck = tmp_path / "ckpt_v082_compat.npz"
    m.save(ck)
    d = dict(np.load(ck, allow_pickle=False))
    meta = str(d["meta_json"].item()).replace('"version": "0.8.3"', '"version": "0.8.2"')
    d["meta_json"] = np.array(meta)
    ck82 = tmp_path / "ckpt_v082_sim.npz"
    np.savez(ck82, **d)
    m_ld = Meniscus.load(ck82, device="cpu")
    assert float(np.max(np.abs(m_ld.transform(X)["Z"] - out["Z"]))) < 1e-5
    assert float(np.max(np.abs(m_ld.denoise(X) - Y0))) < 1e-5
