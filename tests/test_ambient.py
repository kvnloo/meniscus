"""Ambient RNA decontamination invariants: sparsity preservation, empty-droplet & de novo cleanup, alignment, 1-type control."""
import numpy as np
import pytest
import scipy.sparse as sp

from meniscus import Meniscus


def test_ambient_empty_and_denovo_cleanup_and_sparsity():
    rng = np.random.default_rng(10)
    N, G = 800, 400
    types = np.array([0] * 400 + [1] * 400)
    p = np.zeros((2, G), dtype=np.float64)
    p[0, :200] = 1.0 / 200.0
    p[1, 200:] = 1.0 / 200.0
    p_amb = 0.5 * p[0] + 0.5 * p[1]
    L = 1000.0 * rng.lognormal(0.0, 0.35, size=N)
    rates = L[:, None] * p[types] + 60.0 * p_amb[None, :]
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))

    off_raw = float(X[:400, 200:].sum() + X[400:, :200].sum())
    on_raw = float(X[:400, :200].sum() + X[400:, 200:].sum())

    for ep in [p_amb * 50000.0, None]:
        out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=ep)
        Xc = out["X_clean"]
        assert Xc.nnz <= X.nnz
        assert np.all(Xc.toarray()[X.toarray() == 0] == 0.0)
        assert np.all(Xc.toarray() <= X.toarray() + 1e-4)

        off_clean = float(Xc[:400, 200:].sum() + Xc[400:, :200].sum())
        on_clean = float(Xc[:400, :200].sum() + Xc[400:, 200:].sum())
        removed = 1.0 - off_clean / off_raw
        retained = on_clean / on_raw
        assert removed >= 0.75, f"Expected >=75% ambient removal, got {100*removed:.1f}%"
        assert retained >= 0.95, f"Expected >=95% endogenous retention, got {100*retained:.1f}%"


def test_empty_adata_gene_alignment_permuted_and_superset():
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(12)
    N, G = 400, 200
    types = np.array([0] * 200 + [1] * 200)
    p = np.zeros((2, G), dtype=np.float64)
    p[0, :100] = 1.0 / 100.0
    p[1, 100:] = 1.0 / 100.0
    p_amb = 0.5 * p[0] + 0.5 * p[1]
    X = sp.csr_matrix(rng.poisson(800.0 * p[types] + 50.0 * p_amb[None, :]).astype(np.float32))
    genes = [f"G{i}" for i in range(G)]

    ad_cells = anndata.AnnData(X=X)
    ad_cells.var_names = genes

    # Construct empty_adata with REVERSED gene order + 30 extra genes (standard raw 10x superset!)
    X_emp_base = sp.csr_matrix(rng.poisson(40.0 * p_amb[None, :], size=(300, G)).astype(np.float32))
    X_emp_extra = sp.csr_matrix(rng.poisson(0.1, size=(300, 30)).astype(np.float32))
    X_emp_rev = sp.hstack([X_emp_base[:, ::-1], X_emp_extra], format="csr")
    ad_emp = anndata.AnnData(X=X_emp_rev)
    ad_emp.var_names = list(reversed(genes)) + [f"EXTRA_{i}" for i in range(30)]

    out_pos = Meniscus(device="cpu", seed=0).fit_transform(
        ad_cells, empty_profile=np.asarray(X_emp_base.sum(axis=0)).ravel(), copy=True
    )
    out_aligned = Meniscus(device="cpu", seed=0).fit_transform(ad_cells, empty_adata=ad_emp, copy=True)
    np.testing.assert_allclose(
        out_aligned.obs["meniscus_ambient_fraction"].to_numpy(),
        out_pos.obs["meniscus_ambient_fraction"].to_numpy(),
        atol=1e-4,
    )

    # Missing genes in empty_adata must raise ValueError cleanly
    ad_emp_missing = ad_emp[:, 5:].copy()
    with pytest.raises(ValueError, match="missing"):
        Meniscus(device="cpu", seed=0).fit_transform(ad_cells, empty_adata=ad_emp_missing, copy=True)


def test_one_cell_type_negative_control_shrinks_ambient_to_zero():
    rng = np.random.default_rng(11)
    N, G = 500, 300
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L = rng.lognormal(np.log(800.0), 0.3, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p0[None, :]).astype(np.float32))

    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert float(np.median(out["ambient_fraction"])) <= 0.02
