"""Calibrated doublet detection invariants: heterotypic accuracy, calibration, and 0%-doublet control."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from meniscus import Meniscus


def test_heterotypic_doublet_accuracy_and_calibration():
    rng = np.random.default_rng(20)
    N, G = 900, 350
    n_types = 4
    types = rng.integers(0, n_types, size=N)
    p = np.full((n_types, G), 0.05)
    for t in range(n_types):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(1000.0), 0.2, size=N)
    rates = L[:, None] * p[types]

    n_dbl = 72  # 8% true mass-action heterotypic doublets
    t1 = rng.integers(0, n_types, size=n_dbl)
    t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
    rates[:n_dbl] = L[:n_dbl, None] * (p[t1] + p[t2])
    y_true = np.zeros(N, dtype=int)
    y_true[:n_dbl] = 1

    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    lbf = out["doublet_log_bf"]
    prob = out["doublet_prob"]

    auroc = roc_auc_score(y_true, lbf)
    auprc = average_precision_score(y_true, lbf)
    f1 = f1_score(y_true, prob >= 0.5)
    assert auroc >= 0.95, f"Expected AUROC >= 0.95, got {auroc:.4f}"
    assert auprc >= 0.85, f"Expected AUPRC >= 0.85, got {auprc:.4f}"
    assert f1 >= 0.70, f"Expected calibrated F1 >= 0.70, got {f1:.4f}"


def test_zero_doublet_negative_control():
    rng = np.random.default_rng(21)
    N, G = 600, 300
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 60 : (t + 1) * 60] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(900.0), 0.2, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))

    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    # On a clean 0%-doublet dataset, false-positive call rate must remain low
    assert float((out["doublet_prob"] >= 0.5).mean()) <= 0.03


def test_orth_unit_sphere_rank_deficient_depths_preserves_signal_and_row_equivariance():
    """Rank-deficient depth covariates (<=2 distinct depths) must not project out arbitrary directions."""
    import torch
    from meniscus._doublet import _orth_unit_sphere

    # Unit vectors already orthogonal to constant depth groups (zero mean per depth group).
    Z = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] * 2, dtype=torch.float32)
    perm = torch.arange(Z.shape[0] - 1, -1, -1)
    for L in (
        torch.tensor([100.0] * 8, dtype=torch.float32),
        torch.tensor([100.0] * 4 + [200.0] * 4, dtype=torch.float32),
    ):
        out = _orth_unit_sphere(Z, L)
        out_perm = _orth_unit_sphere(Z[perm], L[perm])[perm]
        assert torch.allclose(out, Z, atol=1e-5)
        assert torch.allclose(out, out_perm, atol=1e-5)
