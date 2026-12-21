import math
import pytest
"""Regression tests for Meniscus v0.8.0: asinh-NB-Pearson, paired homotypic doublets, ambient EB, and mandatory nulls."""
import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._doublet import _gpu_batched_knn_exact


def test_weak_20_type_recovery_and_wide_depth_sigma12_nb_null():
    """asinh-NB-Pearson recovers weak 20-type structure while keeping sigma=1.2 pure NB null at K_raw=0 and 0% doublets."""
    rng = np.random.default_rng(99)
    N, G, nt = 3000, 2400, 20
    t = rng.integers(0, nt, size=N)
    p = np.ones((nt, G), dtype=np.float64)
    for k in range(nt):
        p[k, k * 40 : (k + 1) * 40] = 3.5
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(2000.0 * p[t] * rng.gamma(8.0, 1.0 / 8.0, size=(N, G))).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    assert out["K_raw"] >= 16, f"Weak 20-type collapsed: K_raw={out['K_raw']}"
    Z = torch.as_tensor(out["Z"], dtype=torch.float32)
    _, idx = _gpu_batched_knn_exact(Z, Z, k=15, self_ref_pos=torch.arange(N))
    pur = float((t[idx.numpy()] == t[:, None]).mean())
    assert pur >= 0.90, f"Weak 20-type 15-NN purity too low: {pur:.3f}"
    assert float(out["predicted_doublet"].mean()) <= 0.02

    # Wide-depth sigma=1.2 pure NB null must have K_raw=0 and <=2% false doublets
    rng_n = np.random.default_rng(612)
    p0 = rng_n.dirichlet(np.ones(800) * 0.5)
    L_n = rng_n.lognormal(np.log(1000.0), 1.2, size=1500)
    Xn = sp.csr_matrix(rng_n.poisson(L_n[:, None] * p0[None, :] * rng_n.gamma(5.0, 0.2, size=(1500, 800))).astype(np.float32))
    Xn = Xn[:, np.asarray(Xn.sum(0)).ravel() > 0].tocsr()
    on = Meniscus(device="cpu", seed=0).fit_transform(Xn, materialize_clean=False)
    assert on["K_raw"] == 0, f"sigma=1.2 NB null rank inflated: K_raw={on['K_raw']}"
    assert float(on["predicted_doublet"].mean()) <= 0.02


def test_depth_preserving_poisson_null_depth_ramp_and_group_shift():
    """Depth-preserving Poisson null, 20x depth ramp, and 10x 2-group depth shift must yield zero false calls."""
    rng = np.random.default_rng(2026)
    N, G = 1200, 600
    p0 = rng.dirichlet(np.ones(G) * 0.4)

    # 1. 20x monotonic depth ramp across cells
    L_ramp = np.geomspace(200.0, 4000.0, N)
    X_ramp = sp.csr_matrix(rng.poisson(L_ramp[:, None] * p0[None, :]).astype(np.float32))
    X_ramp = X_ramp[:, np.asarray(X_ramp.sum(0)).ravel() > 0].tocsr()
    o_ramp = Meniscus(device="cpu", seed=0).fit_transform(X_ramp, materialize_clean=False)
    assert o_ramp["K_raw"] == 0 and int(o_ramp["predicted_doublet"].sum()) == 0

    # 2. 10x depth shift between two identical-composition groups
    L_grp = np.concatenate([np.full(N // 2, 400.0), np.full(N // 2, 4000.0)])
    X_grp = sp.csr_matrix(rng.poisson(L_grp[:, None] * p0[None, :]).astype(np.float32))
    X_grp = X_grp[:, np.asarray(X_grp.sum(0)).ravel() > 0].tocsr()
    o_grp = Meniscus(device="cpu", seed=0).fit_transform(X_grp, materialize_clean=False)
    assert o_grp["K_raw"] == 0 and int(o_grp["predicted_doublet"].sum()) == 0

    # 3. Depth-preserving Poisson redraw from a structured matrix (same L_i and p_g)
    L_obs = np.asarray(X_grp.sum(1)).ravel()
    p_obs = np.asarray(X_grp.sum(0)).ravel()
    p_obs = p_obs / p_obs.sum()
    X_redr = sp.csr_matrix(rng.poisson(L_obs[:, None] * p_obs[None, :]).astype(np.float32))
    X_redr = X_redr[:, np.asarray(X_redr.sum(0)).ravel() > 0].tocsr()
    o_redr = Meniscus(device="cpu", seed=0).fit_transform(X_redr, materialize_clean=False)
    assert o_redr["K_raw"] == 0 and int(o_redr["predicted_doublet"].sum()) == 0


def test_row_and_column_shuffle_invariance():
    """Shuffling input rows and columns preserves K_star, Gram geometry, doublet calls, and ambient fractions."""
    rng = np.random.default_rng(77)
    N, G = 360, 240
    t = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for k in range(3):
        p[k, k * 40 : (k + 1) * 40] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(900.0 * p[t]).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    rp = rng.permutation(X.shape[0])
    cp = rng.permutation(X.shape[1])
    inv_r = np.argsort(rp)

    o1 = Meniscus(device="cpu", seed=0).fit_transform(X)
    o2 = Meniscus(device="cpu", seed=0).fit_transform(X[rp][:, cp].tocsr())
    assert o1["K_star"] == o2["K_star"]
    G1 = o1["Z"] @ o1["Z"].T
    G2 = o2["Z"][inv_r] @ o2["Z"][inv_r].T
    rel = float(np.linalg.norm(G1 - G2) / max(np.linalg.norm(G1), 1e-6))
    assert rel < 1e-4, f"Row+col shuffle Gram drift too high: {rel:.2e}"
    assert abs(float(np.median(o1["ambient_fraction"])) - float(np.median(o2["ambient_fraction"]))) < 0.01
    assert np.array_equal(o1["predicted_doublet"], o2["predicted_doublet"][inv_r])


def test_small_channel_zero_interior_pi_and_true_doublet_recall():
    """Zero-interior paired-control calibration yields pi_d=0 on Nb=50 zero-doublet lanes and high recall on N=100."""
    rng = np.random.default_rng(11)
    G = 300
    t50 = rng.integers(0, 3, size=50)
    p = np.full((3, G), 0.05)
    for k in range(3):
        p[k, k * 50 : (k + 1) * 50] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X50 = sp.csr_matrix(rng.poisson(1000.0 * p[t50]).astype(np.float32))
    X50 = X50[:, np.asarray(X50.sum(0)).ravel() > 0].tocsr()
    o50 = Meniscus(device="cpu", seed=0).fit_transform(X50, materialize_clean=False)
    assert float(o50["pi_d_batch"][0]) <= 0.02, f"Small channel pi_d inflated: {o50['pi_d_batch'][0]:.4f}"
    assert int(o50["predicted_doublet"].sum()) == 0

    # N=100 with 10 true heterotypic doublets
    t100 = rng.integers(0, 3, size=100)
    rates = 1000.0 * p[t100]
    for i in range(10):
        rates[i] = 1000.0 * (p[t100[i]] + p[(t100[i] + 1) % 3])
    X100 = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X100 = X100[:, np.asarray(X100.sum(0)).ravel() > 0].tocsr()
    o100 = Meniscus(device="cpu", seed=0).fit_transform(X100, materialize_clean=False)
    rec = float(o100["predicted_doublet"][:10].mean())
    fpr = float(o100["predicted_doublet"][10:].mean())
    assert rec >= 0.80 and fpr <= 0.03, f"N=100 doublet recall={rec:.2f}, fpr={fpr:.3f}"


def test_transform_zero_drift_high_pcr_single_and_multibatch(tmp_path):
    """Frozen transform() must remain zero-drift under high PCR amplification (phi >> 1) before and after save/load."""
    rng = np.random.default_rng(42)
    N, G = 400, 300
    t = rng.integers(0, 4, size=N)
    p = np.full((4, G), 0.05)
    for k in range(4):
        p[k, k * 50 : (k + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X_umi = rng.poisson(1000.0 * p[t]).astype(np.float32)
    X_pcr = sp.csr_matrix(X_umi * 20.0)

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X_pcr, materialize_clean=False)
    assert float(out["phi_s"][0]) > 10.0
    q = m.transform(X_pcr)
    rel_drift = float(np.linalg.norm(q["Z"] - out["Z"]) / max(np.linalg.norm(out["Z"]), 1e-6))
    assert rel_drift < 1e-3, f"High-phi single-sample transform drifted: {rel_drift:.4f}"

    p_npz = tmp_path / "m_pcr.npz"
    m.save(str(p_npz))
    m2 = Meniscus.load(str(p_npz), device="cpu")
    q2 = m2.transform(X_pcr)
    rel_drift2 = float(np.linalg.norm(q2["Z"] - out["Z"]) / max(np.linalg.norm(out["Z"]), 1e-6))
    assert rel_drift2 < 1e-3, f"Reloaded high-phi transform drifted: {rel_drift2:.4f}"

    X_mix = sp.vstack([sp.csr_matrix(X_umi[:200]), sp.csr_matrix(X_umi[200:] * 20.0)], format="csr")
    s_lbl = np.array(["umi"] * 200 + ["ss2"] * 200)
    mm = Meniscus(device="cpu", seed=0)
    om = mm.fit_transform(X_mix, batch_idx=s_lbl, materialize_clean=False)
    qm = mm.transform(X_mix, sample_idx=s_lbl)
    Z_ref = om["Z"]; Z_q = qm["Z"]
    d2 = np.sum((Z_q[200:, None, :] - Z_ref[None, :, :]) ** 2, axis=2)
    nn_acc = float((np.argmin(d2, axis=1) == np.arange(200, 400)).mean())
    assert nn_acc >= 0.98, f"Multi-sample high-phi self-nearest accuracy dropped: {nn_acc:.3f}"


def test_weak_1p5x_separated_clean_population_low_false_doublets():
    """Weakly separated clean 6-type populations (1.5x markers, 0 doublets) must not trigger false-doublet inflation."""
    rng = np.random.default_rng(0)
    N, G, nt = 3000, 1800, 6
    t = rng.integers(0, nt, size=N)
    p = np.ones((nt, G), dtype=np.float64)
    for k in range(nt):
        p[k, k * 100 : (k + 1) * 100] = 1.5
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(2000.0), 0.3, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[t] * rng.gamma(10.0, 0.1, size=(N, G))).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    fpr = float(out["predicted_doublet"].mean())
    assert fpr <= 0.04, f"Weak 1.5x zero-doublet false-call rate too high: {100*fpr:.2f}%"


def test_canonical_gene_weight_outputs_and_identity():
    """Per-gene canonical weight and its 3 components are exposed on dict and AnnData.var with exact identity."""
    import anndata as ad

    rng = np.random.default_rng(17)
    N, G = 400, 120
    t = rng.integers(0, 3, size=N)
    batches = rng.integers(0, 2, size=N)
    p = np.full((3, G), 0.05)
    for k in range(3):
        p[k, k * 25 : (k + 1) * 25] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    b_mult = np.ones((2, G))
    b_mult[1, 90:110] = 6.0  # batch-driven genes
    X_dense = rng.poisson(900.0 * p[t] * b_mult[batches]).astype(np.float32)
    X_dense[:, 115:] = 0.0  # 5 unexpressed genes
    X = sp.csr_matrix(X_dense)

    # Dict output (SciPy CSR)
    out = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batches, materialize_clean=False)
    for k in ("gene_weight", "gene_significance", "gene_amplitude", "gene_within_batch_share", "gene_svd_scale"):
        assert k in out and out[k].shape == (G,) and np.all(np.isfinite(out[k]))
        assert np.all(out[k][115:] == 0.0)
    expected = np.sqrt(out["gene_significance"] * out["gene_amplitude"]) * out["gene_within_batch_share"]
    assert np.allclose(out["gene_weight"], expected, atol=1e-6)
    # Batch-shifted genes 90:110 must have lower within-batch share than biological markers 0:75
    assert float(out["gene_within_batch_share"][90:110].mean()) < float(out["gene_within_batch_share"][:75].mean())

    # AnnData.var output + single-batch within_batch_share == 1.0 on expressed genes
    adata = ad.AnnData(X=X.copy())
    Meniscus(device="cpu", seed=0).fit_transform(adata, materialize_clean=False)
    for col in (
        "meniscus_gene_weight",
        "meniscus_gene_significance",
        "meniscus_gene_amplitude",
        "meniscus_gene_within_batch_share",
        "meniscus_gene_svd_scale",
    ):
        assert col in adata.var.columns
        vals = adata.var[col].to_numpy()
        assert np.all(np.isfinite(vals)) and np.all(vals[115:] == 0.0)
    assert np.allclose(adata.var["meniscus_gene_within_batch_share"].to_numpy()[:115], 1.0, atol=1e-6)

    # Works cleanly even on G = 2 genes (zero <4 fallback needed!)
    X2 = sp.csr_matrix(rng.poisson(10.0, size=(120, 2)).astype(np.float32))
    o2 = Meniscus(device="cpu", seed=0).fit_transform(X2, materialize_clean=False)
    assert o2["gene_weight"].shape == (2,) and np.all(np.isfinite(o2["Z"]))


def test_cross_seed_stability_and_structureless_uniform_null():
    """Different random seeds agree closely on structured calls, and uniform structureless counts stay K_raw=0 with 0 false doublets."""
    rng = np.random.default_rng(31)
    N, G = 600, 300
    t = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for k in range(3):
        p[k, k * 50 : (k + 1) * 50] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    rates = 900.0 * p[t]
    for i in range(42):
        rates[i] = 900.0 * (p[t[i]] + p[(t[i] + 1) % 3])
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()

    o0 = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    o1 = Meniscus(device="cpu", seed=1).fit_transform(X, materialize_clean=False)
    assert o0["K_star"] == o1["K_star"]
    agree = float((o0["predicted_doublet"] == o1["predicted_doublet"]).mean())
    assert agree >= 0.98, f"Cross-seed doublet agreement too low: {agree:.3f}"

    # Structureless uniform-rate Poisson null (no cell types, uniform gene rates)
    Xu = sp.csr_matrix(rng.poisson(np.full((800, 400), 1.5)).astype(np.float32))
    ou = Meniscus(device="cpu", seed=0).fit_transform(Xu, materialize_clean=False)
    assert ou["K_raw"] == 0 and int(ou["predicted_doublet"].sum()) == 0


def test_transform_unlabelled_mixed_protocol_csr_heldout():
    """Unlabelled SciPy CSR transform() on HELD-OUT unseen cells of a mixed-protocol (UMI + 40x read-count) reference."""
    rng = np.random.default_rng(77)
    N, G = 600, 300
    t = rng.integers(0, 3, size=N)
    batches = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(300, dtype=np.int64)])
    p = np.full((3, G), 0.05)
    for k in range(3):
        p[k, k * 45 : (k + 1) * 45] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_umi = rng.poisson(900.0 * p[t]).astype(np.float32)
    X_mix = X_umi.copy()
    X_mix[300:] *= 40.0  # batch 1 is 40x PCR-amplified read-count protocol
    X = sp.csr_matrix(X_mix)
    X = X[:, np.asarray(X.sum(0)).ravel() > 0].tocsr()

    perm = rng.permutation(N)
    tr, te = perm[:480], perm[480:]
    m = Meniscus(device="cpu", seed=0)
    o_tr = m.fit_transform(X[tr], batch_idx=batches[tr], materialize_clean=False)
    # Held-out unlabelled SciPy CSR query (zero training cells, zero batch/sample labels!)
    q_u = m.transform(X[te])["Z"]
    q_l = m.transform(X[te], batch_idx=batches[te])["Z"]
    # 15-NN label transfer from reference must match labelled transform closely
    d2_u = ((q_u[:, None, :] - o_tr["Z"][None, :, :]) ** 2).sum(axis=2)
    d2_l = ((q_l[:, None, :] - o_tr["Z"][None, :, :]) ** 2).sum(axis=2)
    nn_u = np.argsort(d2_u, axis=1)[:, :15]
    nn_l = np.argsort(d2_l, axis=1)[:, :15]
    pred_u = np.array([np.bincount(t[tr][row]).argmax() for row in nn_u])
    pred_l = np.array([np.bincount(t[tr][row]).argmax() for row in nn_l])
    acc_u = float((pred_u == t[te]).mean())
    acc_l = float((pred_l == t[te]).mean())
    assert acc_u >= 0.95 and abs(acc_u - acc_l) <= 0.05, (
        f"Held-out unlabelled mixed-protocol accuracy degraded: unlabelled={acc_u:.3f} vs labelled={acc_l:.3f}"
    )


def test_wiener_em_self_stopping_small_n():
    """Verify Smyth-2004 + closed-form erfcx Normal-vs-EMG EM converges beyond 16 steps without a fixed cap."""
    import scipy.special as scsp
    import torch
    from meniscus._spectral import _inv_mills_erfcx, _log_erfcx_safe, _trigamma_inverse, _wiener_gene_weights

    # Construct a small-N, weakly separated mixture whose EM requires > 20 steps to reach fixed point
    G = 400
    v_y_tot = torch.ones(G, dtype=torch.float32)
    v_y_win = torch.ones(G, dtype=torch.float32)
    nz_c = torch.full((G,), 25.0, dtype=torch.float32)
    df_occ = torch.full((G,), 49.0, dtype=torch.float32)
    rng = np.random.default_rng(7)
    vp = np.ones(G, dtype=np.float64)
    vp[:340] = rng.gamma(24.5, 1.0 / 24.5, size=340)
    vp[340:] = rng.uniform(1.35, 1.85, size=60)
    v_p = torch.as_tensor(vp, dtype=torch.float32)

    w_g, wiener, p_sig, s_bio, f_win, _ = _wiener_gene_weights(v_y_win, v_y_tot, v_p, nz_c, df_occ)
    assert torch.isfinite(w_g).all() and torch.isfinite(p_sig).all() and torch.isfinite(s_bio).all()
    assert float((wiener - torch.sqrt((p_sig * s_bio).clamp(min=0.0)) * f_win).abs().max().item()) < 1e-6

    # Compare against a 16-step capped EM vs a 500-step reference EM on the exact same inputs:
    # the shipped self-stopping loop must match the converged reference and differ from a 16-step cap!
    nu_v = np.full(G, 49.0, dtype=np.float64)
    e_v = np.log(vp) - scsp.digamma(0.5 * nu_v) + np.log(0.5 * nu_v)
    psi1_nu = scsp.polygamma(1, 0.5 * nu_v)
    c0 = float(np.median(e_v))
    left = e_v[e_v <= c0]
    sig_left = float(np.median(c0 - left)) / (math.sqrt(2.0) * float(scsp.erfinv(0.5)))
    psi1_exc = max(0.0, sig_left * sig_left - float(np.median(psi1_nu)))
    sig_g = np.sqrt(psi1_nu + psi1_exc)
    inv_s2 = 1.0 / math.sqrt(2.0)
    sqrt_pi_2 = math.sqrt(0.5 * math.pi)

    d0 = 2.0 * _trigamma_inverse(psi1_exc) if psi1_exc > float(np.finfo(np.float32).eps) else float("inf")
    dsh = float(scsp.digamma(0.5 * d0) - math.log(0.5 * d0)) if math.isfinite(d0) else 0.0
    w_prec = 1.0 / np.maximum(sig_g * sig_g, 1e-300)
    log_v0_cap = max(0.0, c0 + dsh)

    def _run_em_steps(max_steps):
        pi1 = 0.5
        v0 = 1.0
        tau1 = max(float(np.mean(np.maximum(e_v + dsh, 0.0))), float(np.median(sig_g)))
        for _ in range(max_steps):
            x = e_v - (math.log(v0) - dsh)
            lam = 1.0 / max(tau1, 1e-7)
            u = (sig_g * lam - x / sig_g) * inv_s2
            log_bf = np.log(np.maximum(lam * sig_g * sqrt_pi_2, 1e-300)) + _log_erfcx_safe(u)
            p_v = 1.0 / (1.0 + np.exp(-np.clip(log_bf + math.log(pi1 / (1.0 - pi1)), -36.0, 36.0)))
            e_E = np.maximum(sig_g * (_inv_mills_erfcx(u) - math.sqrt(2.0) * u), 1e-7)
            pi1 = float(np.clip(np.mean(p_v), 1.0 / (G + 1.0), 1.0 - 1.0 / (G + 1.0)))
            tau1 = float(np.sum(p_v * e_E)) / max(float(np.sum(p_v)), 1e-300)
            w_n = (1.0 - p_v) * w_prec
            v0 = math.exp(min(log_v0_cap, max(0.0, float(np.sum(w_n * e_v)) / max(float(np.sum(w_n)), 1e-300) + dsh)))
        x = e_v - (math.log(v0) - dsh)
        lam = 1.0 / max(tau1, 1e-7)
        u = (sig_g * lam - x / sig_g) * inv_s2
        log_bf = np.log(np.maximum(lam * sig_g * sqrt_pi_2, 1e-300)) + _log_erfcx_safe(u)
        return 1.0 / (1.0 + np.exp(-np.clip(log_bf + math.log(pi1 / (1.0 - pi1)), -36.0, 36.0)))

    p_16 = _run_em_steps(16)
    p_conv = _run_em_steps(500)
    p_ship = p_sig.numpy()
    # Shipped self-stopping EM matches converged fixed point tightly, whereas a 16-step cap does not
    assert float(np.max(np.abs(p_ship - p_conv))) < 5e-3
    assert float(np.max(np.abs(p_16 - p_conv))) > 1e-2


def test_nb_null_gene_significance_continuous_v0():
    """Verify _wiener_gene_weights estimates v0 continuously even when d0 = inf (catches isfinite(d0) cliff)."""
    import scipy.stats as scst
    import torch
    from meniscus._spectral import _wiener_gene_weights

    # 6,000 null genes centered at 1.05 with slightly tighter spread than chi2(2000)/2000 so psi1_excess == 0 -> d0 = inf.
    # Shipped continuous v0 update gives 0/6,000 genes > 0.5; restoring `and math.isfinite(d0)` pins v0 = 1.0 -> 6,000/6,000 > 0.5!
    G = 6000
    probs = (np.arange(G, dtype=np.float64) + 0.5) / float(G)
    vp = 1.05 * scst.chi2.ppf(probs, df=2500.0) / 2500.0
    v_one = torch.ones(G, dtype=torch.float32)
    nz_c = torch.full((G,), 1000.0, dtype=torch.float32)
    df_occ = torch.full((G,), 2000.0, dtype=torch.float32)
    _, _, p_sig, _, _, _ = _wiener_gene_weights(v_one, v_one, torch.as_tensor(vp, dtype=torch.float32), nz_c, df_occ)
    assert float((p_sig > 0.5).float().mean().item()) < 0.05


def test_column_shuffle_knn15_invariance():
    """Verify full-matrix latent 15-NN graph is invariant under arbitrary gene-column permutation."""
    from meniscus import Meniscus

    rng = np.random.default_rng(19)
    N, G = 450, 220
    t = rng.integers(0, 3, size=N)
    pm = np.ones((3, G), dtype=np.float64)
    for k in range(3):
        pm[k, k * 25 : (k + 1) * 25] = 6.0
    pm /= pm.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(800.0 * pm[t]).astype(np.float32))
    perm = rng.permutation(G)
    Z0 = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)["Z"]
    Z1 = Meniscus(device="cpu", seed=0).fit_transform(X[:, perm].tocsr(), materialize_clean=False)["Z"]
    assert Z0.shape == Z1.shape and Z0.shape[1] >= 2
    from sklearn.neighbors import NearestNeighbors
    n0 = NearestNeighbors(n_neighbors=16).fit(Z0).kneighbors(return_distance=False)[:, 1:]
    n1 = NearestNeighbors(n_neighbors=16).fit(Z1).kneighbors(return_distance=False)[:, 1:]
    jacc = float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(n0, n1)]))
    assert jacc >= 0.999


def test_structureless_zero_latent_rank_and_roundtrip():
    """Verify structureless Poisson counts return K_raw=0, K_star=0, Z (N, 0), has_latent_structure=False, and clean roundtrip."""
    import tempfile
    from meniscus import Meniscus

    rng = np.random.default_rng(2026)
    N, G = 600, 300
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L = rng.lognormal(math.log(1000.0), 0.4, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p0[None, :]).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    o = m.fit_transform(X, materialize_clean=False)
    assert o["K_raw"] == 0 and o["K_star"] == 0 and o["has_latent_structure"] is False
    assert o["Z"].shape == (N, 0) and int(o["predicted_doublet"].sum()) == 0
    ot = m.transform(X[:50])
    assert ot["Z"].shape == (50, 0)
    Xd = m.denoise(X[:50])
    assert Xd.shape == (50, G) and np.all(np.isfinite(Xd))
    with tempfile.TemporaryDirectory() as td:
        m.save(f"{td}/m0.pt")
        m2 = Meniscus.load(f"{td}/m0.pt", device="cpu")
        assert m2.has_latent_structure_ is False and m2.transform(X[:20])["Z"].shape == (20, 0)


def test_orthogonal_rotation_and_sign_invariance_alignment_and_kmeans():
    """Verify fast_kmeans_anchors and batch_unique_safe_align are invariant to -Z and orthogonal rotations Z @ Q (full N x K matrix!)."""
    import torch
    from meniscus._alignment import batch_unique_safe_align, fast_kmeans_anchors

    rng = np.random.default_rng(117)
    N, K = 320, 8
    centers = rng.normal(0.0, 4.0, size=(4, K))
    lbl = np.repeat(np.arange(4), N // 4)
    batch = np.tile(np.array([0, 1]), N // 2)
    Z_np = centers[lbl] + rng.normal(0.0, 0.5, size=(N, K)) + (batch[:, None] * 1.5)
    Z = torch.as_tensor(Z_np, dtype=torch.float32)
    b_t = torch.as_tensor(batch, dtype=torch.long)
    w_t = torch.ones(N, dtype=torch.float32)

    Q_np, _ = np.linalg.qr(rng.normal(size=(K, K)))
    Q = torch.as_tensor(Q_np, dtype=torch.float32)

    c0 = fast_kmeans_anchors(Z, 8, seed=0).numpy()
    c_neg = fast_kmeans_anchors(-Z, 8, seed=0).numpy()
    c_rot = fast_kmeans_anchors(Z @ Q, 8, seed=0).numpy()
    m0 = c0[:, None] == c0[None, :]
    assert float(np.mean(m0 == (c_neg[:, None] == c_neg[None, :]))) == 1.0
    assert float(np.mean(m0 == (c_rot[:, None] == c_rot[None, :]))) >= 0.99

    Za0 = batch_unique_safe_align(Z, b_t, w_t, 2, seed=0)
    Za_neg = batch_unique_safe_align(-Z, b_t, w_t, 2, seed=0)
    Za_rot = batch_unique_safe_align(Z @ Q, b_t, w_t, 2, seed=0)
    assert Za0.shape == (N, K) and Za_neg.shape == (N, K) and Za_rot.shape == (N, K)
    assert float((Za_neg + Za0).abs().max().item()) <= 1e-4
    assert float((Za_rot - (Za0 @ Q)).abs().max().item()) <= 1e-3


def test_non_integer_and_binary_inputs_emit_user_warning():
    """Verify fractional entries past index 100,000 AND strictly binary 0/1 matrices emit clear UserWarnings."""
    import warnings
    from meniscus import Meniscus

    # 1. Late-batch fractional entries past index 100,000 (catches [:100_000] truncation bug!)
    rng = np.random.default_rng(7)
    X_big = sp.csr_matrix(rng.poisson(1.5, size=(2200, 100)).astype(np.float32))
    assert X_big.nnz > 120_000
    X_big.data[-500:] = np.log1p(X_big.data[-500:]).astype(np.float32)
    with warnings.catch_warnings(record=True) as w_late:
        warnings.simplefilter("always")
        Meniscus(device="cpu", seed=0).fit_transform(X_big, materialize_clean=False)
    assert any(issubclass(x.category, UserWarning) and "fractional" in str(x.message).lower() for x in w_late)

    # 2. Strictly binary 0/1 input emits UserWarning
    X_bin = sp.csr_matrix(rng.poisson(1.0, size=(160, 80)).astype(np.float32))
    X_bin.data[:] = 1.0
    with warnings.catch_warnings(record=True) as w_bin:
        warnings.simplefilter("always")
        Meniscus(device="cpu", seed=0).fit_transform(X_bin, materialize_clean=False)
    assert any(issubclass(x.category, UserWarning) and "binary" in str(x.message).lower() for x in w_bin)


def test_same_seed_repeatability_and_no_global_determinism_mutation():
    """Verify two same-seed fits agree and never switch on PyTorch global deterministic-algorithm flags."""
    import torch
    from meniscus import Meniscus

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        rng = np.random.default_rng(11)
        N, G = 400, 180
        t = rng.integers(0, 3, size=N)
        pm = np.ones((3, G), dtype=np.float64)
        for k in range(3):
            pm[k, k * 25 : (k + 1) * 25] = 6.0
        pm /= pm.sum(1, keepdims=True)
        X = sp.csr_matrix(rng.poisson(1000.0 * pm[t]).astype(np.float32))
        o1 = Meniscus(device=dev, seed=0).fit_transform(X, materialize_clean=False)
        o2 = Meniscus(device=dev, seed=0).fit_transform(X, materialize_clean=False)
        assert torch.are_deterministic_algorithms_enabled() is False
        assert np.allclose(o1["Z"], o2["Z"], atol=1e-5)
        assert np.array_equal(o1["predicted_doublet"], o2["predicted_doublet"])
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


def test_pooled_rcg_prevalence_invariance():
    """Verify Pass-2 replicates pool (concatenate) synthetic r_joint_g rather than elementwise averaging."""
    import meniscus._doublet as mdb
    from meniscus import Meniscus

    rng = np.random.default_rng(42)
    N, G = 800, 200
    t = rng.integers(0, 4, size=N)
    pm = np.ones((4, G), dtype=np.float64)
    for k in range(4):
        pm[k, k * 20 : (k + 1) * 20] = 5.0
    pm /= pm.sum(1, keepdims=True)
    X_s = rng.poisson(900.0 * pm[t]).astype(np.float32)
    n_d = 80
    i1 = rng.integers(0, N, size=n_d)
    i2 = rng.integers(0, N, size=n_d)
    while np.any(t[i1] == t[i2]):
        m = t[i1] == t[i2]
        i2[m] = rng.integers(0, N, size=int(m.sum()))
    X_all = sp.csr_matrix(np.vstack([X_s, X_s[i1] + X_s[i2]]))

    seen_rs_lens = []
    orig_cal = mdb._calibrate_bls_in_support

    def spy_cal(ro, rs, r_post, *args, **kwargs):
        seen_rs_lens.append(len(rs))
        return orig_cal(ro, rs, r_post, *args, **kwargs)

    orig_R = mdb._PASS2_MC_REPS
    mdb._calibrate_bls_in_support = spy_cal
    try:
        mdb._PASS2_MC_REPS = 1
        seen_rs_lens.clear()
        o1 = Meniscus(device="cpu", seed=0).fit_transform(X_all, materialize_clean=False)
        n_rs_1 = seen_rs_lens[-1]

        mdb._PASS2_MC_REPS = 4
        seen_rs_lens.clear()
        o4 = Meniscus(device="cpu", seed=0).fit_transform(X_all, materialize_clean=False)
        n_rs_4 = seen_rs_lens[-1]
    finally:
        mdb._PASS2_MC_REPS = orig_R
        mdb._calibrate_bls_in_support = orig_cal

    assert n_rs_4 == 4 * n_rs_1, f"Expected pooled synthetic size {4 * n_rs_1}, got {n_rs_4}"
    pi1 = float(o1["pi_d_batch"][0])
    pi4 = float(o4["pi_d_batch"][0])
    assert pi1 > 0.05 and pi4 > 0.05
    assert abs(pi4 - pi1) / max(pi1, 1e-6) < 0.15


def test_ambient_merge_decoupled_from_singlet_weights():
    """Verify decontaminate_ambient_spike_slab_streamed passes uniform ones to merge_states_by_chi2_jsd even when doublets exist."""
    import torch
    import meniscus._ambient as mam
    from meniscus import Meniscus

    seen_weights = []
    orig_merge = mam.merge_states_by_chi2_jsd

    def spy_merge(*args, **kwargs):
        w_arg = args[3] if len(args) == 6 else args[4]
        seen_weights.append(w_arg.detach().cpu().clone())
        return orig_merge(*args, **kwargs)

    # Plant strong cross-type doublets so singlet_w genuinely contains values << 1.0 (catches coupled merge mutant!)
    rng = np.random.default_rng(13)
    N, G = 450, 160
    t = rng.integers(0, 3, size=N)
    pm = np.ones((3, G), dtype=np.float64)
    for k in range(3):
        pm[k, k * 25 : (k + 1) * 25] = 8.0
    pm /= pm.sum(1, keepdims=True)
    X_s = rng.poisson(1000.0 * pm[t]).astype(np.float32)
    n_d = 45
    i1 = rng.integers(0, N, size=n_d)
    i2 = rng.integers(0, N, size=n_d)
    while np.any(t[i1] == t[i2]):
        m = t[i1] == t[i2]
        i2[m] = rng.integers(0, N, size=int(m.sum()))
    X_all = sp.csr_matrix(np.vstack([X_s, X_s[i1] + X_s[i2]]))

    mam.merge_states_by_chi2_jsd = spy_merge
    try:
        out = Meniscus(device="cpu", seed=0).fit_transform(X_all, materialize_clean=True)
    finally:
        mam.merge_states_by_chi2_jsd = orig_merge
    assert int(out["predicted_doublet"].sum()) >= 20
    assert len(seen_weights) >= 1
    assert all(bool(torch.all(w == 1.0).item()) for w in seen_weights)
