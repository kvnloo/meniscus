# Meniscus v0.6.0

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Meniscus (`meniscus-sc`) replaces the usual four-tool preprocessing chain with one Negative Binomial count model: ambient RNA removal (SoupX, DecontX), doublet detection (Scrublet, DoubletFinder), variance transformation (`normalize_total` → `log1p` → HVG → PCA), and integration and denoising (scVI, Harmony, MAGIC).

It ranks #1 on all 7 multi-batch scIB atlases (0.7550 mean in 5.23 s, 89x faster than scVI) and scales to 1,059,210 real-density 10x cells (2.234 billion nonzeros) in 18.65 GB of VRAM on one NVIDIA H100 80 GB GPU.

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## What's new in v0.6.0

- **Past the 2^31-nonzero wall:** streamed CSR shards and backed AnnData run 1.06M cells (2.234B nnz) in 18.65 GB VRAM and 31.6 GB host RAM.
- **#1 on 7 of 7 scIB atlases:** 0.7550 mean score, 89x faster than scVI.
- **Better doublet calls:** 0.8070 AUROC and 0.0848 Brier across 16 ground-truth datasets, with false-doublet runaway on purified CAR-T cut from 51.0% to 16.5%.
- **New ergonomics:** separate `sample_key` (capture lane) and `batch_key` (integration batch), portable `save()`/`load()`, and streaming GPU `denoise_iter()`.

Full release notes are in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install meniscus-sc
```

Or install from source:

```bash
git clone https://github.com/openevidence/meniscus.git
cd meniscus
pip install -e .
```

Requires Python ≥ 3.10, `numpy`, `scipy` and `torch` (CPU or CUDA). Install `anndata` for in-memory and backed HDF5 AnnData support.

## Quick start

### AnnData (in memory or backed HDF5)

```python
import scanpy as sc
from meniscus import Meniscus

adata = sc.read_h5ad("my_counts.h5ad")                  # or backed="r" for out-of-core atlases
raw_adata = sc.read_10x_h5("raw_feature_bc_matrix.h5")  # optional, for empty droplets
adata.var_names_make_unique()
raw_adata.var_names_make_unique()

model = Meniscus(device="auto", seed=0)
model.fit_transform(
    adata,
    batch_key="donor",           # optional: integration covariate
    sample_key="lane",           # optional: physical capture lane (defaults to batch_key)
    empty_adata=raw_adata,       # optional: omit for fully de novo decontamination
    copy=False,
)

# Outputs written directly to adata (for in-memory AnnData):
#   adata.obsm["X_meniscus"]                 -> (N, K*) integrated latent space (ready for UMAP/Leiden)
#   adata.layers["meniscus_clean"]           -> sparse CSR ambient-decontaminated counts (0 -> 0)
#   adata.obs["meniscus_doublet_prob"]       -> calibrated doublet probability in [0, 1]
#   adata.obs["meniscus_predicted_doublet"]  -> boolean doublet call (prob >= 0.5)
#   adata.obs["meniscus_ambient_fraction"]   -> per-cell actual removed ambient RNA fraction
```

<details><summary>More usage: query projection, save/load, streaming denoising, SciPy input</summary>

**Query projection, save/load and streaming denoising**

```python
# Save and reload a portable reference model across CPU/GPU (no pickle):
model.save("meniscus_ref.npz")
model = Meniscus.load("meniscus_ref.npz", device="auto")

# Project unseen query cells (single cell type or new batch) onto the frozen reference:
model.transform(query_adata, copy=False)

# Streaming leave-one-out GPU denoising (no dense N x G allocation):
for g0, g1, mu_block in model.denoise_iter(adata, sample_key="lane", axis="genes"):
    ...  # mu_block has shape (N, g1 - g0)

# Or denoise a gene subset (or the full matrix on small/medium datasets):
X_sub = model.denoise(adata, sample_key="lane", genes=["CD3D", "MS4A1", "LYZ"])
```

**SciPy sparse matrices**

```python
from meniscus import Meniscus

model = Meniscus(device="auto", seed=0)
out = model.fit_transform(X_csr, batch_idx=batch_labels, sample_idx=sample_labels, empty_profile=empty_gene_counts)
Z = out["Z"]
X_clean = out["X_clean"]
doublet_prob = out["doublet_prob"]
rho = out["ambient_fraction"]
```

</details>

## Benchmarks

All v0.6.0 numbers are recorded in `benchmarks/benchmark_results.json` (NVIDIA H100 80 GB GPU). Incumbent baselines are fixed reference runs on identical datasets and preprocessing. Figures show the v0.5.0 plates; the tables below are v0.6.0.

### Ambient RNA removal

SoupX runs in its strongest cluster-level mode with Leiden clusters and oracle marker-based contamination estimates. Meniscus uses no markers or clustering settings. Cells show ambient removed (cell retention).

| Dataset | Split | SoupX (oracle) | Meniscus (with empty droplets) | Meniscus (de novo) | `phi_s` |
|---|---|---:|---:|---:|---:|
| hgmm_1k_v3 (1,046 cells, human/mouse) | Dev | 77.1% (99.5%) | **85.5%** (99.65%) | **85.4%** (99.64%) | 1.03 |
| pbmc_10k_v3 (11,769 cells) | Dev | 88.1% (99.3%) | **92.6%** (97.92%) | 82.2% (98.80%) | 1.02 |
| hgmm_10k_v3 (11,456 cells, human/mouse) | Held-out | 85.4% (97.9%) | **86.7%** (98.27%) | **87.5%** (98.44%) | 1.02 |
| heart_1k_v3 (1,011 cells, 5-seed median) | Held-out | **70.8%** (99.9%) | 65.7% [58.9–81.1%] (99.24%) | 68.3% [59.8–83.2%] (99.23%) | — |
| HEK293T one-type negative control (496 cells) | Control | — | — | median ρ = 0.00271, doublets 8.27% | 1.04 |

### Doublet detection

All 16 experimental ground-truth datasets from Xi & Li (demuxlet, Cell Hashing, MULTI-seq and barnyard), against Scrublet.

| Split | Method | AUROC | AUPRC | F1 (auto threshold) | Brier |
|---|---|---:|---:|---:|---:|
| Development (8) | Scrublet | 0.7497 | 0.4275 | 0.2038 | — |
| Development (8) | **Meniscus** | **0.8087** | **0.5068** | **0.4730** | **0.0743** |
| Held-out (8) | Scrublet | 0.7550 | 0.4741 | 0.2688 | 0.1128 |
| Held-out (8) | **Meniscus** | **0.8052** | **0.5671** | **0.4978** | **0.0953** |
| All 16 | Scrublet | 0.7524 | 0.4508 | 0.2363 | — |
| All 16 | **Meniscus** | **0.8070** | **0.5369** | **0.4854 (2.05x)** | **0.0848** |

On homogeneous real SRA libraries, false-doublet rates fall sharply from the v0.5.2 baseline: purified CAR-T 51.0% → 16.5%, neuron-rich Hypothalamus Drop-seq 28.5% → 8.4%, and Mouse Paw Skin 34.3% → 6.4%.

<details><summary>Per-dataset doublet results (AUROC / AUPRC / F1)</summary>

`phi_s` stays within 1.00–1.17 across all 16 UMI datasets.

| Development | Score | Held-out | Score |
|---|---|---|---|
| HMEC-orig-MULTI | 0.792 / 0.505 / 0.464 | HEK-HMEC-MULTI | 0.821 / 0.516 / 0.535 |
| cline-ch | 0.617 / 0.410 / 0.288 | HMEC-rep-MULTI | 0.726 / 0.588 / 0.227 |
| hm-6k | 0.992 / 0.745 / 0.673 | J293t-dm | 0.525 / 0.224 / 0.231 |
| nuc-MULTI | 0.803 / 0.448 / 0.409 | hm-12k | 0.993 / 0.915 / 0.804 |
| pbmc-1A-dm | 0.858 / 0.433 / 0.521 | mkidney-ch | 0.726 / 0.613 / 0.422 |
| pbmc-1C-dm | 0.835 / 0.482 / 0.494 | pbmc-1B-dm | 0.804 / 0.354 / 0.445 |
| pbmc-ch | 0.841 / 0.623 / 0.491 | pbmc-2ctrl-dm | 0.924 / 0.663 / 0.658 |
| pdx-MULTI | 0.732 / 0.408 / 0.443 | pbmc-2stim-dm | 0.924 / 0.664 / 0.660 |

Homogeneous SRA libraries (v0.5.2 → v0.6.0): `SRX20787342` purified CAR-T 51.0% → 16.5%; `SRX5779277` 88%-neuron Hypothalamus Drop-seq 28.5% → 8.4%; `SRX18945634` Mouse Paw Skin 34.3% → 6.4%; `SRX15182493` Skin control 9.1% → 6.0%. On wide-depth pure NB noise (L = 1,000, G = 800, 20 seeds each), 2/20 seeds show residual false doublets (up to 9.80%) at σ = 0.7, and 3/20 (up to 13.40%) at σ = 0.8.

</details>

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### Multi-batch integration (#1 on 7 of 7 scIB atlases)

Scored with `scib-metrics` (60% bio conservation + 40% batch correction) against textbook Scanpy (`normalize_total(1e4)` → `log1p` → `HVG(2000)` → `PCA(50)`, unscaled and scaled `max_value=10`), PCA + Harmony, and scVI (`n_latent=30`, GPU). Cells show score (time).

| Atlas | Split | Scanpy (unscaled) | Scanpy (scaled) | PCA + Harmony | scVI (GPU) | **Meniscus (GPU)** |
|---|---|---:|---:|---:|---:|---:|
| pbmc_scvi (12.0k, 2 batches) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (314 s) | **0.8233** (K\*=10, 2.37 s) |
| retina_scvi (19.8k, 2 batches) | Dev | 0.5567 (1.0 s) | 0.6571 (6.5 s) | 0.7823 (6.1 s) | 0.7620 (495 s) | **0.8448** (K\*=10, 2.87 s) |
| human_pancreas (16.4k, 9 batches, UMI+SS2) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422 s) | **0.7586** (K\*=52, 6.63 s) |
| Immune_ALL_human (33.5k, 10 batches) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (513 s) | **0.6863** (K\*=37, 6.54 s) |
| Lung_atlas_public (32.5k, 16 batches) | Held-out | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | 0.6372 (519 s) | **0.6519** (K\*=66, 8.13 s) |
| heart_atlas_scvi (18.6k, 4 batches) | Held-out | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487 s) | **0.7551** (K\*=79, 4.46 s) |
| spleen_lymph_scvi (30.5k, 4 batches) | Held-out | 0.5347 (2.5 s) | 0.5918 (6.8 s) | 0.7396 (6.6 s) | 0.7164 (505 s) | **0.7651** (K\*=49, 5.62 s) |
| **Dev mean (4)** | Dev | 0.5773 (3.2 s) | 0.6305 (7.1 s) | 0.7440 (5.6 s) | 0.7026 (436 s) | **0.7783** |
| **Held-out mean (3)** | Held-out | 0.5548 (1.9 s) | 0.5948 (5.7 s) | 0.6921 (5.6 s) | 0.6873 (504 s) | **0.7240** |
| **All 7 mean** | All | 0.5676 (2.7 s) | 0.6152 (6.5 s) | 0.7217 (5.6 s) | 0.6960 (465 s) | **0.7550** (5.23 s) |

### Scale

One NVIDIA H100 80 GB GPU; stacked copies of real `pbmc_10k_v3` density (2,109 nnz per cell, 23,036 active genes), so duplicated rows reach K\* = 128.

| Workload | Scale | v0.5.0 | **v0.6.0** |
|---|---|---|---|
| 200 synthetic batches | 100,000 cells, 211.0M nnz | Untested | **114.5 s, 4.24 GB VRAM**, K\* = 128 |
| 412k real-density 10x | 411,915 cells, 868.9M nnz | 59.1 s (K\* = 50), 45.40 GB VRAM | 339.9 s (K\* = 128), **17.06 GB VRAM (2.7x less)** |
| 1.06M real-density, past 2^31 nnz | 1,059,210 cells, 2.234B nnz | Exceeds 80 GB VRAM and the `int32` CSR limit | **1006.6 s, 18.65 GB VRAM, 31.6 GB host RAM**; `transform` of 1k cells 1649.4 ms |
| Streaming GPU `denoise_iter` | 100,000 cells × 23,036 genes | Dense N × G allocation | **25.02 s, 1.46 GB VRAM** |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

## How it works

1. **Streamed count physics:** sparse row-block shards (each under 2^31 nonzeros) with `float64` accumulators, for in-memory CSR or backed AnnData.
2. **Adaptive rank:** an Anscombe–Bartlett NB transform and a data-weighted Gamma–Poisson parallel-analysis null choose K\* in [2, 128].
3. **One molecule scale:** a per-channel PCR factor `phi_s` keeps UMI protocols near 1.00–1.17 and puts Smart-seq2 reads on the same scale.
4. **Doublets:** an in-support Blanchard–Lee–Scott mixture-proportion estimator over library-size excess, gene richness and a 2-lineage likelihood ratio.
5. **Ambient RNA:** Hurdle-NB decontamination with or without empty droplets, reporting the actual removed UMI fraction per cell.
6. **Integration and denoising:** separate capture lane (`sample_key`) and batch (`batch_key`), zero-drift `transform()`, and leave-one-out GPU denoising.

<details><summary>Model details</summary>

- **Zero tuning knobs:** per-sample molecule scaling (`phi_s`), gene weights, spectral dimension (K\* in [2, 128]), doublet probabilities, lineage granularity, removed ambient fraction (`rho_i`), batch-alignment ridge penalties and denoising shrinkage are all estimated from the raw counts.
- **Streaming:** CSR shards under 60M nonzeros with `float64` accumulators and O(nnz) sample grouping avoid `int32` pointer overflow, `float32` count saturation at 2^24, and O(B × nnz) multi-donor scans.
- **Rank null:** the Anscombe–Bartlett NB transform maps 0 to 0, with noise baseline `v_noise(cm) = cm / (a + b * cm)`. A 3-draw Gamma–Poisson parallel-analysis null reuses the data's own column weights, and stops near the true rank on pure noise and on 3–12 type populations.
- **PCR factor:** `phi_s ≥ 1.0` per capture channel, from low-mean Fano initialization plus within-cluster Bessel-corrected refinement.
- **Doublets:** combines local library-size excess, coupon-collector gene richness (counted at ≥ 0.5 molecules, robust to fractional multi-mapping counts) and a 2-lineage Poisson likelihood ratio inside the Blanchard–Lee–Scott (2010) / Ramaswamy–Scott–Tewari (2016) estimator `pi_bls = min_t (P_obs(r >= t) + SE) / P_{syn|in}(r >= t)`, gated by unit-sphere separation `sep_sp` with `n_syn = min(2 * Nb, 40_000)`. This cut homogeneous-lineage runaway (51.0% → 16.5% on purified CAR-T, 28.5% → 8.4% on neuron-dominated Drop-seq).
- **Ambient RNA:** merges micro-states by JSD excess above the unequal-depth harmonic null `(df + 3 * sqrt(2 * df)) * (1/L1 + 1/L2) / 8`, pairs Poisson–Jensen detection (`1 - exp(-phi_s * lam_amb)`) with count likelihoods, averages empty-droplet and lysis profiles by Quasi-Poisson BIC, and reports `ambient_fraction` as `(L_raw - L_clean) / L_raw`.
- **Projection and denoising:** `transform()` projects onto the frozen basis (IVF-Flat k-NN above 50k cells); `save()`/`load()` use `allow_pickle=False`; `denoise_iter()` streams `P_1 @ (P_1 @ X_g)` in < 1.5 GB VRAM without materializing a dense (N, G) matrix or `P_2`.

</details>

## Limitations

- No raw-droplet cell calling: Meniscus expects cell-filtered matrices, unlike CellBender or EmptyDrops.
- On small heart_1k_v3, ambient removal (65.7% / 68.3%) trails oracle SoupX (70.8%); CellBender, DecontX, DoubletFinder and scDblFinder are not yet benchmarked.
- Rank selection can under-select (down to K\* = 2) on weak-effect 20–30 type mixtures, and reach the 128 cap on very heterogeneous raw libraries.
- Homotypic doublets stay hard (J293t-dm AUROC 0.525), and homogeneous libraries keep some false doublets (HEK293T 8.27%).
- RNA counts only: no native ADT protein, ATAC or spatial modelling yet.

<details><summary>Full limitations</summary>

1. **No raw droplet cell calling:** unlike CellBender or EmptyDrops, Meniscus works on cell-filtered matrices (with optional raw `empty_adata` for background profiling) rather than calling cells from raw barcodes.
2. **Small-N ambient heterogeneity and untested incumbents:** on heart_1k_v3 (1,011 cells), Meniscus reaches a 5-seed median of 65.7% (empty) and 68.3% (de novo) at 99.24% / 99.23% retention, below oracle-cluster SoupX (70.8%). CellBender, DecontX, DoubletFinder and scDblFinder are not yet in `benchmarks/benchmark_results.json`.
3. **Rank stopping:** the parallel-analysis null stops near the true rank on pure noise and 3–12 type populations. In weak-effect 20–30 type mixtures (3–4x markers, each type < 5% of cells), the smooth gene weights and 1.08x margin can under-select (down to K\* = 2). Very heterogeneous raw SRA libraries such as whole skin can still reach `K_max = 128`.
4. **Doublet gate and homotypic doublets:** the 5% tail floor in `_calibrate_bls_in_support` keeps `pi_d ≥ ~0.05` on low-rate datasets (~0.06–0.20 across the 16 datasets). The smooth gate `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)` sits near HMEC-rep-MULTI (F1 0.227, seed-sensitive). Residual false doublets remain on homogeneous libraries (HEK293T 8.27%; purified CAR-T `SRX20787342` ~11–17% across seeds) and some wide-depth NB noise seeds (2/20 up to 9.80% at σ = 0.7, 3/20 up to 13.40% at σ = 0.8). Homotypic doublets (J293t-dm AUROC 0.525, cline-ch 0.617) are harder than heterotypic ones.
5. **Shard throughput, `transform()` overhead and scope:** streaming above 60M nonzeros bounds VRAM (17.06 GB at 412k, 18.65 GB at 1.06M / 2.234B nnz) at the cost of extra streaming time; for N ≥ 100k denoising, use `denoise_iter(..., axis="genes")` or `genes=[...]`. On 1.06M-cell references, `transform` of 1k cells rebuilds the IVF partition per call (1649.4 ms). Meniscus models RNA counts only, not ADT, ATAC or spatial coordinates.

</details>

<details><summary>Fixed internal constants</summary>

Meniscus has zero per-dataset tuning knobs. Every fixed constant in `src/meniscus/`:

| Module | Constants | Purpose |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60,000,000` (< 2^31); `read_chunk_rows = 32,768`; `max_exact = 16,000,000` (2M strided quantile subsample / `searchsorted` multinomial above 2^24) | Constant-VRAM, `int32`-safe shards and > 16.78M-cell safety |
| `_spectral.py` | K\* in [2, 128] (2-step adaptive block SVD `[50, 128]`); 1.08x data-weighted parallel-analysis edge (`Sn[0]` axis 0, `Sn[1]` axes k ≥ 1); `n_draws = 3`; `n_null <= 15,000`; `median(L)` reference depth `L_ref`; pass-1 `theta = 10`, `th_med in [2, 50]`, `theta_g in [1, 1000]`, null `theta in [1, 500]`; +14 oversampling; power iterations (min 3, max 6, tol `2e-3`); `nz >= 3`, `pos < 4` fallback; `rmad >= 0.1`; `sigmoid(2.5 * (z_disp - 1.5))`; median split + q65 of `cm / v_win` and 35th-percentile left-tail MAD; EB prior shrinkage `n / (n + 10)` toward `(-2.3, 0.5)` with `mu in [-5, 2]`, `tau2 in [0.05, 1.5]`, `alpha in [1e-4, 50]`, `var_est = 2 / max(s_x, 2)`; `phi_s` low-mean q25 init (`n_val >= 16`) + within-cluster q25 with `s_x >= 20` and shrinkage `(df / (df + 10)) * (n_val / (n_val + 10))`; null sketch rank 4 | Adaptive rank, NB parallel null, dispersion weights and PCR-factor refinement |
| `_doublet.py` | `n_passes = 2`; `n_syn = min(2 * Nb, 40,000)`; `N_ref <= 40,000`; `n_s_eval <= 4,000`; `k_nn = clamp(round(sqrt(Nb)), 15, 60)` (or `max(3, Nb - 1)` for `Nb < 16`); `kc_sp = min(3 * k_nn, max(3, (n_ref + n_syn) // 2), n_ref + n_syn - 1)`; IVF-Flat above `use_ivf_above = 50,000` (`Nq > 512`, `n_list in [64, 1024]`, `n_probe in [12, 32]`, ≤ 48 candidate lists); ≥ 0.5-molecule detection threshold; bandwidth `d_{k/2}`; Laplace pseudo-count 0.5; `dL_mad >= 0.15`, `r_mad >= 0.05`; joint scaling `0.5 * sigma_1axis` and `0.35 * sigma_1axis`; 2-lineage LLR guard `Nb >= 25`, `M_raw = clamp(round(0.5 * sqrt(Nb)), 2, 32)`, 50/50 mixture, `10.0 * p_bulk`, clamp `[0, 15]`; support floor `c_sup in [0.25, 1.0]`; 50/50 composition/joint average; BLS estimator (5%–50% tail grid of 60 points, `k_min >= 10`, +1 SE bias correction, `p_syn_in >= 0.05`, `pi in [0, 0.45]`); 0.5 call threshold; `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)`; `singlet_w >= 0.05` | Synthetic droplets, k-NN scaling, richness scoring, LLR, separation gate and mixture-proportion calibration |
| `_ambient.py` | JSD merge (`g_tot >= 5`, harmonic null + 0.025-nat floor); `n_em = 6`; `w_gene = g / (g + 15)`; `w_lin = N / (N + 10)`; `pi_sil = (r_dep / (r_dep + 1.5))^2`; `w_init = pi_sil^2`; depletion factor `r_dep / (r_dep + 0.5)`; `eff_th = N * min(theta, 2)` (≥ 2); +1.5 log-odds prior + `0.5 * log(N + 1)` BIC; `a_bar` init +0.05; `a_mle = num / (den + 1.0)`; `w_sh = den / (den + 5.0)`; `0.85 * L` cap; 10 lysis-EM steps; `sigmoid(0.5 * dBIC)` averaging; `beta_e` ridge 5.0 toward 0.5 (in [0, 1]) with `obs/(obs+1) * mass/(mass+1e-3)` and `log_a_emp` floor 0.5; 4 Newton steps with log-normal precision 2.0 | Lineage merging, silent-gene posterior, cluster shrinkage, profile averaging and per-cell MAP ambient estimates |
| `_alignment.py` | Q98 norm clip; `n_restarts = 3`, 10 Lloyd steps; `M_al = clamp(round(N/30), 2, clamp(round(0.5 * sqrt(N)), 100, 256))`; `sigma = 0.1`; `theta_eff = 2 / max(log2(B), 1)`; `lam_b = max(1.0, 0.2 * n_b / M_al)`; `(E + 1) / (O + 1)` smoothing; 20 blocks × 4 sweeps; `n_rounds = 10` (3 before ambient), early stop `rel_chg < 1e-3` after round 2 | Outlier-proof micro-states and batch ridge alignment |
| `_denoising.py` | `k_den = max(min(15, N - 1), min(50, round(0.35 * sqrt(N))))`; 2-step `P_1 @ (P_1 @ X_g)` with bandwidth `d_{k_den // 3}` (≥ 4); gene block in [16, 512] (≤ 64M elements); `P_2` returned for `return_sparse_operator=True` when N ≤ 100k (`P_1` above) | Leave-one-out two-step denoising with bounded VRAM |
| `model.py` | Pass-1 `K_fixed = 30`, `M_micro = clamp(round(0.5 * sqrt(N)), 2, 128)` (capped at `N // 25`); OOD k = 15; empty-droplet ceiling `u_max = clamp(0.1 * Q_0.05(cell_UMI), 50, 500)` (default 100); non-integer warning (> 5% fractional and max < 25) | Initialization, OOD distance, empty-droplet extraction and input checks |

</details>

## Citation

If you use Meniscus in your research, please cite:

```bibtex
@software{tarashansky2026meniscus,
  author  = {Tarashansky, Alexander},
  title   = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/openevidence/meniscus},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
