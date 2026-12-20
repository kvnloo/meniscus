# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

`Meniscus` replaces the standard four-tool single-cell preprocessing chain — `SoupX`/`DecontX` (ambient RNA), `Scrublet`/`DoubletFinder` (doublets), `normalize_total -> log1p -> HVG -> PCA`, and `scVI`/`Harmony`/`MAGIC` (integration and denoising) — with one Negative Binomial count-physics model.

Built on row-block streamed sparse shards (under 2^31 nonzeros per shard, with backed `AnnData` support), v0.7.0 fits 1,059,210 real-density 10x cells (2.234B nonzeros, 23,036 active genes) in 558.3 s and 18.59 GB VRAM on an NVIDIA H100 80 GB GPU. Across 7 multi-batch atlases, it scores 0.7542 mean scIB (rank 1 on 7/7) in 13.05 s (36x faster than `scVI`).

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>


## Known issues (0.7.0)

- **Results depend on the random seed:** On `10x_pbmc_5p_v2` (10,548 cells), same-seed repeats (`seed = 0` vs. `0`) are nearly exact (with empty droplets: 15-NN Jaccard 0.9998, 4 of 619 doublet flips, max `|d_ambient|` **0.0023**; de novo: 0.9999, 2 of 618 flips). Changing only the random seed across 0, 1, 2, 7, and 42 shifts individual cells' ambient share by up to **0.8827** (with empty) / **0.8831** (de novo) and flips **77 (11.8%)** / **79 (12.1%)** of union doublet calls.
- **Results depend on gene (column) order:** Shuffling gene columns on `10x_pbmc_5p_v2` lowers 15-NN neighbor overlap to **0.6834** (with empty) / **0.6469** (de novo), with **56** / **78** doublet flips.
- **Structureless real-depth Poisson null rank:** On a real-depth 10,548-cell structureless Poisson null, v0.7.0 calls 0 of 10,548 doublets but returns **`K_raw = 4`** rather than `0` (on synthetic uniform/wide-depth nulls listed below, `K_raw = 0`). On multi-type PBMC 5× depth thinning, doublet probability correlates with depth (Spearman r = +0.287; low-depth quartile 4.59% vs. high-depth 7.04%).

## Why Meniscus

- **Zero tuning knobs:** PCR scaling (`phi_s`), gene weights, spectral rank (K* in 2 to 128), doublet probabilities, lineage count, ambient fractions, ridge penalties, and denoising shrinkage are estimated from raw counts.
- **Self-stopping fused block-Krylov SVD:** Single-pass normal-equation block-Krylov iteration with full Ritz recycling and GPU row expansion cuts 1.06M-cell runtime from 1006.6 s to 558.3 s and 412k-cell runtime from 339.9 s to 142.9 s, with exact multi-shard parity and matched 2e-3 tolerance on both data and null sketches.
- **Exact rank-1 null scaling & Kish Bessel:** Extrapolates the leading null depth spike by sqrt(N) scaling (preventing underestimation at large N) and applies exact unequal-depth Kish effective-sample-size denominators for conditional `phi_s` and dispersion `theta_g`.
- **Separate capture lane and batch:** `sample_key` defaults to `batch_key`, while cleanly separating physical capture channels (PCR factor, doublet simulation, ambient soup) from integration covariates in multiplexed cohorts.
- **Profile-alpha, contraction-matched doublets:** Combines 1D Newton profile-alpha 2-lineage mixture LLRs with depth-matched binomial-thinned synthetic separation inside in-support Blanchard–Lee–Scott calibration, sharply reducing homogeneous-library runaway (0/40 wide-depth NB noise seeds above 2% and 3.44% on purified CAR-T cells).
- **Exact molecule-scale ambient cleanup:** Uses `q_amb = 1 - exp(-lam_amb)` for PCR detection, gates gene detection at 0.5 effective molecules for fractional EM counts, weights slab expression by `1 - q_sil`, and reports `ambient_fraction` as `(L_raw - L_clean) / L_raw`.
- **Exact leave-one-out denoising:** Subtracts the two-step self-return diagonal `d2_i = sum_j P_1(i,j) P_1(j,i)` in streaming GPU denoising (zero self-leakage), using O(nnz) CSR diagonal removal when returning the sparse operator.
- **Cached zero-drift `transform()`:** Persists models without pickle via `save()`/`load()` and caches the IVF-Flat index, cutting warm 1k-cell queries on a 1.06M reference from 1649.4 ms to 214.0 ms. `unseen_batch=True` skips cohort recentering so single-cell-type queries never collapse to zero.

---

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

**Requirements:** Python 3.10+, `numpy`, `scipy`, `torch` (CPU or CUDA). Optional: `anndata` for `AnnData` (in-memory and backed HDF5) drop-in support.

---

## Quick Start

### 1. Drop-in `AnnData` API (In-Memory or Backed HDF5)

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

### 2. Zero-Drift Query Projection, Portable `save()`/`load()`, & Streaming GPU Denoising

```python
# Save and reload portable reference model across CPU/GPU (zero pickle):
model.save("meniscus_ref.npz")
model = Meniscus.load("meniscus_ref.npz", device="auto")

# Project unseen query cells (single cell type or new batch) onto the frozen reference:
model.transform(query_adata, copy=False)

# Streaming exact leave-one-out GPU denoising (zero N x G dense RAM allocation):
for g0, g1, mu_block in model.denoise_iter(adata, sample_key="lane", axis="genes"):
    ...  # mu_block has shape (N, g1 - g0)

# Or denoise a gene subset (or full matrix on small/medium datasets):
X_sub = model.denoise(adata, sample_key="lane", genes=["CD3D", "MS4A1", "LYZ"])
```

### 3. Direct SciPy Sparse Matrix API

```python
from meniscus import Meniscus

model = Meniscus(device="auto", seed=0)
out = model.fit_transform(X_csr, batch_idx=batch_labels, sample_idx=sample_labels, empty_profile=empty_gene_counts)
Z = out["Z"]
X_clean = out["X_clean"]
doublet_prob = out["doublet_prob"]
rho = out["ambient_fraction"]
```

---

## Benchmarks

### Independent Open Benchmark (v0.7.0, Audited)

On the independent open benchmark (`meniscus-sc==0.7.0` from PyPI, default `Meniscus(device='auto').fit_transform(...)`):

- **Wins — Held-out count prediction (molecular CV, exact matched 2,000 genes, 4/4 splits):** #1 lowest Poisson deviance on all 4 splits (`PBMC p = 0.9`: **0.4121** vs. `scVI` 0.4180, `MAGIC` 0.4399; `p = 0.5`: **0.8222** vs. `scVI` 0.8601; `Neuron p = 0.9`: **0.5226** vs. `scVI` 0.5248; `p = 0.5`: **0.9318** vs. `scVI` 0.9647), running in **1.6–3.1 s** vs. **115.3–132.7 s** for `scVI` (`MAGIC` wins `mse_sqrt_cp10k` and `gene_pearson_r`).
- **Wins — Hashtag-labeled doublets (`gse152981_pbmc_hto_dbl`, 15,831 cells, 2,529 HTO doublets):** #2 overall (AUROC **0.7591**, AUPRC **0.4809**, Brier 0.1134), behind only `Solo` (AUROC 0.7806, AUPRC 0.5231) and ahead of all 4 CPU/R tools (`scds` 0.4686, `scDblFinder` 0.4451, `Scrublet` 0.3993, `DoubletFinder` 0.3075); trails `Solo`/`scDblFinder`/`scds` on automatic-threshold `F1_auto` (0.4166 vs. 0.5569 / 0.4695 / 0.4663).
- **Wins — Empty-droplet null (5,000 droplets, NB r = 10):** **0 of 5,000 (0.00%)** false calls (`K_raw = 0`, `K* = 2`), vs. `Scrublet` 5, `DoubletFinder` 200 (fixed `nExp`), `scDblFinder` **336**, and `scds` **914**.
- **Wins — Mouse-brain multiome ambient removal (`10x_e18_mouse_brain_multiome`, `min100`):** #1 with empty droplets (**67.62%** removal / **95.55%** retention in 1.9 s; de novo 66.33% / 96.10%) ahead of `scAR` (67.61% / 89.81%), `decontX` (59.76% / 96.38%), and `SoupX` (47.73% / 97.69%).
- **Losses — Species-mixing barnyard doublets (`sc3_v3_nextgem_hgmm10k_dbl`, 11,165 cells, 497 true doublets, QC >= 5k UMI):** AUPRC **0.7151** (AUROC 0.9810, `F1_auto` 0.7131) trails all 4 CPU/R tools by **−15.6 to −26.6 pp**: `scDblFinder` 0.9808, `scds` 0.9636, `Scrublet` 0.9201, and `DoubletFinder` 0.8713 (ahead of `Solo` 0.6215).
- **Losses — Ambient removal on 4 of 5 unseen datasets (`min100` / cross-species, with higher retention):** On `sc3_v3_nextgem_hgmm10k`, Meniscus **82.22% / 82.39%** (retention **99.14% / 99.16%**) trails `scAR` (98.97% / 99.02%) and `SoupX` (91.17% / 98.63%); on `10x_pbmc_5p_v2`, **62.58% / 63.59%** (ret **97.79% / 97.76%**) trails `decontX` (74.17% / 98.14%) and `scAR` (68.77% / 92.05%); on `10x_20k_pbmc_ht_nextgem`, **61.97% / 63.20%** (ret **94.74% / 94.87%**) trails `scAR` (83.32% / 91.59%) and `decontX` (73.88% / 97.07%); on `10x_heart_10k_v3`, **56.28%** (empty, ret **98.04%**) trails `decontX` (61.31% / 99.70%). Meniscus retains more on-target counts than `scAR` (95–99% vs. 90–96%, and `scAR` does not preserve zeros on 8–26M entries). On `parse_10x_organoid` cross-platform integration, total scIB is 0.6624 vs. `scVI` 0.6723.

---


All `Meniscus` v0.7.0 results are recorded in `benchmarks/benchmark_results.json` (`v070_verified_runs`, NVIDIA H100 80 GB GPU, single seeded run per dataset except 5-seed `heart_1k_v3` and multi-seed nulls). Incumbent baselines (`SoupX`, `Scrublet`, `Scanpy`, `PCA + Harmony`, `scVI`) are fixed reference measurements in `v050_reference_baselines` on identical datasets.

*(Figures 1–3 display the v0.5.0 plates; updated v0.7.0 numerical tables are reported below.)*

### 1. Ambient RNA Decontamination — Internal Panel (4 Real 10x Datasets + 1-Type Control)

`SoupX` runs in its strongest cluster-level configuration using Leiden clusters and oracle marker-set contamination estimation. `Meniscus` uses zero manual markers or clustering parameters and runs identically with or without empty droplets.

| Dataset | Split | `SoupX` (oracle `rho`) | `Meniscus` v0.7.0 (with empty) | `Meniscus` v0.7.0 (de novo) | `phi_s` |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (1,046 cells, human/mouse) | Dev | 77.1% (99.5% ret) | **86.0%** (99.65% ret) | **85.9%** (99.63% ret) | 1.02 |
| `pbmc_10k_v3` (11,769 cells, PBMC) | Dev | 88.1% (99.3% ret) | **92.3%** (97.92% ret) | 82.2% (98.85% ret) | 1.03 |
| `hgmm_10k_v3` (11,456 cells, human/mouse) | Held-Out | 85.4% (97.9% ret) | **87.5%** (98.25% ret) | **88.3%** (98.43% ret) | 1.02 |
| `heart_1k_v3` (1,011 cells, 5-seed median) | Held-Out | **70.8%** (99.9% ret) | 69.4% [62.6–73.0%] (99.55% ret) | 70.2% [63.6–74.5%] (99.51% ret) | — |
| `HEK293T` 1-type control (496 cells) | Control | — | — | med rho = 0.00076, dbl = 9.07% | 1.03 |

### 2. Doublet Detection (All 16 Experimental Xi & Li Datasets + Homogeneous Controls)

Evaluated across all 16 real experimental ground-truth doublet datasets (demuxlet, Cell Hashing, MULTI-seq, and barnyard) against `Scrublet`.

| Split | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier |
|---|---|---:|---:|---:|---:|
| Development (8) | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — |
| Development (8) | **`Meniscus` v0.7.0** | **0.8099** | **0.5060** | **0.4890** | **0.0750** |
| Held-Out (8) | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | 0.1128 |
| Held-Out (8) | **`Meniscus` v0.7.0** | **0.8099** | **0.5764** | **0.4921** | **0.0986** |
| **All 16 Datasets** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — |
| **All 16 Datasets** | **`Meniscus` v0.7.0** | **0.8099** | **0.5412** | **0.4906** (2.08x) | **0.0868** |

Per-dataset breakdown (AUROC / AUPRC / `F1_auto`):

- **Development:** `HMEC-orig-MULTI` 0.794 / 0.510 / 0.500, `cline-ch` 0.621 / 0.418 / 0.310, `hm-6k` 0.992 / 0.746 / 0.673, `nuc-MULTI` 0.804 / 0.463 / 0.428, `pbmc-1A-dm` 0.857 / 0.405 / 0.517, `pbmc-1C-dm` 0.836 / 0.462 / 0.499, `pbmc-ch` 0.844 / 0.627 / 0.530, `pdx-MULTI` 0.732 / 0.416 / 0.455.
- **Held-Out:** `HEK-HMEC-MULTI` 0.833 / 0.527 / 0.544, `HMEC-rep-MULTI` 0.731 / 0.596 / 0.085, `J293t-dm` 0.534 / 0.228 / 0.235, `hm-12k` 0.997 / 0.961 / 0.851, `mkidney-ch` 0.726 / 0.615 / 0.443, `pbmc-1B-dm` 0.809 / 0.372 / 0.445, `pbmc-2ctrl-dm` 0.925 / 0.660 / 0.669, `pbmc-2stim-dm` 0.924 / 0.651 / 0.665.
- **Homogeneous SRA libraries (`seed=42`, raw EM counts):** Purified CAR-T (`SRX20787342`) drops from 16.5% to 3.44%, Hypothalamus Drop-seq (`SRX5779277`) from 8.4% to 0.00%, Mouse Paw Skin (`SRX18945634`) from 6.4% to 2.03%, and Skin (`SRX15182493`) from 6.0% to 5.71%.
- **Null calibration:** On wide-depth NB noise (L = 1,000, G = 800, 20 seeds each), false-doublet rates are 0/20 (max 0.00%) at sigma = 0.7 and 0/20 (max 0.00%) at sigma = 0.8 (K_raw = 0 on all 40 seeds).
- **Large & tiny nulls:** On a synthetic 60,000 x 3,000 pure Poisson null, K_raw = 0 with 0.0000% false doublets (8.00 s) (note: on the real-depth 10,548-cell Poisson null, v0.7.0 returns K_raw = 4 with 0 false doublets; see Known issues). On tiny capture lanes (10 seeds each), n = 30 has 1/10 above 20% (max 30.0%); n = 60 and n = 100 are 0/10 (max 0.0%).

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 3. Multi-Batch Latent Integration (7 Multi-Batch scIB Atlases)

Benchmarked with `scib-metrics` (60% Bio conservation + 40% Batch correction) against textbook `Scanpy` (`normalize_total(1e4) -> log1p -> HVG(2000) -> PCA(50)`, unscaled and scaled `max_value=10`), `PCA + Harmony`, and `scVI` (`n_latent=30`, GPU).

Compared with v0.6.0 (0.7550), the all-7 mean is 0.7542 (-0.0008), with `spleen_lymph_scvi` shifting from 0.7651 to 0.7534 under converged SVD (still rank 1 on all 7 atlases).

| Atlas | Split | `Scanpy` (unscaled) | `Scanpy` (scaled) | `PCA + Harmony` | `scVI` (GPU) | **`Meniscus` v0.7.0 (GPU)** |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2 batches) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (314 s) | **0.8272** (K*=9, 5.39 s) |
| `retina_scvi` (19.8k, 2 batches) | Dev | 0.5567 (1.0 s) | 0.6571 (6.5 s) | 0.7823 (6.1 s) | 0.7620 (495 s) | **0.8450** (K*=10, 7.57 s) |
| `human_pancreas` (16.4k, 9 batches, UMI+SS2) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422 s) | **0.7629** (K*=49, 17.72 s) |
| `Immune_ALL_human` (33.5k, 10 batches) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (513 s) | **0.6908** (K*=35, 17.04 s) |
| **Development Mean (4 Atlases)** | Dev | 0.5773 (3.2 s) | 0.6305 (7.1 s) | 0.7440 (5.6 s) | 0.7026 (436 s) | **0.7815** |
| `Lung_atlas_public` (32.5k, 16 batches) | Held-Out | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | 0.6372 (519 s) | **0.6459** (K*=54, 22.32 s) |
| `heart_atlas_scvi` (18.6k, 4 batches) | Held-Out | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487 s) | **0.7543** (K*=48, 9.99 s) |
| `spleen_lymph_scvi` (30.5k, 4 batches) | Held-Out | 0.5347 (2.5 s) | 0.5918 (6.8 s) | 0.7396 (6.6 s) | 0.7164 (505 s) | **0.7534** (K*=46, 11.30 s) |
| **Held-Out Mean (3 Atlases)** | Held-Out | 0.5548 (1.9 s) | 0.5948 (5.7 s) | 0.6921 (5.6 s) | 0.6873 (504 s) | **0.7179** |
| **All 7 Atlases Mean** | All 7 | 0.5676 (2.7 s) | 0.6152 (6.5 s) | 0.7217 (5.6 s) | 0.6960 (465 s) | **0.7542** (13.05 s, 36x faster than `scVI`) |

### 4. Production-Scale Stress Tests & Exact-LOO Denoising

Measured on a single NVIDIA H100 80 GB GPU (2,109 nnz/cell, 23,036 active genes, stacked copies of real `pbmc_10k_v3` density; duplicated rows naturally reach K* = 128).

| Stress Workload | Scale (N, B, nnz) | `Meniscus` v0.6.0 | **`Meniscus` v0.7.0** | Speedup |
|---|---|---|---|---:|
| Multi-batch (200 synthetic labels) | 100,000 cells, 200 batches, 211.1M nnz | 114.5 s, 4.24 GB VRAM | **83.8 s**, 4.93 GB VRAM | 1.37x |
| 412k real-density 10x | 411,915 cells, 868.9M nnz | 339.9 s, 17.06 GB VRAM | **142.9 s**, 17.10 GB VRAM | 2.38x |
| 1.06M real-density (> 2^31 nnz) | 1,059,210 cells, 2.234B nnz | 1006.6 s, 18.65 GB VRAM, 31.6 GB RSS | **558.3 s**, 18.59 GB VRAM, 40.5 GB RSS | 1.80x |
| `transform(1k)` on 1.06M ref | 1,000 query cells | 1649.4 ms (per-call rebuild) | **214.0 ms** warm (1687.4 ms cold) | 7.71x |
| Streaming GPU `denoise_iter` | 100,000 cells x 23,036 genes | 25.02 s, 1.46 GB VRAM | 28.44 s, 1.68 GB VRAM | 0.88x |

On 50% binomial-thinning denoising (all expressed genes, zero self-leakage), v0.7.0 achieves Poisson deviance 0.3380 (cell r = 0.9295, gene r = 0.1904) on `pbmc_scvi` and 0.1455 (cell r = 0.9418, gene r = 0.1671) on `heart_atlas_scvi`.

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

---

## Honest Limitations

- **Raw droplet cell calling is not included:** Unlike `CellBender` or `EmptyDrops`, `Meniscus` operates on cell-filtered count matrices (with optional raw `empty_adata` for background profiling).
- **Small-N ambient heterogeneity & untested incumbents:** On `heart_1k_v3` (1,011 cells), `Meniscus` reaches a 5-seed median of 69.4% empty / 70.2% de novo, just below oracle-cluster `SoupX` (70.8%). `CellBender`, `DecontX`, `DoubletFinder`, and `scDblFinder` are not yet in `benchmarks/benchmark_results.json`.
- **Weak-effect many-type mixtures:** In simulated weak-effect mixtures (20–30 types with 3–4x markers), the rate-scaled empirical noise curve and 1.08x parallel-analysis margin still under-select dimensions (K* = 2).
- **Separation gate & homotypic doublets:** The 5% tail floor keeps `pi_d` near or above 0.05 on low-rate libraries, and `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)` sits near `HMEC-rep-MULTI` after thinning (`F1_auto` = 0.085). Residual false calls remain on `HEK293T` (9.07%) and tiny n = 30 lanes (1/10 at 30.0%); homotypic doublets (`J293t-dm` AUROC 0.534) remain harder than heterotypic ones.
- **Latent space & RNA-only scope:** `X_meniscus` aligns raw rather than decontaminated projections to avoid artificial shifts between single-type and multi-type batches during de novo decontamination. `Meniscus` models single-cell RNA counts only.

---

<details>
<summary><strong>Fixed Constants Inventory</strong> (zero per-dataset tuning knobs; click to expand)</summary>

| Module | Constant(s) | Purpose |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60,000,000`; `read_chunk_rows = 32,768`; `max_exact = 16,000,000` (2M strided quantile subsample / `searchsorted` multinomial above 2^24) | Hardware shard tiling (constant VRAM and `int32`-safe CSR shards) and large-array PyTorch safety. |
| `_spectral.py` | `K*` in 2..128 (2-step block SVD 50, 128); 1.08x data-weighted parallel-analysis edge (exact `sqrt(N)` rank-1 scaling for axis 0, MP bulk scaling for axes >= 1); `n_draws = 3`; `n_null <= 15,000`; `median(L)` reference depth; pass-1 `theta = 10`, `th_med` in 2..50, `theta_g` in 1..1000, null `theta` in 1..500; self-stopping block-Krylov `q_min = 4` (3 for fixed K, 2 on warm expansion), `q_max = 12`, oversample 10, `tol = 2e-3`, full Ritz recycling capped at 512 cols (fallback power SVD oversample 14, min 3 / max 6 iters, tol 2e-3); symmetric null sketch (block-Krylov `q_min = 4`, `q_max = 12`, oversample 10, `tol = 2e-3` for `n_null > G`, else power SVD `r_n <= 16`, max 12 iters); `nz >= 3`, `pos < 4` fallback; `rmad >= 0.1`; `sigmoid(2.5 * (z_disp - 1.5))`; median split + q65 of `cm / v_win` & 35th-pct left-tail MAD; EB prior shrinkage `n / (n + 10)` toward `(-2.3, 0.5)` with `mu` in -5..2, `tau2` in 0.05..1.5, `alpha` in 1e-4..50, `var_est = 2 / max(s_x, 2)`; `phi_s` low-mean q25 init (`n_val >= 16`) + conditional within-cluster q25 with `s_x >= 20`, `eff_sx >= 1`, shrinkage `(df / (df + 10)) * (n_val / (n_val + 10))` | Adaptive data-weighted spectral rank, exact rank-1 null extrapolation, 3-draw Gamma–Poisson parallel null with matched solver convergence, smooth excess-dispersion weights, self-stopping fused block-Krylov SVD, Kish ESS dispersion, and PCR-factor refinement. |
| `_doublet.py` | `n_passes = 2`; `n_syn = min(2 * Nb, 40,000)`; `N_ref <= 40,000`; `n_s_eval <= 4,000`; `k_nn = clamp(round(sqrt(Nb)), 15, 60)` (or `max(3, Nb - 1)` for `Nb < 16`); `kc_sp = min(3 * k_nn, max(3, (n_ref + n_syn) // 2), n_ref + n_syn - 1)`; IVF-Flat k-NN `use_ivf_above = 50,000` (`Nq > 512`, `n_list` in 64..1024, `n_probe` in 12..32, <= 48 candidate lists); >= 0.5 effective-molecule detection threshold; Gaussian bandwidth `d_(k/2)`; Laplace pseudo-count 0.5; `dL_mad >= 0.15`, `r_mad >= 0.05`; joint scaling `0.5 * sigma_1axis` & `0.35 * sigma_1axis`; 2-lineage LLR guard `Nb >= 25`, `M_raw = clamp(round(0.5 * sqrt(Nb)), 2, 32)`, 50/50 coarse scan + 4 damped Newton steps on `alpha` in 0.05..0.95 (step clamp 0.3), `10.0 * p_bulk`, clamp 0..15; support floor `c_sup` in 0.25..1.0; 50/50 composition/joint ratio average; in-support BLS MPE (5%–50% tail grid of 60 points, `k_min >= 10`, +1 SE RST correction, `p_syn_in >= 0.05`, `pi` in 0..0.45); 0.5 call threshold; `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)`; `singlet_w >= 0.05` | Capture-channel synthetic sampling, deterministic depth-matched binomial thinning for separation, cached IVF-Flat scaling above 50k cells, local-depth + richness joint k-NN, profile-alpha 2-lineage LLR, unit-sphere separation gate, and in-support Blanchard–Lee–Scott calibration. |
| `_ambient.py` | Cached equal-weight JSD merge (`g_tot >= 5`, unequal-depth harmonic null `(df + 3 * sqrt(2 * df)) * (1/L1 + 1/L2) / 8` + 0.025 nats floor); `n_em = 6`; >= 0.5 effective-molecule detection threshold; `q_amb = 1 - exp(-lam_amb)`; `w_gene = g / (g + 15)`; `w_lin = N / (N + 10)`; `pi_sil = (r_dep / (r_dep + 1.5))^2`; `w_init = pi_sil^2`; `q_sil` depletion factor `r_dep / (r_dep + 0.5)`; `eff_th = N * min(theta, 2)` (>= 2); +1.5 log-odds prior + `0.5 * log(N + 1)` BIC; `a_bar` init +0.05; `a_mle = num / (den + 1.0)`; `w_sh = den / (den + 5.0)`; `0.85 * L` physical cap; 10 lysis-EM steps; `sigmoid(0.5 * dBIC)` empty/lysis averaging; `beta_e` ridge 5.0 toward 0.5 (in 0..1); 4 Newton steps with log-normal precision 2.0 | Unequal-depth harmonic-JSD lineage merging, molecule-scale Hurdle-NB silent-gene posterior, `(1 - q_sil)`-weighted slab profile, Gamma–Poisson cluster shrinkage, Quasi-Poisson BIC profile averaging, and per-cell MAP ambient estimation. |
| `_alignment.py` | Q98 norm clip; 3 restarts, 10 Lloyd steps; `M_al = clamp(round(N/30), 2, clamp(round(0.5 * sqrt(N)), 100, 256))`; `sigma = 0.1`; `theta_eff = 2 / max(log2(B), 1)`; `lam_b = max(1.0, 0.2 * n_b / M_al)`; `(E + 1) / (O + 1)` smoothing; 20 blocks x 4 sweeps; `n_rounds = 10` (3 pre-ambient), early stop `rel_chg < 1e-3` after round 2 | Outlier-proof k-means++ micro-states and entropy-normalized contiguous-batch block-coordinate ridge alignment. |
| `_denoising.py` | Leave-one-out self-masked k-NN `k_den = max(min(15, N - 1), min(50, round(0.35 * sqrt(N))))`; exact 2-step LOO with self-return subtraction `d2_i = sum_j P_1(i,j) P_1(j,i)` and 1-hop fallback when `L_nbr2 <= 1e-6`; bandwidth `d_(k_den // 3)` (>= 4); gene block in 16..512 (<= 64M elements); O(nnz) zero-diagonal `P_2` returned for `return_sparse_operator=True` when `N <= 100k` (`P_1` above 100k) | Exact leave-one-out two-step adaptive-manifold Empirical-Bayes count denoising with bounded streaming VRAM. |
| `model.py` | Pass-1 `K_fixed = 30`, `M_micro = clamp(round(0.5 * sqrt(N)), 2, 128)` (capped at `N // 25` in k-means); OOD `k = 15`; adaptive empty-droplet UMI ceiling `u_max = clamp(0.1 * Q_0.05(cell_UMI), 50, 500)` (default 100); non-integer warning (> 5% fractional and max < 25) | Two-pass initialization, inductive OOD distance, adaptive raw-matrix empty-droplet extraction, and count-input validation. |

</details>

---

## Citation

If you use `Meniscus` in your research, please cite:

```bibtex
@software{tarashansky2026meniscus,
  author  = {Tarashansky, Alexander},
  title   = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year    = {2026},
  version = {0.7.0},
  url     = {https://github.com/openevidence/meniscus},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
