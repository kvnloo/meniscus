# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

`Meniscus` replaces the fragmented four-tool single-cell preprocessing chain — `SoupX`/`DecontX` (ambient RNA decontamination), `Scrublet`/`DoubletFinder` (doublet detection), `normalize_total -> log1p -> HVG -> PCA` (heuristic variance transformation), and `scVI`/`Harmony`/`MAGIC` (latent integration and count denoising) — with **one unified Negative Binomial count-physics model** built on row-block streamed sparse shards (`< 2^31` nonzeros per shard, out-of-core backed `AnnData` support) that scales past **`1,059,210` real-density 10x cells (`2.234 billion` nonzeros, 23,036 active genes) in `18.65 GB VRAM` (`31.6 GB` host RSS)** on a single NVIDIA H100 80 GB GPU while leading every benchmarked incumbent across all 7 multi-batch scIB atlases (`#1` on `7/7`, **`0.7550`** mean in **`5.23 s`**, **`89x`** faster than `scVI`).

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## Why Meniscus

1. **Zero tuning knobs (fixed dimensionless constants documented openly below):** Every dataset-dependent choice — per-sample molecule scaling (`phi_s`), gene weighting, adaptive spectral dimension (`K* in [2, 128]`), doublet scores and calibrated probabilities (`P(doublet)`), lineage granularity, true removed ambient fraction (`rho_i`), batch-alignment ridge penalties, and leave-one-out denoising shrinkage — is estimated directly from raw count data rather than tuned per dataset.
2. **Row-block streamed sparse count physics (`O(nnz)`, `> 2^31`-nnz safe):** Streams `< 60M`-nonzero CSR shards (supporting both in-memory SciPy CSR and backed `AnnData` HDF5 matrices) with `float64` count accumulators and contiguous `O(nnz)` sample/batch grouping — eliminating `int32` CSR pointer overflow, `float32` `2^24` count saturation, and `O(B * nnz)` multi-donor scans. Uses the Anscombe–Bartlett Negative Binomial VST (`0 -> 0` identically), concave noise baseline `v_noise(cm) = cm / (a + b * cm)`, and a **data-weighted 3-draw exact Gamma–Poisson NB parallel-analysis null** (applying the data's own column weights `wiener_data` to every null draw, which stops near the true rank on pure noise and moderate-to-strong structured populations `[3–12 types]`; see Honest Limitations #3 for weak-effect 20–30 type mixtures and high-heterogeneity raw libraries).
3. **Protocol-agnostic representation with unconditional conditional `phi_s`:** Estimates per-capture-channel PCR amplification (`phi_s >= 1.0`) via low-mean Fano initialization followed by unconditional within-cluster occupied-strata Bessel-corrected Fano refinement, keeping UMI protocols tightly at `phi_s ~ 1.00–1.17` while unifying full-length Smart-seq2/Fluidigm read counts onto one common molecule scale.
4. **Separate physical capture channel (`sample_key`) vs integration batch (`batch_key`):** Defaults `sample_key = batch_key` when omitted, while cleanly separating physical microfluidic lanes (PCR factor, doublet simulation, ambient soup) from donor/study integration covariates in multiplexed or cell-hashed cohorts.
5. **In-support Blanchard–Lee–Scott PU doublet detection (zero `K_raw` skip, single continuous estimator):** Combines local neighborhood library-size excess, coupon-collector gene-detection richness (counted at the physical `>= 0.5`-molecule threshold for robustness to fractional multi-mapping EM counts), and a positive 2-lineage Poisson mixture log-likelihood ratio inside an in-support Blanchard–Lee–Scott (2010) / Ramaswamy–Scott–Tewari (2016) mixture-proportion estimator (`pi_bls = min_t (P_obs(r >= t) + SE) / P_{syn|in}(r >= t)`), gated smoothly by rank-aware `float64` unit-sphere separation `sep_sp` with `2:1` small-batch synthetic ratios (`n_syn = min(2 * Nb, 40_000)`), eliminating severe homogeneous-lineage runaway (e.g., `51.0% -> 16.5%` on purified CAR-T and `28.5% -> 8.4%` on neuron-dominated Drop-seq).
6. **Unequal-depth harmonic-JSD Hurdle-NB ambient decontamination:** Merges micro-states via cached `O(M^2 * G)` pairwise JSD excess above the unequal-depth harmonic null `(df + 3 * sqrt(2 * df)) * (1/L1 + 1/L2) / 8`, pairs raw-count Poisson–Jensen binary detection (`1 - exp(-phi_s * lam_amb)`) with `q_amb^2 * ll_cnt`, averages empty-droplet (with adaptive empty-droplet UMI ceiling) and lysis profiles via Quasi-Poisson BIC, and reports `ambient_fraction` directly as the actual removed UMI fraction `(L_raw - L_clean) / L_raw`.
7. **Zero-drift `transform()`, portable `save()`/`load()`, and lazy GPU streaming `denoise_iter()`:** Projects new batches or single-cell-type queries onto the frozen basis (with IVF-Flat centroid-partitioned k-NN above `50k` cells), persists models cleanly with `allow_pickle=False` across CPU/GPU, and streams leave-one-out two-step GPU denoising (`P_1 @ (P_1 @ X_g)`) in `< 1.5 GB VRAM` without ever materializing dense `(N, G)` or `P_2 = P_1 @ P_1`.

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

**Requirements:** Python `>= 3.10`, `numpy`, `scipy`, `torch` (CPU or CUDA). Optional: `anndata` for `AnnData` (in-memory and backed HDF5) drop-in support.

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

# Streaming leave-one-out GPU denoising (zero N x G dense RAM allocation):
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

All `Meniscus` v0.6.0 numbers below are recorded in `benchmarks/benchmark_results.json` (`v060_verified_runs`, NVIDIA H100 80 GB GPU); incumbent baselines (`SoupX`, `Scrublet`, `Scanpy`, `PCA + Harmony`, `scVI`, `MAGIC-style`) are fixed reference measurements in `v050_reference_baselines` on the identical datasets and preprocessing definitions. *(Note: Figures 1–3 depict the v0.5.0 plates; updated v0.6.0 numerical tables are below.)*

### 1. Ambient RNA Decontamination (4 Real 10x Datasets + 1-Type Control)

`SoupX` is run in its strongest cluster-level configuration using Leiden clusters and oracle marker-set contamination estimation; `Meniscus` uses zero manual markers or clustering parameters and runs identically with or without empty droplets.

| Dataset | Split | `SoupX` (cluster-level, oracle `rho`) | `Meniscus` v0.6.0 (with empty) | `Meniscus` v0.6.0 (de novo) | `phi_s` |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (1,046 cells, human/mouse) | Dev | 77.1% (99.5% ret) | **85.5%** (99.65% ret) | **85.4%** (99.64% ret) | 1.03 |
| `pbmc_10k_v3` (11,769 cells, PBMC) | Dev | 88.1% (99.3% ret) | **92.6%** (97.92% ret) | 82.2% (98.80% ret) | 1.02 |
| `hgmm_10k_v3` (11,456 cells, human/mouse) | Held-Out | 85.4% (97.9% ret) | **86.7%** (98.27% ret) | **87.5%** (98.44% ret) | 1.02 |
| `heart_1k_v3` (1,011 cells, 5-seed median) | Held-Out | **70.8%** (99.9% ret) | 65.7% `[58.9–81.1%]` (99.24% ret) | 68.3% `[59.8–83.2%]` (99.23% ret) | — |
| `HEK293T` 1-type negative control (496 cells) | Control | — | — | **`med rho = 0.00271`**, `dbl = 8.27%` | 1.04 |

### 2. Doublet Detection (All 16 Experimental Xi & Li Datasets + Real-World Homogeneous SRA Libraries)

Evaluated across all 16 real experimental ground-truth doublet datasets (demuxlet, Cell Hashing, MULTI-seq, and barnyard) against `Scrublet`.

| Split | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier |
|---|---|---:|---:|---:|---:|
| **Development (8)** | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — |
| **Development (8)** | **`Meniscus` v0.6.0** | **0.8087** | **0.5068** | **0.4730** | **0.0743** |
| **Held-Out (8)** | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | 0.1128 |
| **Held-Out (8)** | **`Meniscus` v0.6.0** | **0.8052** | **0.5671** | **0.4978** | **0.0953** |
| **All 16 Datasets** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — |
| **All 16 Datasets** | **`Meniscus` v0.6.0** | **0.8070** | **0.5369** | **0.4854 (`2.05x`)** | **0.0848** |

Per-dataset breakdown (`AUROC / AUPRC / F1_auto`, `phi_s` in `1.00–1.17` across all 16 UMI datasets):
- **Development:** `HMEC-orig-MULTI` `0.792 / 0.505 / 0.464`, `cline-ch` `0.617 / 0.410 / 0.288`, `hm-6k` `0.992 / 0.745 / 0.673`, `nuc-MULTI` `0.803 / 0.448 / 0.409`, `pbmc-1A-dm` `0.858 / 0.433 / 0.521`, `pbmc-1C-dm` `0.835 / 0.482 / 0.494`, `pbmc-ch` `0.841 / 0.623 / 0.491`, `pdx-MULTI` `0.732 / 0.408 / 0.443`.
- **Held-Out:** `HEK-HMEC-MULTI` `0.821 / 0.516 / 0.535`, `HMEC-rep-MULTI` `0.726 / 0.588 / 0.227`, `J293t-dm` `0.525 / 0.224 / 0.231`, `hm-12k` `0.993 / 0.915 / 0.804`, `mkidney-ch` `0.726 / 0.613 / 0.422`, `pbmc-1B-dm` `0.804 / 0.354 / 0.445`, `pbmc-2ctrl-dm` `0.924 / 0.663 / 0.658`, `pbmc-2stim-dm` `0.924 / 0.664 / 0.660`.
- **Homogeneous / wide-depth real-world SRA & noise stress checks (`v052_sra_reproducer_baseline` vs `v060_verified_runs`):** In-support BLS MPE with `>= 0.5`-molecule gene richness substantially curbs homogeneous-lineage doublet inflation across raw EM-quantified SRA libraries (`SRX20787342` purified CAR-T: `51.0% -> 16.5%`; `SRX5779277` 88%-neuron Hypothalamus Drop-seq: `28.5% -> 8.4%`; `SRX18945634` Mouse Paw Skin: `34.3% -> 6.4%`; `SRX15182493` Skin control: `9.1% -> 6.0%`) and keeps unseen wide-depth pure NB noise (`L = 1,000, G = 800`, 20 seeds each) to `2/20` (max `9.80%`) at `sigma = 0.7` and `3/20` (max `13.40%`) at `sigma = 0.8`.

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 3. Multi-Batch Latent Integration (7 Multi-Batch scIB Atlases — `#1` on 7 of 7)

Benchmarked with `scib-metrics` (60% Bio conservation + 40% Batch correction) against textbook `Scanpy` (`normalize_total(1e4) -> log1p -> HVG(2000) -> PCA(50)`, both unscaled and scaled `max_value=10`), `PCA + Harmony`, and `scVI` (`n_latent=30`, GPU).

| Atlas | Split | `Scanpy` (unscaled) | `Scanpy` (scaled) | `PCA + Harmony` | `scVI` (GPU) | **`Meniscus` v0.6.0 (GPU)** |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2 batches) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (314 s) | **0.8233** (`K*=10`, 2.37 s) |
| `retina_scvi` (19.8k, 2 batches) | Dev | 0.5567 (1.0 s) | 0.6571 (6.5 s) | 0.7823 (6.1 s) | 0.7620 (495 s) | **0.8448** (`K*=10`, 2.87 s) |
| `human_pancreas` (16.4k, 9 batches, UMI+SS2) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422 s) | **0.7586** (`K*=52`, 6.63 s) |
| `Immune_ALL_human` (33.5k, 10 batches) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (513 s) | **0.6863** (`K*=37`, 6.54 s) |
| **Development Mean (4 Atlases)** | **Dev** | **0.5773** (3.2 s) | **0.6305** (7.1 s) | **0.7440** (5.6 s) | **0.7026** (436 s) | **0.7783** |
| `Lung_atlas_public` (32.5k, 16 batches) | Held-Out | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | 0.6372 (519 s) | **0.6519** (`K*=66`, 8.13 s) |
| `heart_atlas_scvi` (18.6k, 4 batches) | Held-Out | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487 s) | **0.7551** (`K*=79`, 4.46 s) |
| `spleen_lymph_scvi` (30.5k, 4 batches) | Held-Out | 0.5347 (2.5 s) | 0.5918 (6.8 s) | 0.7396 (6.6 s) | 0.7164 (505 s) | **0.7651** (`K*=49`, 5.62 s) |
| **Held-Out Mean (3 Atlases)** | **Held-Out** | **0.5548** (1.9 s) | **0.5948** (5.7 s) | **0.6921** (5.6 s) | **0.6873** (504 s) | **0.7240** |
| **All 7 Atlases Mean** | **All 7** | **0.5676** (2.7 s) | **0.6152** (6.5 s) | **0.7217** (5.6 s) | **0.6960** (465 s) | **0.7550** (5.23 s, **`89x` faster than `scVI`**) |

### 4. Production-Scale Stress Tests (`> 2^31` Nonzeros, `B = 200` Synthetic Batches, Streaming GPU Denoising)

Measured on a single NVIDIA H100 80 GB GPU (`2,109 nnz/cell`, 23,036 active genes, stacked copies of real `pbmc_10k_v3` density; duplicated rows naturally reach `K* = 128`):

| Stress Workload | Scale (`N`, `B`, `nnz`) | Prior Single-Shard Architecture (v0.5.0) | **`Meniscus` v0.6.0** |
|---|---|---|---|
| **Multi-batch (`B = 200` synthetic labels)** | `100,000` cells, `200` synthetic batches, `211.0M` nnz | Untested (`O(B * nnz)` ~13 scans/batch) | **`114.5 s`**, **`4.24 GB VRAM`**, `K* = 128` |
| **412k real-density 10x** | `411,915` cells, `868.9M` nnz | `59.1 s` (`K* = 50`), `45.40 GB VRAM` | `339.9 s` (`K* = 128`), **`17.06 GB VRAM` (`2.7x` less VRAM)** |
| **1.06M real-density (`> 2^31` nnz!)** | `1,059,210` cells, **`2.234B` nnz** (`+86.8M` past `int32` max) | Exceeds 80 GB VRAM (`56 B/nnz`) & `int32` CSR pointer limit (`2^31 - 1`) | **`1006.6 s`**, **`18.65 GB VRAM`**, **`31.6 GB` Host RSS**, `K* = 128`, `transform(1k) = 1649.4 ms` |
| **Streaming GPU `denoise_iter`** | `100,000` cells × `23,036` genes (`2.3B` entries) | Dense `(N, G)` allocation + CPU `P_2` | **`25.02 s`**, **`1.46 GB VRAM`** (zero dense `N x G` allocation!) |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

---

## Fixed Constants Audit

`Meniscus` exposes zero per-dataset tuning knobs while retaining fixed dimensionless mathematical, statistical, and computational-scaling constants. Every fixed constant in `src/meniscus/` is documented openly here:

| Module | Constant(s) | Purpose |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60,000,000` (`< 2^31`); `read_chunk_rows = 32,768`; `max_exact = 16,000,000` (`2M` strided quantile subsample / `searchsorted` multinomial above `2^24`) | Hardware shard tiling (constant VRAM & `int32`-safe CSR shards) and `> 16.78M`-cell PyTorch safety. |
| `_spectral.py` | `K* in [2, 128]` (2-step adaptive block SVD `[50, 128]`); `1.08x` data-weighted parallel-analysis edge (`Sn[0]` axis 0, `Sn[1]` axes `k >= 1`); `n_draws = 3`; `n_null <= 15,000`; `median(L)` reference depth `L_ref`; pass-1 `theta = 10`, `th_med in [2, 50]`, `theta_g in [1, 1000]`, null `theta in [1, 500]`; `+14` oversampling; symmetric convergence-stopped power iters (`min 3, max 6, tol 2e-3` on leading non-oversampled SVs); `nz >= 3`, `pos < 4` fallback; `rmad >= 0.1`; `sigmoid(2.5 * (z_disp - 1.5))`; median split + `q65` of `cm / v_win` & `35th`-pct left-tail MAD; EB prior shrinkage `n / (n + 10)` toward `(-2.3, 0.5)` with `mu in [-5, 2]`, `tau2 in [0.05, 1.5]`, `alpha in [1e-4, 50]`, `var_est = 2 / max(s_x, 2)`; `phi_s` low-mean `q25` init (`n_val >= 16` guard) + conditional within-cluster `q25` with `s_x >= 20` & shrinkage `(df / (df + 10)) * (n_val / (n_val + 10))`; null sketch rank `4` | Adaptive data-weighted spectral rank, 3-draw exact Gamma–Poisson NB parallel null, smooth continuous excess-dispersion weights, conditional EB dispersion, and unconditional PCR-factor refinement. |
| `_doublet.py` | `n_passes = 2`; `n_syn = min(2 * Nb, 40,000)`; `N_ref <= 40,000`; `n_s_eval <= 4,000`; `k_nn = clamp(round(sqrt(Nb)), 15, 60)` (or `max(3, Nb - 1)` for `Nb < 16`); `kc_sp = min(3 * k_nn, max(3, (n_ref + n_syn) // 2), n_ref + n_syn - 1)`; IVF-Flat k-NN runtime switch `use_ivf_above = 50,000` (`Nq > 512`, `n_list in [64, 1024]`, `n_probe in [12, 32]`, `<= 48` candidate lists); `>= 0.5` effective-molecule gene detection threshold; Gaussian bandwidth `d_{k/2}`; Laplace pseudo-count `0.5`; `dL_mad >= 0.15`, `r_mad >= 0.05`; joint scaling `0.5 * sigma_1axis` & `0.35 * sigma_1axis`; 2-lineage LLR guard `Nb >= 25`, `M_raw = clamp(round(0.5 * sqrt(Nb)), 2, 32)`, `50/50` mixture, `10.0 * p_bulk`, clamp `[0, 15]`; support floor `c_sup in [0.25, 1.0]`; `50/50` composition/joint ratio average; single-estimator in-support BLS MPE (`5%–50%` tail grid of `60` points, `k_min >= 10`, `+1 SE` RST bias correction, `p_syn_in >= 0.05`, `pi in [0, 0.45]`); `0.5` call threshold; `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)`; `singlet_w >= 0.05` | Capture-channel synthetic droplet sampling, IVF-Flat scaling above 50k cells, local-depth + molecule-threshold richness joint k-NN, 2-lineage LLR, scale-invariant unit-sphere separation gate, and single-estimator in-support Blanchard–Lee–Scott mixture-proportion calibration. |
| `_ambient.py` | Cached equal-weight JSD merge (`g_tot >= 5`, unequal-depth harmonic null `(df + 3 * sqrt(2 * df)) * (1/L1 + 1/L2) / 8` + `0.025` nats floor); `n_em = 6`; `w_gene = g / (g + 15)`; `w_lin = N / (N + 10)`; `pi_sil = (r_dep / (r_dep + 1.5))^2`; `w_init = pi_sil^2`; `q_sil` depletion factor `r_dep / (r_dep + 0.5)`; `eff_th = N * min(theta, 2)` (`>= 2`); `+1.5` log-odds prior + `0.5 * log(N + 1)` BIC; `a_bar` init `+0.05`; `a_mle = num / (den + 1.0)`; `w_sh = den / (den + 5.0)`; `0.85 * L` physical cap; `10` lysis-EM steps; `sigmoid(0.5 * dBIC)` empty/lysis averaging; `beta_e` ridge `5.0` toward `0.5` (`in [0, 1]`) with `obs/(obs+1) * mass/(mass+1e-3)` and `log_a_emp` floor `0.5`; `4` Newton steps with log-normal precision `2.0` | Unequal-depth harmonic-JSD lineage merging, Poisson–Jensen Hurdle-NB silent-gene posterior, Gamma–Poisson cluster shrinkage, Quasi-Poisson BIC profile averaging, and per-cell MAP ambient estimation. |
| `_alignment.py` | `Q98` norm clip; `n_restarts = 3`, `10` Lloyd steps; `M_al = clamp(round(N/30), 2, clamp(round(0.5 * sqrt(N)), 100, 256))`; `sigma = 0.1`; `theta_eff = 2 / max(log2(B), 1)`; `lam_b = max(1.0, 0.2 * n_b / M_al)`; `(E + 1) / (O + 1)` smoothing; `20` blocks x `4` sweeps; `n_rounds = 10` (`3` for pre-ambient alignment), early stop `rel_chg < 1e-3` after round `2` | Outlier-proof k-means++ micro-states and entropy-normalized contiguous-batch block-coordinate ridge alignment. |
| `_denoising.py` | Leave-one-out self-masked k-NN `k_den = max(min(15, N - 1), min(50, round(0.35 * sqrt(N))))`; `2`-step lazy GPU application `P_1 @ (P_1 @ X_g)` with bandwidth `d_{k_den // 3}` (`>= 4`); gene block `in [16, 512]` (`<= 64M` elements); `P_2` returned for `return_sparse_operator=True` when `N <= 100k` (`P_1` above `100k`) | Leave-one-out two-step adaptive-manifold Empirical-Bayes count denoising with bounded streaming VRAM. |
| `model.py` | Pass-1 `K_fixed = 30`, `M_micro = clamp(round(0.5 * sqrt(N)), 2, 128)` (capped at `N // 25` in k-means); OOD `k = 15`; adaptive empty-droplet UMI ceiling `u_max = clamp(0.1 * Q_0.05(cell_UMI), 50, 500)` (default `100`); non-integer warning (`> 5%` fractional and `max < 25`) | Two-pass initialization, inductive OOD distance, adaptive raw-matrix empty-droplet extraction, and count-input validation. |

---

## Honest Limitations

1. **Raw unfiltered droplet cell calling is not included:** Unlike `CellBender` or `EmptyDrops`, `Meniscus` operates on cell-filtered count matrices (with optional raw `empty_adata` for background profiling) rather than performing raw-barcode empty-vs-cell calling.
2. **Small-N ambient heterogeneity & untested ambient/doublet incumbents:** On `heart_1k_v3` (1,011 cells), `Meniscus` reaches a 5-seed median of `65.7%` empty / `68.3%` de novo (`99.24%` / `99.23%` retention), remaining below oracle-cluster `SoupX` (`70.8%`). `CellBender`, `DecontX`, `DoubletFinder`, and `scDblFinder` are not yet included in `benchmarks/benchmark_results.json`.
3. **Rank-stopping sensitivity in weak-effect many-type mixtures & high-heterogeneity raw libraries:** While the data-weighted NB parallel-analysis null stops cleanly near the true intrinsic rank on pure NB noise and moderate-to-strong structured populations (`3–12` cell types), in simulated weak-effect many-type mixtures (`20–30` types with `3–4x` markers where each type represents `< 5%` of cells and marginal gene excess dispersion is small), the smooth gene weights and `1.08x` parallel-analysis margin can under-select dimensions (down to `K* = 2`), whereas highly heterogeneous raw SRA libraries (e.g., whole-skin tissues) can still reach `K_max = 128`.
4. **Smooth doublet separation gate (`w_sep`), `pi_d` 5% tail floor, & homotypic regimes:** The `5%` tail floor in `_calibrate_bls_in_support` keeps `pi_d >= ~0.05` on low-rate datasets (spanning `~0.06–0.20` across the 16 experimental datasets), and `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)` remains a smooth documented gate that sits near `HMEC-rep-MULTI` (`F1_auto 0.227`, seed-sensitive). Residual false-doublet calls remain on homogeneous real libraries (`HEK293T`: `8.27%`; purified CAR-T `SRX20787342`: `~11–17%` across seeds) and occasional wide-depth pure NB noise seeds (`2/20` up to `9.80%` at `sigma = 0.7`, `3/20` up to `13.40%` at `sigma = 0.8`). Homotypic doublets (`J293t-dm` AUROC `0.525`, `cline-ch` `0.617`) remain harder than heterotypic doublets.
5. **Multi-shard SVD throughput, `transform()` IVF overhead, & RNA-only scope:** Streaming `> 60M`-nonzero datasets in shards keeps peak VRAM bounded (`17.06 GB` at `412k`, `18.65 GB` at `1.06M` / `2.234B` nnz) at the cost of extra shard-streaming time; for `N >= 100k` denoising, use `model.denoise_iter(..., axis="genes")` or `genes=[...]`. On `1.06M` references, `transform(1k)` rebuilds the IVF partition per call (`1649.4 ms`). `Meniscus` models single-cell RNA counts only and does not yet natively model ADT protein counts, ATAC fragments, or spatial coordinates.

---

## Citation

If you use `Meniscus` in your research, please cite:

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
