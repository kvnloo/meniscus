# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Meniscus replaces the standard four-tool single-cell preprocessing chain — ambient RNA removal, doublet detection, normalization plus HVG-PCA, and batch integration or denoising — with one Negative Binomial count-physics model.

Built on row-block streamed sparse shards (under 2^31 nonzeros per shard, with backed AnnData support), v0.8.0 fits 1,059,210 real-density 10x cells (2.234B nonzeros, 23,036 active genes) in 580.3 s, 21.86 GB VRAM, and 56.37 GB fresh-process peak RSS on an NVIDIA H100 GPU (PyTorch 2.16).

Across 7 multi-batch atlases, Meniscus v0.8.0 reaches 0.7528 All-7 mean scIB (4 clean integer cohorts plus 3 mixed-scale public files) and 0.6986 across 9 independent open multi-batch cohorts.

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## What Is New in v0.8.0

### Canonical Empirical-Bayes Gene Weighting (Zero Hand-Set Constants)

Every empirical threshold and exponent has been removed from gene weighting (`_wiener_gene_weights`). For each gene, Meniscus computes the exact Negative Binomial fourth-cumulant Satterthwaite effective degrees of freedom in effective molecule units and estimates background gene-to-gene bursting dispersion via Smyth (2004) lower-half robust moments for a scaled F null.

A self-stopping Normal-versus-Exponentially-Modified-Gaussian EM over log-variances (converging at float32 machine epsilon) then yields posterior significance, biological signal share, and linear within-batch variance share.

The composite weight is written to `adata.var` alongside all four diagnostic components. On real cohorts this automatically absorbs housekeeping transcriptional bursting without starving markers, recovering clean-integer integration quality while preserving zero-rank abstention on structureless count nulls.

### Core Highlights

- **Exact zero-rank abstention on count nulls:** Subtracting the exact NB null expectation inside the 56-node Chebyshev-SVD zero-offset table and removing the forced minimum rank returns K_raw = 0, K_star = 0, `(N, 0)` embeddings, and 0 false doublets across every raw-count null tested.
- **Calibrated, tie-free doublet detection:** Singlet-deconvolved k-NN ratios, 4 pooled synthetic Pass-2 replicates, and an exact unclipped Bayes posterior yield 0 ties at 1.0 everywhere, lifting Next GEM barnyard AUPRC to 0.9798, 4-HTO cell hashing to 0.5347 AUPRC, and 16 Xi & Li sets to 0.8188 AUROC / 0.5905 AUPRC / 0.5253 F1 / 0.0765 Brier.
- **Decoupled lineage merging & soup-ceiling guard:** Decoupling lineage merging from doublet weights and enforcing a physical 100%-ambient ceiling reaches 95.39% empty / 86.87% de novo on Next GEM barnyard (vs scAR 98.97%, SoupX 91.17%), 71.36% on 20k PBMC HT, and 0.000014 bleed on HEK293T while cutting cross-seed ambient drift >10x vs v0.7.0.
- **Deterministic spectral & alignment primitives:** Float64 CSR matvecs, float64 Krylov SVD with automatic fallbacks, and deterministic medoid-Gonzalez alignment give 1.0000 15-NN Jaccard across 5 seeds and shuffles, 4.51% 5-seed union flips on 10x_pbmc_5p_v2 (down from 20.88%), and 0 CuBLAS/cuSOLVER warnings without `CUBLAS_WORKSPACE_CONFIG`.
- **Advisory input-scale warnings:** Meniscus scans all nonzero entries in memory (and the first 32,768 rows on `backed="r"` AnnData) and emits a clear `UserWarning` when given fractional (log-normalized or TPM) or strictly binary 0/1 matrices.

---

## Installation

```bash
pip install meniscus-sc
```

Requires Python 3.10+, PyTorch 2.1+, NumPy, and SciPy (`anndata` optional for `AnnData` workflows). Runs on NVIDIA GPUs automatically when CUDA is available and falls back cleanly to CPU.

---

## Quick Start

```python
import anndata as ad
from meniscus import Meniscus

adata = ad.read_h5ad("raw_counts.h5ad")  # raw integer UMI or read counts
model = Meniscus()                       # auto-detects CUDA or CPU; zero tuning knobs
model.fit_transform(adata, batch_key="batch", sample_key="lane")

# Cell-level outputs:
has_struct = adata.uns["meniscus"]["has_latent_structure"]  # False when K_raw == 0 (Z has shape (N, 0))
Z = adata.obsm["X_meniscus"]                       # batch-integrated latent embedding (N, K*)
X_clean = adata.layers["meniscus_clean"]           # ambient-decontaminated count matrix
dbl_prob = adata.obs["meniscus_doublet_prob"]      # calibrated doublet probability
is_dbl = adata.obs["meniscus_predicted_doublet"]   # boolean doublet call
amb_frac = adata.obs["meniscus_ambient_fraction"]  # exact removed UMI fraction per cell

# Zero-constant per-gene weights and components in adata.var:
w_gene = adata.var["meniscus_gene_weight"]              # composite weight sqrt(p_sig * s_bio) * f_win
w_sig  = adata.var["meniscus_gene_significance"]        # Smyth-2004 / EMG posterior significance p_sig
w_amp  = adata.var["meniscus_gene_amplitude"]           # biological variance share s_bio
w_fwin = adata.var["meniscus_gene_within_batch_share"]  # within-batch variance share V_win / V_tot
w_svd  = adata.var["meniscus_gene_svd_scale"]           # SVD column scale w_gene / sqrt(V_tot)
```

For SciPy CSR inputs (`out = model.fit_transform(X_csr, batch_idx=batches)`), the same arrays and `has_latent_structure` flag are returned in the output dictionary.

---

## Benchmarks

Open-tier and blind sealed-tier benchmarks (Tables 1, 1B, 2A, and 5) ran in fresh OS subprocesses on an NVIDIA H100 80 GB GPU with PyTorch 2.8.0+cu128 and `scib-metrics` 0.6.3.

Internal atlas, 16-dataset Xi & Li, repeatability, and 1.06M scale benchmarks were measured on an NVIDIA H100 80 GB GPU with PyTorch 2.16.0+cu132 (and PyTorch 2.15.0+cu132 for cross-version repeatability). Embedded figures show the earlier v0.5.0 plates (which carry legacy "Held-out" panel labels); current v0.8.0 numbers and split disclosures appear in the tables below.

### 1. Independent Open-Tier Benchmarks (PyTorch 2.8.0+cu128)

| Open-Tier Dataset / Metric | Best Incumbent | v0.7.0 | v0.8.0 Result |
|---|---:|---:|---:|
| Next GEM barnyard doublets sc3_v3_nextgem_hgmm10k_dbl (AUPRC / F1) | scDblFinder 0.9808 / Scrublet 0.9181 | 0.7176 / 0.7195 | **0.9798 / 0.8765** |
| 4-HTO cell hashing doublets gse152981_pbmc_hto_dbl (AUPRC / F1) | Solo 0.5231 / Solo 0.5569 | 0.4811 / 0.4147 | **0.5347 / 0.4278** |
| Barnyard doublets 10x_hgmm_1k_v2_dbl (AUPRC / F1) | scDblFinder/scds/DoubletFinder 1.0000 / Scrublet 0.7500 | 0.3000 / 0.2222 | **1.0000 / 0.4000** |
| CITE-seq doublets stoeckius_cbmc_8k (AUPRC / F1) | — | 0.0643 / 0.1004 | **0.2172 / 0.1088** |
| Open ambient sc3_v3_nextgem_hgmm10k (empty / de novo cross-sp rem) | scAR 98.97% (SoupX 91.17%) | 82.12% / 82.38% | **95.39% / 86.87%** |
| Open ambient 10x_20k_pbmc_ht_nextgem (empty / de novo min100 rem) | scAR 83.32% | 61.96% / 63.20% | **71.36% / 62.20%** |
| Open ambient 10x_pbmc_5p_v2 (empty / de novo min100 rem) | decontX 74.17% | 62.58% / 63.60% | **63.11% / 61.21%** |
| Open ambient 10x_e18_mouse_brain_multiome (empty / de novo min100 rem) | scAR 67.61% | 67.61% / 66.33% | **66.35% / 58.87%** |
| Open ambient 10x_heart_10k_v3 (empty / de novo min100 rem) | decontX 61.31% | 56.28% / 47.71% | **47.47% / 52.84%** |
| MCV denoising 10x_pbmc_5p_v2 matched-2k (p=0.9 / p=0.5 Poisson dev) | — | 0.41209 / 0.82218 | **0.41118 / 0.83036** |
| MCV denoising 10x_neuron_10k_v3 matched-2k (p=0.9 / p=0.5 Poisson dev) | scVI 0.5248 (p=0.9) | 0.52257 / 0.93179 | **0.52438 / 0.94647** |

### 1B. Independent Blind Sealed-Tier Aggregates (Slot 1/4, PyTorch 2.8.0+cu128)

Evaluated blind on untouched held-out cohorts (26/26 runs monitored, 0 warnings; aggregate metrics only, private dataset identities withheld).

| Sealed Track (Aggregate) | Best Incumbent | v0.7.0 | v0.8.0 Result |
|---|---:|---:|---:|
| Validated primary doublet (n=1): AUPRC / AUROC / Brier | scds 0.4885 / Solo 0.8009 / scDblFinder 0.0711 | 0.4457 / 0.7872 / 0.0627 | **0.5265 / 0.8439 / 0.0536** (#1 all 3) |
| Validated primary doublet (n=1): F1_auto / ties at 1.0 / 4x same-seed | scDblFinder 0.5211 | 0.5205 / 3.9% / — | **0.5157 / 0.0% / 0.00%** |
| Ambient empty (n=3): unfloored rem / ret / min100 rem / ret | decontX 60.48% / scAR 63.73% | 48.52% / 94.80% / 51.06% / 97.07% | **52.10% / 95.03% / 53.92% / 96.78%** (3/3 vs SoupX) |
| Ambient de novo (n=3): unfloored rem / ret / min100 rem / ret | — | 47.94% / 94.81% / 50.28% / 97.15% | **42.28% / 95.87% / 45.94% / 97.00%** |
| MCV denoising (n=3, 15k cap, matched-2k): Poisson dev / cell r | scVI 0.2788 / MAGIC 0.4629 | 0.2739 / 0.4573 | **0.2736 / 0.4580** (#1 dev, 3/3 wins) |
| Latent integration (n=3, `scib-metrics` 0.6.3): Total / Bio / Batch | scVI 0.5453 / Harmony 0.5348 | 0.5579 / 0.5269 / 0.6045 | **0.5607 / 0.5125 / 0.6331** (#1 Total) |
| Sealed 5-seed stability: true union flips / max d_amb / min kNN-15 | — | 17.34% / 0.8821 / 0.7071 | **4.35% / 0.0609 / 1.0000** (mean d_amb 62x lower) |
| Structureless 17,031-gene 5k / 20k / 60k: K_star / false dbl | — | 10 / 2 / 2 (0 dbl) | **0 / 0 / 0** (0 dbl, 0.50–0.79x wall, 0.24–0.37x VRAM) |

### 2. Multi-Batch Latent Integration (`scib-metrics` 0.6.3)

#### 2A. Independent Open-Tier Cohorts (9 Cohorts, PyTorch 2.8.0+cu128)

| Cohort | Input Scale (`frac_non_int`) | Scanpy PCA50 | v0.7.0 Total | v0.8.0 Bio | v0.8.0 Batch | v0.8.0 Total |
|---|---:|---:|---:|---:|---:|---:|
| parse_10x_organoid | Integer (0.0000) | 0.4994 | 0.6625 | 0.5914 | 0.7789 | **0.6664** |
| wilk_seqwell_covid | Integer (0.0000) | 0.5763 | 0.6471 | 0.6534 | 0.6412 | **0.6485** |
| kang_ifnb_clean | Integer (0.0000) | 0.5150 | 0.8026 | 0.7820 | 0.8549 | **0.8111** |
| op_dkd_kidney | Integer (0.0000) | 0.5700 | 0.7184 | 0.7463 | 0.6551 | **0.7098** |
| kidney_multiome_obstruction | Integer (0.0000) | 0.6197 | 0.7321 | 0.8011 | 0.5861 | **0.7151** |
| tms_aging_pancreas_10x | Integer (0.0000) | 0.6442 | 0.7858 | 0.7940 | 0.6996 | **0.7562** |
| tms_aging_muscle_ss2 | Integer (0.0000) | 0.6432 | 0.7537 | 0.8201 | 0.6745 | **0.7618** |
| **Clean-Integer Mean (7)** | **Integer (0.0000)** | **0.5811** | **0.7289** | **0.7412** | **0.6986** | **0.7241** |
| scib_human_lung | Fractional (0.9183) | 0.5480 | 0.6267 | 0.6937 | 0.5730 | **0.6454** |
| scib_immune_hum_mou | Fractional (0.0240) | 0.4843 | 0.5014 | 0.6278 | 0.4916 | **0.5733** |
| **All-9 Open Mean** | **7 int + 2 frac** | **0.5667** | **0.6923** | **0.7233** | **0.6617** | **0.6986** |

#### 2B. Original 7-Atlas Panel (PyTorch 2.16; Separated by Input Integrality)

All 7 atlases below were scored during model selection and are not held-out test sets. Three public scIB files contain non-integer normalized/TPM batches in `layers["counts"]` (`human_pancreas`: 4/9 batches, 42.8% non-integer; `Immune_ALL_human`: 1/10 batches, 7.9%; `Lung_atlas_public`: 12/16 batches, 91.8%), disclosed beside the 4 clean integer-count atlases.

| Atlas | Input Integrity | Scanpy PCA50 | Harmony | scVI | v0.7.0 Total | v0.8.0 Bio | v0.8.0 Batch | v0.8.0 Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pbmc_scvi | Clean integer (0/2) | 0.7276 | 0.8015 | 0.7256 | 0.8267 | 0.7765 | 0.8935 | **0.8233** |
| retina_scvi | Clean integer (0/2) | 0.6571 | 0.7823 | 0.7620 | 0.8449 | 0.8443 | 0.8578 | **0.8497** |
| heart_atlas_scvi | Clean integer (0/4) | 0.6242 | 0.7009 | 0.7081 | 0.7564 | 0.7908 | 0.6062 | **0.7170** |
| spleen_lymph_scvi | Clean integer (0/4) | 0.5918 | 0.7396 | 0.7164 | 0.7471 | 0.6648 | 0.8829 | **0.7521** |
| **Clean-Integer Mean (4)** | **0.0% non-int** | **0.6502** | **0.7561** | **0.7280** | **0.7938** | **0.7691** | **0.8101** | **0.7855** |
| human_pancreas | Mixed (4/9, 42.8%) | 0.5709 | 0.7249 | 0.6753 | 0.7546 | 0.8229 | 0.6678 | **0.7609** |
| Immune_ALL_human | Mixed (1/10, 7.9%) | 0.5663 | 0.6672 | 0.6474 | 0.6914 | 0.7529 | 0.6235 | **0.7012** |
| Lung_atlas_public | Mixed (12/16, 91.8%) | 0.5683 | 0.6356 | 0.6372 | 0.6475 | 0.6945 | 0.6217 | **0.6654** |
| **All-7 Original Mean** | **4 int + 3 mixed** | **0.6152** | **0.7217** | **0.6960** | **0.7527** | **0.7638** | **0.7362** | **0.7528** |

### 3. Doublet Detection (16 Real Xi & Li Benchmarks, PyTorch 2.16)

Across all 16 datasets, v0.8.0 has 0 ties at 1.0 and reaches 0.8188 AUROC, 0.5905 AUPRC, 0.5253 auto-F1 (2.23x Scrublet 0.236), and 0.0765 Brier score.

| Dataset | v0.7.0 AUROC | v0.8.0 AUROC | v0.8.0 AUPRC | v0.7.0 F1 | v0.8.0 F1 | v0.8.0 Brier |
|---|---:|---:|---:|---:|---:|---:|
| HMEC-orig-MULTI | 0.7964 | 0.7863 | 0.4936 | 0.4925 | 0.3356 | 0.0915 |
| cline-ch | 0.6178 | 0.6211 | 0.4257 | 0.3120 | 0.2829 | 0.1445 |
| hm-6k | 0.9928 | 0.9993 | 0.9785 | 0.6864 | 0.8630 | 0.0070 |
| nuc-MULTI | 0.8010 | 0.8100 | 0.4831 | 0.4208 | 0.4533 | 0.0660 |
| pbmc-1A-dm | 0.8555 | 0.8397 | 0.5423 | 0.5228 | 0.6099 | 0.0237 |
| pbmc-1C-dm | 0.8444 | 0.8620 | 0.6087 | 0.5355 | 0.6480 | 0.0330 |
| pbmc-ch | 0.8433 | 0.8639 | 0.6783 | 0.5219 | 0.6050 | 0.0826 |
| pdx-MULTI | 0.7337 | 0.7369 | 0.4349 | 0.4511 | 0.3490 | 0.0907 |
| HEK-HMEC-MULTI | 0.8282 | 0.8139 | 0.4925 | 0.5386 | 0.5422 | 0.0349 |
| HMEC-rep-MULTI | 0.7259 | 0.7422 | 0.6366 | 0.0793 | 0.2967 | 0.2001 |
| J293t-dm | 0.5304 | 0.6076 | 0.2436 | 0.2353 | 0.2222 | 0.0751 |
| hm-12k | 0.9973 | 0.9981 | 0.9694 | 0.8568 | 0.8897 | 0.0134 |
| mkidney-ch | 0.7269 | 0.7080 | 0.6033 | 0.4467 | 0.3970 | 0.2300 |
| pbmc-1B-dm | 0.8037 | 0.8414 | 0.4697 | 0.4297 | 0.5350 | 0.0282 |
| pbmc-2ctrl-dm | 0.9271 | 0.9359 | 0.7002 | 0.6778 | 0.6900 | 0.0499 |
| pbmc-2stim-dm | 0.9242 | 0.9340 | 0.6883 | 0.6677 | 0.6857 | 0.0529 |
| **All-16 Mean** | **0.8093** | **0.8188** | **0.5905** | **0.4922** | **0.5253** | **0.0765** |

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 4. Internal Ambient Panel & 1-Type Negative Control

| Dataset | SoupX (empty) | v0.7.0 Empty / De Novo | v0.8.0 Empty Rem / Ret | v0.8.0 De Novo Rem / Ret |
|---|---:|---:|---:|---:|
| heart_1k_v3 | 70.8% | 61.97% / 63.30% | **93.44%** / 98.76% | **91.31%** / 98.71% |
| hgmm_1k_v3 | 89.2% | 85.51% / 85.45% | **85.84%** / 99.64% | **84.99%** / 99.69% |
| hgmm_10k_v3 | 93.1% | 88.50% / 89.32% | **92.66%** / 98.36% | **79.15%** / 98.71% |
| HEK293T 1-type control (med rho / dbl) | — | 0.000817 / 9.48% | — | **0.000014** / **0.00%** |

### 5. Null Calibration (All 5 Mandatory Classes), Repeatability & Runtime Scaling

| Check / Stress Test | v0.7.0 | v0.8.0 Result |
|---|---:|---:|
| Class 1 depth nulls: pbmc5p Poisson / depth_ramp_10x / nb25 / nb40 (K_raw > 0) | 11 / 8 / 0 / 0 | **0 / 0 / 0 / 0** (0 false dbl) |
| Class 1 5x thinning 10x_pbmc_5p_v2 (overall / within-thin / unthin / between r; gap) | 0.525 / — / — / 0.534; 2.92 pp | **0.690 / 0.422 / 0.512 / 0.555; 2.37 pp** |
| Class 1 open-tier multitype_pbmc5p_thin5x Spearman r | +0.2798 | **+0.4212** |
| Class 2 col-shuffle 10x_pbmc_5p_v2 (kNN-15 / max d_amb / flips) | 0.6801 / 0.7663 / 60 | **1.0000 / 0.0194 / 7** |
| Class 2 row-shuffle 10x_pbmc_5p_v2 (kNN-15 / max d_amb / flips) | 0.9199 / 0.8445 / 57 | **1.0000 / 0.0593 / 15** |
| Class 2/3 2-batch pbmc_scvi (seed kNN-15 / row-shuffle kNN-15) | 0.9889 / 0.9600 | **0.9968 / 0.9961** |
| Class 3 5-seed 10x_pbmc_5p_v2 (min kNN-15 / max d_amb / union flips) | 0.6459 / 0.8381 / 20.88% | **1.0000 / 0.0839 / 4.51%** |
| Class 4 batch role-swap flip share (pbmc_scvi) | 0.00548 | **0.00150** |
| Class 5 structureless 17k-gene 5k / 20k / 60k (K_raw / false dbl) | 17 / 0 / 0 (0 dbl) | **0 / 0 / 0** (0 false dbl) |
| Class 5 structureless constant-density 2k / 60k / 120k multi-shard (K_raw / dbl) | 0 / 0 / 0 | **0 / 0 / 0** (0 false dbl) |
| 4x same-seed PyTorch 2.8.0+cu128 (sc3_dbl / hto_dbl / pbmc_5p flips, 0 warn) | 2.23% / 3.62% / 1 | **0.00% / 0.00% / 0** |
| 4x same-seed PyTorch 2.15 / 2.16 (sc3 & pbmc_5p / hto / mkidney / HMEC-orig) | 0% / 0% / 2.29% / 2.12% | **0.0% / 0.0–1.18% / 1.85–2.09% / 2.70–2.89%** |
| 10x interleaved hm-6k flips (PyTorch 2.15 and 2.16, 0 warn) | — | **4 / 219** |
| Weak-signal controls: 6t 1.8x 5-seed dbl / 20t 3x pur15 / 30t 4x pur15 / 300g 10t | 0.67% / 0.118 / 0.084 / 0.00 | **0.49% / 0.440 / 0.630 / 1.000** |
| Smart-seq2 transform drift / 80-20 held-out unlabelled pancreas acc | 0.06% / 0.9767 | **0.13% / 0.9729** |
| Scale PyTorch 2.8: sc3_dbl wall & VRAM / parse_10x_organoid wall & VRAM | 49.8s 27.6 GB / 19.6s 12.7 GB | **96.5s 25.1 GB / 62.4s 16.1 GB** |
| Scale PyTorch 2.16: 100k stacked PBMC / 1.06M cells (2.23B nnz, fresh VmHWM) | 58.6s 5.1 GB / 479.5s 18.6 GB / 31.0 GB | **66.3s 16.6 GB / 580.3s 21.9 GB / 56.4 GB RSS** |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

## Known Issues & Honest Limitations

- **Runtime & VRAM overhead:** On PyTorch 2.8.0+cu128 anchors, v0.8.0 is 1.32x–3.19x slower than v0.7.0 (`parse_10x_organoid` 62.4 s vs 19.6 s; `sc3_dbl` 96.5 s vs 49.8 s), lowering single-batch VRAM (0.91x–0.93x) while raising multi-batch VRAM 1.26x–1.58x. On PyTorch 2.16, 1.06M cells runs in 580.3 s, 21.86 GB VRAM, and 56.37 GB fresh-process `VmHWM` (vs 31.0 GB in v0.7.0).
- **Same-seed repeatability across PyTorch versions:** On PyTorch 2.8.0+cu128, 4x same-seed runs show 0.00% doublet flips on `sc3_dbl`, `gse152981_pbmc_hto_dbl`, and `10x_pbmc_5p_v2` (ambient residual up to 6e-6). On PyTorch 2.15/2.16 without global deterministic flags, `sc3` and `pbmc_5p` stay 0.00%, while `hto` (2.16) has 1.18%, `mkidney-ch` 1.85–2.09%, `HMEC-orig-MULTI` 2.70–2.89%, and 10x interleaved `hm-6k` 4/219 flips.
- **Open-tier ambient & MCV trades:** `10x_heart_10k_v3` empty ambient removal drops from 56.28% to 47.47% (pooled 76.51% to 43.68%, Erythroid 79.85% to 40.24%), `10x_e18_mouse_brain_multiome` de novo drops from 66.33% to 58.87%, and `10x_pbmc_5p_v2` de novo sits at 61.21% vs 63.60%. MCV Poisson deviance ticks up on `10x_neuron_10k_v3` (p=0.9: 0.52257 to 0.52438; p=0.5: 0.93179 to 0.94647) and `10x_pbmc_5p_v2` p=0.5 (0.82218 to 0.83036).
- **Planted doublets in ambient cleanup:** On a 150-cell planted cross-lineage doublet control (`10x_pbmc_5p_v2` + 4% ambient soup), minor-partner marker retention is 9.1% because doublets assigned to one parent cluster lose minor-partner markers as ambient. Filter `meniscus_predicted_doublet` cells before ambient-cleaned differential expression.
- **Depth thinning & weak-mixture limits:** On 5x-thinned `10x_pbmc_5p_v2`, doublet probability correlates with depth (open Spearman r = +0.4212 vs +0.2798 in v0.7.0; 3-way split overall 0.690, within-thin 0.422, unthin 0.512, between 0.555; call gap 2.37 pp). On weak 20-type 3x and 30-type 4x mixtures, exact NB fourth-cumulant df recovers 15-NN purity 0.440 and 0.630 (up from 0.118 and 0.084).
- **NB(theta=3) gene-significance edge case:** Real-depth NB(theta=3) 17k-gene nulls have 3.7–4.0% of genes with `gene_significance > 0.5` (`K_raw = 0`, 0 dbl); an ultra-sparse uniform-Dirichlet(0.5) 17k-gene null saturates at 100% while still abstaining (`K_raw = 0`, 0 dbl; queued for v0.8.1).
- **Non-raw inputs & backed scan scope:** Non-integer and strictly binary 0/1 inputs emit a `UserWarning` and do not abstain on latent rank; `backed="r"` AnnData is currently scanned in its first 32,768 rows only.
- **Sealed-tier tradeoffs:** On the blind sealed suite (26/26 runs, 0 warnings), v0.8.0 ranks #1 on doublet AUPRC/AUROC/Brier, MCV deviance (3/3), and latent Total (0.5607; ranks 2nd, 2nd, 1st), trading doublet F1_auto (0.5205 to 0.5157), latent Bio (0.5269 to 0.5125; Batch +0.0286), and de novo ambient (47.94% to 42.28%; empty +3.58 pp, 3/3 vs SoupX, 0/3 vs scAR min100).
- **Sealed-tier runtime & same-seed residual:** Same-container sealed non-null wall time is 1.53x–2.07x v0.7.0 and VRAM is 1.07x–1.59x, and same-seed 0-vs-0 de novo repeats on the sealed stability cohort show a 0.0070 union doublet flip rate (max d_prob 0.0831, max d_amb 0.0358, kNN-15 1.0000).
- **Structureless 17,031-gene null caveats (5k/20k/60k):** Three caveats apply to the sealed structureless run: (a) it shares its synthetic generator, seed, and source gene profile with the open-tier test; (b) zero depth correlation holds vacuously when K_star = 0; and (c) zero-rank abstention short-circuits before the >50k IVF neighbor search path.
- **Downstream `(N, 0)` compatibility:** On structureless count matrices where `has_latent_structure = False` (`Z` has shape `(N, 0)`), MERIDIAN, FISSURE, and RHEON currently raise a `ValueError`, FULCRUM raises `IndexError`, and NOMOS accepts `tf_names=None`.

<details>
<summary>Fixed Constants Inventory (dimensionless constants remaining in src/meniscus/)</summary>

| Module | Constants | Role & Audit Status |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60_000_000`, 16_000_000 chunk | Sharding below `int32` 2^31 and PyTorch 2^24 limits (infrastructure) |
| `_spectral.py` | `_ASINH_SCALE = 2.0`, 56-node Chebyshev-SVD (`mu <= 400` exact PMF / 64-pt Gamma quadrature), `K_max = 128`, `n_null <= 15_000`, 1.08 3-draw parallel-analysis margin, Krylov tol 2e-3, `theta` clamp `[1, 500]` / `[2, 50]` | Zero hand-set literals remain in `_wiener_gene_weights` (self-stopping at float32 epsilon); 1.08 is the 1 remaining original cliff from v0.7.0 (down from 5) |
| `_doublet.py` | `_PASS2_MC_REPS = 4` (pooled synthetic replicates, flat across R = 1, 2, 4, 8 on prevalence and AUPRC), `k_hom = min(15, n_ref - 1)`, `thr = 2.0`, `pi` clip 0.45, `exp(0.5 * llr)`, bridge JSD slack 0.025, ratio floors 0.25, `n_syn <= 40_000`, `n_thin <= 12_000`, IVF above 50_000 refs | Eliminates 0.26^4 gate and `k_min = 10` floor; `thr = 2.0`, `exp(0.5 * llr)`, and bridge slack 0.025 tracked for future derivation |
| `_ambient.py` | `f_dep^3` fractional depletion prior, 0.025-nat JSD merge floor, `mu_g > 0.5` rare-gene floor (`_ambient.py:251`), geometric `th = 1` EBIC guard | Eliminates 1.5 ratio half-point and +1.5 offset; `f_dep^3` and `th = 1` tracked for future derivation |
| `_alignment.py` | Q98 norm clip, `M_max = 128`, damping 0.5 (flat), deterministic medoid-Gonzalez float64 Lloyd (`<= 20` iters) | Deterministic multi-batch alignment invariant to seed, row order, `-Z`, and orthogonal rotations |
| `_denoising.py` | `N <= 100_000` for `P_2` vs `P_1`, gene-block floor 16, `k = clamp(round(sqrt(N)/2), 15, 30)` | Streaming memory bounds and diffusion graph degree |
| `model.py` | Adaptive empty-droplet ceiling `u_max in [50, 500]`, 0.5 effective-molecule richness threshold, `mu_eff <= 0.5` (5 steps) for unlabelled `transform()` | Input validation and scale-invariant query PCR estimation |

</details>

## Citation

```bibtex
@software{meniscus2026,
  author = {Tarashansky, Alexander},
  title = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year = {2026},
  version = {0.8.0},
  url = {https://github.com/openevidence/meniscus}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
