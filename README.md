# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Meniscus replaces the four-tool single-cell preprocessing chain — ambient RNA removal, doublet detection, normalization plus HVG-PCA, and batch integration or denoising — with one Negative Binomial count-physics model.

Built on row-block streamed sparse shards (under 2^31 nonzeros per shard, with backed AnnData support), v0.8.1 fits 1,059,210 real-density 10x cells (2.234B nonzeros, 23,036 active genes) in 538.1 s, 16.70 GB VRAM (5.16 GB below v0.8.0), and 56.37 GB fresh-process peak RSS on an NVIDIA H100 GPU (PyTorch 2.16).

Across 7 original multi-batch atlases, Meniscus v0.8.1 reaches 0.7620 All-7 mean scIB (0.7964 on 4 clean integer atlases) and 0.6996 across 9 independent open multi-batch cohorts (0.7275 on 7 clean integer cohorts).

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## What Is New in v0.8.1

### Two-Space Architecture: Homoskedastic SNR Detection vs Depth-Invariant Rate Embedding

In v0.8.0, `asinh`-Pearson residuals gave exact zero-rank null calibration (`K_raw = 0`) because null variance equals 1 across all depths, but biological signal scaled as sqrt(L_i) in the Poisson regime — separating 3x-thinned cells from unthinned replicates of the same donors.

v0.8.1 decouples these two statistical roles with zero hand-set constants or dataset switches. Homoskedastic `asinh`-Pearson (`Z_snr`) performs exact `K_raw` rank testing, Smyth (2004) gene weighting (`_wiener_gene_weights`), doublet detection, and rare-lineage ambient micro-clustering.

Whenever `K_raw > 0`, Meniscus computes the exported cell embedding `X_meniscus` (`Z_rate`) on globally centered depth-normalized `log1p(X_eff * L_ref / L_eff)` (`L_ref = median(L_eff)`) weighted by the same zero-constant gene weights, with exact `Z_rate = mv(V_k)` projection (0.0000% Smart-seq2 `transform()` drift) and multi-block VRAM streaming.

### Core Highlights

- **Structured 3x-thinning depth invariance:** On Kang 2018 PBMC control cells (12,315 x 15,706, 8 donors, half thinned 3x), kNN-15 same-condition mixing drops 0.8590 to 0.5827, linear-probe AUROC drops 0.9468 to 0.5856, and norm ratio B/A rises 0.6367 to 0.8834 (downstream Fulcrum 0.9.0 false DA drops 47.3%/27.7% to 0.03%/0.38% and false state shifts 9,497/6,678 to 0/0).
- **Reversible co-neighbor 2-source LOMO denoiser (`denoise()`):** Replaces Gamma-Poisson EB with a smooth, zero-cliff per-gene leave-one-molecule-out `(K, own)` denoiser (`w_0 = 0`, 0.0 disjoint leakage, true bounded-memory streaming `axis='cells'`), sweeping 8/8 open MCV splits over both v0.8.0 and v0.7.0 on Poisson deviance (0.6696 vs 0.6778 / 0.6753) and sqrt-CP10k MSE (2.4484 vs 2.4539).
- **Empirical empty-droplet overdispersion (`p_soup_hi`):** Adds zero-constant method-of-moments empty-droplet excess SD to the ambient ceiling when `empty_adata` is supplied, lifting `10x_heart_10k_v3` Erythroid removal by +13.76 pp (40.24% to 54.00%, min100 47.47% to 51.16%) while keeping Platelet (99.95%–99.99%) and OPC (99.77%) retention intact.
- **Faster fit & lower VRAM at every scale:** Lexicographically sorted float64 CSR SpMM and Pass-2 replicate-0 reuse speed up 11/11 open fit/MCV anchors (geomean 1.14x; `parse_10x_organoid` 50.0 to 43.8 s and 15.8 to 11.6 GiB on PyTorch 2.8, 36.0 s on PyTorch 2.16; 1.06M cells 580.3 to 538.1 s and 21.86 to 16.70 GB VRAM).
- **Full-backed input warnings & ecosystem stability:** `backed='r'` AnnData now streams non-integer and binary 0/1 checks across all chunks past row 32,768. In PANBIOTA 5-seed Kang chains, v0.8.0+ cuts downstream DA seed flips from 71.90% to 0.00% with cluster ARI 1.0000 and clean `(N, 0)` null abstention.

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
Z = adata.obsm["X_meniscus"]                       # depth-invariant rate embedding Z_rate (N, K*)
X_clean = adata.layers["meniscus_clean"]           # ambient-decontaminated count matrix
dbl_prob = adata.obs["meniscus_doublet_prob"]      # calibrated doublet probability (scored on Z_snr)
is_dbl = adata.obs["meniscus_predicted_doublet"]   # boolean doublet call
amb_frac = adata.obs["meniscus_ambient_fraction"]  # exact removed UMI fraction per cell

# Zero-constant per-gene weights and components in adata.var:
w_gene = adata.var["meniscus_gene_weight"]              # composite weight sqrt(p_sig * s_bio) * f_win
w_sig  = adata.var["meniscus_gene_significance"]        # Smyth-2004 / EMG posterior significance p_sig
w_amp  = adata.var["meniscus_gene_amplitude"]           # biological variance share s_bio
w_fwin = adata.var["meniscus_gene_within_batch_share"]  # within-batch variance share V_win / V_tot
w_svd  = adata.var["meniscus_gene_svd_scale"]           # Z_rate SVD column scale w_gene / sqrt(V_tot)
```

For SciPy CSR inputs (`out = model.fit_transform(X_csr, batch_idx=batches)`), the same arrays and `has_latent_structure` flag are returned in the output dictionary. Checkpoints saved with `model.save()` store `emb_mode` and load legacy v0.8.0 `asinh_pearson` archives cleanly.

---

## Benchmarks

Open-tier and blind sealed-tier benchmarks (Tables 1, 1B, 2A, and PyTorch 2.8 rows of Table 5) ran paired in fresh OS subprocesses on an NVIDIA H100 80 GB GPU with PyTorch 2.8.0+cu128 and `scib-metrics` 0.6.3 (26/26 sealed runs monitored, 0 warnings).

Original 7-atlas, 16-dataset Xi & Li, repeatability, and 1.06M scale benchmarks were measured on an NVIDIA H100 80 GB GPU with PyTorch 2.16.0+cu132. Embedded figures show the earlier v0.5.0 plates (which carry legacy "Held-out" panel labels); current v0.8.1 numbers and split disclosures appear below.

### 1. Independent Open-Tier Benchmarks (PyTorch 2.8.0+cu128)

| Open-Tier Dataset / Metric | Best Incumbent | v0.8.0 | v0.8.1 Result |
|---|---:|---:|---:|
| Next GEM barnyard doublets sc3_v3_nextgem_hgmm10k_dbl (AUPRC / F1) | scDblFinder 0.9808 / Scrublet 0.9181 | 0.9798 / 0.8765 | **0.9797 / 0.8828** |
| 4-HTO cell hashing doublets gse152981_pbmc_hto_dbl (AUPRC / F1) | Solo 0.5231 / Solo 0.5569 | 0.5347 / 0.4278 | **0.5349 / 0.4278** |
| Barnyard doublets 10x_hgmm_1k_v2_dbl (AUPRC / F1) | scDblFinder/scds/DoubletFinder 1.0000 / Scrublet 0.7500 | 1.0000 / 0.4000 | **1.0000 / 0.4000** |
| CITE-seq doublets stoeckius_cbmc_8k (AUPRC / F1) | — | 0.2172 / 0.1088 | **0.2107 / 0.0841** |
| Open ambient sc3_v3_nextgem_hgmm10k (empty / de novo cross-sp rem) | scAR 98.97% (SoupX 91.17%) | 95.39% / 86.87% | **95.37% / 86.74%** |
| Open ambient 10x_20k_pbmc_ht_nextgem (empty / de novo min100 rem) | scAR 83.32% | 71.36% / 62.20% | **71.36% / 62.20%** |
| Open ambient 10x_pbmc_5p_v2 (empty / de novo min100 rem) | decontX 74.17% | 63.11% / 61.21% | **63.15% / 61.22%** |
| Open ambient 10x_e18_mouse_brain_multiome (empty / de novo min100 rem) | scAR 67.61% | 66.35% / 58.87% | **66.73% / 58.89%** |
| Open ambient 10x_heart_10k_v3 (empty / de novo min100 rem) | decontX 61.31% | 47.47% / 52.84% | **51.16% / 52.84%** |
| MCV denoising 10x_pbmc_5p_v2 matched-2k (p=0.9 / p=0.5 Poisson dev) | — | 0.41118 / 0.83036 | **0.40983 / 0.81872** |
| MCV denoising 10x_neuron_10k_v3 matched-2k (p=0.9 / p=0.5 Poisson dev) | scVI 0.5248 (p=0.9) | 0.52438 / 0.94647 | **0.52179 / 0.92744** |
| Kang 3x structured thinning (kNN-15 same / LinProbe AUROC / B/A norm) | ideal 0.50 / 0.50 / 1.00 | 0.8590 / 0.9468 / 0.6367 | **0.5827 / 0.5856 / 0.8834** |

### 1B. Independent Blind Held-Out Aggregates (PyTorch 2.8.0+cu128)

Evaluated paired against fresh v0.8.0 on untouched held-out cohorts (26/26 runs monitored, 0 warnings; aggregate metrics only, private dataset identities withheld).

| Sealed Track (Aggregate) | Best Incumbent | v0.8.0 (paired) | v0.8.1 Result |
|---|---:|---:|---:|
| Validated primary doublet (n=1): AUPRC / AUROC / Brier | scds 0.4885 / Solo 0.8009 / scDblFinder 0.0711 | 0.5265 / 0.8439 / 0.0536 | **0.5242 / 0.8435 / 0.0537** (#1 all 4) |
| Validated primary doublet (n=1): F1_auto / ties at 1.0 / 4x same-seed | scDblFinder 0.5211 | 0.5157 / 0.0% / 0.00% | **0.5260 / 0.0% / 0.00%** (#1 F1, 0.62x VRAM) |
| Ambient empty (n=3): unfloored rem / ret / min100 rem / ret | decontX 60.48% / scAR 63.73% | 52.10% / 95.03% / 53.93% / 96.78% | **52.28% / 94.97% / 54.14% / 96.77%** |
| Ambient de novo (n=3): unfloored rem / ret / min100 rem / ret | — | 42.28% / 95.87% / 45.94% / 97.00% | **42.28% / 95.86% / 45.98% / 97.00%** |
| MCV denoising (n=3, 15k cap, matched-2k): Poisson dev / sqrt MSE / cell r | scVI 0.2788 / MAGIC 5.1077 / 0.4629 | 0.2736 / 5.4398 / 0.4580 | **0.2727 / 5.4274 / 0.4597** (#1 dev, 3/3) |
| Latent integration (n=3, `scib-metrics` 0.6.3): Total / Bio / Batch | scVI 0.5453 / Harmony 0.5348 | 0.5608 / 0.5125 / 0.6332 | **0.5735 / 0.5406 / 0.6228** (#1 Total, 0.81x wall) |
| Sealed 5-seed stability: true union flips / max d_amb / min kNN-15 | — | 4.49% / 0.0527 / 1.0000 | **4.62% / 0.0584 / 1.0000** (same-seed 0.00%) |
| Structureless 17,031-gene 5k / 20k / 60k: K_star / false dbl | — | 0 / 0 / 0 (0 dbl) | **0 / 0 / 0** (0 dbl, 0.85x–1.31x wall) |

### 2. Multi-Batch Latent Integration (`scib-metrics` 0.6.3)

#### 2A. Independent Open-Tier Cohorts (9 Cohorts, PyTorch 2.8.0+cu128)

| Cohort | Input Scale (`frac_non_int`) | Scanpy PCA50 | v0.8.0 Total | v0.8.1 Bio | v0.8.1 Batch | v0.8.1 Total |
|---|---:|---:|---:|---:|---:|---:|
| parse_10x_organoid | Integer (0.0000) | 0.4994 | 0.6664 | 0.6149 | 0.8015 | **0.6896** |
| wilk_seqwell_covid | Integer (0.0000) | 0.5762 | 0.6485 | 0.6462 | 0.6463 | **0.6462** |
| kang_ifnb_clean | Integer (0.0000) | 0.5240 | 0.8111 | 0.7704 | 0.8240 | **0.7918** |
| op_dkd_kidney | Integer (0.0000) | 0.5700 | 0.7098 | 0.7505 | 0.6373 | **0.7052** |
| kidney_multiome_obstruction | Integer (0.0000) | 0.6197 | 0.7151 | 0.8062 | 0.5832 | **0.7170** |
| tms_aging_pancreas_10x | Integer (0.0000) | 0.6442 | 0.7562 | 0.8403 | 0.6892 | **0.7799** |
| tms_aging_muscle_ss2 | Integer (0.0000) | 0.6432 | 0.7618 | 0.8193 | 0.6778 | **0.7627** |
| **Clean-Integer Mean (7)** | **Integer (0.0000)** | **0.5824** | **0.7241** | **0.7497** | **0.6942** | **0.7275** |
| scib_human_lung | Fractional (0.9183) | 0.5480 | 0.6454 | 0.7042 | 0.5712 | **0.6510** |
| scib_immune_hum_mou | Fractional (0.0240) | 0.4843 | 0.5733 | 0.6078 | 0.4717 | **0.5534** |
| **All-9 Open Mean** | **7 int + 2 frac** | **0.5677** | **0.6986** | **0.7289** | **0.6558** | **0.6996** |

#### 2B. Original 7-Atlas Panel (PyTorch 2.16; Separated by Input Integrality)

All 7 atlases below were scored during model selection and are not held-out test sets. Three public scIB files contain non-integer batches in `layers['counts']` (`human_pancreas`: 42.8%; `Immune_ALL_human`: 7.9%; `Lung_atlas_public`: 91.8%); both v0.8.0 and v0.8.1 below are paired on identical unrounded inputs.

| Atlas | Input Integrity | Scanpy PCA50 | Harmony | scVI | v0.8.0 Total | v0.8.1 Bio | v0.8.1 Batch | v0.8.1 Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pbmc_scvi | Clean integer (0/2) | 0.7276 | 0.8015 | 0.7256 | 0.8233 | 0.7755 | 0.9155 | **0.8315** |
| retina_scvi | Clean integer (0/2) | 0.6571 | 0.7823 | 0.7620 | 0.8497 | 0.8582 | 0.8585 | **0.8583** |
| heart_atlas_scvi | Clean integer (0/4) | 0.6242 | 0.7009 | 0.7081 | 0.7170 | 0.8013 | 0.6082 | **0.7241** |
| spleen_lymph_scvi | Clean integer (0/4) | 0.5918 | 0.7396 | 0.7164 | 0.7521 | 0.7009 | 0.8780 | **0.7718** |
| **Clean-Integer Mean (4)** | **0.0% non-int** | **0.6502** | **0.7561** | **0.7280** | **0.7855** | **0.7840** | **0.8151** | **0.7964** |
| human_pancreas | Mixed unrounded (42.8%) | 0.5709 | 0.7249 | 0.6753 | 0.7565 | 0.8612 | 0.6782 | **0.7880** |
| Immune_ALL_human | Mixed unrounded (7.9%) | 0.5663 | 0.6672 | 0.6474 | 0.7002 | 0.7395 | 0.6251 | **0.6937** |
| Lung_atlas_public | Mixed unrounded (91.8%) | 0.5683 | 0.6356 | 0.6372 | 0.6620 | 0.7042 | 0.6098 | **0.6665** |
| **All-7 Original Mean** | **4 int + 3 unrounded** | **0.6152** | **0.7217** | **0.6960** | **0.7515** | **0.7773** | **0.7390** | **0.7620** |

### 3. Doublet Detection (16 Real Xi & Li Benchmarks, PyTorch 2.16)

Across all 16 datasets, v0.8.1 has 0 ties at 1.0 and reaches 0.8186 AUROC, 0.5903 AUPRC, 0.5252 auto-F1 (2.23x Scrublet 0.236), and 0.0765 Brier score.

| Dataset | v0.8.0 AUROC | v0.8.1 AUROC | v0.8.1 AUPRC | v0.8.0 F1 | v0.8.1 F1 | v0.8.1 Brier |
|---|---:|---:|---:|---:|---:|---:|
| HMEC-orig-MULTI | 0.7863 | 0.7866 | 0.4936 | 0.3356 | 0.3338 | 0.0915 |
| cline-ch | 0.6211 | 0.6209 | 0.4255 | 0.2829 | 0.2827 | 0.1446 |
| hm-6k | 0.9993 | 0.9994 | 0.9786 | 0.8630 | 0.8630 | 0.0070 |
| nuc-MULTI | 0.8100 | 0.8098 | 0.4838 | 0.4533 | 0.4596 | 0.0658 |
| pbmc-1A-dm | 0.8397 | 0.8398 | 0.5421 | 0.6099 | 0.6099 | 0.0237 |
| pbmc-1C-dm | 0.8620 | 0.8618 | 0.6080 | 0.6480 | 0.6480 | 0.0329 |
| pbmc-ch | 0.8639 | 0.8639 | 0.6782 | 0.6050 | 0.6048 | 0.0826 |
| pdx-MULTI | 0.7369 | 0.7367 | 0.4321 | 0.3490 | 0.3481 | 0.0909 |
| HEK-HMEC-MULTI | 0.8139 | 0.8143 | 0.4928 | 0.5422 | 0.5412 | 0.0349 |
| HMEC-rep-MULTI | 0.7422 | 0.7421 | 0.6367 | 0.2967 | 0.2955 | 0.2003 |
| J293t-dm | 0.6076 | 0.6057 | 0.2436 | 0.2222 | 0.2222 | 0.0751 |
| hm-12k | 0.9981 | 0.9981 | 0.9694 | 0.8897 | 0.8916 | 0.0134 |
| mkidney-ch | 0.7080 | 0.7078 | 0.6031 | 0.3970 | 0.3975 | 0.2300 |
| pbmc-1B-dm | 0.8414 | 0.8416 | 0.4688 | 0.5350 | 0.5289 | 0.0281 |
| pbmc-2ctrl-dm | 0.9359 | 0.9358 | 0.7004 | 0.6900 | 0.6891 | 0.0499 |
| pbmc-2stim-dm | 0.9340 | 0.9340 | 0.6885 | 0.6857 | 0.6865 | 0.0529 |
| **All-16 Mean** | **0.8188** | **0.8186** | **0.5903** | **0.5253** | **0.5252** | **0.0765** |

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 4. Internal Ambient Panel & 1-Type Negative Control (Paired Same-Scorer)

| Dataset | SoupX (empty) | v0.8.0 Empty / De Novo | v0.8.1 Empty Rem / Ret | v0.8.1 De Novo Rem / Ret |
|---|---:|---:|---:|---:|
| heart_1k_v3 (paired CM/non-CM) | 70.8% | 88.41% / 84.49% | **88.44%** / 98.58% | **84.64%** / 98.82% |
| hgmm_1k_v3 | 89.2% | 85.84% / 84.99% | **85.84%** / 99.64% | **85.00%** / 99.69% |
| hgmm_10k_v3 | 93.1% | 92.66% / 79.15% | **92.65%** / 98.36% | **79.15%** / 98.71% |
| HEK293T 1-type control (med rho / dbl) | — | 0.000014 / 0.00% | — | **0.000014** / **0.00%** |

### 5. Null Calibration (All 5 Mandatory Classes), Repeatability & Runtime Scaling

| Check / Stress Test | v0.8.0 | v0.8.1 Result |
|---|---:|---:|
| Class 1 depth nulls: pbmc5p Poisson / depth_ramp_10x / nb25 / nb40 (K_raw > 0) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** (0 false dbl) |
| Class 1 5x thinning 10x_pbmc_5p_v2 (overall / within-thin / unthin / between r; gap) | 0.690 / 0.422 / 0.512 / 0.555; 2.37 pp | **0.696 / 0.414 / 0.527 / 0.560; 2.55 pp** |
| Class 1 open-tier multitype_pbmc5p_thin5x Spearman r | +0.4212 | **+0.4213** |
| Class 2 col-shuffle 10x_pbmc_5p_v2 (kNN-15 / flips) | 1.0000 / 7 | **1.0000 / 11** |
| Class 2 row-shuffle 10x_pbmc_5p_v2 (kNN-15 / flips) | 1.0000 / 15 | **1.0000 / 14** |
| Class 2/3 2-batch pbmc_scvi (seed kNN-15 / row-shuffle kNN-15) | 0.9968 / 0.9961 | **0.9966 / 0.9971** |
| Class 3 5-seed 10x_pbmc_5p_v2 (min kNN-15 / union flips) | 1.0000 / 4.51% | **1.0000 / 4.66%** |
| Class 4 batch role-swap max abs delta prob (open null4) | 0.0000 | **0.0000** |
| Class 5 structureless 17k-gene 5k / 20k / 60k (K_raw / false dbl) | 0 / 0 / 0 (0 dbl) | **0 / 0 / 0** (0 false dbl) |
| 4x same-seed PyTorch 2.8.0+cu128 (sc3_dbl / hto_dbl / pbmc_5p flips, 0 warn) | 0.00% / 0.00% / 0 | **1.15% / 0.00% / 0** |
| 4x same-seed PyTorch 2.16 (sc3 / hto / pbmc_5p; 8x in-proc pbmc_5p) | 0.00% / 1.18% / 0.00% | **0.00% / 0.55% / 0.00% / 0.00%** |
| Weak-signal controls: 20t 3x pur15 / 30t 4x pur15 / 300g 10t | 0.440 / 0.630 / 1.000 | **0.387 / 0.559 / 1.000** |
| Smart-seq2 transform drift / save-load max diff | 0.13% / 0.0 | **0.0000% / 0.0** |
| Scale PyTorch 2.8: sc3_dbl wall & VRAM / parse_10x_organoid wall & VRAM | 95.9s 24.5 GiB / 50.0s 15.8 GiB | **93.0s 24.5 GiB / 43.8s 11.6 GiB** |
| Scale PyTorch 2.16: 100k stacked PBMC / 1.06M cells (2.23B nnz, fresh VmHWM) | 66.3s 16.6 GB / 580.3s 21.9 GB / 56.4 GB RSS | **55.2s 14.2 GB / 538.1s 16.70 GB / 56.37 GB RSS** |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

## Known Issues & Honest Limitations

- **Cross-species tail in `denoise()` (`hgmm_1k_v3`, both directions):** On pure-human cells, >5% mouse share stays 1/491 raw (0/491 clean) and p99 drops 3.198% to 2.023% (max 5.48% to 6.46%). On pure-mouse cells, >5% human share rises 2/532 to 15/532 raw (p99 3.141% to 12.276%, vs undenoised raw 0/532, 4.155%) and 1/532 to 4/532 on `meniscus_clean` (p99 4.222%–4.575%); filter doublets and ambient counts before `denoise()`.
- **Isolated `denoise()` wall time:** Per-call full-transcriptome `denoise()` on `hgmm_1k_v3` (112,137 genes) takes 6.91–7.21 s vs 0.88–1.24 s in v0.8.0 (5.8x–7.9x; Kang 2.50 vs 1.09 s; Class-5B 60k null with 100-gene denoise 18.98 vs 11.46 s), trading wall time for the 8/8 open MCV accuracy sweep.
- **Per-cohort `Z_rate` integration & memory spread:** Moving `X_meniscus` to `Z_rate` raises Clean-7 (+0.0033) and All-9 (+0.0010), while lowering 4/9 cohorts (`kang` -0.0193 cross-run, `immune` -0.0199, `op_dkd` -0.0046, `wilk` -0.0023). Reserved VRAM rises on 5/11 anchors (to 1.21x) and Kang 3x (1.65x–1.76x); `wilk` alloc VRAM rises 4.97 to 5.85 GiB and `sc3` RSS 14.4 to 16.0 GiB.
- **Kang 3x thinning range across configs:** Across 14 test configurations (`batch_key=None` and `'replicate'`, CPU/CUDA), `knn15_same` spans 0.5809–0.5972, `LinProbe AUROC` spans 0.5840–0.6242 (one config above 0.62), and `||Z||` B/A spans 0.842–0.889 (one config below 0.85).
- **Doublet repeatability & `stoeckius_cbmc_8k`:** On PyTorch 2.8, 4x same-seed `sc3_dbl` flipped 7/610 calls (1.15%, max d_prob 0.0847), while `hto_dbl` (0/1080) and `pbmc_5p` (0/603) had 0 flips. On PyTorch 2.16 without global CUDA determinism, `mkidney-ch` (1.85–2.09%) and `HMEC-orig-MULTI` (2.70–2.89%, v0.8.0 path) show CUDA reduction jitter; CPU is bit-exact on the same ISA. `stoeckius_cbmc_8k` moves 0.2172 to 0.2107 AUPRC.
- **5x depth thinning, weak mixtures & `NB(theta=3)` gene-sig null:** Because doublet scoring stays on `Z_snr`, 5x-thinned `10x_pbmc_5p_v2` keeps Spearman r = +0.4213 (gap 2.55 pp). Weak 20-type 3x / 30-type 4x mixtures score 0.387 / 0.559 15-NN purity in `Z_rate`. On `NB(theta=3)` 17k nulls, `K_raw = 0` and 0 false doublets hold, while `gene_significance > 0.5` is 3.7–4.0% on real depths and 100% on uniform-Dirichlet(0.5).
- **Non-raw inputs & structureless null caveats:** Non-integer and binary 0/1 matrices emit a `UserWarning` (including past row 32,768 on `backed='r'` AnnData) and still extract `K_star = 1..4` depth factors. On structureless 5k/20k/60k nulls, `K_star = 0` short-circuits before the >50k IVF path and makes zero depth correlation vacuous; 1.06M fresh-process peak host RSS (`VmHWM`) is 56.37 GB.
- **Scaled-count PCR trade & `return_sparse_operator` change:** Removing `round(X/phi)` eliminates the half-integer `phi` cliff at a small MSE trade on 40x synthetic counts (0.0226 vs 0.0081). `denoise(return_sparse_operator=True)` now returns `(K_loo, L)` (zero-diagonal reversible operator) for N <= 100,000 and `(P_1, L)` above 100,000. On PANBIOTA 5-seed Kang chains, DA flips are 0.00% with clean `(N, 0)` abstention.
- **Planted doublets in ambient cleanup & held-out blind trades:** On planted cross-lineage doublets in ambient cleanup (v0.8.0 path), minor-partner marker retention is 9.1%; filter predicted doublets before decontamination. On held-out blind cohorts (26/26 runs, 0 warnings), latent ranks move 2nd/2nd/1st to 2nd/3rd/1st (Batch -0.0104, Total +0.0127), doublet AUPRC -0.0023 (F1 +0.0103), 5-seed flips 4.49% to 4.62%, and 5k null wall 1.31x.

<details>
<summary>Fixed Constants Inventory (dimensionless constants remaining in src/meniscus/)</summary>

| Module | Constants | Role & Audit Status |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60_000_000`, 16_000_000 chunk | Sharding below `int32` 2^31 and PyTorch 2^24 limits (infrastructure) |
| `_spectral.py` | `_ASINH_SCALE = 2.0`, 56-node Chebyshev-SVD (`mu <= 400` exact PMF / 64-pt Gamma quadrature), `K_max = 128`, `n_null <= 15_000`, 1.08 3-draw parallel-analysis margin, Krylov tol 2e-3, `theta` clamp `[1, 500]` / `[2, 50]`, `L_ref = median(L_eff)` in `depth_norm_rate_svd` | Zero hand-set literals in `_wiener_gene_weights`; 1.08 is the 1 remaining original cliff from v0.7.0 (down from 5); `L_ref` inside `log1p(X_eff * L_ref / L_eff)` (`_spectral.py:1434`) is a smooth sloped convention tracked for v0.8.2 |
| `_doublet.py` | `_PASS2_MC_REPS = 4` (pooled synthetic replicates, flat across R = 1, 2, 4, 8), `k_hom = min(15, n_ref - 1)`, `thr = 2.0`, `pi` clip 0.45, `exp(0.5 * llr)`, bridge JSD slack 0.025, ratio floors 0.25, `n_syn <= 40_000`, `n_thin <= 12_000`, IVF above 50_000 refs | Eliminates 0.26^4 gate and `k_min = 10` floor; `thr = 2.0`, `exp(0.5 * llr)`, and bridge slack 0.025 tracked for future derivation |
| `_ambient.py` | `f_dep^3` fractional depletion prior, 0.025-nat JSD merge floor, `mu_g > 0.5` rare-gene floor, geometric `th = 1` EBIC guard, 1x empirical empty-droplet excess SD (`p_soup_hi = clamp(p_amb + sd_frac, max=1)`) | 1x `sd_frac` multiplier verified flat across 0.5x–4x; `f_dep^3` and `th = 1` tracked for future derivation |
| `_alignment.py` | Q98 norm clip, `M_max = 128`, damping 0.5 (flat), deterministic medoid-Gonzalez float64 Lloyd (`<= 20` iters) | Deterministic multi-batch alignment invariant to seed, row order, `-Z`, and orthogonal rotations |
| `_denoising.py` | `N <= 100_000` for `K_loo` vs `P_1`, gene-block floor 16, `k = max(min(15, N - 1), min(50, round(0.35 * sqrt(N))))`, Newton-bisection cap 32 / tol 1e-12 | Zero `round()` cliff (smooth `min(1, X_eff)`); solver cap 32 & tol 1e-12 verified flat |
| `model.py` | Adaptive empty-droplet ceiling `u_max in [50, 500]`, 0.5 effective-molecule richness threshold, `mu_eff <= 0.5` (5 steps) for unlabelled `transform()` | Input validation and scale-invariant query PCR estimation |

</details>

## Citation

```bibtex
@software{meniscus2026,
  author = {Tarashansky, Alexander},
  title = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year = {2026},
  version = {0.8.1},
  url = {https://github.com/openevidence/meniscus}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
