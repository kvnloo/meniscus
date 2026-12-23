# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Meniscus replaces the four-tool single-cell preprocessing chain — ambient RNA removal, doublet detection, normalization plus HVG-PCA, and batch integration or denoising — with one Negative Binomial count-physics model.

Built on row-block streamed sparse shards (under 2^31 nonzeros per shard, with backed AnnData support), v0.8.4 fits 1,059,210 real-density 10x cells (2.234B nonzeros, 23,036 active genes) in 810.2 s presorted at 4 threads (16.72 GiB alloc VRAM, 31.50 GiB reserved, 31.77 GiB RSS, 0 warnings; vs 735.8 s / 16.70 GiB / 31.50 GiB / 31.76 GiB in v0.8.3).

Across 9 independent open multi-batch cohorts, Meniscus v0.8.4 reaches 0.7009 All-9 mean scIB (0.7003 on the 7-cohort core panel, +0.0018 vs v0.8.3; 0.7291 on 7 clean integer cohorts) with v0.8.1's 0.7620 All-7 original atlas mean (carried from v0.8.1).

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## What Is New in v0.8.4

- **Canonical known-batch `transform()` alignment (`_alignment.py`, `model.py`):** Uses the fitted ridge operator (`align_state_`) for known reference batches, cutting drift 2.54x–84.71x across 6 real cohorts (10.92x–84.71x on 4 cohorts; 2.54x–3.54x on 16- and 23-batch atlases) with exact row independence (<= 9.5e-7).
- **Preserved unseen-batch defaults & robust labels (`model.py`):** Keeps v0.8.3's 15-NN local alignment on unseen batch labels when `unseen_batch=False` (0.0000 OOD AUROC delta across 5/5 real benchmarks & 8/8 `immune` seeds) and keeps `unseen_batch=True` in unshifted raw rate space. Persists `batch_key_`, handles float-upcast `NaN` labels, empty `N_q == 0` queries, mixed OOD (0.0), and v0.8.0–v0.8.3 checkpoints.
- **Deterministic k-means & CPU float64 CDF sampling (`_matrix.py`, `_alignment.py`, `_doublet.py`):** Replaces CUDA `torch.multinomial` and `index_add_` centroids with strict CPU float64 CDF sampling (`right=True`) and 8,192-row float64 GEMM centroids. Hits 0 same-seed flips on 6/7 cohorts, cuts `lupus300` 5-seed false calls 84% (7,212 to 1,145; seeds 2–4 still emit 149–592), and trims 100k reserved VRAM 1.19 GiB.
- **Backed `denoise()` & input-validation fixes (PR #10, `@kvnloo`):** Fixes chunked `denoise()` on `backed='r'` AnnData (0.0 diff vs in-memory), supports boolean masks and empty gene lists in `genes=`, and safely handles non-numeric ambient columns. Leaves `_ambient.py`, `_spectral.py`, and `_denoising.py` byte-identical to v0.8.3 (2/4 sealed slots preserved; no new sealed claim).

### Two-Space Architecture: Homoskedastic SNR Detection vs Depth-Invariant Rate Embedding

In v0.8.0, `asinh`-Pearson residuals gave exact zero-rank null calibration (`K_raw = 0`) because null variance equals 1 across all depths, but biological signal scaled as sqrt(L_i) in the Poisson regime — separating 3x-thinned cells from unthinned replicates of the same donors.

Since v0.8.1, Meniscus decouples these two roles with zero dataset switches. Homoskedastic `asinh`-Pearson (`Z_snr`) performs `K_raw` rank testing, Smyth (2004) gene weighting (`_wiener_gene_weights`), doublet detection, and rare-lineage ambient micro-clustering.

Whenever `K_raw > 0`, Meniscus computes the exported cell embedding `X_meniscus` (`Z_rate`) on globally centered `log1p(X_eff * L_ref / L_eff)` (pseudo-count 1 at `L_ref = median(L_eff)`, inventoried below) weighted by the same gene weights, with exact `Z_rate = mv(V_k)` projection (0.0000% Smart-seq2 `transform()` drift).

### Core Highlights (v0.8.1–v0.8.4)

- **Structured 3x-thinning depth invariance:** On Kang 2018 PBMC control cells (12,315 x 15,706, 8 donors, half thinned 3x), kNN-15 same-condition mixing stays at 0.5827 (vs 0.8590 in v0.8.0), linear-probe AUROC at 0.5856 (vs 0.9468), and norm ratio B/A at 0.8834 (downstream Fulcrum 0.9.0 false DA 0.03%/0.38% and 0/0 state shifts).
- **Reversible co-neighbor 2-source LOMO denoiser (`denoise()`):** Runs a smooth per-gene leave-one-molecule-out `(K, own)` weight solve on an adaptive kNN graph (`k = max(min(15, N-1), min(50, 0.35*sqrt(N)))`, bandwidth rank `max(4, k//3)`), with 0.0 disjoint leakage, `w_0 = 0`, and bounded-memory streaming `axis='cells'`.
- **Empirical empty-droplet overdispersion (`p_soup_hi`):** Adds method-of-moments empty-droplet excess SD to the ambient ceiling when `empty_adata` is supplied, lifting `10x_heart_10k_v3` Erythroid removal by +13.76 pp (40.24% to 54.00%, min100 51.16%) while preserving Platelet (99.95%–99.99%) and OPC (99.77%) retention.
- **Full-backed validation & ecosystem stability:** `backed='r'` AnnData streams non-integer and binary 0/1 `UserWarning` checks across all chunks past row 32,768. In PANBIOTA 5-seed Kang chains, v0.8.0+ cuts downstream DA seed flips from 71.90% to 0.00% with cluster ARI 1.0000 and clean `(N, 0)` null abstention.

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

# Per-gene weights and components in adata.var:
w_gene = adata.var["meniscus_gene_weight"]              # composite weight sqrt(p_sig * s_bio) * f_win
w_sig  = adata.var["meniscus_gene_significance"]        # Smyth-2004 / EMG posterior significance p_sig
w_amp  = adata.var["meniscus_gene_amplitude"]           # biological variance share s_bio
w_fwin = adata.var["meniscus_gene_within_batch_share"]  # within-batch variance share V_win / V_tot
w_svd  = adata.var["meniscus_gene_svd_scale"]           # Z_rate SVD column scale w_gene / sqrt(V_tot)
```

For SciPy CSR inputs (`out = model.fit_transform(X_csr, batch_idx=batches)`), the same arrays and `has_latent_structure` flag are returned in the output dictionary. Checkpoints saved with `model.save()` store `emb_mode`, `ambient_fraction`, and row fingerprints, and load legacy v0.8.0/v0.8.1 archives cleanly for both `transform()` and `denoise()`.

---

## Benchmarks

Open-tier benchmarks (Tables 1, 2A, and Table 5) ran paired in fresh OS subprocesses on NVIDIA H200 (ambient, doublet, MCV, null, `hgmm_1k`, Kang 3x, 40k streaming) and H100 (scIB, 100k PBMC, 40k dense, and 2 PyTorch 2.8 repeatability rows) GPUs with PyTorch 2.8.0+cu128 and `scib-metrics` 0.6.3 (0 unexpected warnings; the 2 fractional scIB cohorts emit the expected non-integer `UserWarning`).

Table 1B reports the paired blind held-out evaluation of v0.8.1 on H100 (v0.8.2–v0.8.4 preserve 2 of 4 sealed slots, leave `_ambient.py`, `_spectral.py`, and `_denoising.py` math untouched in v0.8.4, and make no new sealed-tier claim).

Original 7-atlas, 16-dataset Xi & Li (2x paired on shipped wheels), repeatability, and 1.06M scale benchmarks were measured on an NVIDIA H100 80 GB GPU with PyTorch 2.16.0+cu132. Embedded figures show the earlier v0.5.0 plates (which carry legacy "Held-out" panel labels); current v0.8.4 numbers and split disclosures appear below.

### 1. Independent Open-Tier Benchmarks (PyTorch 2.8.0+cu128)

Rows marked *(carried v0.8.3)* use unchanged `_ambient.py` / `_denoising.py` modules (not re-run on PyTorch 2.8 in v0.8.4; PyTorch 2.16 paired checks confirmed <= 0.18 pp ambient drift and exact 0.00000 MCV parity).

| Open-Tier Dataset / Metric | Best Incumbent | v0.8.3 (paired) | v0.8.4 Result |
|---|---:|---:|---:|
| Next GEM barnyard doublets sc3_v3_nextgem_hgmm10k_dbl (AUPRC / F1) | scDblFinder 0.9808 / Scrublet 0.9181 | 0.9798 / 0.8796 | **0.9798 / 0.8645** |
| 4-HTO cell hashing doublets gse152981_pbmc_hto_dbl (AUPRC / F1) | Solo 0.5231 / Solo 0.5569 | 0.5349 / 0.4278 | **0.5361 / 0.4343** |
| Barnyard doublets 10x_hgmm_1k_v2_dbl (AUPRC / F1) | scDblFinder/scds/DoubletFinder 1.0000 / Scrublet 0.7500 | 1.0000 / 0.4000 | **1.0000 / 0.3750** |
| CITE-seq doublets stoeckius_cbmc_8k (AUPRC / F1) | — | 0.2107 / 0.0841 | **0.2048 / 0.0836** |
| Open ambient sc3_v3_nextgem_hgmm10k (empty / de novo cross-sp rem) *(carried v0.8.3)* | scAR 98.97% (SoupX 91.17%) | 95.37% / 86.74% | **95.37% / 86.74%** |
| Open ambient 10x_20k_pbmc_ht_nextgem (empty / de novo unfloored rem) *(carried v0.8.3)* | — (min100 scAR 83.32%) | 70.19% / 58.44% | **70.19% / 58.44%** |
| Open ambient 10x_pbmc_5p_v2 (empty / de novo equal-lineage unfloored rem) | — (min100 decontX 74.17%) | 50.52% / 52.19% | **50.10% / 52.18%** |
| Open ambient 10x_e18_mouse_brain_multiome (empty / de novo min100 rem) *(carried v0.8.3)* | scAR 67.61% | 66.73% / 58.89% | **66.73% / 58.89%** |
| Open ambient 10x_heart_10k_v3 (empty / de novo min100 rem) *(carried v0.8.3)* | decontX 61.31% | 51.16% / 52.84% | **51.16% / 52.84%** |
| Known-batch `transform()` drift: kang / pancreas / muscle_ss2 / pbmc_scvi | — | 5.13% / 6.93% / 11.04% / 2.04% | **0.15% / 0.64% / 1.01% / 0.02%** |
| Known-batch `transform()` drift: human_lung (16b) / immune_hum_mou (23b) | — | 11.25% / 11.39% | **3.18% / 4.48%** |
| MCV denoising 10x_pbmc_5p_v2 matched-2k (p=0.9 / p=0.5 dev) *(carried v0.8.3)* | — | 0.40979 / 0.81856 | **0.40979 / 0.81856** |
| MCV denoising 10x_neuron_10k_v3 matched-2k (p=0.9 / p=0.5 dev) *(carried v0.8.3)* | scVI 0.5248 (p=0.9) | 0.52186 / 0.92785 | **0.52186 / 0.92785** |
| Kang 3x structured thinning (kNN-15 same / LinProbe AUROC / unit-Z AUROC) | ideal 0.50 / 0.50 / 0.50 | 0.5809 / 0.5840 / 0.6389 | **0.5809 / 0.5840 / 0.6389** |

### 1B. Independent Blind Held-Out Aggregates (v0.8.1 Evaluated; PyTorch 2.8.0+cu128)

Evaluated paired on v0.8.1 vs v0.8.0 on untouched held-out cohorts (26/26 runs monitored, 0 warnings; aggregate metrics only, private dataset identities withheld). Neither v0.8.2, v0.8.3, nor v0.8.4 consumed a new sealed slot, and none claims an additional sealed-tier gain.

| Sealed Track (Aggregate) | Best Incumbent | v0.8.0 (paired) | v0.8.1 Result (held-out baseline) |
|---|---:|---:|---:|
| Validated primary doublet (n=1): AUPRC / AUROC / Brier | scds 0.4885 / Solo 0.8009 / scDblFinder 0.0711 | 0.5265 / 0.8439 / 0.0536 | **0.5242 / 0.8435 / 0.0537** (#1 all 4) |
| Validated primary doublet (n=1): F1_auto / ties at 1.0 / 4x same-seed | scDblFinder 0.5211 | 0.5157 / 0.0% / 0.00% | **0.5260 / 0.0% / 0.00%** (#1 F1, 0.62x VRAM) |
| Ambient empty (n=3): unfloored rem / ret / min100 rem / ret | decontX 60.48% / scAR 63.73% | 52.10% / 95.03% / 53.93% / 96.78% | **52.28% / 94.97% / 54.14% / 96.77%** |
| Ambient de novo (n=3): unfloored rem / ret / min100 rem / ret | — | 42.28% / 95.87% / 45.94% / 97.00% | **42.28% / 95.86% / 45.98% / 97.00%** |
| MCV denoising (n=3, 15k cap, matched-2k): Poisson dev / sqrt MSE / cell r | scVI 0.2788 / MAGIC 5.1077 / 0.4629 | 0.2736 / 5.4398 / 0.4580 | **0.2727 / 5.4274 / 0.4597** (#1 dev, 3/3) |
| Latent integration (n=3, `scib-metrics` 0.6.3): Total / Bio / Batch | scVI 0.5453 / Harmony 0.5348 | 0.5608 / 0.5125 / 0.6332 | **0.5735 / 0.5406 / 0.6228** (#1 Total, 0.81x wall) |
| Sealed 5-seed stability: true union flips / max d_amb / min kNN-15 | — | 4.49% / 0.0527 / 1.0000 | **4.62% / 0.0584 / 1.0000** (same-seed 0.00%) |
| Structureless 17,031-gene 5k / 20k / 60k: K_star / false dbl (via K_star=0 switch) | — | 0 / 0 / 0 (0 dbl) | **0 / 0 / 0** (0 dbl, 0.85x–1.31x wall) |

### 2. Multi-Batch Latent Integration (`scib-metrics` 0.6.3)

#### 2A. Independent Open-Tier Cohorts (9 Cohorts, PyTorch 2.8.0+cu128)

| Cohort | Input Scale (`frac_non_int`) | Scanpy PCA50 | v0.8.3 Total | v0.8.4 Bio | v0.8.4 Batch | v0.8.4 Total |
|---|---:|---:|---:|---:|---:|---:|
| parse_10x_organoid | Integer (0.0000) | 0.4994 | 0.6896 | 0.6150 | 0.8005 | **0.6892** |
| wilk_seqwell_covid | Integer (0.0000) | 0.5764 | 0.6462 | 0.6462 | 0.6457 | **0.6460** |
| kang_ifnb_clean | Integer (0.0000) | 0.5150 | 0.7918 | 0.7900 | 0.8240 | **0.8036** |
| op_dkd_kidney | Integer (0.0000) | 0.5700 | 0.7047 | 0.7510 | 0.6360 | **0.7050** |
| kidney_multiome_obstruction | Integer (0.0000) | 0.6197 | 0.7170 | 0.8062 | 0.5831 | **0.7170** |
| tms_aging_pancreas_10x | Integer (0.0000) | 0.6442 | 0.7799 | 0.8413 | 0.6885 | **0.7802** |
| tms_aging_muscle_ss2 | Integer (0.0000) | 0.6432 | 0.7627 | 0.8191 | 0.6788 | **0.7630** |
| **Clean-Integer Mean (7)** | **Integer (0.0000)** | **0.5811** | **0.7274** | **0.7527** | **0.6938** | **0.7291** |
| scib_human_lung | Fractional (0.9181) | 0.5480 | 0.6510 | 0.7043 | 0.5711 | **0.6510** |
| scib_immune_hum_mou | Fractional (0.0240) | 0.4843 | 0.5534 | 0.6079 | 0.4722 | **0.5536** |
| **All-9 Open Mean** | **7 int + 2 frac** | **0.5667** | **0.6996** | **0.7312** | **0.6555** | **0.7009** |

#### 2B. Original 7-Atlas Panel (v0.8.1 Baseline; `_spectral.py` & `_alignment.py` Unchanged in v0.8.2)

All 7 atlases below were scored during model selection (not held-out). Three files hold non-integer batches in `layers['counts']` (`human_pancreas` 42.8%, `Immune_ALL_human` 7.9%, `Lung_atlas_public` 91.8%); v0.8.0 and v0.8.1 are paired unrounded, and v0.8.2 stays within run-to-run CUDA spread on 6/7 atlases (0.0 on pbmc/pancreas/heart, 1.8e-5 retina, 0.086 Immune, 8.4 [0.66% rel] spleen; 6.7e-6 Lung).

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

### 3. Doublet Detection (16 Real Xi & Li Benchmarks, 2x Paired on Shipped Wheels, PyTorch 2.16)

Across all 16 datasets (2x paired runs per version on the shipped v0.8.1 and v0.8.2 wheels, 0 warnings), v0.8.2 has 0 ties at 1.0 and reaches 0.8187 AUROC, 0.5902 AUPRC, 0.5251 auto-F1 (2.23x Scrublet 0.236), and 0.0765 Brier score (within run-to-run spread of paired v0.8.1).

| Dataset | v0.8.1 AUROC | v0.8.2 AUROC | v0.8.2 AUPRC | v0.8.1 F1 | v0.8.2 F1 | v0.8.2 Brier |
|---|---:|---:|---:|---:|---:|---:|
| HMEC-orig-MULTI | 0.7863 | 0.7863 | 0.4936 | 0.3352 | 0.3349 | 0.0915 |
| cline-ch | 0.6209 | 0.6209 | 0.4255 | 0.2827 | 0.2827 | 0.1446 |
| hm-6k | 0.9993 | 0.9993 | 0.9763 | 0.8586 | 0.8586 | 0.0071 |
| nuc-MULTI | 0.8098 | 0.8098 | 0.4838 | 0.4596 | 0.4596 | 0.0658 |
| pbmc-1A-dm | 0.8398 | 0.8398 | 0.5421 | 0.6099 | 0.6099 | 0.0237 |
| pbmc-1C-dm | 0.8618 | 0.8618 | 0.6080 | 0.6480 | 0.6480 | 0.0329 |
| pbmc-ch | 0.8651 | 0.8651 | 0.6793 | 0.6062 | 0.6062 | 0.0825 |
| pdx-MULTI | 0.7361 | 0.7361 | 0.4318 | 0.3489 | 0.3489 | 0.0910 |
| HEK-HMEC-MULTI | 0.8142 | 0.8142 | 0.4928 | 0.5428 | 0.5428 | 0.0349 |
| HMEC-rep-MULTI | 0.7421 | 0.7421 | 0.6367 | 0.2955 | 0.2955 | 0.2003 |
| J293t-dm | 0.6057 | 0.6057 | 0.2436 | 0.2222 | 0.2222 | 0.0751 |
| hm-12k | 0.9981 | 0.9981 | 0.9694 | 0.8916 | 0.8916 | 0.0134 |
| mkidney-ch | 0.7078 | 0.7082 | 0.6031 | 0.3961 | 0.3963 | 0.2301 |
| pbmc-1B-dm | 0.8416 | 0.8416 | 0.4688 | 0.5289 | 0.5289 | 0.0281 |
| pbmc-2ctrl-dm | 0.9358 | 0.9358 | 0.7004 | 0.6891 | 0.6891 | 0.0499 |
| pbmc-2stim-dm | 0.9340 | 0.9340 | 0.6885 | 0.6865 | 0.6865 | 0.0529 |
| **All-16 Mean** | **0.8186** | **0.8187** | **0.5902** | **0.5251** | **0.5251** | **0.0765** |

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 4. Internal Ambient Panel & 1-Type Negative Control (v0.8.1 Baseline; `_ambient.py` Unchanged)

Cleaned count matrices on the shipped v0.8.2 wheel agree with v0.8.1 to <= 1.1e-8 relative across all three datasets (1.4e-4 on `hgmm_10k_v3` empty mode from same-seed CUDA jitter).

| Dataset | SoupX (empty) | v0.8.1 Empty / De Novo | v0.8.1 Empty Ret | v0.8.1 De Novo Ret |
|---|---:|---:|---:|---:|
| heart_1k_v3 (paired CM/non-CM) | 70.8% | **88.44% / 84.64%** | 98.58% | 98.82% |
| hgmm_1k_v3 | 89.2% | **85.84% / 85.00%** | 99.64% | 99.69% |
| hgmm_10k_v3 | 93.1% | **92.65% / 79.15%** | 98.36% | 98.71% |
| HEK293T 1-type control (med rho / dbl) | — | **0.000014 / 0.00%** | — | — |

### 5. Null Calibration (All 5 Mandatory Classes), Repeatability & Runtime Scaling

| Check / Stress Test | v0.8.3 (paired) | v0.8.4 Result |
|---|---:|---:|
| Class 1 depth nulls: pbmc5p Poisson / depth_ramp_10x / nb25 / nb40 (K_raw > 0) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** (0 false dbl) |
| Class 1 open-tier multitype_pbmc5p_thin5x Spearman r | +0.4213 | **+0.4230** |
| Class 2 col-shuffle 10x_pbmc_5p_v2 (kNN-15 / flips) | 1.0000 / 11 | **1.0000 / 5** |
| Class 2 row-shuffle 10x_pbmc_5p_v2 (kNN-15 / flips) | 1.0000 / 14 | **1.0000 / 13** |
| Class 3 5-seed pbmc_5p / hm-6k / mkidney union flips (PyTorch 2.8) | 4.66% / 5.88% / 10.19% | **4.66% / 5.80% / 10.28%** |
| Class 3 5-seed sc3 / hto / HMEC-rep union flips (PyTorch 2.8) | 9.60% / 12.08% / 17.13% | **9.04% / 12.23% / 22.86%** |
| Class 3 shallow 300-UMI lupus300 5-seed total false dbl (seeds 0–4) | 7,212 (100% seed-flip) | **1,145** (0/0/592/404/149; 100% seed-flip) |
| Class 4 batch role-swap max abs delta prob (open null4) | 0.0000 | **0.0000** |
| Class 5 structureless 17k-gene 5k / 20k / 60k (K_raw / false dbl via K_star=0 switch) | 0 / 0 / 0 (0 dbl) | **0 / 0 / 0** (0 false dbl) |
| 4x same-seed PyTorch 2.8 paired (pbmc_5p / hto / sc3 / HMEC / hm-6k / lupus300) | 0 / 0 / 0 (dprob 0.086) / 0 / 0 / 0 | **0 / 0 / 0 (dprob 0.0) / 0 / 0 / 0** (6/7 zero-flip) |
| Same-seed PyTorch 2.16 (12x lupus300 s0 / 4x hto / 4x pbmc_5p / 4x sc3) | 29 / 0 / 0 / 0–12 flips | **0 / 0 / 0 / 0** flips (max dprob 0.0) |
| 4x same-seed residual jitter: xili_mkidney-ch / 100k 10-batch PBMC | 82 flips / 47 flips | **75 flips / 9 flips** |
| Backed `denoise()` & boolean `genes` (PR #10, vs in-memory) | ValueError / KeyError | **0.0 max diff / 0.0 max diff** (0 warnings) |
| 40k x 12k dense `denoise()` 0z & 1,500z wall / alloc / fit resv (PT2.8 H100) | 9.05s 1.05G 20.08G / 14.39s 1.05G 19.91G | **9.09s 1.05G 24.52G / 14.45s 1.05G 22.09G** |
| Smart-seq2 transform drift / save-load max diff | 0.0000% / 0.0 | **0.0000% / 0.0** |
| Scale PyTorch 2.8 H100: 100k 10-batch PBMC (wall, alloc, resv, RSS) | 118.13s / 6.95 GiB / 17.45 GiB / 11.14 GiB | **119.86s / 6.95 GiB / 16.26 GiB / 11.07 GiB** |
| Scale PyTorch 2.16 H100: 1.06M presorted (4t: wall, alloc, resv, RSS) | 735.8s / 16.70 GiB / 31.50 GiB / 31.76 GiB | **810.2s / 16.72 GiB / 31.50 GiB / 31.77 GiB** |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

## Known Issues & Honest Limitations

- **Cross-species tail in `denoise()` (`hgmm_1k_v3`, both directions):** Clean-molecule weighting cuts pure-mouse >5% human share from 15/532 (p99 12.276%) to 10/532 (p99 7.754%) raw and 4/532 (4.222%) to 3/532 (2.738%) on `meniscus_clean`, while pure-human stays 1/491 raw (p99 1.762%) and 0/491 clean (0.468%); filter doublets and ambient counts before `denoise()`.
- **Denoiser MCV trade (all 4 metrics):** On 8 open MCV splits, `L_j * (1 - rho_j)` weighting is 4 better / 4 worse on Poisson deviance (mean +0.000135; `pbmc_5p` improves, `neuron_10k` worsens), worse on 6/8 sqrt-MSE (mean +0.00045), lower on 8/8 per-cell Pearson r (largest drop 0.00035), and lower on 6/8 per-gene r (largest drop 0.00124); no accuracy gain is claimed.
- **Denoiser speed & gene-density scope:** Contiguous slicing recovers v0.8.1 speed when all genes are expressed (40k x 12k: 5.29 s vs 5.36 s v0.8.1 / 10.25 s v0.8.2; PT2.8 H100 14.04 to 11.36 s, +28.57 MiB RSS; 105k 17.48 s; 210k 37.64 s). Even 1 unexpressed gene falls back to the indexed path (9.69 s vs 5.46 s v0.8.1; 1,500z PT2.8: 11.72 s isolated, 11.70 to 12.10 s alternating); `hgmm_1k_v3` stays ~1.0 s.
- **Denoiser low-N vs high-N VRAM:** Peak `denoise()` VRAM rises under 1 GiB at <= 10k cells (50 to 483 MiB at 1k; 336 to 934 MiB at 10k) and drops sharply at >= 40k cells (1.32 to 1.05 GiB at 40k; 3.37 to 1.09 GiB at 105k).
- **Raw-CSR row order & `X_clean`:** `AnnData` `denoise()` is row-order-safe (4.5e-9 unfiltered, <= 4.9e-5 on 17k genes). Raw CSR without `Z` must stay in fit order (`X[perm]` warns). Fit-order `out['X_clean']` matches `fit_clean_fp` (0 warnings; discounts `(1 - rho_j)` twice like `meniscus_clean`).
- **Repeatability & shallow `lupus300` (v0.8.4):** Same-seed calls hit 0 flips on 6/7 cohorts (12/12 `lupus300` s0), with residual jitter on `xili_mkidney-ch` (82 to 75) and 100k PBMC (47 to 9). On `lupus300`, 5-seed false calls drop 84% (7,212 to 1,145), though seeds 2–4 still emit 149–592 calls (100% seed-varying); `HMEC-rep` 5-seed flips move 17.13% to 22.86% and `HEK293T` doublets 80 to 85.
- **Doublet F1 & `40k` reserved VRAM trades (v0.8.4):** Deterministic CDF sampling shifts seed-0 `sc3_dbl` F1 0.8796 to 0.8645 (5-seed 0.8749 to 0.8679 +/- 0.0065, AUPRC 0.9798; `hgmm_1k_v2` 0.4000 to 0.3750; `stoeckius_cbmc_8k` 0.2107 to 0.2048). Dense `40k x 12k` `fit` reserved VRAM rises +22.2% (24.52 GiB) / +10.9% (22.09 GiB) at unchanged allocated and `denoise()` VRAM; 100k drops 1.19 GiB.
- **Held-out known-batch F1 deltas (v0.8.4):** Despite 2.54x–84.71x lower known-batch reference drift across 6 cohorts, held-20% known-batch macro-F1 moves on `scib_human_lung` (0.7857 to 0.7651), `scib_immune_hum_mou` (0.6830 to 0.6767), and `pancreas` (0.9477 to 0.9439) while rising on `kang` (0.8515 to 0.8579), `muscle_ss2` (0.9488 to 0.9498), and `pbmc_scvi` (0.9343 to 0.9344).
- **5x thinning, weak mixtures, & Kang 3x range:** 5x-thinned `pbmc_5p` keeps Spearman r = +0.4230 (v0.8.3: +0.4213). Weak 20-type 3x / 30-type 4x mixtures score 0.387 / 0.559 15-NN purity (72 / 14 false doublets). Across 14 Kang 3x configs, `knn15_same` spans 0.5809–0.5972, AUROC 0.5840–0.6242, and B/A 0.842–0.889.
- **Nulls & non-raw inputs:** On `NB(theta=3)` 17k nulls, `K_raw = 0` and 0 doublets hold while `gene_significance > 0.5` is 3.7–4.0% (100% on uniform-Dirichlet(0.5)). Non-integer and binary 0/1 inputs emit `UserWarning` (past row 32,768 on `backed='r'`) and extract `K_star = 1..4` depth factors; on 5k/20k/60k nulls, `K_star == 0` short-circuits before doublet/ambient/IVF.
- **Matching null SVD solver (`N > G > 15,000`):** On 100k PBMC (`N = 105,480 > G = 17,031`), matching Krylov shifts `K` 61 to 59 (3.9%–4.0% doublet shifts) and raised v0.8.3 reserved VRAM (15.06 to 17.45 GiB, trimmed back to 16.26 GiB in v0.8.4) at unchanged allocated VRAM.
- **Scaled-count PCR, `return_sparse_operator`, PR #8, & planted doublets:** Smooth `min(1, X_eff)` trades 40x PCR MSE (0.0226 vs 0.0081). `return_sparse_operator=True` returns `(K_loo, L)` for N <= 100k and `(P_1, L)` above. PR #8 adds ~0.8 ms on 600-cell labelled-unseen queries while cutting 4x-PCR error 58% and 100k RSS 160 MB. Planted cross-lineage doublets retain 9.1% minor markers; filter doublets first.
- **v0.8.1 blind held-out baseline trades (Table 1B):** Latent ranks moved 2nd/2nd/1st to 2nd/3rd/1st (Batch -0.0104, Total +0.0127), doublet AUPRC -0.0023 (F1 +0.0103), 5-seed flips 4.49% to 4.62%, and 5k null wall 1.31x; v0.8.2–v0.8.4 preserve 2 of 4 sealed slots and claim no additional sealed gain.

<details>
<summary>Fixed Constants Inventory (complete audit inventory of fixed constants in src/meniscus/)</summary>

| Module | Constants | Role & Audit Status |
|---|---|---|
| `_matrix.py` | `max_block_nnz = 60_000_000`, `read_chunk_rows = 32_768`, 16M / 12M nnz chunks, 2M-point strided quantile subsample above 2^24, int32 CSR guard < 2^31 | Sharding below int32 2^31 and PyTorch 2^24 limits (infrastructure) |
| `_spectral.py` | `_ASINH_SCALE = 2.0`, 56-node Chebyshev-SVD (ranges (-2, 18) / (-28, 4), 512-pt grid, SVD tol 1e-8 / 1e-9, cache 256, `mu <= 400` exact PMF <= 6000 terms / 64-pt Gamma quadrature), `K_max = 128`, `n_null <= 15_000` (6M null-draw chunk, Poisson rate clamp 1e6), 1.08 3-draw parallel-analysis margin, Krylov tol 2e-3 (oversampling +10/+12/+14, null rank 16, 512-vec Ritz recycle, rank schedule 50, iters 3–12), 65,536-row chunks, EM start `pi1 = 0.5`, `s_x >= 20` (`eff_sx >= 1`), PCR estimator Q25 Fano among lowest-mean Q25 genes (`n_val >= 16`, shrink `n/(n+10)`), dispersion window `alpha in (1e-4, 50)` / `eff_mu2 > 1e-3`, log-normal hyperprior -2.3 / `tau2 = 0.5` (bounds [-5, 2] / [0.05, 1.5]), `theta` clamps [1, 500] / `th_med in [2, 50]` / `theta_out in [1, 1000]`, variance floors 1e-6 (bind for single-nonzero genes above ~480k cells), `L_ref = median(L_eff)` in `log1p(X_eff * L_ref / L_eff)` (`_spectral.py:1360, 1378`) | Zero hand-set literals inside `_wiener_gene_weights` itself (its inputs pass through `_ASINH_SCALE`, [2, 50] `th_med`, and `s_x >= 20` upstream); 1.08 is the 1 remaining original tracked cliff from v0.7.0; `L_ref` inside `log1p` is a smooth sloped convention; PCR quantiles & dispersion hyperprior tracked for v0.9.0+ |
| `_doublet.py` | `_PASS2_MC_REPS = 4` (flat across R = 1, 2, 4, 8), `n_passes = 2`, `k_nn = clamp(sqrt(Nb), 15, 60)` (`max(3, Nb-1)` below 16), `k_hom = min(15, n_ref - 1)`, `kc_sp = 3 * k_nn`, Gaussian bandwidth rank `k/2`, density-ratio add-half +0.5, `max_genes = 500` co-expression panel (`det in [0.01, 0.90]`, EB pseudo-count 5), `M_raw = clamp(0.5*sqrt(Nb), 2, 32)` lineages (`w_core >= 0.02`, Dirichlet +10 * p_bulk, 4 Newton steps <= 0.3, `alpha in [0.05, 0.95]`), small-sample switches (`Nb < 15/25`, `n_avail < 10`), MAD/SD floors 0.05 / 0.15 / 0.15 / 0.25, 2-SE James-Stein gate (`4.0 * se^2`), covariate weights 0.5 (depth) & 0.35 (richness, LLR, PMI), `thr = 2.0`, `pi <= 0.45`, ratio floors 0.25, `exp(0.5 * llr)`, bridge JSD slack 0.025 + `3.0 * sqrt(2*df)` + `count >= 5`, singlet floor 0.05, `n_syn <= 40_000` (warm-up 16k, eval 4k, ref pool 40k), `n_thin <= 12_000`, block sizes 8192 / 16,384 / 64 pairs / 1024 cells, kNN slabs 2048 / 64 / 64M, IVF above 50,000 refs & > 512 queries (`n_list in [64, 1024]`, `n_probe in [12, 32]`, 48-list cap, 8 Lloyd iters) | Eliminates v0.7.0 0.26^4 gate and `k_min = 10` floor; covariate weights (0.5/0.35), `thr = 2.0`, 2-SE gate, `exp(0.5 * llr)`, and bridge slack 0.025 tracked for future derivation |
| `_ambient.py` | `f_dep^3` fractional depletion prior (init `pi^2`, posterior `* f_dep`), `0.85 * L` ambient depth ceiling, NB dispersion cap `min(theta, 2.0)`, `q_amb^2 * ll_cnt`, cluster/gene/depth shrinks `N/(N+10)`, `g/(g+15)`, `den/(den+5)` (`init_den+0.05`, `den_c+1.0`), `n_em = 6` / 10 omega / 4 Newton steps, 0.025-nat JSD merge floor + `3.0 * sqrt(2*df)` + `count >= 5`, `mu_g > 0.5` rare-gene floor, `kappa in [1, 1e6]`, per-cell slope prior 0.5 at strength 5 (`obs/(obs+1)`, `mass/(mass+1e-3)`, `ratio >= 0.5`), log-ambient prior precision 2.0 (`u >= -10`), geometric `th = 1` EBIC guard, 1x empirical empty-droplet excess SD (`p_soup_hi = clamp(p_amb + sd_frac, max=1)`), singlet floor 1e-4 | 1x `sd_frac` multiplier verified flat across 0.5x–4x; `f_dep^3`, `0.85 * L`, `min(theta, 2.0)`, and `th = 1` tracked for v0.9.0+ derivation |
| `_alignment.py` | Soft-assignment temperature `sigma = 0.1` (`softmax(-2*(1-cos)/sigma)`), batch-diversity strength `theta = 2.0 / max(log2(B), 1)`, ridge `lam_b = max(0.2 * N_b / M, 1)`, anchor capacity `cap = min(256, max(100, 0.5*sqrt(N)))` & `M = N/30` (`M <= N // 25`), Q98 norm clip, damping 0.5 (flat), 4 inner EM steps, `n_rounds = 3` micro-state / tol 1e-3 full alignment, 65,536-row chunks, deterministic tie-safe medoid-Gonzalez float64 Lloyd (<= 20 iters, 8,192-row GEMM), known-batch fixed-point projection (<= 12 damped iters, per-row rel tol 1e-4) | Deterministic multi-batch alignment invariant to seed, row order, `-Z`, and orthogonal rotations; `sigma = 0.1`, `theta`, and ridge 0.2 tracked for v0.9.0+ |
| `_denoising.py` | `k = max(min(15, N - 1), min(50, round(0.35 * sqrt(N))))`, Gaussian bandwidth rank `max(4, k//3)`, ambient-weight floor 1e-4 (`clip(1 - rho, 1e-4, 1.0)`, verified flat across 0..0.1), `N <= 100_000` for `K_loo` vs `P_1`, 8M working-buffer cap (`cg in [16, 4096]`), `chunk_rows = 2048`, `<= 1024` gene-chunk passthrough, Newton-bisection cap 32 / tol 1e-12 / start 0.5 | Zero `round()` cliff (smooth `min(1, X_eff)`); 1e-4 floor, cap 32, and tol 1e-12 verified flat |
| `model.py` & shared guards | Adaptive empty-droplet ceiling `u_max = clip(0.1 * Q05(L), 50, 500)` (default 100), pass-1 bootstrap `K_fixed = 30` & `theta = 10`, `M_micro = clamp(0.5*sqrt(N), 2, 128)`, 0.5 effective-molecule richness threshold, `mu_eff <= 0.5` (5 steps) for unlabelled `transform()`, `k = 15` transform kNN, 4,096-row chunked `blake2b` CSR fingerprint (`col_w in [1, 997]`, digest 16), non-integer tol 1e-4 / 4M-entry scan chunk; shared FP guards <= 1e-10, division/log guards 1e-9..1e-3, overflow clamps +-15/+-20/+-30 / [1e-6, 1e6] / 1e7 / 0.9999 / -1e30, seed offsets 17, 19, 31, 37, 77, 101 | Input validation, chunk-invariant row fingerprinting, scale-invariant query PCR estimation, and shared numeric safety guards |

</details>

## Citation

```bibtex
@software{meniscus2026,
  author = {Tarashansky, Alexander},
  title = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year = {2026},
  version = {0.8.4},
  url = {https://github.com/openevidence/meniscus}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
