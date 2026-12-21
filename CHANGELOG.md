# Changelog

All notable changes to Meniscus (`meniscus-sc`).

## v0.8.0 (2026-12-20)

- **Zero-constant Empirical-Bayes gene weighting (`_wiener_gene_weights`) & `adata.var` output:** Replaced every hand-set number in gene weighting with exact NB fourth-cumulant Satterthwaite effective degrees of freedom (in effective molecule units), Smyth (2004) lower-half robust background dispersion estimation, and a self-stopping Normal-vs-EMG EM (converging at float32 machine epsilon) with continuous null-center updates across finite and infinite `d_0`. Exposed all five per-gene arrays (`meniscus_gene_weight`, `meniscus_gene_significance`, `meniscus_gene_amplitude`, `meniscus_gene_within_batch_share`, `meniscus_gene_svd_scale`) on `adata.var` and SciPy dict outputs.
- **NB Jensen-unbiased `asinh` spectral core & zero fabricated latent rank (`K_star = 0`):** Subtracted the NB null expectation inside the 56-node Chebyshev-SVD zero-offset table and removed the forced `K_star >= 2` floor so structureless raw-count inputs return `K_raw = 0`, `K_star = 0`, `(N, 0)` embedding, `has_latent_structure = False`, and 0 false doublets across all tested sizes (2k–120k cells) and depth ramps.
- **Singlet-deconvolved, pooled, tie-free doublet detection:** Added singlet-deconvolved k-NN density ratios, exact unclipped Bayes posteriors (0 ties at 1.0 across all benchmarks), pooled synthetic controls across 4 Pass-2 replicates (eliminating prevalence shrinkage bias while cutting 5-seed union flips on `10x_pbmc_5p_v2` from 20.88% to 4.51%), paired local-homotypic controls, and harmonic-JSD bridge-cluster pruning — reaching 0.9798 AUPRC / 0.8765 F1 on Next GEM barnyard doublets, 0.5347 AUPRC / 0.4278 F1 on 4-HTO cell hashing, and 0.8188 AUROC / 0.5905 AUPRC / 0.5253 F1 / 0.0765 Brier across 16 Xi & Li benchmarks.
- **Decoupled agglomerative JSD ambient cleanup & soup-ceiling guard:** Decoupled lineage merging from Monte Carlo doublet weights (cutting cross-seed and shuffle ambient drift >= 10x vs v0.7.0), added a physical 100%-ambient profile ceiling in both streamed and legacy paths, replaced `1.5`/`+1.5` cliffs with cubic fractional depletion `f_dep^3` and zero-offset `q_sil`, and reached 95.39% empty / 86.87% de novo on Next GEM barnyard and 71.36% on 20k PBMC HT (0.000014 median bleed on HEK293T).
- **Deterministic alignment, float64 Krylov SVD fallback, & advisory input warnings:** Replaced stochastic alignment seeding with deterministic medoid-Gonzalez float64 alignment (invariant to seed, row order, `-Z`, and orthogonal rotations), promoted small Krylov `B_mat` SVD/eigh decompositions to float64 with automatic fallbacks (0 CuBLAS/cuSOLVER warnings without `CUBLAS_WORKSPACE_CONFIG`), and added full-array chunked `UserWarning` checks for fractional and strictly binary 0/1 inputs (first 32,768 rows on `backed="r"` AnnData).
- **Blind sealed-tier validation (Slot 1/4, PyTorch 2.8.0+cu128, 26/26 runs, 0 warnings):** #1 validated primary doublet AUPRC (0.4457 -> 0.5265, +0.0808), AUROC (0.7872 -> 0.8439), and Brier (0.0627 -> 0.0536, 0.0% ties at 1.0, 0.00% 4x same-seed; F1_auto 0.5205 -> 0.5157); #1 MCV Poisson deviance (0.2739 -> 0.2736, 3/3 wins vs scVI/MAGIC); #1 latent integration Total (0.5579 -> 0.5607, Batch +0.0286, Bio -0.0144); empty ambient +3.58 pp unfloored (48.52% -> 52.10%, 3/3 vs SoupX) and +2.87 pp min100 (51.06% -> 53.92%), while de novo ambient traded -5.66 pp (47.94% -> 42.28%); 5-seed union doublet flips cut 3.99x (17.34% -> 4.35%), max ambient drift cut 14.49x (0.8821 -> 0.0609, mean 62.25x), min kNN-15 Jaccard 0.7071 -> 1.0000 (0.0070 same-seed de novo residual); structureless 17,031-gene 5k/20k/60k K_star = 0 and 0 false doublets (same-container non-null wall 1.53x–2.07x, VRAM 1.07x–1.59x).
- **Open constant cliffs status:** 4 of 5 original v0.7.0 kept-cliff rows are replaced by derived rules in v0.8.0 (plus the forced `K_star >= 2` floor is removed); 1 of 5 original rows remains open (`1.08` 3-draw parallel-analysis margin in `_spectral.py`), alongside inventoried flat/secondary constants (`_PASS2_MC_REPS = 4`, damping `0.5`, ratio floors `0.25`, `mu_g > 0.5`, `thr = 2.0`, `exp(0.5 * llr)`, `f_dep^3`, geometric `th = 1`, and bridge slack `0.025`).

## v0.7.0 (2026-12-17)

- Self-stopping single-pass block-Krylov `A^T A` SVD with CGS2 re-orthogonalization, Ritz recycling, and matched converged null sketch (`1.37x` at 100k, `2.38x` at 412k, `1.80x` at 1.06M cells / 2.234B nnz).
- Cached IVF-Flat index persisted without pickle cuts `transform(1k)` on 1.06M cells `1,649 -> 214 ms` warm (`7.71x`).
- Profile-alpha LLR + deterministic binomial-thinned `sep_sp`: 16 Xi & Li doublets up (`AUROC 0.8099`, `AUPRC 0.5412`, `F1 0.4906`), SRA runaway cut `3.2–4.8x` (`SRX20787342 16.5% -> 3.44%`, `SRX5779277 8.4% -> 0.00%`, `SRX18945634 6.4% -> 2.03%`), `0/40` NB nulls, and `60k x 3k` Poisson null `K_raw = 0`.
- Molecule-scale ambient fixes (`HEK293T` false ambient `0.00271 -> 0.00076`, `heart_1k_v3` `69.4% / 70.2%` with halved seed spread), exact 2-step LOO (`8.7% -> 4e-7` self-leak), and exact Kish ESS Bessel denominators.

## v0.6.0 — 2026-12-17

- **Past the 2^31-nonzero wall:** row-block streamed CSR shards and `backed='r'` AnnData run 1.06M real-density cells (2.234B nnz) in 18.65 GB VRAM and 31.6 GB RSS.
- **Multi-batch scale:** O(nnz) contiguous batch grouping (B = 200), `float64` accumulators and primitives safe beyond 16.78M cells.
- **Streaming denoising:** lazy GPU `denoise_iter()` on 100k × 23k in 1.46 GB VRAM.
- **Ergonomics:** physical `sample_key` separated from integration `batch_key`, and portable `save()`/`load()`.
- **Integration:** data-weighted NB parallel-analysis null and adaptive block SVD; #1 on 7/7 scIB atlases at 0.7550 mean, 89x faster than scVI.
- **Ambient RNA:** exact unequal-depth harmonic JSD null (HEK293T ambient bleed 6.9x cleaner; heart_1k +2.5 / +4.0 pp).
- **Doublets:** Blanchard–Lee–Scott mixture-proportion estimation plus a small-batch fix: 0.8070 AUROC and 0.0848 Brier across 16 Xi & Li benchmarks, cutting homogeneous-lineage runaway 3.1x–5.4x. Thanks to @birnayt for the small-batch doublet ratio fix (#5).

## v0.5.2 — 2026-12-17

- Multi-batch `transform()` aligns queries into `Z_ref_` by chunked local displacement transport while scoring OOD in raw `spec_state_` space; masks absent-in-batch lineages and zero-UMI rows in ambient decontamination; lazily slices and validates `empty_adata` (including COO). Thanks to Andrea Causio (@causius0) in #3.
- `denoise(..., return_sparse_operator=True)` applies per-batch `phi_b` scaling, dense `denoise()` runs in 2048-cell slabs to bound peak RAM, and `gpu_batched_knn()` caps query slab size. Thanks to Andrea Causio (@causius0) in #4.

## v0.5.1 — 2026-12-16

- `estimate_conditional_eb_dispersion_from_clusters` counts only occupied `(batch, state)` strata in its Bessel correction, preventing dispersion underestimates when lineages are batch-specific. Thanks to Kevin Rajan (@kvnloo) in #1.
- `_orth_unit_sphere` uses a `float64` thin-SVD projector instead of reduced QR, preserving signal and row-permutation equivariance when library sizes take one or two distinct values. Thanks to Kevin Rajan (@kvnloo) in #2.

## v0.5.0 — 2026-12-16

- Outlier-proof Hurdle-NB ambient EM (heart_1k_v3 +45.3 pp to 63.2% / 64.3% at 99.8% retention; pbmc_10k_v3 92.7%; hgmm_10k_v3 87.5%; hgmm_1k_v3 85.1%).
- Fixed-point doublet engine with coupon-collector richness and a 2-lineage likelihood ratio (16-dataset mean AUROC 0.805, AUPRC 0.539, F1 0.505 = 2.14x Scrublet, Brier 0.085; cycling-singlet FPR cut 4x to 5.0%; high-depth NB noise 18/30 → 1/30).
- scIB 7-atlas mean 0.7482 (#1 on 6/7), #1 denoising on 6/6 metrics with 0.021% cross-species soup, and 1M cells in 20.0 s / 6.48 GB.

## v0.4.0 — 2026-12-16

- Replaced rescue gates, ambient cutoffs and doublet fallback ladders with a physical Anscombe-NB noise curve and a 3-draw Gamma–Poisson parallel analysis.
- Monotone spike-and-slab ambient EM (pbmc_10k_v3 91.2%, HEK293T 0.0000), continuous doublet EM (AUROC 0.782, 1.73x Scrublet F1), and strictly local adaptive-manifold `denoise()` that removes cross-species soup inflation.
- Batch-entropy-normalized alignment: scIB 7-atlas mean 0.7439 (#1 on 6/7; held-out Lung 0.591 → 0.632). Tradeoffs on heart_1k_v3 ambient and doublet F1 are disclosed.

## v0.3.0 — 2026-12-15

- Exact O(nnz) Anscombe–Bartlett NB transform with a rescaled NB null and GPU ridge-intercept alignment (scIB 7-atlas 0.7348 in 3.4 s vs PCA + Harmony 0.7217 and scVI 0.6960 in 465 s; held-out heart_atlas_scvi 0.544 → 0.752).
- Geometric-mean Bayes doublets (AUROC 0.798, AUPRC 0.527, F1 0.475 = 2.01x Scrublet at 11.8x speed), Q98 ambient cleanup (hgmm_10k_v3 35.8% → 85.0%), and 1M-cell sparse GPU scaling in 15.9 s.

## v0.2.0 — 2026-12-15

- First release: unified count-physics single-cell preprocessing.
