# Changelog

All notable changes to Meniscus (`meniscus-sc`).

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
