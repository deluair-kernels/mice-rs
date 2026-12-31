# Codebase ledger

## 2026-12-31 | Verified architecture and data

- `mice-core` owns column-major numeric data, original missingness masks, expressions, distributions, model fitting, chained imputation, MVN augmentation and pooling. `mice-cli` parses JSON requests and projects named CSV columns. Both crates use only std.
- [Stata Press release 19](../data/MANIFEST.md) supplies 28,534 person-years. The benchmark makes ten completions. The 285,340 completed rows share subjects and outcomes. Interview years are two-digit codes. Tenure is in years. The outcome is log deflated wage.
- [Measured results](../benchmarks/results.json) retain raw timings, versions, both file digests and independent errors. The prepared file includes the incomplete original as block zero. Only blocks 1–10 enter pooled fits. No permanent intermediate database is required.

## 2026-12-31 | Resolved

- High. The OLS path formed normal equations and truncated the design to manufacture residual degrees of freedom. General OLS now uses scaled column-pivoted Householder QR and triangular solves. Aliased columns are exposed by low-level fits. Completed-data OLS rejects aliases. The one-predictor path falls back to QR on ill-conditioned or near-perfect fits.
- High. Chained imputation randomly filled unrelated missing columns. Unselected data now retain their missing cells, and incomplete predictors need a target specification. Fixed type-1 designs share the posterior fit and donor index. The sorted matcher randomizes ties at the selected distance.
- High. Covariance inputs now require consistent labels and complete-data degrees of freedom, finite values, symmetry and nonnegative diagonals. OLS adds HC0–HC3, CRV1–CRV3, Bartlett HAC and seeded pairs bootstrap before pooling. Nonlinear fits retain model-based inference.
- Medium. MVN EM now centers moments and reuses row storage. The augmentation step reuses normal draws’ workspace. Truncated-normal rejection exhaustion returns an error instead of silently imputing the interval midpoint.
- Medium. The previous synthetic scale timings were removed. The local runner times fresh processes and in-process kernels separately, with seven rotations. The original independent distribution and EM checks remain in `benchmarks/parity.py`.

## 2026-12-31 | Verification and open limits

- Verified on Apple M4. Rust release benchmark against StataNow 19.5 SE, R, NumPy and Clang. Largest absolute shared-data difference across coefficients and total covariance entries was 6.883e-15. Panel EM differed from NumPy by 9.006e-13. The first completed panel’s HC and HAC matrices and CRV1 matched statsmodels. CRV2 and scaled CRV3 matched clubSandwich within 1e-10. Bootstrap received a seeded smoke check only.
- High, open. Matching conventions and random streams differ. The Stata imputed tenure mean differs from Rust. No stochastic equivalence claim. The empirical example is descriptive and omits the survey design.
- Medium, open. PMM compute speedup over NumPy was 1.59×. Clang narrowly led PMM wall time. Pooling wall ratios versus Python and R were below 10×. No universal speed guarantee.
- Medium, open. Nonlinear fits retain regularization and numerical Hessians where applicable. Convergence and sparse categories need model-specific review. Cluster degrees of freedom use G−1. Row bootstrap does not model within-person dependence.
