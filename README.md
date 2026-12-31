# mice-rs

Parallel Multiple Imputation by Chained Equations (FCS/MICE), Schafer (1997) Multivariate Normal MCMC data augmentation, and Rubin/Barnard-Rubin/LMRR estimation pooling in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external crate dependencies).

Designed as a high-speed, zero-dependency replacement for Stata `mi impute chained`, `mi impute mvn`, `mi estimate`, and `mi test`.

## Capabilities

- **Parallel `mi impute chained` (FCS/MICE)** parallelized across `m` imputations via `std::thread::scope` with deterministic per-chain seeding (`SplitMix64` + `Xoshiro256++`; identical output regardless of thread count):
  - **Predictive Mean Matching (`pmm`)**: Bayesian linear regression posterior draw ($\sigma^2 \sim \text{Inv-}\chi^2$, $\beta^* \sim \mathcal{N}(\hat\beta, \sigma^2 (X_o^T X_o)^{-1})$), Type 0 / Type 1 / Type 2 donor matching, and `k`-NN donor pools via both 1D sorted binary search and multi-dimensional `KdTree`.
  - **Bayesian Linear Regression (`regress`)**: Inverse-chi-square residual variance + MVN posterior parameter draw + predictive noise.
  - **Binary Logistic (`logit`)**: IRLS / damped Newton-Raphson with collinearity detection, separation-safe ridge stabilization, and MVN posterior draw.
  - **Ordered Logit (`ologit`)**: Proportional-odds cumulative logit MLE with unconstrained log-gap threshold parameterization and posterior draw.
  - **Multinomial Logit (`mlogit`)**: Multi-equation Newton-Raphson MLE with exact Fisher information and softmax categorical sampling.
  - **Poisson (`poisson`)**: Log-link IRLS MLE with Knuth / Atkinson PTRS count sampling.
  - **Truncated Regression (`truncreg`)**: Exact truncated-normal MLE on arbitrary `[lower, upper]` bounds with inverse-CDF / Robert exponential rejection sampling.
  - **Arbitrary missingness patterns, passive derived variables, burn-in cycles, and convergence trace diagnostics** (`mean`, `sd` per cycle across chains + Gelman-Rubin $\hat R$).
- **Schafer (1997) `mi impute mvn`**:
  - Pattern-grouped EM starting values via the Goodnight/Schafer Sweep operator (with monotone non-decreasing observed-data log-likelihood).
  - Data Augmentation MCMC (I-step + P-step with Inverse-Wishart and MVN draws) under Jeffreys, Uniform, or Ridge priors, emitting Gelman-Rubin $\hat R$ and lag-`k` ACF diagnostics.
- **`mi estimate` & `mi test` pooling**:
  - Rubin (1987) combination rules (within $W$, between $B$, total variance $T$).
  - Barnard-Rubin (1999) small-sample adjusted degrees of freedom ($\nu_{BR}$), Relative Variance Increase (RVI), Fraction of Missing Information (FMI), and Relative Efficiency (RE).
  - Multivariate hypothesis tests: Li-Raghunathan-Rubin $D_1$, Li-Meng-Raghunathan-Rubin $D_2$, and Meng-Rubin $D_3$ likelihood-ratio pooling.

## Workspace Layout

- `crates/mice-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/mice-cli`: Zero-dependency `mice` CLI (`chained`, `mvn`, `estimate`, `test`, `patterns`)
- `benchmarks/`: Deterministic data generator (`generate_data.py`), parity/scale benchmark runner (`run_benchmarks.py` with `--check` and `--out`), and canonical receipt (`results.json`)
- `scripts/verify.sh`: Idempotent 6-gate local CI script

## CLI Usage

```bash
cargo build --release -p mice-cli
./target/release/mice chained --input request.json --pretty
./target/release/mice mvn --input mvn_request.json
./target/release/mice estimate --input estimates.json
./target/release/mice test --input test_request.json
./target/release/mice patterns --input dataset.json
```

## Measured Parity & Scale Benchmark

Evaluated on Apple M5 (`N = 10,000` observations, `m = 10` imputations, `burn_in = 10` FCS cycles across `regress`, `pmm(k=5, type=1)`, `logit`, and `poisson` followed by `mi estimate: ols`):

- **Thread count disclosure:** `mice` (`rust_m5`) runs across `10` OS threads (`std::thread::scope`, 10 logical CPUs); the Python NumPy/SciPy reference (`python_m5`) runs single-threaded (`1` thread).
- **Parity precision (vs NumPy/SciPy):** `max_abs_diff = 9.095e-13` overall (`9.095e-13` on Rubin/Barnard-Rubin/$D_1$/$D_2$/$D_3$, `1.776e-14` on Schafer MVN EM).

| Engine | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs Python | Max Abs Diff |
|---|---:|---:|---:|---:|---:|
| `mice` (`rust_m5`, release) | 10 | 123.360 | 29.656 | 9.01x | 9.095e-13 |
| Python (`numpy`/`scipy`) | 1 | 1111.029 | 98.312 | 1.00x | reference |

## Local Verification

```bash
./scripts/verify.sh
```
