# mice-rs

Multiple imputation and pooled inference in Rust. The library and CLI use only the standard library. The core forbids unsafe code.

## Job tenure and wages in the NLS Young Women panel

The [Stata release 19 extract](data/MANIFEST.md) follows 4,711 women from 1968 to 1988. The unit of observation is a woman in an interview year. Tenure is missing in 433 of 28,534 records. The example imputes tenure from log deflated wage by predictive mean matching (PMM) with five donors. Each of ten independent chains makes one draw because the only predictor is fully observed.

| Quantity | Result |
|---|---:|
| Mean observed tenure, 28,101 records | 3.123836 years |
| Mean imputed tenure, 4,330 draws | 2.925751 years |
| Mean log deflated wage, 28,534 records | 1.674907 |
| Pooled slope of log deflated wage on tenure | 0.047166 log points per year |
| Standard error, clustered by woman (CRV1) | 0.001244 |
| 95% Barnard–Rubin interval | 0.044727 to 0.049605 |
| Relative variance increase for the slope | 0.011068 |
| Fraction of missing information for the slope | 0.011398 |

This is an unadjusted association. The regression includes an intercept and pools observations across years. Clustering accounts for repeated observations in the standard error. The imputation model omits work histories and survey design, and the slope has no causal interpretation. [Full estimates and checks](benchmarks/results.json) are under `empirical`.

## Run the example

```sh
cargo build --release --locked
target/release/mice chained --input - --pretty <<'JSON'
{
  "dataset": {"csv": "data/nlswork.csv", "names": ["idcode", "tenure", "ln_wage"]},
  "specs": [{"target": "tenure", "method": "pmm", "predictors": ["ln_wage"], "k_donors": 5}],
  "m": 10, "burn_in": 1, "seed": 42,
  "estimate": {"model": "ols", "outcome": "ln_wage", "predictors": ["tenure"],
               "vce": "crv1", "cluster": "idcode"}
}
JSON

target/release/mice patterns --input - <<'JSON'
{"dataset":{"csv":"data/nlswork.csv","names":["age","tenure","ln_wage"]}}
JSON

target/release/mice mvn --input - <<'JSON'
{"dataset":{"csv":"data/nlswork.csv","names":["tenure","ln_wage"]},
 "m":3,"burn_in":30,"prior":"jeffreys","seed":42}
JSON
```

Requests accept a file path or stdin. Use `dataset.names` to select numeric CSV columns. Paths resolve from the working directory. The reader accepts quoted fields on one line, CRLF, blank cells, `NA`, `N/A`, `NaN`, `null`, `?`, `.` and `.a` through `.z`. Inline JSON uses a `columns` object of arrays with `null` for missing cells. Set `include_imputations` to return completed data. In Rust, use `Dataset::from_csv` or `Dataset::from_columns`.

- **Chained equations** support `pmm` (types 0–2), `regress`, `logit`, `ologit`, `mlogit`, `poisson` and `truncreg`. List incomplete predictors as targets. Passive expressions are recomputed after each update. Independent seeds allow parallel chains with reproducible ordering.
- **MVN** uses pattern-specific conditional expectations for EM, followed by Gaussian and inverse-Wishart draws. Jeffreys, uniform and diagonal ridge priors are available. Check EM convergence, traces, autocorrelation and between-chain diagnostics. Gaussian draws can violate bounds such as nonnegative tenure.
- **Estimation** accepts completed datasets or coefficient vectors and full covariance matrices. Rubin pooling reports within, between and total variance, Barnard–Rubin degrees of freedom, RVI, FMI and relative efficiency. The `test` command supports D1 and D2 Wald tests and D3 likelihood-ratio pooling. The small-sample D1 adjustment is approximate.
- **OLS covariance** defaults to homoskedastic. Set `vce` to `hc0`–`hc3`, `crv1`–`crv3` with a numeric `cluster` column, `hac` with Bartlett `lags` in row order, or `bootstrap` with `reps` and `seed`. CRV2 uses an identity working covariance. CRV3 scales the uncentered leave-cluster-out correction by (G−1)/G. Clustered inference uses G−1 complete-data degrees of freedom. Bootstrap resamples rows within each completion using the same seed. It does not rerun imputation. HAC treats the rows as one series.
- **Rank and convergence** use column-scaled pivoted QR for general OLS. Low-level fits expose retained columns. Pooled OLS rejects aliased coefficients. Nonlinear models use stabilization and approximate normal parameter draws. Check sparse categories, separation and sensitivity to model choice before interpreting them.

## Same-host measurements

[Seven-run medians and individual observations](benchmarks/results.json), 2026-12-31 UTC, Apple M4, 16 GiB RAM. Each measurement launches a fresh process. Kernel timing starts after loading and arranging the input. Wall time includes startup, imports, parsing, setup, calculation and exit. Stata uses `timer on 1` and `timer off 1`. Engine order rotates. The benchmark requests one worker and single-threaded BLAS. Rust uses native CPU tuning and release LTO. C uses `clang -O3 -mcpu=native`. Ratios use unrounded times.

### PMM for 433 missing tenure values

Ten completions over 28,534 rows. Rust, C, NumPy and base R use fixed-design type-1 matching, with one fit and a shared donor index. Stata runs [mi impute chained](https://www.stata.com/manuals/mimiimputechained.pdf) with its own matching and setup. R and Python are independent implementations. Seed 42 does not synchronize random streams. The last column summarizes draws, and the difference from Stata remains unexplained. These timings do not establish distributional parity.

| Engine | Kernel ms | Wall ms | Kernel time / Rust | Wall time / Rust | Imputed mean (years) |
|---|---:|---:|---:|---:|---:|
| Rust 1.101.0 | 2.992 | 13.652 | 1.00× | 1.00× | 2.925751 |
| Apple Clang 21.0.0 | 3.055 | 13.550 | 1.02× | 0.99× | 2.911066 |
| Python 3.12.13 | 4.772 | 202.298 | 1.59× | 14.82× | 2.920708 |
| R 4.6.2 | 101.390 | 270.844 | 33.89× | 19.84× | 3.043957 |
| StataNow 19.5 SE | 2464.000 | 3271.257 | 823.59× | 239.62× | 2.467186 |

Rust and C are close on this PMM workload. Clang has the lower wall median. The Rust kernel is 1.59× faster than NumPy, below the 10× target.

### Fit and pool the same completed data

All engines read the same [flong](https://www.stata.com/manuals/mimiimportflong.pdf) file generated from Rust PMM. The original panel is retained as imputation zero. The ten completed panels contribute 285,340 row visits. They represent 28,534 distinct person-years. This comparison uses conventional OLS covariance, separately from the clustered analysis above. The error covers both coefficients and all three distinct entries of Rubin’s total covariance matrix across all runs.

| Engine | Kernel ms | Wall ms | Kernel time / Rust | Wall time / Rust | Max absolute difference from Rust |
|---|---:|---:|---:|---:|---:|
| Rust 1.101.0 | 0.107 | 27.138 | 1.00× | 1.00× | reference |
| Apple Clang 21.0.0 | 0.182 | 35.524 | 1.70× | 1.31× | 2.220e-16 |
| Python 3.12.13 | 4.012 | 201.549 | 37.53× | 7.43× | 6.883e-15 |
| R 4.6.2 | 51.699 | 228.251 | 483.54× | 8.41× | 5.329e-15 |
| StataNow 19.5 SE | 356.000 | 1851.715 | 3329.69× | 68.23× | 4.885e-15 |

Rust and C use shifted, eight-lane moment reductions. NumPy uses least squares, R uses `lm`, and Stata runs [mi estimate, post](https://www.stata.com/manuals/mimiestimate.pdf) with `regress`. Stata also computes additional inference. The ratios apply to these commands and output sets. The five-engine benchmark covers one predictor and one incomplete variable. It cannot establish an overall speed ratio for mixed chains, MVN or arbitrary models.

## Local verification

```sh
./scripts/verify.sh
```

The full gate requires the macOS benchmark environment, Rust with Clippy and rustfmt, Clang, uv, Stata SE, R with data.table and clubSandwich, and Python with NumPy, SciPy, pandas and statsmodels. Override executable paths with `STATA`, `RSCRIPT` and `MICE_PYTHON`. The gate rebuilds, runs the release tests, regenerates the completed panel, checks donor membership and reruns both benchmarks into a temporary receipt. It checks the data digests, medians and absolute numerical tolerance of 1e-10. The original generated fixtures remain as numerical regression checks only.

Run `cargo test --workspace --release` for Rust-only checks. To replace the measurement receipt deliberately, run `python3 benchmarks/run_benchmarks.py --out benchmarks/results.json` in the scientific environment and refresh the tables.
