# NLS Young Women panel

Verified on 2026-12-31 UTC against [Stata Press, release 19, nlswork.dta](https://www.stata-press.com/data/r19/nlswork.dta) with StataNow 19.5 SE. The source file is dated 27 Nov 2024 08:14. It has 28,534 observations and 21 variables. The cohort was aged 14–24 in 1968. Interview years in this extract run from 1968 to 1988.

| File | Rows | Columns | SHA-256 of file bytes |
|---|---:|---:|---|
| nlswork.csv | 28,534 | 5 | b0b51694300cd76a8567c995cb7cf7462e47ea20473a1a3a0f988115e7b18f06 |

All original rows remain in source order. The extract contains 4,711 distinct women. Columns in file order are NLS identifier (`idcode`), two-digit interview year (`year`), age in years (`age`), job tenure in years (`tenure`) and log deflated wage (`ln_wage`, Stata label `ln(wage/GNP deflator)`). Empty cells denote missing observations, 24 for age and 433 for tenure. The other columns are complete.

Reproduce from the repository root in Stata.

```stata
webuse nlswork, clear
keep idcode year age ln_wage tenure
format ln_wage tenure %24.17g
export delimited using data/nlswork.csv, datafmt replace
```

The benchmark creates a temporary long file with the original observations and ten completed panels. Its digest is in [results.json](../benchmarks/results.json). The ten panels contain repeated measurements of the same sample.
