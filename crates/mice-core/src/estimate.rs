//! Rubin (1987) combination rules, Barnard-Rubin (1999) degrees of freedom,
//! completed-data estimation (`mi estimate`), and multivariate `D1`/`D2`/`D3` tests (`mi test`).

use crate::data::Dataset;
use crate::dist::{f_sf, normal_ppf, t_cdf, t_ppf};
use crate::error::{MiceError, Result};
use crate::linalg::{cholesky_inverse, cholesky_solve, mat_mul, mat_vec};
use crate::models::{fit_logit, fit_ologit, fit_ols, fit_poisson};

/// Supported built-in completed-data analysis models for `mi estimate`.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisModel {
    /// Linear regression `outcome ~ 1 + predictors`.
    Ols {
        /// Dependent variable column name.
        outcome: String,
        /// Predictor variable column names.
        predictors: Vec<String>,
    },
    /// Linear model with an alternative completed-data covariance.
    RobustOls {
        /// Dependent variable.
        outcome: String,
        /// Explanatory variables.
        predictors: Vec<String>,
        /// Completed-data variance estimator.
        covariance: crate::Covariance,
    },
    /// Binary logistic regression `outcome ~ 1 + predictors`.
    Logit {
        /// Binary dependent variable column name.
        outcome: String,
        /// Predictor variable column names.
        predictors: Vec<String>,
    },
    /// Poisson regression `outcome ~ 1 + predictors`.
    Poisson {
        /// Count dependent variable column name.
        outcome: String,
        /// Predictor variable column names.
        predictors: Vec<String>,
    },
    /// Proportional-odds ordered logistic regression `outcome ~ predictors` (cutpoints included).
    Ologit {
        /// Ordinal dependent variable column name.
        outcome: String,
        /// Predictor variable column names.
        predictors: Vec<String>,
    },
    /// Sample mean of a single variable (`mi estimate: mean var`).
    Mean {
        /// Target variable column name.
        variable: String,
    },
}

/// Completed-data parameter estimate and covariance from one imputed dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedEstimate {
    /// Parameter labels (`len == beta.len()`).
    pub names: Vec<String>,
    /// Point estimates `Q_hat` (`p`).
    pub beta: Vec<f64>,
    /// Within-imputation covariance matrix `U_hat` (`p x p` row-major).
    pub vce: Vec<f64>,
    /// Complete-data degrees of freedom `nu_com` (`None` = infinite / asymptotic).
    pub df_complete: Option<f64>,
}

/// Pooled parameter row from `mi estimate`.
#[derive(Debug, Clone, PartialEq)]
pub struct PooledParam {
    /// Parameter name.
    pub name: String,
    /// Pooled estimate `Q_bar`.
    pub estimate: f64,
    /// Pooled total standard error `sqrt(T_kk)`.
    pub std_error: f64,
    /// Within-imputation variance `W_kk`.
    pub within_var: f64,
    /// Between-imputation variance `B_kk`.
    pub between_var: f64,
    /// Total variance `T_kk = W_kk + (1 + 1/m) B_kk`.
    pub total_var: f64,
    /// Student-t statistic `Q_bar / SE`.
    pub t_stat: f64,
    /// Barnard-Rubin (1999) (or Rubin 1987 if `df_complete` is None) degrees of freedom.
    pub df: f64,
    /// Large-sample Rubin (1987) degrees of freedom `nu_old`.
    pub df_rubin: f64,
    /// Two-sided p-value under `t(df)`.
    pub p_value: f64,
    /// Lower bound of `(1 - alpha)` confidence interval.
    pub ci_low: f64,
    /// Upper bound of `(1 - alpha)` confidence interval.
    pub ci_high: f64,
    /// Relative Variance Increase `r = (1 + 1/m) B_kk / W_kk`.
    pub rvi: f64,
    /// Fraction of Missing Information `FMI = (r + 2 / (df + 3)) / (r + 1)`.
    pub fmi: f64,
    /// Relative Efficiency `RE = (1 + FMI / m)^{-1}`.
    pub re: f64,
}

/// Full pooled estimation summary (`mi estimate`).
#[derive(Debug, Clone, PartialEq)]
pub struct PooledResult {
    /// Number of imputations `m`.
    pub m: usize,
    /// Significance level `alpha` used for CIs (e.g. `0.05` for 95% CI).
    pub alpha: f64,
    /// Pooled parameter rows.
    pub params: Vec<PooledParam>,
    /// Within-imputation covariance matrix `W` (`p x p` row-major).
    pub within_cov: Vec<f64>,
    /// Between-imputation covariance matrix `B` (`p x p` row-major).
    pub between_cov: Vec<f64>,
    /// Total pooled covariance matrix `T = W + (1 + 1/m) B` (`p x p` row-major).
    pub total_cov: Vec<f64>,
    /// Average Relative Variance Increase across parameters.
    pub avg_rvi: f64,
    /// Largest Fraction of Missing Information across parameters.
    pub largest_fmi: f64,
    /// Complete-data degrees of freedom if provided.
    pub df_complete: Option<f64>,
}

/// Multivariate test statistic kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiTestKind {
    /// Li, Raghunathan & Rubin (1991) equal-FMI Wald test `D1`.
    D1,
    /// Li, Meng, Raghunathan & Rubin (1991) chi-square/Wald pooling test `D2`.
    D2,
    /// Meng & Rubin (1992) likelihood-ratio pooling test `D3`.
    D3,
}

/// Result of a multivariate hypothesis test (`mi test`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTestResult {
    /// Test kind (`D1`, `D2`, or `D3`).
    pub kind: MultiTestKind,
    /// F test statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom `k`.
    pub df1: f64,
    /// Denominator degrees of freedom `nu`.
    pub df2: f64,
    /// P-value `P(F_{df1, df2} >= f_stat)`.
    pub p_value: f64,
    /// Estimated average relative variance increase (`r1`, `r2`, or `r3`).
    pub r_stat: f64,
    /// Fraction of missing information diagnostic `r / (1 + r)`.
    pub fmi: f64,
}

/// Point estimate and Rubin variance components without distribution evaluations.
pub struct Moments {
    /// Mean coefficients.
    pub beta: Vec<f64>,
    /// Within-imputation covariance.
    pub within: Vec<f64>,
    /// Between-imputation covariance.
    pub between: Vec<f64>,
    /// Rubin total covariance.
    pub total: Vec<f64>,
}

/// Combine coefficients and full covariance matrices in row-major order.
pub fn pool_moments(estimates: &[CompletedEstimate]) -> Result<Moments> {
    let m = estimates.len();
    if m < 2 {
        return Err(MiceError::InvalidInput(
            "mi estimate pooling requires at least m >= 2 imputations".to_string(),
        ));
    }
    let p = estimates[0].beta.len();
    if p == 0 {
        return Err(MiceError::InvalidInput(
            "cannot pool zero-dimensional parameter vector".to_string(),
        ));
    }
    let names = estimates[0].names.clone();
    if names.len() != p {
        return Err(MiceError::DimensionMismatch(
            "names length must match beta length".to_string(),
        ));
    }
    for (j, est) in estimates.iter().enumerate() {
        if est.names != names
            || est.df_complete != estimates[0].df_complete
            || est.df_complete.is_some_and(|d| !d.is_finite() || d <= 0.)
            || est.beta.iter().chain(&est.vce).any(|v| !v.is_finite())
        {
            return Err(MiceError::InvalidInput(format!(
                "imputation {j} has inconsistent labels, degrees of freedom or nonfinite inputs"
            )));
        }
        if est.beta.len() != p || est.vce.len() != p * p {
            return Err(MiceError::DimensionMismatch(format!(
                "imputation {j} parameter or VCE dimension mismatch"
            )));
        }
        for i in 0..p {
            if est.vce[i * p + i] < 0.
                || (0..i).any(|h| {
                    (est.vce[i * p + h] - est.vce[h * p + i]).abs()
                        > 1e-10 * est.vce[i * p + h].abs().max(1.)
                })
            {
                return Err(MiceError::InvalidInput(format!(
                    "invalid covariance in imputation {j}"
                )));
            }
        }
    }

    let m_f = m as f64;
    let inv_m = 1.0 / m_f;
    let inv_m_minus_1 = 1.0 / ((m - 1) as f64);

    let mut q_bar = vec![0.0_f64; p];
    let mut within_cov = vec![0.0_f64; p * p];
    for est in estimates {
        for (qi, &bi) in q_bar.iter_mut().zip(est.beta.iter()) {
            *qi += bi * inv_m;
        }
        for (wi, &vi) in within_cov.iter_mut().zip(est.vce.iter()) {
            *wi += vi * inv_m;
        }
    }

    let mut between_cov = vec![0.0_f64; p * p];
    for est in estimates {
        for i in 0..p {
            let di = est.beta[i] - q_bar[i];
            for j in i..p {
                between_cov[i * p + j] += di * (est.beta[j] - q_bar[j]) * inv_m_minus_1;
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            between_cov[i * p + j] = between_cov[j * p + i];
        }
    }

    let factor = 1.0 + inv_m;
    let mut total_cov = vec![0.0_f64; p * p];
    for idx in 0..(p * p) {
        total_cov[idx] = within_cov[idx] + factor * between_cov[idx];
    }

    Ok(Moments {
        beta: q_bar,
        within: within_cov,
        between: between_cov,
        total: total_cov,
    })
}

/// Pool a slice of `m >= 2` completed-data parameter estimates via Rubin (1987) + Barnard-Rubin (1999).
pub fn pool_estimates(estimates: &[CompletedEstimate], alpha: f64) -> Result<PooledResult> {
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(MiceError::InvalidInput(format!(
            "alpha must be in (0, 1): {alpha}"
        )));
    }
    let Moments {
        beta: q_bar,
        within: within_cov,
        between: between_cov,
        total: total_cov,
    } = pool_moments(estimates)?;
    let names = &estimates[0].names;
    let p = names.len();
    let m = estimates.len();
    let m_f = m as f64;
    let inv_m = 1. / m_f;
    let factor = 1. + inv_m;
    let df_complete = estimates[0].df_complete;
    let mut params = Vec::with_capacity(p);
    let mut sum_rvi = 0.0_f64;
    let mut largest_fmi = 0.0_f64;

    for i in 0..p {
        let w_ii = within_cov[i * p + i].max(0.0);
        let b_ii = between_cov[i * p + i].max(0.0);
        let t_ii = total_cov[i * p + i].max(0.0);
        let se = t_ii.sqrt();

        let rvi = if w_ii > 1e-30 {
            factor * b_ii / w_ii
        } else if b_ii > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };

        let df_rubin = if rvi == 0.0 {
            f64::INFINITY
        } else if rvi.is_infinite() {
            (m - 1) as f64
        } else {
            (m_f - 1.0) * (1.0 + 1.0 / rvi).powi(2)
        };

        let df = match df_complete {
            Some(nu_com) if nu_com.is_finite() && nu_com > 0.0 => {
                let gamma_small = if t_ii > 1e-30 {
                    (factor * b_ii / t_ii).clamp(0.0, 1.0 - 1e-12)
                } else {
                    0.0
                };
                let nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - gamma_small);
                if df_rubin.is_infinite() {
                    nu_obs
                } else {
                    1.0 / (1.0 / df_rubin + 1.0 / nu_obs)
                }
            }
            _ => df_rubin,
        };

        let fmi = if rvi.is_infinite() {
            1.0
        } else if df.is_infinite() {
            rvi / (rvi + 1.0)
        } else {
            (rvi + 2.0 / (df + 3.0)) / (rvi + 1.0)
        };
        let re = 1.0 / (1.0 + fmi * inv_m);

        let t_stat = if se > 1e-30 { q_bar[i] / se } else { 0.0 };
        let p_value = if se > 1e-30 {
            (2.0 * t_cdf(-t_stat.abs(), df)?).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let crit = if df.is_infinite() {
            normal_ppf(1.0 - 0.5 * alpha)?
        } else {
            t_ppf(1.0 - 0.5 * alpha, df)?
        };
        let ci_low = q_bar[i] - crit * se;
        let ci_high = q_bar[i] + crit * se;

        if rvi.is_finite() {
            sum_rvi += rvi;
        }
        if fmi > largest_fmi {
            largest_fmi = fmi;
        }

        params.push(PooledParam {
            name: names[i].clone(),
            estimate: q_bar[i],
            std_error: se,
            within_var: w_ii,
            between_var: b_ii,
            total_var: t_ii,
            t_stat,
            df,
            df_rubin,
            p_value,
            ci_low,
            ci_high,
            rvi,
            fmi,
            re,
        });
    }

    Ok(PooledResult {
        m,
        alpha,
        params,
        within_cov,
        between_cov,
        total_cov,
        avg_rvi: sum_rvi / (p as f64),
        largest_fmi,
        df_complete,
    })
}

/// Fit an `AnalysisModel` on a single completed dataset.
pub fn fit_completed_model(ds: &Dataset, model: &AnalysisModel) -> Result<CompletedEstimate> {
    if let AnalysisModel::Ols {
        outcome,
        predictors,
    } = model
    {
        if let [pred] = predictors.as_slice() {
            let c = ds.col_index(pred)?;
            if !matches!(
                ds.types[c],
                crate::ColumnType::Nominal(_) | crate::ColumnType::Ordinal(_)
            ) {
                if let Some(est) =
                    simple_ols(&ds.columns[c], &ds.columns[ds.col_index(outcome)?], pred)
                {
                    return Ok(est);
                }
            }
        }
    }
    let rows: Vec<usize> = (0..ds.n_rows).collect();
    let n = ds.n_rows;
    match model {
        AnalysisModel::Mean { variable } => {
            let col = ds.col_index(variable)?;
            let vals = &ds.columns[col];
            if n < 2 || vals.iter().any(|v| !v.is_finite()) {
                return Err(MiceError::InvalidInput(
                    "mean requires at least two complete observations".into(),
                ));
            }
            let mean = vals.iter().sum::<f64>() / (n as f64);
            let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
                / ((n.max(2) - 1) as f64);
            Ok(CompletedEstimate {
                names: vec![variable.clone()],
                beta: vec![mean],
                vce: vec![var / (n as f64)],
                df_complete: Some((n - 1) as f64),
            })
        }
        AnalysisModel::RobustOls {
            outcome,
            predictors,
            ..
        }
        | AnalysisModel::Ols {
            outcome,
            predictors,
        } => {
            let y_col = ds.col_index(outcome)?;
            let p_cols: Vec<usize> = predictors
                .iter()
                .map(|s| ds.col_index(s))
                .collect::<Result<Vec<_>>>()?;
            let (x, p) = ds.build_design_matrix(&rows, &p_cols, true);
            let fit = fit_ols(&x, &ds.columns[y_col], n, p)?;
            if fit.kept_cols.len() != p {
                return Err(MiceError::InvalidInput(
                    "cannot pool aliased coefficients, remove dependent predictors".into(),
                ));
            }
            let (vce, df) = if let AnalysisModel::RobustOls { covariance, .. } = model {
                crate::covariance::compute(ds, &x, &ds.columns[y_col], &fit, covariance)?
            } else {
                (fit.vce, fit.df)
            };
            let names = expanded_predictor_names(ds, &p_cols, true);
            Ok(CompletedEstimate {
                names,
                beta: fit.beta,
                vce,
                df_complete: Some(df as f64),
            })
        }
        AnalysisModel::Logit {
            outcome,
            predictors,
        } => {
            let y_col = ds.col_index(outcome)?;
            let p_cols: Vec<usize> = predictors
                .iter()
                .map(|s| ds.col_index(s))
                .collect::<Result<Vec<_>>>()?;
            let (x, p) = ds.build_design_matrix(&rows, &p_cols, true);
            let fit = fit_logit(&x, &ds.columns[y_col], n, p)?;
            let names = expanded_predictor_names(ds, &p_cols, true);
            Ok(CompletedEstimate {
                names,
                beta: fit.beta,
                vce: fit.vce,
                df_complete: None,
            })
        }
        AnalysisModel::Poisson {
            outcome,
            predictors,
        } => {
            let y_col = ds.col_index(outcome)?;
            let p_cols: Vec<usize> = predictors
                .iter()
                .map(|s| ds.col_index(s))
                .collect::<Result<Vec<_>>>()?;
            let (x, p) = ds.build_design_matrix(&rows, &p_cols, true);
            let fit = fit_poisson(&x, &ds.columns[y_col], None, n, p)?;
            let names = expanded_predictor_names(ds, &p_cols, true);
            Ok(CompletedEstimate {
                names,
                beta: fit.beta,
                vce: fit.vce,
                df_complete: None,
            })
        }
        AnalysisModel::Ologit {
            outcome,
            predictors,
        } => {
            let y_col = ds.col_index(outcome)?;
            let p_cols: Vec<usize> = predictors
                .iter()
                .map(|s| ds.col_index(s))
                .collect::<Result<Vec<_>>>()?;
            let (x, p) = ds.build_design_matrix(&rows, &p_cols, false);
            let fit = fit_ologit(&x, &ds.columns[y_col], None, n, p)?;
            let mut names = expanded_predictor_names(ds, &p_cols, false);
            for j in 0..(fit.levels.len().saturating_sub(1)) {
                names.push(format!("/cut{}", j + 1));
            }
            Ok(CompletedEstimate {
                names,
                beta: fit.beta,
                vce: fit.vce,
                df_complete: None,
            })
        }
    }
}

fn expanded_predictor_names(
    ds: &Dataset,
    p_cols: &[usize],
    include_intercept: bool,
) -> Vec<String> {
    let mut names = Vec::new();
    if include_intercept {
        names.push("_cons".to_string());
    }
    for &c in p_cols {
        match &ds.types[c] {
            crate::data::ColumnType::Nominal(lvls) | crate::data::ColumnType::Ordinal(lvls)
                if lvls.len() >= 2 =>
            {
                for &lvl in lvls.iter().skip(1) {
                    names.push(format!("{}={lvl}", ds.names[c]));
                }
            }
            _ => names.push(ds.names[c].clone()),
        }
    }
    names
}

/// Fit `AnalysisModel` across `imputations` in parallel (`std::thread::scope`) and pool via Rubin's rules.
pub fn mi_estimate(
    imputations: &[Dataset],
    model: &AnalysisModel,
    alpha: f64,
    threads: Option<usize>,
) -> Result<(PooledResult, Vec<CompletedEstimate>)> {
    let m = imputations.len();
    if m < 2 {
        return Err(MiceError::InvalidInput(
            "mi_estimate requires at least 2 imputed datasets".to_string(),
        ));
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n_workers = threads.unwrap_or(avail).max(1).min(m);
    let chunk_size = m.div_ceil(n_workers);

    let mut slots: Vec<Option<Result<CompletedEstimate>>> = (0..m).map(|_| None).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for (w_idx, chunk) in slots.chunks_mut(chunk_size).enumerate() {
            let base = w_idx * chunk_size;
            handles.push(scope.spawn(move || {
                for (off, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(fit_completed_model(&imputations[base + off], model));
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut estimates = Vec::with_capacity(m);
    for (j, slot) in slots.into_iter().enumerate() {
        let est = slot.ok_or_else(|| {
            MiceError::NumericalError(format!("missing estimate for dataset {j}"))
        })??;
        estimates.push(est);
    }
    let pooled = pool_estimates(&estimates, alpha)?;
    Ok((pooled, estimates))
}

/// Compute Li-Raghunathan-Rubin (1991) `D1` multivariate Wald test for `C * beta = h0`.
///
/// `contrast` is `k x p` row-major (`k >= 1`), `h0` has length `k` (`None` = zero vector).
pub fn mi_test_d1(
    pooled: &PooledResult,
    contrast: &[f64],
    k: usize,
    h0: Option<&[f64]>,
) -> Result<MultiTestResult> {
    let p = pooled.params.len();
    if k == 0 || contrast.len() != k * p {
        return Err(MiceError::DimensionMismatch(
            "D1 contrast matrix dimension mismatch".to_string(),
        ));
    }
    let q_bar: Vec<f64> = pooled.params.iter().map(|pr| pr.estimate).collect();
    let mut diff = mat_vec(contrast, k, p, &q_bar);
    if let Some(rhs) = h0 {
        if rhs.len() != k {
            return Err(MiceError::DimensionMismatch(
                "D1 h0 vector length mismatch".to_string(),
            ));
        }
        for i in 0..k {
            diff[i] -= rhs[i];
        }
    }

    // W_c = C * W * C^T, B_c = C * B * C^T
    let cw = mat_mul(contrast, k, p, &pooled.within_cov, p);
    let cb = mat_mul(contrast, k, p, &pooled.between_cov, p);
    let mut c_t = vec![0.0_f64; p * k];
    for i in 0..k {
        for j in 0..p {
            c_t[j * k + i] = contrast[i * p + j];
        }
    }
    let w_c = mat_mul(&cw, k, p, &c_t, k);
    let b_c = mat_mul(&cb, k, p, &c_t, k);

    let w_c_inv = cholesky_inverse(&w_c, k)?;
    let b_w_inv = mat_mul(&b_c, k, k, &w_c_inv, k);
    let mut tr = 0.0_f64;
    for i in 0..k {
        tr += b_w_inv[i * k + i];
    }

    let m = pooled.m as f64;
    let k_f = k as f64;
    let r1 = (1.0 + 1.0 / m) * tr.max(0.0) / k_f;

    // D1 = diff^T * ((1 + r1) W_c)^{-1} * diff / k
    let quad_w = {
        let sol = cholesky_solve(&w_c, k, &diff)?;
        diff.iter().zip(sol.iter()).map(|(a, b)| a * b).sum::<f64>()
    };
    let d1 = quad_w / (k_f * (1.0 + r1));

    let t = k_f * (m - 1.0);
    let df2 = if r1 <= 1e-15 {
        f64::INFINITY
    } else if t > 4.0 {
        4.0 + (t - 4.0) * (1.0 + (1.0 - 2.0 / t) / r1).powi(2)
    } else {
        0.5 * t * (1.0 + 1.0 / k_f) * (1.0 + 1.0 / r1).powi(2)
    };

    // Optional Barnard-Rubin / Reiter (2007) small-sample adjustment if df_complete is finite
    let df2_adj = match pooled.df_complete {
        Some(nu_com) if nu_com.is_finite() && nu_com > 0.0 => {
            let fmi1 = r1 / (1.0 + r1);
            let nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - fmi1);
            let inv_sum = 1.0 / df2 + 1.0 / nu_obs.max(1.0);
            1.0 / inv_sum
        }
        _ => df2,
    };

    let p_value = f_sf(d1, k_f, df2_adj)?;
    Ok(MultiTestResult {
        kind: MultiTestKind::D1,
        f_stat: d1,
        df1: k_f,
        df2: df2_adj,
        p_value,
        r_stat: r1,
        fmi: r1 / (1.0 + r1),
    })
}

/// Compute Li-Meng-Raghunathan-Rubin (1991) `D2` multivariate Wald test from completed-data estimates.
pub fn mi_test_d2(
    estimates: &[CompletedEstimate],
    contrast: &[f64],
    k: usize,
    h0: Option<&[f64]>,
) -> Result<MultiTestResult> {
    let m = estimates.len();
    if m < 2 {
        return Err(MiceError::InvalidInput(
            "D2 test requires m >= 2 imputations".to_string(),
        ));
    }
    pool_moments(estimates)?;
    let p = estimates[0].beta.len();
    if k == 0 || contrast.len() != k * p {
        return Err(MiceError::DimensionMismatch(
            "D2 contrast matrix dimension mismatch".to_string(),
        ));
    }
    let mut c_t = vec![0.0_f64; p * k];
    for i in 0..k {
        for j in 0..p {
            c_t[j * k + i] = contrast[i * p + j];
        }
    }

    let mut d_stats = Vec::with_capacity(m);
    for est in estimates {
        let mut diff = mat_vec(contrast, k, p, &est.beta);
        if let Some(rhs) = h0 {
            if rhs.len() != k {
                return Err(MiceError::DimensionMismatch(
                    "D2 h0 vector length mismatch".to_string(),
                ));
            }
            for i in 0..k {
                diff[i] -= rhs[i];
            }
        }
        let cu = mat_mul(contrast, k, p, &est.vce, p);
        let u_c = mat_mul(&cu, k, p, &c_t, k);
        let sol = cholesky_solve(&u_c, k, &diff)?;
        let d_j: f64 = diff.iter().zip(sol.iter()).map(|(a, b)| a * b).sum();
        d_stats.push(d_j.max(0.0));
    }

    let m_f = m as f64;
    let k_f = k as f64;
    let d_bar = d_stats.iter().sum::<f64>() / m_f;
    let sqrt_d: Vec<f64> = d_stats.iter().map(|&d| d.sqrt()).collect();
    let mean_sqrt = sqrt_d.iter().sum::<f64>() / m_f;
    let s_d_sq = sqrt_d
        .iter()
        .map(|&s| (s - mean_sqrt) * (s - mean_sqrt))
        .sum::<f64>()
        / (m_f - 1.0);
    let r2 = (1.0 + 1.0 / m_f) * s_d_sq;
    let d2 = ((d_bar / k_f - ((m_f + 1.0) / (m_f - 1.0)) * r2) / (1.0 + r2)).max(0.0);

    let df2 = if r2 <= 1e-15 {
        f64::INFINITY
    } else {
        k_f.powf(-3.0 / m_f) * (m_f - 1.0) * (1.0 + 1.0 / r2).powi(2)
    };
    let p_value = f_sf(d2, k_f, df2)?;
    Ok(MultiTestResult {
        kind: MultiTestKind::D2,
        f_stat: d2,
        df1: k_f,
        df2,
        p_value,
        r_stat: r2,
        fmi: r2 / (1.0 + r2),
    })
}

/// Compute Meng & Rubin (1992) `D3` likelihood-ratio pooling test from per-imputation LR stats.
///
/// - `d_l_bar`: average across `m` imputations of `2 * (ll_j(theta_hat_j) - ll_j(theta_0_hat_j))`
/// - `d_l_tilde`: average across `m` imputations of `2 * (ll_j(theta_bar) - ll_j(theta_0_bar))`
pub fn mi_test_d3_from_stats(
    m: usize,
    k: usize,
    d_l_bar: f64,
    d_l_tilde: f64,
) -> Result<MultiTestResult> {
    if m < 2 || k == 0 {
        return Err(MiceError::InvalidInput(
            "D3 requires m >= 2 and k >= 1".to_string(),
        ));
    }
    let m_f = m as f64;
    let k_f = k as f64;
    let r3 = ((m_f + 1.0) / (k_f * (m_f - 1.0)) * (d_l_bar - d_l_tilde)).max(0.0);
    let d3 = (d_l_tilde / (k_f * (1.0 + r3))).max(0.0);
    let t = k_f * (m_f - 1.0);
    let df2 = if r3 <= 1e-15 {
        f64::INFINITY
    } else if t > 4.0 {
        4.0 + (t - 4.0) * (1.0 + (1.0 - 2.0 / t) / r3).powi(2)
    } else {
        0.5 * t * (1.0 + 1.0 / k_f) * (1.0 + 1.0 / r3).powi(2)
    };
    let p_value = f_sf(d3, k_f, df2)?;
    Ok(MultiTestResult {
        kind: MultiTestKind::D3,
        f_stat: d3,
        df1: k_f,
        df2,
        p_value,
        r_stat: r3,
        fmi: r3 / (1.0 + r3),
    })
}

/// Compute `D3` likelihood-ratio pooling test directly on `m` completed datasets for nested
/// OLS, Logit, or Poisson models (`full_predictors` vs `reduced_predictors`).
pub fn mi_test_d3_nested(
    imputations: &[Dataset],
    outcome: &str,
    full_predictors: &[String],
    reduced_predictors: &[String],
    kind: &str,
) -> Result<MultiTestResult> {
    let m = imputations.len();
    if m < 2 {
        return Err(MiceError::InvalidInput(
            "D3 nested test requires m >= 2".to_string(),
        ));
    }
    if imputations.iter().any(|ds| {
        ds.n_rows != imputations[0].n_rows
            || ds.names != imputations[0].names
            || ds.types != imputations[0].types
    }) || !reduced_predictors
        .iter()
        .all(|v| full_predictors.contains(v))
        || reduced_predictors.len() >= full_predictors.len()
    {
        return Err(MiceError::InvalidInput(
            "D3 requires aligned datasets and strictly nested predictors".into(),
        ));
    }
    let rows: Vec<usize> = (0..imputations[0].n_rows).collect();
    let n = rows.len();

    let fit_pair = |ds: &Dataset| -> Result<(Vec<f64>, Vec<f64>, f64, f64)> {
        let y_col = ds.col_index(outcome)?;
        let y = &ds.columns[y_col];
        let full_cols: Vec<usize> = full_predictors
            .iter()
            .map(|s| ds.col_index(s))
            .collect::<Result<Vec<_>>>()?;
        let red_cols: Vec<usize> = reduced_predictors
            .iter()
            .map(|s| ds.col_index(s))
            .collect::<Result<Vec<_>>>()?;
        let (xf, pf) = ds.build_design_matrix(&rows, &full_cols, true);
        let (xr, pr) = ds.build_design_matrix(&rows, &red_cols, true);
        match kind {
            "ols" => {
                let ff = fit_ols(&xf, y, n, pf)?;
                let fr = fit_ols(&xr, y, n, pr)?;
                let n_f = n as f64;
                let ll_f = -0.5 * n_f * ((ff.rss / n_f).max(1e-300).ln() + 1.0);
                let ll_r = -0.5 * n_f * ((fr.rss / n_f).max(1e-300).ln() + 1.0);
                Ok((ff.beta, fr.beta, ll_f, ll_r))
            }
            "logit" => {
                let ff = fit_logit(&xf, y, n, pf)?;
                let fr = fit_logit(&xr, y, n, pr)?;
                Ok((ff.beta, fr.beta, ff.log_lik, fr.log_lik))
            }
            "poisson" => {
                let ff = fit_poisson(&xf, y, None, n, pf)?;
                let fr = fit_poisson(&xr, y, None, n, pr)?;
                Ok((ff.beta, fr.beta, ff.log_lik, fr.log_lik))
            }
            other => Err(MiceError::InvalidInput(format!(
                "unsupported D3 nested model '{other}' (expected ols|logit|poisson)"
            ))),
        }
    };

    let mut full_betas = Vec::with_capacity(m);
    let mut red_betas = Vec::with_capacity(m);
    let mut d_l_sum = 0.0_f64;

    for ds in imputations {
        let (bf, br, ll_f, ll_r) = fit_pair(ds)?;
        d_l_sum += 2.0 * (ll_f - ll_r);
        full_betas.push(bf);
        red_betas.push(br);
    }

    let pf = full_betas[0].len();
    let pr = red_betas[0].len();
    let k = pf.saturating_sub(pr).max(1);
    let mut bf_bar = vec![0.0_f64; pf];
    let mut br_bar = vec![0.0_f64; pr];
    for j in 0..m {
        for i in 0..pf {
            bf_bar[i] += full_betas[j][i] / (m as f64);
        }
        for i in 0..pr {
            br_bar[i] += red_betas[j][i] / (m as f64);
        }
    }

    let eval_ll = |ds: &Dataset, beta_f: &[f64], beta_r: &[f64]| -> Result<(f64, f64)> {
        let y_col = ds.col_index(outcome)?;
        let y = &ds.columns[y_col];
        let full_cols: Vec<usize> = full_predictors
            .iter()
            .map(|s| ds.col_index(s))
            .collect::<Result<Vec<_>>>()?;
        let red_cols: Vec<usize> = reduced_predictors
            .iter()
            .map(|s| ds.col_index(s))
            .collect::<Result<Vec<_>>>()?;
        let (xf, _) = ds.build_design_matrix(&rows, &full_cols, true);
        let (xr, _) = ds.build_design_matrix(&rows, &red_cols, true);
        let etaf = mat_vec(&xf, n, pf, beta_f);
        let etar = mat_vec(&xr, n, pr, beta_r);
        match kind {
            "ols" => {
                let rss_f: f64 = y
                    .iter()
                    .zip(etaf.iter())
                    .map(|(yi, ei)| (yi - ei).powi(2))
                    .sum();
                let rss_r: f64 = y
                    .iter()
                    .zip(etar.iter())
                    .map(|(yi, ei)| (yi - ei).powi(2))
                    .sum();
                let n_f = n as f64;
                // Under pooled beta_bar in Gaussian LR, evaluate at pooled sigma^2_hat
                let sig2_f = (rss_f / n_f).max(1e-300);
                let sig2_r = (rss_r / n_f).max(1e-300);
                let ll_f = -0.5 * n_f * (sig2_f.ln() + 1.0);
                let ll_r = -0.5 * n_f * (sig2_r.ln() + 1.0);
                Ok((ll_f, ll_r))
            }
            "logit" => {
                let mut ll_f = 0.0;
                let mut ll_r = 0.0;
                for i in 0..n {
                    let ef = etaf[i].clamp(-30.0, 30.0);
                    let sf = if ef > 0.0 {
                        ef + (-ef).exp().ln_1p()
                    } else {
                        ef.exp().ln_1p()
                    };
                    ll_f += y[i] * ef - sf;
                    let er = etar[i].clamp(-30.0, 30.0);
                    let sr = if er > 0.0 {
                        er + (-er).exp().ln_1p()
                    } else {
                        er.exp().ln_1p()
                    };
                    ll_r += y[i] * er - sr;
                }
                Ok((ll_f, ll_r))
            }
            "poisson" => {
                let mut ll_f = 0.0;
                let mut ll_r = 0.0;
                for i in 0..n {
                    let ef = etaf[i].clamp(-25.0, 25.0);
                    ll_f += y[i] * ef - ef.exp();
                    let er = etar[i].clamp(-25.0, 25.0);
                    ll_r += y[i] * er - er.exp();
                }
                Ok((ll_f, ll_r))
            }
            other => Err(MiceError::InvalidInput(format!(
                "unsupported D3 nested model '{other}'"
            ))),
        }
    };

    let mut d_l_tilde_sum = 0.0_f64;
    for ds in imputations {
        let (ll_f, ll_r) = eval_ll(ds, &bf_bar, &br_bar)?;
        d_l_tilde_sum += 2.0 * (ll_f - ll_r);
    }

    mi_test_d3_from_stats(m, k, d_l_sum / (m as f64), d_l_tilde_sum / (m as f64))
}

// Shift by a nearby observation before accumulating moments. Independent
// lanes permit SIMD without reassociating reductions under fast-math.
// Defer ill-conditioned, nearly perfect and nonfinite fits to pivoted QR.
fn simple_ols(x: &[f64], y: &[f64], name: &str) -> Option<CompletedEstimate> {
    if x.len() < 3 {
        return None;
    }
    let n = x.len() as f64;
    let mut sums = [[0_f64; 8]; 5];
    for (xs, ys) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0) {
        for i in 0..8 {
            let a = xs[i] - x[0];
            let b = ys[i] - y[0];
            sums[0][i] += a;
            sums[1][i] += b;
            sums[2][i] += a * a;
            sums[3][i] += a * b;
            sums[4][i] += b * b;
        }
    }
    let [mut sx, mut sy, mut xx, mut xy, mut yy] = sums.map(|s| s.iter().sum::<f64>());
    for i in x.len() / 8 * 8..x.len() {
        let a = x[i] - x[0];
        let b = y[i] - y[0];
        sx += a;
        sy += b;
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    let mx = x[0] + sx / n;
    let my = y[0] + sy / n;
    let sxx = xx - sx * sx / n;
    let sxy = xy - sx * sy / n;
    let slope = sxy / sxx;
    let rss = yy - sy * sy / n - slope * sxy;
    if !rss.is_finite() || sxx <= 1e-8 * xx || sxx <= 1e-20 * n * mx * mx || rss <= 1e-8 * yy {
        return None;
    }
    let scale = rss / (n - 2.);
    let v = scale / sxx;
    Some(CompletedEstimate {
        names: vec!["_cons".into(), name.into()],
        beta: vec![my - slope * mx, slope],
        vce: vec![scale / n + mx * mx * v, -mx * v, -mx * v, v],
        df_complete: Some(n - 2.),
    })
}
