//! Schafer (1997) Multivariate Normal EM + Data Augmentation MCMC (`mi impute mvn`).

use crate::chained::gelman_rubin_rhat;
use crate::data::Dataset;
use crate::error::{MiceError, Result};
use crate::linalg::{cholesky_with_jitter, sweep};
use crate::rng::{derive_chain_seed, Rng};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Prior specification for MVN Data Augmentation (`mi impute mvn`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MvnPrior {
    /// Noninformative Jeffreys prior `p(mu, Sigma) \propto |Sigma|^{-(p+1)/2}` (Stata default).
    Jeffreys,
    /// Flat uniform prior `p(mu, Sigma) \propto 1`.
    Uniform,
    /// Stabilizing ridge prior with `df` prior degrees of freedom toward diagonal observed variance.
    Ridge(f64),
}

/// Configuration for `mi impute mvn`.
#[derive(Debug, Clone, PartialEq)]
pub struct MvnConfig {
    /// Columns to jointly model and impute. `None` uses all columns in the dataset.
    pub variables: Option<Vec<String>>,
    /// Number of imputed datasets `m`.
    pub m: usize,
    /// Burn-in Data Augmentation iterations per chain.
    pub burn_in: usize,
    /// Extra iterations after burn-in per chain (or thinning interval).
    pub burn_between: usize,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Prior distribution on `(mu, Sigma)`.
    pub prior: MvnPrior,
    /// Maximum EM iterations for starting values.
    pub em_max_iter: usize,
    /// EM parameter convergence tolerance.
    pub em_tol: f64,
    /// Number of worker threads (`None` -> `available_parallelism()`).
    pub threads: Option<usize>,
}

impl Default for MvnConfig {
    fn default() -> Self {
        Self {
            variables: None,
            m: 5,
            burn_in: 100,
            burn_between: 0,
            seed: 42,
            prior: MvnPrior::Jeffreys,
            em_max_iter: 500,
            em_tol: 1e-8,
            threads: None,
        }
    }
}

/// EM parameter estimates used to initialize DA chains.
#[derive(Debug, Clone, PartialEq)]
pub struct EmResult {
    /// Variable names in modeled order.
    pub variables: Vec<String>,
    /// Estimated mean vector `mu` (`p`).
    pub mu: Vec<f64>,
    /// Estimated covariance matrix `Sigma` (`p x p` row-major).
    pub sigma: Vec<f64>,
    /// Number of EM iterations executed.
    pub iterations: usize,
    /// Whether EM reached `em_tol` convergence.
    pub converged: bool,
    /// Observed-data log-likelihood across EM iterations.
    pub log_lik_history: Vec<f64>,
}

/// MCMC convergence diagnostics for `mi impute mvn`.
#[derive(Debug, Clone, PartialEq)]
pub struct MvnDiagnostics {
    /// Variable names.
    pub variables: Vec<String>,
    /// Gelman-Rubin `Rhat` for each variable mean `mu_j` (when `m >= 2`).
    pub rhat_means: Vec<Option<f64>>,
    /// Gelman-Rubin `Rhat` for each variable variance `Sigma_jj` (when `m >= 2`).
    pub rhat_vars: Vec<Option<f64>>,
    /// Average lag-`1..=max_lag` autocorrelation across chains for each `mu_j`.
    pub acf_means: Vec<Vec<f64>>,
    /// Average lag-`1..=max_lag` autocorrelation across chains for each `Sigma_jj`.
    pub acf_vars: Vec<Vec<f64>>,
    /// Trace of `mu_j` `[chain][iter][var]`.
    pub trace_means: Vec<Vec<Vec<f64>>>,
    /// Trace of `Sigma_jj` `[chain][iter][var]`.
    pub trace_vars: Vec<Vec<Vec<f64>>>,
}

/// Result of `mi impute mvn`.
#[derive(Debug, Clone, PartialEq)]
pub struct MvnResult {
    /// `m` completed datasets.
    pub imputations: Vec<Dataset>,
    /// EM starting values and log-likelihood history.
    pub em: EmResult,
    /// MCMC convergence diagnostics (`Rhat` and `ACF`).
    pub diagnostics: MvnDiagnostics,
    /// Number of OS threads used.
    pub threads_used: usize,
}

#[derive(Debug, Clone)]
struct PatternGroup {
    obs_cols: Vec<usize>,
    mis_cols: Vec<usize>,
    rows: Vec<usize>,
}

fn extract_patterns(
    data: &[Vec<f64>],
    missing: &[Vec<bool>],
    n: usize,
    p: usize,
) -> Vec<PatternGroup> {
    let mut map: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
    for (r, pat) in (0..n).map(|r| (r, (0..p).map(|c| missing[c][r]).collect::<Vec<bool>>())) {
        map.entry(pat).or_default().push(r);
    }
    let _ = data;
    map.into_iter()
        .map(|(pat, rows)| {
            let mut obs_cols = Vec::new();
            let mut mis_cols = Vec::new();
            for (c, &is_mis) in pat.iter().enumerate() {
                if is_mis {
                    mis_cols.push(c);
                } else {
                    obs_cols.push(c);
                }
            }
            PatternGroup {
                obs_cols,
                mis_cols,
                rows,
            }
        })
        .collect()
}

/// Run Schafer (1997) EM algorithm on the selected columns to obtain MLE `(mu, Sigma)`.
pub fn mvn_em(
    data: &[Vec<f64>],
    missing: &[Vec<bool>],
    names: &[String],
    n: usize,
    max_iter: usize,
    tol: f64,
    prior: MvnPrior,
) -> Result<EmResult> {
    let p = data.len();
    if p == 0 || n <= p {
        return Err(MiceError::InvalidInput(format!(
            "MVN requires n > p >= 1 (got n={n}, p={p})"
        )));
    }
    if names.len() != p
        || missing.len() != p
        || data.iter().zip(missing).any(|(col, mask)| {
            col.len() != n
                || mask.len() != n
                || col.iter().zip(mask).any(|(v, m)| !*m && !v.is_finite())
        })
    {
        return Err(MiceError::InvalidInput(
            "invalid MVN dimensions or observed values".into(),
        ));
    }
    if max_iter == 0
        || !tol.is_finite()
        || tol <= 0.
        || matches!(prior,MvnPrior::Ridge(df) if !df.is_finite() || df<0.)
    {
        return Err(MiceError::InvalidInput("invalid EM settings".into()));
    }
    let patterns = extract_patterns(data, missing, n, p);

    // Initialize mu and diagonal Sigma from observed entries
    let mut mu = vec![0.0_f64; p];
    let mut obs_vars = vec![1.0_f64; p];
    for c in 0..p {
        let mut sum = 0.0_f64;
        let mut cnt = 0_usize;
        for r in 0..n {
            if !missing[c][r] {
                sum += data[c][r];
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Err(MiceError::InvalidInput(format!(
                "variable '{}' has zero observed values",
                names[c]
            )));
        }
        mu[c] = sum / (cnt as f64);
        let mut ss = 0.0_f64;
        for r in 0..n {
            if !missing[c][r] {
                let d = data[c][r] - mu[c];
                ss += d * d;
            }
        }
        obs_vars[c] = (ss / (cnt.max(2) - 1) as f64).max(1e-6);
    }

    let mut sigma = vec![0.0_f64; p * p];
    for c in 0..p {
        sigma[c * p + c] = obs_vars[c];
    }

    // Accumulate moments around a fixed origin to avoid subtracting
    // squared levels for columns with large offsets and small spreads.
    let origin = mu.clone();
    let mut log_lik_history = Vec::new();
    let mut converged = false;
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;
        let mut s1 = vec![0.0_f64; p];
        let mut s2 = vec![0.0_f64; p * p];
        let mut obs_ll = 0.0_f64;

        for pat in &patterns {
            if pat.obs_cols.is_empty() {
                // Completely missing row: conditional expectation is mu, conditional cov is Sigma
                let k_rows = pat.rows.len() as f64;
                for j in 0..p {
                    s1[j] += k_rows * (mu[j] - origin[j]);
                    for l in 0..p {
                        s2[j * p + l] +=
                            k_rows * ((mu[j] - origin[j]) * (mu[l] - origin[l]) + sigma[j * p + l]);
                    }
                }
                continue;
            }

            // Sweep Sigma on observed indices O
            let mut g = sigma.clone();
            for &o in &pat.obs_cols {
                sweep(&mut g, p, o)?;
            }

            // Compute log|Sigma_OO| using Cholesky of Sigma_OO for observed-data log-likelihood
            let po = pat.obs_cols.len();
            let mut sig_oo = vec![0.0_f64; po * po];
            for (a, &oa) in pat.obs_cols.iter().enumerate() {
                for (b, &ob) in pat.obs_cols.iter().enumerate() {
                    sig_oo[a * po + b] = sigma[oa * p + ob];
                }
            }
            let chol_oo = cholesky_with_jitter(&sig_oo, po)?;
            let mut log_det_oo = 0.0_f64;
            for a in 0..po {
                log_det_oo += 2.0 * chol_oo[a * po + a].ln();
            }

            let mut y_hat = vec![0.0_f64; p];
            for &r in &pat.rows {
                for &o in &pat.obs_cols {
                    y_hat[o] = data[o][r] - origin[o];
                }
                // Observed-data Mahalanobis distance: -(y_O - mu_O)^T (-G_OO) (y_O - mu_O)
                let mut quad = 0.0_f64;
                for &oa in &pat.obs_cols {
                    let da = data[oa][r] - mu[oa];
                    for &ob in &pat.obs_cols {
                        let db = data[ob][r] - mu[ob];
                        // After sweeping O, G[oa, ob] = -(Sigma_OO^-1)[oa, ob]
                        quad += da * (-g[oa * p + ob]) * db;
                    }
                }
                obs_ll += -0.5 * ((po as f64) * (2.0 * PI).ln() + log_det_oo + quad);

                for &m in &pat.mis_cols {
                    let mut val = mu[m];
                    for &o in &pat.obs_cols {
                        // G[m, o] = (Sigma_MO * Sigma_OO^-1)[m, o]
                        val += g[m * p + o] * (data[o][r] - mu[o]);
                    }
                    y_hat[m] = val - origin[m];
                }

                for j in 0..p {
                    s1[j] += y_hat[j];
                    for l in j..p {
                        s2[j * p + l] += y_hat[j] * y_hat[l];
                    }
                }
                // Add conditional covariance Sigma_{M|O} = G[m1, m2]
                for &m1 in &pat.mis_cols {
                    for &m2 in &pat.mis_cols {
                        if m1 <= m2 {
                            s2[m1 * p + m2] += g[m1 * p + m2];
                        }
                    }
                }
            }
        }
        log_lik_history.push(obs_ll);

        let inv_n = 1.0 / (n as f64);
        let new_mu: Vec<f64> = s1
            .iter()
            .zip(&origin)
            .map(|(&v, o)| o + v * inv_n)
            .collect();
        let mut new_sigma = vec![0.0_f64; p * p];
        for j in 0..p {
            for l in j..p {
                let mut val = s2[j * p + l] * inv_n - (s1[j] * inv_n) * (s1[l] * inv_n);
                if j == l {
                    val = val.max(1e-10);
                }
                new_sigma[j * p + l] = val;
                new_sigma[l * p + j] = val;
            }
        }
        if let MvnPrior::Ridge(df_r) = prior {
            if df_r > 0.0 {
                let denom = (n as f64) + df_r;
                for j in 0..p {
                    for l in 0..p {
                        new_sigma[j * p + l] *= (n as f64) / denom;
                    }
                    new_sigma[j * p + j] += df_r * obs_vars[j] / denom;
                }
            }
        }

        let mut max_delta = 0.0_f64;
        for j in 0..p {
            let dm = (new_mu[j] - mu[j]).abs() / (1.0 + mu[j].abs());
            if dm > max_delta {
                max_delta = dm;
            }
            for l in j..p {
                let ds = (new_sigma[j * p + l] - sigma[j * p + l]).abs()
                    / (1.0 + sigma[j * p + l].abs());
                if ds > max_delta {
                    max_delta = ds;
                }
            }
        }
        mu = new_mu;
        sigma = new_sigma;
        if max_delta < tol {
            converged = true;
            break;
        }
    }

    Ok(EmResult {
        variables: names.to_vec(),
        mu,
        sigma,
        iterations,
        converged,
        log_lik_history,
    })
}

/// Compute sample lag-`1..=max_lag` autocorrelations of a scalar trace.
pub fn compute_acf(series: &[f64], max_lag: usize) -> Vec<f64> {
    let n = series.len();
    if n < 3 || max_lag == 0 {
        return Vec::new();
    }
    let mean = series.iter().sum::<f64>() / (n as f64);
    let denom: f64 = series.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let max_k = max_lag.min(n - 2);
    let mut acf = Vec::with_capacity(max_k);
    if denom <= 1e-18 {
        acf.resize(max_k, 0.0);
        return acf;
    }
    for lag in 1..=max_k {
        let mut num = 0.0_f64;
        for t in 0..(n - lag) {
            num += (series[t] - mean) * (series[t + lag] - mean);
        }
        acf.push((num / denom).clamp(-1.0, 1.0));
    }
    acf
}

/// Run Schafer (1997) `mi impute mvn` (EM starting values + parallel DA MCMC chains).
pub fn impute_mvn(dataset: &Dataset, config: &MvnConfig) -> Result<MvnResult> {
    if config.m == 0 {
        return Err(MiceError::InvalidInput("m must be >= 1".to_string()));
    }
    if config.burn_in == 0 {
        return Err(MiceError::InvalidInput("burn_in must be >= 1".to_string()));
    }

    let col_indices: Vec<usize> = match &config.variables {
        Some(names) => {
            if names.is_empty() {
                return Err(MiceError::InvalidInput(
                    "mvn variables list cannot be empty".to_string(),
                ));
            }
            let mut out = Vec::with_capacity(names.len());
            for name in names {
                let idx = dataset.col_index(name)?;
                if out.contains(&idx) {
                    return Err(MiceError::InvalidInput(format!(
                        "duplicate variable '{name}' in mvn config"
                    )));
                }
                out.push(idx);
            }
            out
        }
        None => (0..dataset.n_cols).collect(),
    };

    let p = col_indices.len();
    let n = dataset.n_rows;
    match config.prior {
        MvnPrior::Jeffreys => {
            if n <= p {
                return Err(MiceError::InvalidInput(format!(
                    "Jeffreys prior requires n > p (got n={n}, p={p})"
                )));
            }
        }
        MvnPrior::Uniform => {
            if n <= 2 * p + 1 {
                return Err(MiceError::InvalidInput(format!(
                    "Uniform prior requires n > 2p + 1 (got n={n}, p={p})"
                )));
            }
        }
        MvnPrior::Ridge(df_r) => {
            if df_r < 0.0 || (n as f64) + df_r <= (p as f64) {
                return Err(MiceError::InvalidInput(format!(
                    "invalid ridge df={df_r} for n={n}, p={p}"
                )));
            }
        }
    }

    let sub_names: Vec<String> = col_indices
        .iter()
        .map(|&c| dataset.names[c].clone())
        .collect();
    let sub_data: Vec<Vec<f64>> = col_indices
        .iter()
        .map(|&c| dataset.columns[c].clone())
        .collect();
    let sub_missing: Vec<Vec<bool>> = col_indices
        .iter()
        .map(|&c| dataset.missing[c].clone())
        .collect();

    let mut obs_vars = vec![1.0_f64; p];
    for c in 0..p {
        let mut vals = Vec::new();
        for r in 0..n {
            if !sub_missing[c][r] {
                vals.push(sub_data[c][r]);
            }
        }
        let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
        let ss: f64 = vals.iter().map(|&v| (v - mean) * (v - mean)).sum();
        obs_vars[c] = (ss / (vals.len().max(2) - 1) as f64).max(1e-6);
    }

    let em = mvn_em(
        &sub_data,
        &sub_missing,
        &sub_names,
        n,
        config.em_max_iter,
        config.em_tol,
        config.prior,
    )?;
    let patterns = extract_patterns(&sub_data, &sub_missing, n, p);

    let avail = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let threads_used = config.threads.unwrap_or(avail).max(1).min(config.m);
    let total_iters = config
        .burn_in
        .checked_add(config.burn_between)
        .ok_or_else(|| MiceError::InvalidInput("iteration count overflow".into()))?;

    type ChainOut = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);
    let mut chain_slots: Vec<Option<Result<ChainOut>>> = (0..config.m).map(|_| None).collect();
    let chunk_size = config.m.div_ceil(threads_used);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads_used);
        for (w_idx, chunk) in chain_slots.chunks_mut(chunk_size).enumerate() {
            let base_idx = w_idx * chunk_size;
            let s_data = &sub_data;
            let pats = &patterns;
            let em_ref = &em;
            let ov = &obs_vars;
            let prior = config.prior;
            let base_seed = config.seed;
            handles.push(scope.spawn(move || {
                for (off, slot) in chunk.iter_mut().enumerate() {
                    let chain_idx = base_idx + off;
                    *slot = Some(run_mvn_chain(
                        s_data,
                        pats,
                        n,
                        p,
                        &em_ref.mu,
                        &em_ref.sigma,
                        ov,
                        prior,
                        total_iters,
                        base_seed,
                        chain_idx,
                    ));
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut imputations = Vec::with_capacity(config.m);
    let mut trace_means = Vec::with_capacity(config.m);
    let mut trace_vars = Vec::with_capacity(config.m);

    for (chain_idx, slot) in chain_slots.into_iter().enumerate() {
        let (completed_cols, tr_mu, tr_var) = slot.ok_or_else(|| {
            MiceError::NumericalError(format!("missing MVN output for chain {chain_idx}"))
        })??;
        let mut ds = dataset.clone();
        for (local_c, &orig_c) in col_indices.iter().enumerate() {
            ds.columns[orig_c] = completed_cols[local_c].clone();
        }
        imputations.push(ds);
        trace_means.push(tr_mu);
        trace_vars.push(tr_var);
    }

    // Compute per-variable Rhat and average ACF across chains
    let max_lag = 10_usize.min(total_iters / 2);
    let mut rhat_means = Vec::with_capacity(p);
    let mut rhat_vars = Vec::with_capacity(p);
    let mut acf_means = Vec::with_capacity(p);
    let mut acf_vars = Vec::with_capacity(p);

    for v in 0..p {
        let mu_chains: Vec<Vec<f64>> = (0..config.m)
            .map(|c| (0..total_iters).map(|t| trace_means[c][t][v]).collect())
            .collect();
        let var_chains: Vec<Vec<f64>> = (0..config.m)
            .map(|c| (0..total_iters).map(|t| trace_vars[c][t][v]).collect())
            .collect();
        rhat_means.push(gelman_rubin_rhat(&mu_chains));
        rhat_vars.push(gelman_rubin_rhat(&var_chains));

        let mut avg_acf_mu = vec![0.0_f64; max_lag];
        let mut avg_acf_var = vec![0.0_f64; max_lag];
        let mut acf_len = 0_usize;
        for c in 0..config.m {
            let a_mu = compute_acf(&mu_chains[c], max_lag);
            let a_var = compute_acf(&var_chains[c], max_lag);
            acf_len = a_mu.len();
            for l in 0..acf_len {
                avg_acf_mu[l] += a_mu[l] / (config.m as f64);
                avg_acf_var[l] += a_var[l] / (config.m as f64);
            }
        }
        avg_acf_mu.truncate(acf_len);
        avg_acf_var.truncate(acf_len);
        acf_means.push(avg_acf_mu);
        acf_vars.push(avg_acf_var);
    }

    Ok(MvnResult {
        imputations,
        em,
        diagnostics: MvnDiagnostics {
            variables: sub_names,
            rhat_means,
            rhat_vars,
            acf_means,
            acf_vars,
            trace_means,
            trace_vars,
        },
        threads_used,
    })
}

type MvnChainOut = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

#[allow(clippy::too_many_arguments)]
fn run_mvn_chain(
    sub_data: &[Vec<f64>],
    patterns: &[PatternGroup],
    n: usize,
    p: usize,
    init_mu: &[f64],
    init_sigma: &[f64],
    obs_vars: &[f64],
    prior: MvnPrior,
    total_iters: usize,
    base_seed: u64,
    chain_idx: usize,
) -> Result<MvnChainOut> {
    let mut rng = Rng::from_seed(derive_chain_seed(base_seed, chain_idx));
    let mut y = sub_data.to_vec();
    let mut mu = init_mu.to_vec();
    let mut sigma = init_sigma.to_vec();

    let mut trace_mu = Vec::with_capacity(total_iters);
    let mut trace_var = Vec::with_capacity(total_iters);

    for _iter in 0..total_iters {
        // I-step: conditional normal draw for missing entries in each missingness pattern
        for pat in patterns {
            if pat.mis_cols.is_empty() {
                continue;
            }
            let pm = pat.mis_cols.len();
            let mut g = sigma.clone();
            for &o in &pat.obs_cols {
                sweep(&mut g, p, o)?;
            }
            let mut sig_mo = vec![0.0_f64; pm * pm];
            for (a, &ma) in pat.mis_cols.iter().enumerate() {
                for (b, &mb) in pat.mis_cols.iter().enumerate() {
                    sig_mo[a * pm + b] = g[ma * p + mb];
                }
            }
            let chol_mo = cholesky_with_jitter(&sig_mo, pm)?;

            let mut z = vec![0.; pm];
            for &r in &pat.rows {
                for v in &mut z {
                    *v = rng.normal();
                }
                for (a, &m) in pat.mis_cols.iter().enumerate() {
                    let mut val = mu[m];
                    for &o in &pat.obs_cols {
                        val += g[m * p + o] * (y[o][r] - mu[o]);
                    }
                    let noise: f64 = chol_mo[a * pm..a * pm + a + 1]
                        .iter()
                        .zip(&z)
                        .map(|(l, z)| l * z)
                        .sum();
                    y[m][r] = val + noise;
                }
            }
        }

        // P-step: sample (Sigma, mu) given completed Y
        let mut y_bar = vec![0.0_f64; p];
        for (yb, col) in y_bar.iter_mut().zip(y.iter()) {
            *yb = col.iter().sum::<f64>() / (n as f64);
        }
        let mut sscp = vec![0.0_f64; p * p];
        for a in 0..p {
            let ma = y_bar[a];
            for b in a..p {
                let mb = y_bar[b];
                let val: f64 = y[a]
                    .iter()
                    .zip(y[b].iter())
                    .map(|(&va, &vb)| (va - ma) * (vb - mb))
                    .sum();
                sscp[a * p + b] = val;
                sscp[b * p + a] = val;
            }
        }

        let (df_iw, scale_iw) = match prior {
            MvnPrior::Jeffreys => ((n - 1) as f64, sscp),
            MvnPrior::Uniform => ((n - p - 2) as f64, sscp),
            MvnPrior::Ridge(df_r) => {
                let mut sc = sscp;
                for c in 0..p {
                    sc[c * p + c] += df_r * obs_vars[c];
                }
                (((n - 1) as f64) + df_r, sc)
            }
        };

        sigma = rng.inv_wishart(df_iw, &scale_iw, p)?;
        let inv_n = 1.0 / (n as f64);
        let sig_mean: Vec<f64> = sigma.iter().map(|&v| v * inv_n).collect();
        let chol_mean = cholesky_with_jitter(&sig_mean, p)?;
        mu = rng.mvn_from_chol(&y_bar, &chol_mean)?;

        trace_mu.push(mu.clone());
        let diag_var: Vec<f64> = (0..p).map(|c| sigma[c * p + c]).collect();
        trace_var.push(diag_var);
    }

    Ok((y, trace_mu, trace_var))
}
