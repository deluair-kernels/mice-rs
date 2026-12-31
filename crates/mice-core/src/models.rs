//! Conditional univariate imputation models and fitters for FCS/MICE and `mi estimate`.

use crate::dist::{log_normal_interval_prob, normal_pdf};
use crate::error::{MiceError, Result};
use crate::linalg::{
    cholesky_solve_from_factor, cholesky_with_jitter, independent_columns, mat_vec,
    symmetric_inverse_with_ridge, xt_w_x,
};
use crate::rng::Rng;

use std::f64::consts::PI;

/// Predictive Mean Matching donor-matching convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PmmMatchType {
    /// Type 0: `X_mis * beta_hat` matched against `X_obs * beta_hat`.
    Type0,
    /// Type 1 (Stata/MICE default): `X_mis * beta_star` matched against `X_obs * beta_hat`.
    Type1,
    /// Type 2: `X_mis * beta_star` matched against `X_obs * beta_star`.
    Type2,
}

/// Fitted OLS regression result.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsFit {
    /// Full parameter vector matching input `p` (dropped collinear columns are `0.0`).
    pub beta: Vec<f64>,
    /// Full `p x p` covariance matrix `s2 * (X^T X)^-1` (zeros on dropped columns).
    pub vce: Vec<f64>,
    /// Kept linearly independent column indices.
    pub kept_cols: Vec<usize>,
    /// Parameter estimates on `kept_cols`.
    pub beta_kept: Vec<f64>,
    /// Inverse `(X_kept^T X_kept)^-1` (`k x k`).
    pub xtx_inv_kept: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Residual variance `s2 = rss / df`.
    pub sigma2: f64,
    /// Residual degrees of freedom `n - k`.
    pub df: usize,
}

/// Fitted GLM / discrete-choice / truncated regression result.
#[derive(Debug, Clone, PartialEq)]
pub struct GlmFit {
    /// Full parameter vector (dropped collinear columns are `0.0`).
    pub beta: Vec<f64>,
    /// Full covariance matrix (`p_total x p_total`).
    pub vce: Vec<f64>,
    /// Kept column indices (relative to design matrix `X`).
    pub kept_cols: Vec<usize>,
    /// Parameter estimates on active dimensions (`theta`).
    pub theta: Vec<f64>,
    /// Covariance matrix of `theta` (`theta.len() x theta.len()`).
    pub vce_theta: Vec<f64>,
    /// Maximized log-likelihood.
    pub log_lik: f64,
    /// Number of observations used.
    pub n_obs: usize,
    /// Sorted unique levels (for `ologit` / `mlogit`).
    pub levels: Vec<f64>,
}

/// 1D/multi-D k-d tree for exact k-NN donor pool lookup in PMM.
#[derive(Debug, Clone)]
pub struct KdTree {
    dim: usize,
    nodes: Vec<KdNode>,
}

#[derive(Debug, Clone)]
struct KdNode {
    point: Vec<f64>,
    payload: f64,
    axis: usize,
    left: Option<usize>,
    right: Option<usize>,
}

impl KdTree {
    /// Build a k-d tree from `(point, outcome_value)` pairs.
    pub fn build(points: Vec<(Vec<f64>, f64)>) -> Result<Self> {
        if points.is_empty() {
            return Err(MiceError::InvalidInput(
                "cannot build KdTree from empty donor set".to_string(),
            ));
        }
        let dim = points[0].0.len();
        if dim == 0 {
            return Err(MiceError::InvalidInput(
                "KdTree point dimension must be >= 1".to_string(),
            ));
        }
        let mut items = points;
        let mut nodes = Vec::with_capacity(items.len());
        Self::build_rec(&mut items, 0, dim, &mut nodes);
        Ok(Self { dim, nodes })
    }

    fn build_rec(
        slice: &mut [(Vec<f64>, f64)],
        depth: usize,
        dim: usize,
        nodes: &mut Vec<KdNode>,
    ) -> Option<usize> {
        if slice.is_empty() {
            return None;
        }
        let axis = depth % dim;
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (left_slice, rest) = slice.split_at_mut(mid);
        let (pivot_slice, right_slice) = rest.split_at_mut(1);
        let pivot = &pivot_slice[0];

        let idx = nodes.len();
        nodes.push(KdNode {
            point: pivot.0.clone(),
            payload: pivot.1,
            axis,
            left: None,
            right: None,
        });
        let left = Self::build_rec(left_slice, depth + 1, dim, nodes);
        let right = Self::build_rec(right_slice, depth + 1, dim, nodes);
        nodes[idx].left = left;
        nodes[idx].right = right;
        Some(idx)
    }

    /// Return the `k` nearest donor outcome values (`y_obs`) to `query` by squared Euclidean distance.
    pub fn knn(&self, query: &[f64], k: usize) -> Result<Vec<(f64, f64)>> {
        if query.len() != self.dim {
            return Err(MiceError::DimensionMismatch(
                "KdTree query dimension mismatch".to_string(),
            ));
        }
        let k = k.max(1).min(self.nodes.len());
        // Keep max-heap of (dist_sq, payload) maintained as sorted descending vec (k is typically 3..10).
        let mut best: Vec<(f64, f64)> = Vec::with_capacity(k + 1);
        self.search_rec(Some(0), query, k, &mut best);
        Ok(best)
    }

    fn search_rec(
        &self,
        node_idx: Option<usize>,
        query: &[f64],
        k: usize,
        best: &mut Vec<(f64, f64)>,
    ) {
        let Some(idx) = node_idx else {
            return;
        };
        let node = &self.nodes[idx];
        let mut dist_sq = 0.0;
        for (q, np) in query.iter().zip(node.point.iter()) {
            let d = q - np;
            dist_sq += d * d;
        }
        if best.len() < k || dist_sq < best[best.len() - 1].0 {
            best.push((dist_sq, node.payload));
            best.sort_by(|a, b| a.0.total_cmp(&b.0));
            if best.len() > k {
                best.pop();
            }
        }
        let diff = query[node.axis] - node.point[node.axis];
        let (near, far) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.search_rec(near, query, k, best);
        if best.len() < k || diff * diff < best[best.len() - 1].0 {
            self.search_rec(far, query, k, best);
        }
    }
}

/// Extract submatrix of `n x p` row-major `x` restricted to `kept` column indices.
fn extract_kept_matrix(x: &[f64], n: usize, p: usize, kept: &[usize]) -> Vec<f64> {
    let k = kept.len();
    let mut out = vec![0.0_f64; n * k];
    for i in 0..n {
        let src = &x[i * p..(i + 1) * p];
        let dst = &mut out[i * k..(i + 1) * k];
        for (j_idx, &col_j) in kept.iter().enumerate() {
            dst[j_idx] = src[col_j];
        }
    }
    out
}

/// Fit OLS regression `y = X * beta + eps` with automatic collinearity dropping.
pub fn fit_ols(x: &[f64], y: &[f64], n: usize, p: usize) -> Result<OlsFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_ols dimension mismatch".to_string(),
        ));
    }
    let mut qty = y.to_vec();
    let (kept, r) = crate::linalg::pivot_qr(x, n, p, 1e-10, &mut qty)?;
    let k = kept.len();
    if k == 0 || k >= n {
        return Err(MiceError::InvalidInput(
            "OLS needs positive rank and residual degrees of freedom".into(),
        ));
    }
    let mut beta_kept = qty[..k].to_vec();
    let mut inverse = vec![0.; k * k];
    for i in (0..k).rev() {
        inverse[i * k + i] = 1.;
        for j in i + 1..k {
            beta_kept[i] -= r[j][i] * beta_kept[j];
            for h in j..k {
                inverse[i * k + h] -= r[j][i] * inverse[j * k + h];
            }
        }
        beta_kept[i] /= r[i][i];
        for h in i..k {
            inverse[i * k + h] /= r[i][i];
        }
    }
    let mut xtx_inv_kept = vec![0.; k * k];
    for i in 0..k {
        for j in 0..k {
            xtx_inv_kept[i * k + j] = (i.max(j)..k)
                .map(|h| inverse[i * k + h] * inverse[j * k + h])
                .sum();
        }
    }
    let rss = qty[k..].iter().map(|e| e * e).sum::<f64>();
    if !rss.is_finite()
        || beta_kept
            .iter()
            .chain(&xtx_inv_kept)
            .any(|v| !v.is_finite())
    {
        return Err(MiceError::NumericalError("OLS overflow".into()));
    }
    let df = n - k;
    let sigma2 = rss / df as f64;

    let mut beta = vec![0.0_f64; p];
    let mut vce = vec![0.0_f64; p * p];
    for (a, &col_a) in kept.iter().enumerate() {
        beta[col_a] = beta_kept[a];
        for (b, &col_b) in kept.iter().enumerate() {
            vce[col_a * p + col_b] = sigma2 * xtx_inv_kept[a * k + b];
        }
    }

    Ok(OlsFit {
        beta,
        vce,
        kept_cols: kept,
        beta_kept,
        xtx_inv_kept,
        rss,
        sigma2,
        df,
    })
}

fn validate_design(x_mis: &[f64], n_mis: usize, p: usize) -> Result<()> {
    if n_mis.checked_mul(p) != Some(x_mis.len()) || x_mis.iter().any(|v| !v.is_finite()) {
        return Err(MiceError::InvalidInput("invalid missing-row design".into()));
    }
    Ok(())
}

/// Sample missing values using Bayesian Linear Regression (`regress`).
pub fn impute_regress(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_ols(x_obs, y_obs, n_obs, p)?;
    let k = fit.kept_cols.len();
    let sigma2_star = rng.inv_chi_square(fit.df as f64, fit.sigma2)?;
    let sd_star = sigma2_star.sqrt();

    let chol_inv = cholesky_with_jitter(&fit.xtx_inv_kept, k)?;
    let chol_beta: Vec<f64> = chol_inv.into_iter().map(|v| v * sd_star).collect();
    let beta_star = rng.mvn_from_chol(&fit.beta_kept, &chol_beta)?;

    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);
    let mu_mis = mat_vec(&x_mis_k, n_mis, k, &beta_star);
    let out: Vec<f64> = mu_mis
        .into_iter()
        .map(|mu| mu + sd_star * rng.normal())
        .collect();
    Ok(out)
}

/// Sample missing values using Predictive Mean Matching (`pmm`).
#[allow(clippy::too_many_arguments)]
pub fn impute_pmm(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    k_donors: usize,
    match_type: PmmMatchType,
    use_kdtree: bool,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_ols(x_obs, y_obs, n_obs, p)?;
    let k = fit.kept_cols.len();
    let x_obs_k = extract_kept_matrix(x_obs, n_obs, p, &fit.kept_cols);
    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);

    let (beta_obs, beta_mis) = match match_type {
        PmmMatchType::Type0 => (fit.beta_kept.clone(), fit.beta_kept.clone()),
        PmmMatchType::Type1 | PmmMatchType::Type2 => {
            let sigma2_star = rng.inv_chi_square(fit.df as f64, fit.sigma2)?;
            let sd_star = sigma2_star.sqrt();
            let chol_inv = cholesky_with_jitter(&fit.xtx_inv_kept, k)?;
            let chol_beta: Vec<f64> = chol_inv.into_iter().map(|v| v * sd_star).collect();
            let beta_star = rng.mvn_from_chol(&fit.beta_kept, &chol_beta)?;
            if match_type == PmmMatchType::Type1 {
                (fit.beta_kept.clone(), beta_star)
            } else {
                (beta_star.clone(), beta_star)
            }
        }
    };

    let yhat_obs = mat_vec(&x_obs_k, n_obs, k, &beta_obs);
    let yhat_mis = mat_vec(&x_mis_k, n_mis, k, &beta_mis);
    if k_donors == 0 {
        return Err(MiceError::InvalidInput(
            "PMM needs positive donor count".into(),
        ));
    }
    if yhat_obs.iter().chain(&yhat_mis).any(|v| !v.is_finite()) {
        return Err(MiceError::NumericalError("invalid PMM score".into()));
    }
    let pool_k = k_donors.min(n_obs);

    if use_kdtree {
        let mut points: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            points.push((vec![yhat_obs[i]], y_obs[i]));
        }
        let tree = KdTree::build(points)?;
        let mut out = Vec::with_capacity(n_mis);
        for &qm in &yhat_mis {
            let donors = tree.knn(&[qm], pool_k)?;
            let pick = rng.uniform_index(donors.len());
            out.push(donors[pick].1);
        }
        return Ok(out);
    }

    let donors = sorted_donors(yhat_obs, y_obs);
    Ok(match_donors(&donors, &yhat_mis, pool_k, rng))
}

fn sorted_donors(scores: Vec<f64>, y: &[f64]) -> Vec<(f64, f64)> {
    let mut donors: Vec<_> = scores.into_iter().zip(y.iter().copied()).collect();
    donors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    donors
}

// Sample a rank first. If its distance straddles k, include every tied
// observation in the randomization, even for intercept-only regressions.
fn match_donors(donors: &[(f64, f64)], queries: &[f64], k: usize, rng: &mut Rng) -> Vec<f64> {
    let mut out = Vec::with_capacity(queries.len());
    for &q in queries {
        let pos = donors.partition_point(|d| d.0 < q);
        let (mut left, mut right) = (pos, pos);
        let mut distance = 0.;
        for _ in 0..=rng.uniform_index(k) {
            if right == donors.len() || (left > 0 && q - donors[left - 1].0 <= donors[right].0 - q)
            {
                left -= 1;
                distance = q - donors[left].0;
            } else {
                distance = donors[right].0 - q;
                right += 1;
            }
        }
        let a = donors[..pos].partition_point(|d| q - d.0 > distance);
        let b = donors[..pos].partition_point(|d| q - d.0 >= distance);
        let c = donors[pos..].partition_point(|d| d.0 - q < distance) + pos;
        let d = donors[pos..].partition_point(|d| d.0 - q <= distance) + pos;
        let idx = rng.uniform_index((b - a) + (d - c));
        out.push(
            donors[if idx < b - a {
                a + idx
            } else {
                c + (idx - (b - a))
            }]
            .1,
        );
    }
    out
}

/// Shared fixed-design type-1 PMM sufficient statistics.
#[derive(Debug, Clone)]
pub(crate) struct FixedPmm {
    fit: OlsFit,
    chol: Vec<f64>,
    donors: Vec<(f64, f64)>,
    missing: Vec<f64>,
    k: usize,
}
impl FixedPmm {
    pub(crate) fn new(x: &[f64], y: &[f64], xm: &[f64], p: usize, k: usize) -> Result<Self> {
        let fit = fit_ols(x, y, y.len(), p)?;
        let rank = fit.kept_cols.len();
        let chol = cholesky_with_jitter(&fit.xtx_inv_kept, rank)?;
        let donors = sorted_donors(mat_vec(x, y.len(), p, &fit.beta), y);
        let missing = extract_kept_matrix(xm, xm.len() / p, p, &fit.kept_cols);
        Ok(Self {
            fit,
            chol,
            donors,
            missing,
            k: k.min(y.len()),
        })
    }
    pub(crate) fn draw(&self, rng: &mut Rng) -> Result<Vec<f64>> {
        let sd = rng
            .inv_chi_square(self.fit.df as f64, self.fit.sigma2)?
            .sqrt();
        let l: Vec<_> = self.chol.iter().map(|v| v * sd).collect();
        let beta = rng.mvn_from_chol(&self.fit.beta_kept, &l)?;
        let p = beta.len();
        let scores = mat_vec(&self.missing, self.missing.len() / p, p, &beta);
        if scores.iter().any(|v| !v.is_finite()) {
            return Err(MiceError::NumericalError("PMM score overflow".into()));
        }
        Ok(match_donors(&self.donors, &scores, self.k, rng))
    }
}

#[inline]
fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        let e = (-eta).exp();
        1.0 / (1.0 + e)
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Fit binary logistic regression via damped Newton-Raphson (IRLS) with ridge safeguard.
pub fn fit_logit(x: &[f64], y: &[f64], n: usize, p: usize) -> Result<GlmFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_logit dimension mismatch".to_string(),
        ));
    }
    if y.iter().any(|v| *v != 0. && *v != 1.) {
        return Err(MiceError::InvalidInput("invalid logit outcome".into()));
    }
    let mut kept = independent_columns(x, n, p, 1e-10)?;
    if kept.is_empty() && p > 0 {
        kept.push(0);
    }
    let k = kept.len();
    let x_k = extract_kept_matrix(x, n, p, &kept);
    let mut beta_k = vec![0.0_f64; k];
    // Penalization keeps coefficients bounded under separation.
    let ridge = 1e-7_f64;

    let eval_ll = |b: &[f64]| -> f64 {
        let eta = mat_vec(&x_k, n, k, b);
        let mut ll = 0.0_f64;
        for i in 0..n {
            let e = eta[i].clamp(-30.0, 30.0);
            let softplus = if e > 0.0 {
                e + (-e).exp().ln_1p()
            } else {
                e.exp().ln_1p()
            };
            ll += y[i] * e - softplus;
        }
        let pen: f64 = b.iter().map(|v| v * v).sum();
        ll - 0.5 * ridge * pen
    };

    let mut ll = eval_ll(&beta_k);
    for _iter in 0..40 {
        let eta = mat_vec(&x_k, n, k, &beta_k);
        let mut grad = vec![0.0_f64; k];
        let mut w = vec![0.0_f64; n];
        for i in 0..n {
            let p_i = logistic(eta[i].clamp(-30.0, 30.0));
            let diff = y[i] - p_i;
            w[i] = (p_i * (1.0 - p_i)).max(1e-10);
            let row = &x_k[i * k..(i + 1) * k];
            for j in 0..k {
                grad[j] += row[j] * diff;
            }
        }
        for j in 0..k {
            grad[j] -= ridge * beta_k[j];
        }
        let mut info = xt_w_x(&x_k, &w, n, k);
        for j in 0..k {
            info[j * k + j] += ridge;
        }
        let chol = cholesky_with_jitter(&info, k)?;
        let step = cholesky_solve_from_factor(&chol, k, &grad)?;
        let step_norm: f64 = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        if step_norm < 1e-10 {
            break;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let cand: Vec<f64> = beta_k
                .iter()
                .zip(step.iter())
                .map(|(&b, &s)| b + alpha * s)
                .collect();
            let cand_ll = eval_ll(&cand);
            if cand_ll.is_finite() && cand_ll >= ll - 1e-12 {
                beta_k = cand;
                ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || alpha * step_norm < 1e-10 {
            break;
        }
    }

    // Final Fisher information covariance
    let eta = mat_vec(&x_k, n, k, &beta_k);
    let mut w = vec![0.0_f64; n];
    let mut raw_ll = 0.0_f64;
    for i in 0..n {
        let e = eta[i].clamp(-30.0, 30.0);
        let p_i = logistic(e);
        w[i] = (p_i * (1.0 - p_i)).max(1e-10);
        let softplus = if e > 0.0 {
            e + (-e).exp().ln_1p()
        } else {
            e.exp().ln_1p()
        };
        raw_ll += y[i] * e - softplus;
    }
    let mut info = xt_w_x(&x_k, &w, n, k);
    for j in 0..k {
        info[j * k + j] += ridge;
    }
    let vce_k = symmetric_inverse_with_ridge(&info, k)?;

    let mut beta = vec![0.0_f64; p];
    let mut vce = vec![0.0_f64; p * p];
    for (a, &col_a) in kept.iter().enumerate() {
        beta[col_a] = beta_k[a];
        for (b, &col_b) in kept.iter().enumerate() {
            vce[col_a * p + col_b] = vce_k[a * k + b];
        }
    }

    Ok(GlmFit {
        beta,
        vce,
        kept_cols: kept,
        theta: beta_k,
        vce_theta: vce_k,
        log_lik: raw_ll,
        n_obs: n,
        levels: vec![0.0, 1.0],
    })
}

/// Impute binary missing values via Bayesian Logistic Regression (`logit`).
pub fn impute_logit(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_logit(x_obs, y_obs, n_obs, p)?;
    let k = fit.kept_cols.len();
    let chol = cholesky_with_jitter(&fit.vce_theta, k)?;
    let beta_star = rng.mvn_from_chol(&fit.theta, &chol)?;
    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);
    let eta_mis = mat_vec(&x_mis_k, n_mis, k, &beta_star);
    let out = eta_mis
        .into_iter()
        .map(|eta| {
            let prob = logistic(eta.clamp(-30.0, 30.0));
            if rng.uniform_open01() < prob {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    Ok(out)
}

/// Fit Poisson log-link regression `E[y] = exp(X * beta + offset)` via IRLS.
pub fn fit_poisson(
    x: &[f64],
    y: &[f64],
    offset: Option<&[f64]>,
    n: usize,
    p: usize,
) -> Result<GlmFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_poisson dimension mismatch".to_string(),
        ));
    }
    if y.iter().any(|v| *v < 0. || v.fract() != 0.) {
        return Err(MiceError::InvalidInput("invalid poisson outcome".into()));
    }
    let mut kept = independent_columns(x, n, p, 1e-10)?;
    if kept.is_empty() && p > 0 {
        kept.push(0);
    }
    let k = kept.len();
    let x_k = extract_kept_matrix(x, n, p, &kept);
    let mut beta_k = vec![0.0_f64; k];
    // Initialize intercept (if col 0 is constant 1) to log(mean(y))
    let mean_y = (y.iter().sum::<f64>() / (n as f64)).max(1e-4);
    if !kept.is_empty() && kept[0] == 0 {
        let is_const = (0..n).all(|i| (x_k[i * k] - 1.0).abs() < 1e-12);
        if is_const {
            beta_k[0] = mean_y.ln();
        }
    }

    let ridge = 1e-8_f64;
    let eval_ll = |b: &[f64]| -> f64 {
        let mut eta = mat_vec(&x_k, n, k, b);
        if let Some(off) = offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        let mut ll = 0.0;
        for i in 0..n {
            let e = eta[i].clamp(-25.0, 25.0);
            ll += y[i] * e - e.exp();
        }
        let pen: f64 = b.iter().map(|v| v * v).sum();
        ll - 0.5 * ridge * pen
    };

    let mut ll = eval_ll(&beta_k);
    for _iter in 0..45 {
        let mut eta = mat_vec(&x_k, n, k, &beta_k);
        if let Some(off) = offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        let mut grad = vec![0.0_f64; k];
        let mut w = vec![0.0_f64; n];
        for i in 0..n {
            let mu = eta[i].clamp(-25.0, 25.0).exp();
            w[i] = mu.max(1e-10);
            let diff = y[i] - mu;
            let row = &x_k[i * k..(i + 1) * k];
            for j in 0..k {
                grad[j] += row[j] * diff;
            }
        }
        for j in 0..k {
            grad[j] -= ridge * beta_k[j];
        }
        let mut info = xt_w_x(&x_k, &w, n, k);
        for j in 0..k {
            info[j * k + j] += ridge;
        }
        let chol = cholesky_with_jitter(&info, k)?;
        let step = cholesky_solve_from_factor(&chol, k, &grad)?;
        let step_norm: f64 = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        if step_norm < 1e-10 {
            break;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let cand: Vec<f64> = beta_k
                .iter()
                .zip(step.iter())
                .map(|(&b, &s)| b + alpha * s)
                .collect();
            let cand_ll = eval_ll(&cand);
            if cand_ll.is_finite() && cand_ll >= ll - 1e-12 {
                beta_k = cand;
                ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || alpha * step_norm < 1e-10 {
            break;
        }
    }

    let mut eta = mat_vec(&x_k, n, k, &beta_k);
    if let Some(off) = offset {
        for (e, &o) in eta.iter_mut().zip(off.iter()) {
            *e += o;
        }
    }
    let mut w = vec![0.0_f64; n];
    let mut raw_ll = 0.0_f64;
    for i in 0..n {
        let e = eta[i].clamp(-25.0, 25.0);
        let mu = e.exp();
        w[i] = mu.max(1e-10);
        raw_ll += y[i] * e - mu - crate::dist::ln_gamma(y[i].max(0.0) + 1.0);
    }
    let mut info = xt_w_x(&x_k, &w, n, k);
    for j in 0..k {
        info[j * k + j] += ridge;
    }
    let vce_k = symmetric_inverse_with_ridge(&info, k)?;

    let mut beta = vec![0.0_f64; p];
    let mut vce = vec![0.0_f64; p * p];
    for (a, &col_a) in kept.iter().enumerate() {
        beta[col_a] = beta_k[a];
        for (b, &col_b) in kept.iter().enumerate() {
            vce[col_a * p + col_b] = vce_k[a * k + b];
        }
    }
    Ok(GlmFit {
        beta,
        vce,
        kept_cols: kept,
        theta: beta_k,
        vce_theta: vce_k,
        log_lik: raw_ll,
        n_obs: n,
        levels: Vec::new(),
    })
}

/// Impute count missing values via Bayesian Poisson regression (`poisson`).
pub fn impute_poisson(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_poisson(x_obs, y_obs, None, n_obs, p)?;
    let k = fit.kept_cols.len();
    let chol = cholesky_with_jitter(&fit.vce_theta, k)?;
    let beta_star = rng.mvn_from_chol(&fit.theta, &chol)?;
    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);
    let eta_mis = mat_vec(&x_mis_k, n_mis, k, &beta_star);
    let mut out = Vec::with_capacity(n_mis);
    for eta in eta_mis {
        let rate = eta.clamp(-25.0, 20.0).exp();
        out.push(rng.poisson(rate)? as f64);
    }
    Ok(out)
}

/// Generic BFGS minimizer for smooth objectives `f(theta) -> (value, grad)`.
fn bfgs_minimize<F>(
    mut x0: Vec<f64>,
    max_iter: usize,
    tol: f64,
    mut eval: F,
) -> Result<(Vec<f64>, f64)>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let d = x0.len();
    if d == 0 {
        let (v, _) = eval(&x0);
        return Ok((x0, v));
    }
    let mut h_inv = vec![0.0_f64; d * d];
    for i in 0..d {
        h_inv[i * d + i] = 1.0;
    }
    let (mut f_val, mut grad) = eval(&x0);

    for _ in 0..max_iter {
        let g_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if g_norm < tol {
            break;
        }
        // p_dir = -H_inv * grad
        let mut p_dir = vec![0.0_f64; d];
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..d {
                s -= h_inv[i * d + j] * grad[j];
            }
            p_dir[i] = s;
        }
        let mut dg: f64 = p_dir.iter().zip(grad.iter()).map(|(p, g)| p * g).sum();
        if dg >= 0.0 || !dg.is_finite() {
            // Reset inverse Hessian to identity if not a descent direction
            h_inv.fill(0.0);
            for i in 0..d {
                h_inv[i * d + i] = 1.0;
                p_dir[i] = -grad[i];
            }
            dg = -g_norm * g_norm;
        }

        // Armijo backtracking line search
        let mut alpha = 1.0_f64;
        let mut x_new = vec![0.0_f64; d];
        let mut f_new = f_val;
        let mut g_new = grad.clone();
        let mut accepted = false;
        for _ in 0..30 {
            for i in 0..d {
                x_new[i] = x0[i] + alpha * p_dir[i];
            }
            let (fn_cand, gn_cand) = eval(&x_new);
            if fn_cand.is_finite() && fn_cand <= f_val + 1e-4 * alpha * dg {
                f_new = fn_cand;
                g_new = gn_cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let s: Vec<f64> = x_new.iter().zip(x0.iter()).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(grad.iter()).map(|(a, b)| a - b).collect();
        let ys: f64 = y.iter().zip(s.iter()).map(|(yi, si)| yi * si).sum();
        let s_norm: f64 = s.iter().map(|v| v * v).sum::<f64>().sqrt();
        x0 = x_new;
        f_val = f_new;
        grad = g_new;
        if s_norm < 1e-12 {
            break;
        }
        if ys > 1e-12 {
            // Standard BFGS inverse Hessian update
            let rho = 1.0 / ys;
            let hy = mat_vec(&h_inv, d, d, &y);
            let yhy: f64 = y.iter().zip(hy.iter()).map(|(yi, hyi)| yi * hyi).sum();
            let coeff = (ys + yhy) * rho * rho;
            for i in 0..d {
                for j in 0..=i {
                    let upd = h_inv[i * d + j] + coeff * s[i] * s[j]
                        - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    h_inv[i * d + j] = upd;
                    h_inv[j * d + i] = upd;
                }
            }
        }
    }
    Ok((x0, f_val))
}

/// Finite-difference symmetric Hessian of scalar function gradient `grad_fn(theta)` at `theta`.
fn hessian_from_grad<F>(theta: &[f64], mut grad_fn: F) -> Vec<f64>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let d = theta.len();
    let mut hess = vec![0.0_f64; d * d];
    for j in 0..d {
        let h = 1e-5 * (1.0 + theta[j].abs());
        let mut tp = theta.to_vec();
        let mut tm = theta.to_vec();
        tp[j] += h;
        tm[j] -= h;
        let gp = grad_fn(&tp);
        let gm = grad_fn(&tm);
        for i in 0..d {
            hess[i * d + j] = (gp[i] - gm[i]) / (2.0 * h);
        }
    }
    for i in 0..d {
        for j in 0..i {
            let sym = 0.5 * (hess[i * d + j] + hess[j * d + i]);
            hess[i * d + j] = sym;
            hess[j * d + i] = sym;
        }
    }
    hess
}

fn sorted_unique_levels(y: &[f64]) -> Vec<f64> {
    let mut lvls = Vec::new();
    for &v in y {
        if !lvls.iter().any(|&u: &f64| (u - v).abs() <= 1e-9) {
            lvls.push(v);
        }
    }
    lvls.sort_by(|a, b| a.total_cmp(b));
    lvls
}

fn level_index(levels: &[f64], v: f64) -> usize {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;
    for (idx, &l) in levels.iter().enumerate() {
        let d = (l - v).abs();
        if d < best_dist {
            best_dist = d;
            best_idx = idx;
        }
    }
    best_idx
}

/// Fit Proportional-Odds Ordered Logit (`ologit`).
///
/// Design matrix `x` (`n x p`) should NOT include a constant column; thresholds `kappa_0 < ... < kappa_{K-2}`
/// absorb the intercepts. Returns `theta = [beta_0..beta_{k-1}, kappa_0..kappa_{K-2}]`.
pub fn fit_ologit(
    x: &[f64],
    y: &[f64],
    levels_opt: Option<&[f64]>,
    n: usize,
    p: usize,
) -> Result<GlmFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_ologit dimension mismatch".to_string(),
        ));
    }
    let levels = match levels_opt {
        Some(l) if l.len() >= 2 => l.to_vec(),
        _ => sorted_unique_levels(y),
    };
    let num_cats = levels.len();
    if num_cats < 2 {
        return Err(MiceError::InvalidInput(
            "ologit requires at least 2 distinct outcome levels".to_string(),
        ));
    }
    if levels.iter().any(|v| !v.is_finite())
        || levels.windows(2).any(|w| w[0] >= w[1])
        || y.iter().any(|v| !levels.contains(v))
    {
        return Err(MiceError::InvalidInput(
            "invalid categorical levels or outcome".into(),
        ));
    }
    let y_idx: Vec<usize> = y.iter().map(|&v| level_index(&levels, v)).collect();

    let kept = if p > 0 {
        independent_columns(x, n, p, 1e-10)?
    } else {
        Vec::new()
    };
    let k = kept.len();
    let x_k = extract_kept_matrix(x, n, p, &kept);
    let n_cuts = num_cats - 1;
    let d_total = k + n_cuts;

    // Initialize cutpoints from empirical marginal proportions
    let mut counts = vec![0_usize; num_cats];
    for &c in &y_idx {
        counts[c] += 1;
    }
    let mut init_cuts = Vec::with_capacity(n_cuts);
    let mut cum = 0_usize;
    for &cnt in counts.iter().take(n_cuts) {
        cum += cnt;
        let prop = ((cum as f64) / (n as f64)).clamp(1e-3, 1.0 - 1e-3);
        init_cuts.push((prop / (1.0 - prop)).ln());
    }
    for j in 1..n_cuts {
        if init_cuts[j] <= init_cuts[j - 1] + 0.05 {
            init_cuts[j] = init_cuts[j - 1] + 0.05;
        }
    }

    // Parameterize unconstrained u = [beta_0..beta_{k-1}, kappa_0, log(kappa_1 - kappa_0), ...]
    let mut u0 = vec![0.0_f64; d_total];
    u0[k] = init_cuts[0];
    for j in 1..n_cuts {
        u0[k + j] = (init_cuts[j] - init_cuts[j - 1]).max(1e-3).ln();
    }

    let nll_and_grad_beta_kappa =
        |beta_slice: &[f64], kappa: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
            let mut nll = 0.0_f64;
            let mut g_beta = vec![0.0_f64; k];
            let mut g_kappa = vec![0.0_f64; n_cuts];
            let xb = if k > 0 {
                mat_vec(&x_k, n, k, beta_slice)
            } else {
                vec![0.0; n]
            };

            for i in 0..n {
                let c = y_idx[i];
                let eta = xb[i];
                let (p_hi, dp_hi_deta) = if c < n_cuts {
                    let z = (kappa[c] - eta).clamp(-35.0, 35.0);
                    let l = logistic(z);
                    (l, l * (1.0 - l))
                } else {
                    (1.0, 0.0)
                };
                let (p_lo, dp_lo_deta) = if c > 0 {
                    let z = (kappa[c - 1] - eta).clamp(-35.0, 35.0);
                    let l = logistic(z);
                    (l, l * (1.0 - l))
                } else {
                    (0.0, 0.0)
                };
                let prob = (p_hi - p_lo).max(1e-15);
                nll -= prob.ln();

                // d(-ln(p_hi - p_lo))/d(eta) = (dp_hi - dp_lo)/prob since dp/deta = -dp/dz
                let d_nll_d_eta = (dp_hi_deta - dp_lo_deta) / prob;
                if k > 0 {
                    let row = &x_k[i * k..(i + 1) * k];
                    for j in 0..k {
                        g_beta[j] += d_nll_d_eta * row[j];
                    }
                }
                if c < n_cuts {
                    g_kappa[c] -= dp_hi_deta / prob;
                }
                if c > 0 {
                    g_kappa[c - 1] += dp_lo_deta / prob;
                }
            }
            (nll, g_beta, g_kappa)
        };

    let (u_opt, _) = bfgs_minimize(u0, 120, 1e-7, |u| {
        let mut kappa = Vec::with_capacity(n_cuts);
        kappa.push(u[k]);
        let mut deltas = Vec::with_capacity(n_cuts);
        for j in 1..n_cuts {
            let d = u[k + j].clamp(-20.0, 15.0).exp();
            deltas.push(d);
            kappa.push(kappa[j - 1] + d);
        }
        let (nll, g_beta, g_kappa) = nll_and_grad_beta_kappa(&u[..k], &kappa);
        let mut g_u = vec![0.0_f64; d_total];
        g_u[..k].copy_from_slice(&g_beta);
        // Chain rule from kappa to u:
        // d kappa_m / d u_k = 1 for all m >= 0
        // d kappa_m / d u_{k+j} = delta_j for all m >= j
        let mut tail_sum = 0.0_f64;
        for j in (1..n_cuts).rev() {
            tail_sum += g_kappa[j];
            g_u[k + j] = tail_sum * deltas[j - 1];
        }
        g_u[k] = tail_sum + g_kappa[0];
        let pen: f64 = u.iter().map(|v| v * v).sum();
        for (gi, &ui) in g_u.iter_mut().zip(u.iter()) {
            *gi += 1e-8 * ui;
        }
        (nll + 0.5e-8 * pen, g_u)
    })?;

    let mut theta = vec![0.0_f64; d_total];
    theta[..k].copy_from_slice(&u_opt[..k]);
    theta[k] = u_opt[k];
    for j in 1..n_cuts {
        theta[k + j] = theta[k + j - 1] + u_opt[k + j].clamp(-20.0, 15.0).exp();
    }
    let (nll_opt, _, _) = nll_and_grad_beta_kappa(&theta[..k], &theta[k..]);

    let hess = hessian_from_grad(&theta, |th| {
        let (_, gb, gk) = nll_and_grad_beta_kappa(&th[..k], &th[k..]);
        let mut g = Vec::with_capacity(d_total);
        g.extend_from_slice(&gb);
        g.extend_from_slice(&gk);
        g
    });
    let vce_theta = symmetric_inverse_with_ridge(&hess, d_total)?;

    let mut beta = vec![0.0_f64; p + n_cuts];
    let mut vce = vec![0.0_f64; (p + n_cuts) * (p + n_cuts)];
    let mut full_map = Vec::with_capacity(d_total);
    full_map.extend_from_slice(&kept);
    for c in 0..n_cuts {
        full_map.push(p + c);
    }
    for (a, &fa) in full_map.iter().enumerate() {
        beta[fa] = theta[a];
        for (b, &fb) in full_map.iter().enumerate() {
            vce[fa * (p + n_cuts) + fb] = vce_theta[a * d_total + b];
        }
    }

    Ok(GlmFit {
        beta,
        vce,
        kept_cols: kept,
        theta,
        vce_theta,
        log_lik: -nll_opt,
        n_obs: n,
        levels,
    })
}

/// Impute ordered categorical missing values via Bayesian Ordered Logit (`ologit`).
#[allow(clippy::too_many_arguments)]
pub fn impute_ologit(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    levels_opt: Option<&[f64]>,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_ologit(x_obs, y_obs, levels_opt, n_obs, p)?;
    let k = fit.kept_cols.len();
    let d_total = fit.theta.len();
    let n_cuts = fit.levels.len() - 1;
    let chol = cholesky_with_jitter(&fit.vce_theta, d_total)?;

    let mut theta_star = fit.theta.clone();
    for _ in 0..32 {
        let cand = rng.mvn_from_chol(&fit.theta, &chol)?;
        let cuts = &cand[k..];
        let ordered = cuts.windows(2).all(|w| w[0] < w[1]);
        if ordered {
            theta_star = cand;
            break;
        }
    }
    // Ensure monotonicity if posterior tail rejected 32 times
    let mut cuts = theta_star[k..].to_vec();
    cuts.sort_by(|a, b| a.total_cmp(b));

    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);
    let xb = if k > 0 {
        mat_vec(&x_mis_k, n_mis, k, &theta_star[..k])
    } else {
        vec![0.0; n_mis]
    };

    let mut out = Vec::with_capacity(n_mis);
    for eta in xb {
        let mut probs = Vec::with_capacity(fit.levels.len());
        let mut prev = 0.0_f64;
        for &cut in cuts.iter().take(n_cuts) {
            let cum = logistic((cut - eta).clamp(-35.0, 35.0));
            probs.push((cum - prev).max(0.0));
            prev = cum;
        }
        probs.push((1.0 - prev).max(0.0));
        let cat = rng.categorical(&probs)?;
        out.push(fit.levels[cat]);
    }
    Ok(out)
}

/// Fit Multinomial Logit (`mlogit`) with `levels[0]` as reference category.
pub fn fit_mlogit(
    x: &[f64],
    y: &[f64],
    levels_opt: Option<&[f64]>,
    n: usize,
    p: usize,
) -> Result<GlmFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_mlogit dimension mismatch".to_string(),
        ));
    }
    let levels = match levels_opt {
        Some(l) if l.len() >= 2 => l.to_vec(),
        _ => sorted_unique_levels(y),
    };
    let num_cats = levels.len();
    if num_cats < 2 {
        return Err(MiceError::InvalidInput(
            "mlogit requires at least 2 distinct outcome levels".to_string(),
        ));
    }
    let c_eqs = num_cats - 1;
    if levels.iter().any(|v| !v.is_finite())
        || levels.windows(2).any(|w| w[0] >= w[1])
        || y.iter().any(|v| !levels.contains(v))
    {
        return Err(MiceError::InvalidInput(
            "invalid categorical levels or outcome".into(),
        ));
    }
    let y_idx: Vec<usize> = y.iter().map(|&v| level_index(&levels, v)).collect();

    let mut kept = independent_columns(x, n, p, 1e-10)?;
    if kept.is_empty() && p > 0 {
        kept.push(0);
    }
    let k = kept.len();
    let x_k = extract_kept_matrix(x, n, p, &kept);
    let d_total = c_eqs * k;
    let mut theta = vec![0.0_f64; d_total];
    let ridge = 1e-7_f64;

    let eval_ll = |th: &[f64]| -> f64 {
        let mut ll = 0.0_f64;
        for i in 0..n {
            let row = &x_k[i * k..(i + 1) * k];
            let mut max_eta = 0.0_f64;
            let mut etas = vec![0.0_f64; num_cats];
            for c in 1..num_cats {
                let b_c = &th[(c - 1) * k..c * k];
                let mut e = 0.0;
                for j in 0..k {
                    e += row[j] * b_c[j];
                }
                e = e.clamp(-30.0, 30.0);
                etas[c] = e;
                if e > max_eta {
                    max_eta = e;
                }
            }
            let mut sum_exp = 0.0_f64;
            for &e in &etas {
                sum_exp += (e - max_eta).exp();
            }
            let lse = max_eta + sum_exp.ln();
            ll += etas[y_idx[i]] - lse;
        }
        let pen: f64 = th.iter().map(|v| v * v).sum();
        ll - 0.5 * ridge * pen
    };

    let mut ll = eval_ll(&theta);
    for _iter in 0..40 {
        let mut grad = vec![0.0_f64; d_total];
        let mut info = vec![0.0_f64; d_total * d_total];
        for i in 0..n {
            let row = &x_k[i * k..(i + 1) * k];
            let mut max_eta = 0.0_f64;
            let mut etas = vec![0.0_f64; num_cats];
            for c in 1..num_cats {
                let b_c = &theta[(c - 1) * k..c * k];
                let mut e = 0.0;
                for j in 0..k {
                    e += row[j] * b_c[j];
                }
                e = e.clamp(-30.0, 30.0);
                etas[c] = e;
                if e > max_eta {
                    max_eta = e;
                }
            }
            let mut probs = vec![0.0_f64; num_cats];
            let mut sum_exp = 0.0_f64;
            for c in 0..num_cats {
                let v = (etas[c] - max_eta).exp();
                probs[c] = v;
                sum_exp += v;
            }
            for p_c in &mut probs {
                *p_c /= sum_exp;
            }
            for a in 0..c_eqs {
                let pa = probs[a + 1];
                let ind = if y_idx[i] == a + 1 { 1.0 } else { 0.0 };
                let diff = ind - pa;
                for r in 0..k {
                    grad[a * k + r] += diff * row[r];
                }
                for b in a..c_eqs {
                    let pb = probs[b + 1];
                    let w_ab = if a == b { pa * (1.0 - pa) } else { -pa * pb };
                    for r in 0..k {
                        let wr = w_ab * row[r];
                        for s in 0..k {
                            info[(a * k + r) * d_total + (b * k + s)] += wr * row[s];
                        }
                    }
                }
            }
        }
        for i in 0..d_total {
            grad[i] -= ridge * theta[i];
            info[i * d_total + i] += ridge;
            for j in 0..i {
                info[i * d_total + j] = info[j * d_total + i];
            }
        }
        let chol = cholesky_with_jitter(&info, d_total)?;
        let step = cholesky_solve_from_factor(&chol, d_total, &grad)?;
        let step_norm: f64 = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        if step_norm < 1e-10 {
            break;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let cand: Vec<f64> = theta
                .iter()
                .zip(step.iter())
                .map(|(&t, &s)| t + alpha * s)
                .collect();
            let cand_ll = eval_ll(&cand);
            if cand_ll.is_finite() && cand_ll >= ll - 1e-12 {
                theta = cand;
                ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || alpha * step_norm < 1e-10 {
            break;
        }
    }

    // Final Fisher information covariance
    let mut info = vec![0.0_f64; d_total * d_total];
    let mut raw_ll = 0.0_f64;
    for i in 0..n {
        let row = &x_k[i * k..(i + 1) * k];
        let mut max_eta = 0.0_f64;
        let mut etas = vec![0.0_f64; num_cats];
        for c in 1..num_cats {
            let b_c = &theta[(c - 1) * k..c * k];
            let mut e = 0.0;
            for j in 0..k {
                e += row[j] * b_c[j];
            }
            e = e.clamp(-30.0, 30.0);
            etas[c] = e;
            if e > max_eta {
                max_eta = e;
            }
        }
        let mut probs = vec![0.0_f64; num_cats];
        let mut sum_exp = 0.0_f64;
        for c in 0..num_cats {
            let v = (etas[c] - max_eta).exp();
            probs[c] = v;
            sum_exp += v;
        }
        for p_c in &mut probs {
            *p_c /= sum_exp;
        }
        raw_ll += probs[y_idx[i]].max(1e-300).ln();
        for a in 0..c_eqs {
            let pa = probs[a + 1];
            for b in a..c_eqs {
                let pb = probs[b + 1];
                let w_ab = if a == b { pa * (1.0 - pa) } else { -pa * pb };
                for r in 0..k {
                    let wr = w_ab * row[r];
                    for s in 0..k {
                        info[(a * k + r) * d_total + (b * k + s)] += wr * row[s];
                    }
                }
            }
        }
    }
    for i in 0..d_total {
        info[i * d_total + i] += ridge;
        for j in 0..i {
            info[i * d_total + j] = info[j * d_total + i];
        }
    }
    let vce_theta = symmetric_inverse_with_ridge(&info, d_total)?;

    let full_d = c_eqs * p;
    let mut beta = vec![0.0_f64; full_d];
    let mut vce = vec![0.0_f64; full_d * full_d];
    for ca in 0..c_eqs {
        for (a, &col_a) in kept.iter().enumerate() {
            let ta = ca * k + a;
            let fa = ca * p + col_a;
            beta[fa] = theta[ta];
            for cb in 0..c_eqs {
                for (b, &col_b) in kept.iter().enumerate() {
                    let tb = cb * k + b;
                    let fb = cb * p + col_b;
                    vce[fa * full_d + fb] = vce_theta[ta * d_total + tb];
                }
            }
        }
    }

    Ok(GlmFit {
        beta,
        vce,
        kept_cols: kept,
        theta,
        vce_theta,
        log_lik: raw_ll,
        n_obs: n,
        levels,
    })
}

/// Impute unordered nominal categorical missing values via Bayesian Multinomial Logit (`mlogit`).
#[allow(clippy::too_many_arguments)]
pub fn impute_mlogit(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    levels_opt: Option<&[f64]>,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_mlogit(x_obs, y_obs, levels_opt, n_obs, p)?;
    let k = fit.kept_cols.len();
    let num_cats = fit.levels.len();
    let c_eqs = num_cats - 1;
    let d_total = fit.theta.len();

    let chol = cholesky_with_jitter(&fit.vce_theta, d_total)?;
    let theta_star = rng.mvn_from_chol(&fit.theta, &chol)?;
    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);

    let mut out = Vec::with_capacity(n_mis);
    for i in 0..n_mis {
        let row = &x_mis_k[i * k..(i + 1) * k];
        let mut etas = vec![0.0_f64; num_cats];
        let mut max_eta = 0.0_f64;
        for c in 1..=c_eqs {
            let b_c = &theta_star[(c - 1) * k..c * k];
            let mut e = 0.0;
            for j in 0..k {
                e += row[j] * b_c[j];
            }
            e = e.clamp(-30.0, 30.0);
            etas[c] = e;
            if e > max_eta {
                max_eta = e;
            }
        }
        let mut probs = vec![0.0_f64; num_cats];
        let mut sum_exp = 0.0_f64;
        for c in 0..num_cats {
            let v = (etas[c] - max_eta).exp();
            probs[c] = v;
            sum_exp += v;
        }
        for p_c in &mut probs {
            *p_c /= sum_exp;
        }
        let cat = rng.categorical(&probs)?;
        out.push(fit.levels[cat]);
    }
    Ok(out)
}

/// Fit Truncated Normal Regression `Y ~ TN(X * beta, sigma^2, lower, upper)`.
pub fn fit_truncreg(
    x: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
    lower: f64,
    upper: f64,
) -> Result<GlmFit> {
    if x.len() != n * p || y.len() != n {
        return Err(MiceError::DimensionMismatch(
            "fit_truncreg dimension mismatch".to_string(),
        ));
    }
    if lower.is_nan()
        || upper.is_nan()
        || lower >= upper
        || y.iter().any(|v| *v < lower || *v > upper)
    {
        return Err(MiceError::InvalidInput(format!(
            "truncreg bounds invalid: lower={lower}, upper={upper}"
        )));
    }
    let ols = fit_ols(x, y, n, p)?;
    let kept = ols.kept_cols;
    let k = kept.len();
    let x_k = extract_kept_matrix(x, n, p, &kept);
    let d_total = k + 1;

    let mut u0 = Vec::with_capacity(d_total);
    u0.extend_from_slice(&ols.beta_kept);
    u0.push(ols.sigma2.sqrt().max(1e-3).ln());

    let nll_and_grad = |th: &[f64]| -> (f64, Vec<f64>) {
        let beta_s = &th[..k];
        let log_sig = th[k].clamp(-12.0, 12.0);
        let sig = log_sig.exp();
        let inv_sig = 1.0 / sig;
        let inv_sig2 = inv_sig * inv_sig;

        let mu = mat_vec(&x_k, n, k, beta_s);
        let mut nll = 0.0_f64;
        let mut grad = vec![0.0_f64; d_total];
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();

        for i in 0..n {
            let mui = mu[i];
            let res = y[i] - mui;
            let l = if lower.is_finite() {
                (lower - mui) * inv_sig
            } else {
                f64::NEG_INFINITY
            };
            let u = if upper.is_finite() {
                (upper - mui) * inv_sig
            } else {
                f64::INFINITY
            };
            let log_mass = log_normal_interval_prob(l, u);
            let mass = log_mass.exp().max(1e-300);

            nll -= -half_ln_2pi - log_sig - 0.5 * res * res * inv_sig2 - log_mass;

            let phi_l = if l.is_finite() { normal_pdf(l) } else { 0.0 };
            let phi_u = if u.is_finite() { normal_pdf(u) } else { 0.0 };
            let lam_l = phi_l / mass;
            let lam_u = phi_u / mass;
            let dl_dmu = res * inv_sig2 + (lam_u - lam_l) * inv_sig;
            let row = &x_k[i * k..(i + 1) * k];
            for j in 0..k {
                grad[j] -= dl_dmu * row[j];
            }
            let term_u = if u.is_finite() { u * phi_u } else { 0.0 };
            let term_l = if l.is_finite() { l * phi_l } else { 0.0 };
            let dl_dlogsig = -1.0 + (res * res) * inv_sig2 + (term_u - term_l) / mass;
            grad[k] -= dl_dlogsig;
        }
        (nll, grad)
    };

    let (theta, nll_opt) = bfgs_minimize(u0, 120, 1e-7, nll_and_grad)?;
    let hess = hessian_from_grad(&theta, |th| nll_and_grad(th).1);
    let vce_theta = symmetric_inverse_with_ridge(&hess, d_total)?;

    let mut beta = vec![0.0_f64; p + 1];
    let mut vce = vec![0.0_f64; (p + 1) * (p + 1)];
    let mut full_map = kept.clone();
    full_map.push(p);
    for (a, &fa) in full_map.iter().enumerate() {
        beta[fa] = theta[a];
        for (b, &fb) in full_map.iter().enumerate() {
            vce[fa * (p + 1) + fb] = vce_theta[a * d_total + b];
        }
    }

    Ok(GlmFit {
        beta,
        vce,
        kept_cols: kept,
        theta,
        vce_theta,
        log_lik: -nll_opt,
        n_obs: n,
        levels: Vec::new(),
    })
}

/// Impute truncated continuous missing values via Bayesian Truncated Regression (`truncreg`).
#[allow(clippy::too_many_arguments)]
pub fn impute_truncreg(
    x_obs: &[f64],
    y_obs: &[f64],
    n_obs: usize,
    x_mis: &[f64],
    n_mis: usize,
    p: usize,
    lower: f64,
    upper: f64,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    validate_design(x_mis, n_mis, p)?;
    if n_mis == 0 {
        return Ok(Vec::new());
    }
    let fit = fit_truncreg(x_obs, y_obs, n_obs, p, lower, upper)?;
    let k = fit.kept_cols.len();
    let d_total = fit.theta.len();
    let chol = cholesky_with_jitter(&fit.vce_theta, d_total)?;
    let theta_star = rng.mvn_from_chol(&fit.theta, &chol)?;
    let sig_star = theta_star[k].clamp(-12.0, 12.0).exp();

    let x_mis_k = extract_kept_matrix(x_mis, n_mis, p, &fit.kept_cols);
    let mu_mis = mat_vec(&x_mis_k, n_mis, k, &theta_star[..k]);
    let mut out = Vec::with_capacity(n_mis);
    for mu in mu_mis {
        out.push(rng.truncated_normal(mu, sig_star, lower, upper)?);
    }
    Ok(out)
}
