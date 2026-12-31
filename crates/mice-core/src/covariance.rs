//! Completed-data variance estimators for linear regression.
use crate::linalg::{cholesky, cholesky_inverse, mat_mul, mat_vec};
use crate::{fit_ols, Dataset, MiceError, OlsFit, Result, Rng};
use std::collections::BTreeMap;

/// Alternatives to homoskedastic model covariance, applied before pooling.
#[derive(Debug, Clone, PartialEq)]
pub enum Covariance {
    /// HC0 through HC3, indexed by correction.
    Hc(u8),
    /// CRV1, CRV2 (identity working covariance), or CRV3 (jackknife).
    Cluster(String, u8),
    /// Bartlett kernel with this many lags in input order.
    Hac(usize),
    /// Pairs bootstrap (replicates, seed).
    Bootstrap(usize, u64),
}

fn outer(v: &mut [f64], a: &[f64], b: &[f64], weight: f64) {
    for (row, x) in v.chunks_exact_mut(b.len()).zip(a) {
        for (entry, y) in row.iter_mut().zip(b) {
            *entry += weight * x * y;
        }
    }
}

// Denman-Beavers iteration on the small p x p complement, never n_g x n_g.
fn inverse_root(mut a: Vec<f64>, p: usize) -> Result<Vec<f64>> {
    let mut z = vec![0.; p * p];
    for j in 0..p {
        z[j * p + j] = 1.;
    }
    for _ in 0..40 {
        let ai = cholesky_inverse(&a, p)?;
        let zi = cholesky_inverse(&z, p)?;
        let mut delta = 0_f64;
        for j in 0..p * p {
            a[j] = (a[j] + zi[j]) * 0.5;
            delta = delta.max((z[j] - ai[j]).abs());
            z[j] = (z[j] + ai[j]) * 0.5;
        }
        if delta < 1e-12 {
            return Ok(z);
        }
    }
    Err(MiceError::NumericalError(
        "CRV2 inverse root failed to converge".into(),
    ))
}

pub(crate) fn compute(
    ds: &Dataset,
    x: &[f64],
    y: &[f64],
    fit: &OlsFit,
    kind: &Covariance,
) -> Result<(Vec<f64>, usize)> {
    let n = y.len();
    let p = fit.beta.len();
    if fit.kept_cols.len() != p {
        return Err(MiceError::InvalidInput(
            "robust covariance requires full rank".into(),
        ));
    }
    let mut v = vec![0.; p * p];
    if let Covariance::Bootstrap(reps, seed) = *kind {
        if reps < 2 {
            return Err(MiceError::InvalidInput(
                "bootstrap requires at least two replicates".into(),
            ));
        }
        let mut rng = Rng::from_seed(seed);
        let mut xx = vec![0.; n * p];
        let mut yy = vec![0.; n];
        let mut mean = vec![0.; p];
        let mut delta = vec![0.; p];
        for b in 1..=reps {
            for (row, val) in xx.chunks_exact_mut(p).zip(&mut yy) {
                let i = rng.uniform_index(n);
                row.copy_from_slice(&x[i * p..i * p + p]);
                *val = y[i];
            }
            let draw = fit_ols(&xx, &yy, n, p)?;
            if draw.kept_cols.len() != p {
                return Err(MiceError::NumericalError(format!(
                    "bootstrap replicate {b} lost rank"
                )));
            }
            for j in 0..p {
                delta[j] = draw.beta[j] - mean[j];
                mean[j] += delta[j] / b as f64;
            }
            outer(
                &mut v,
                &delta,
                &delta,
                (b - 1) as f64 / b as f64 / (reps - 1) as f64,
            );
        }
        return Ok((v, fit.df));
    }

    let mut bread = vec![0.; p * p];
    for (i, &a) in fit.kept_cols.iter().enumerate() {
        for (j, &b) in fit.kept_cols.iter().enumerate() {
            bread[a * p + b] = fit.xtx_inv_kept[i * p + j];
        }
    }
    let l = cholesky(&bread, p)?;
    let z = mat_mul(x, n, p, &l, p);
    let mut residuals = mat_vec(x, n, p, &fit.beta);
    for (r, t) in residuals.iter_mut().zip(y) {
        *r = t - *r;
    }
    let mut df = fit.df;
    match kind {
        Covariance::Hc(h @ 0..=3) => {
            for (row, e) in z.chunks_exact(p).zip(residuals) {
                let w = match h {
                    0 => 1.,
                    1 => n as f64 / fit.df as f64,
                    _ => {
                        let d = 1. - row.iter().map(|q| q * q).sum::<f64>();
                        if d <= 1e-12 {
                            return Err(MiceError::NumericalError("unit leverage".into()));
                        }
                        d.powi(1 - i32::from(*h))
                    }
                };
                outer(&mut v, row, row, w * e * e);
            }
        }
        Covariance::Hac(lags) if *lags < n => {
            for i in 0..n {
                let a = &z[i * p..i * p + p];
                outer(&mut v, a, a, residuals[i].powi(2));
                for lag in 1..=i.min(*lags) {
                    let j = i - lag;
                    let b = &z[j * p..j * p + p];
                    let w = (1. - lag as f64 / (lags + 1) as f64) * residuals[i] * residuals[j];
                    outer(&mut v, a, b, w);
                    outer(&mut v, b, a, w);
                }
            }
        }
        Covariance::Cluster(name, h @ 1..=3) => {
            let ids = &ds.columns[ds.col_index(name)?];
            let mut groups = BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                if !id.is_finite() {
                    return Err(MiceError::InvalidInput("missing cluster id".into()));
                }
                groups
                    .entry(if id == 0. { 0 } else { id.to_bits() })
                    .or_insert_with(Vec::new)
                    .push(i);
            }
            if groups.len() < 2 {
                return Err(MiceError::InvalidInput("need at least two clusters".into()));
            }
            df = groups.len() - 1;
            let g = groups.len() as f64;
            let w = match h {
                1 => g / (g - 1.) * (n - 1) as f64 / fit.df as f64,
                2 => 1.,
                _ => (g - 1.) / g,
            };
            let mut score = vec![0.; p];
            for rows in groups.values() {
                score.fill(0.);
                let mut complement = vec![0.; p * p];
                for j in 0..p {
                    complement[j * p + j] = 1.;
                }
                for &i in rows {
                    let row = &z[i * p..i * p + p];
                    for j in 0..p {
                        score[j] += row[j] * residuals[i];
                    }
                    if *h > 1 {
                        outer(&mut complement, row, row, -1.);
                    }
                }
                // Z_g' f(I-Z_g Z_g') = f(I-Z_g' Z_g) Z_g'.
                if *h > 1 {
                    let correction = if *h == 2 {
                        inverse_root(complement, p)?
                    } else {
                        cholesky_inverse(&complement, p)?
                    };
                    score = mat_vec(&correction, p, p, &score);
                }
                outer(&mut v, &score, &score, w);
            }
        }
        _ => {
            return Err(MiceError::InvalidInput(
                "invalid covariance correction or bandwidth".into(),
            ))
        }
    }
    let tmp = mat_mul(&l, p, p, &v, p);
    let mut lt = vec![0.; p * p];
    for i in 0..p {
        for j in 0..p {
            lt[i * p + j] = l[j * p + i];
        }
    }
    Ok((mat_mul(&tmp, p, p, &lt, p), df))
}
