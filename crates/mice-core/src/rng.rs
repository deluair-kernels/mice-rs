//! Deterministic PRNG and statistical samplers (`Xoshiro256++` + `SplitMix64`).

use crate::dist::{normal_cdf, normal_ppf};
use crate::error::{MiceError, Result};
use std::f64::consts::{E, PI};

/// Mix a 64-bit value using SplitMix64.
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministically derive a per-chain seed from a base seed and 0-based chain index.
pub fn derive_chain_seed(base_seed: u64, chain_idx: usize) -> u64 {
    splitmix64(
        base_seed
            ^ ((chain_idx as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    )
}

/// Deterministic PRNG based on `Xoshiro256++`.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    /// Construct a new PRNG from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let s0 = splitmix64(seed);
        let s1 = splitmix64(s0);
        let s2 = splitmix64(s1);
        let s3 = splitmix64(s2);
        Self {
            state: [s0, s1, s2, s3],
            spare_normal: None,
        }
    }

    /// Generate next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform `f64` strictly in `(0, 1)`.
    #[inline]
    pub fn uniform_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 + 0.5;
        u * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Uniform `usize` in `[0, upper)`. Returns `0` if `upper <= 1`.
    #[inline]
    pub fn uniform_index(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        // Lemire's fast unbiased range reduction using 128-bit multiplication
        let range = upper as u128;
        let mut x = self.next_u64();
        let mut m = (x as u128) * range;
        let mut l = m as u64;
        if l < (upper as u64) {
            let threshold = (0_u64.wrapping_sub(upper as u64)) % (upper as u64);
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * range;
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Standard normal draw `N(0, 1)` via Box-Muller with cached spare.
    pub fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.uniform_open01();
        let u2 = self.uniform_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Gamma draw `Gamma(shape, scale)` using Marsaglia-Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if shape <= 0.0 || scale <= 0.0 || shape.is_nan() || scale.is_nan() {
            return Err(MiceError::InvalidInput(format!(
                "invalid Gamma params: shape={shape}, scale={scale}"
            )));
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.uniform_open01();
            return Ok(scale * g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.uniform_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Chi-square draw `chi2(df)`.
    pub fn chi_square(&mut self, df: f64) -> Result<f64> {
        self.gamma(0.5 * df, 2.0)
    }

    /// Scaled inverse-chi-square draw: `df * scale_sq / chi2(df)`.
    pub fn inv_chi_square(&mut self, df: f64, scale_sq: f64) -> Result<f64> {
        if df <= 0.0 || scale_sq < 0.0 {
            return Err(MiceError::InvalidInput(format!(
                "invalid inv_chi_square params: df={df}, scale_sq={scale_sq}"
            )));
        }
        let c = self.chi_square(df)?;
        Ok(df * scale_sq / c.max(1e-300))
    }

    /// Poisson draw `Poisson(lambda)` via Knuth (`lambda < 30`) or Atkinson PTRS (`lambda >= 30`).
    pub fn poisson(&mut self, lambda: f64) -> Result<u64> {
        if lambda < 0.0 || lambda.is_nan() {
            return Err(MiceError::InvalidInput(format!(
                "invalid Poisson rate: {lambda}"
            )));
        }
        if lambda == 0.0 {
            return Ok(0);
        }
        if lambda > 1e12 {
            // Normal approximation fallback for extreme rates
            let z = lambda + lambda.sqrt() * self.normal();
            return Ok(z.max(0.0).round() as u64);
        }
        if lambda < 30.0 {
            let l = (-lambda).exp();
            let mut k = 0_u64;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.uniform_open01();
                if p <= l {
                    return Ok(k - 1);
                }
            }
        }
        // Atkinson (1979) PTRS algorithm
        let slam = lambda.sqrt();
        let loglam = lambda.ln();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let invalpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.uniform_open01() - 0.5;
            let v = self.uniform_open01();
            let us = 0.5 - u.abs();
            let k_f = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if k_f < 0.0 {
                continue;
            }
            let k = k_f as u64;
            if us >= 0.07 && v <= vr {
                return Ok(k);
            }
            if us < 0.013 && v > us {
                continue;
            }
            let lhs = (v * invalpha / (a / (us * us) + b)).ln();
            let rhs = -lambda + (k as f64) * loglam - ln_factorial(k);
            if lhs <= rhs {
                return Ok(k);
            }
        }
    }

    /// Sample category index `0..probs.len()` from normalized probability slice.
    pub fn categorical(&mut self, probs: &[f64]) -> Result<usize> {
        if probs.is_empty() {
            return Err(MiceError::InvalidInput(
                "empty probability vector for categorical draw".to_string(),
            ));
        }
        let sum: f64 = probs.iter().sum();
        if sum <= 0.0 || sum.is_nan() {
            return Err(MiceError::NumericalError(
                "non-positive probability sum in categorical draw".to_string(),
            ));
        }
        let u = self.uniform_open01() * sum;
        let mut acc = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            acc += p.max(0.0);
            if u <= acc {
                return Ok(i);
            }
        }
        Ok(probs.len() - 1)
    }

    /// Sample from truncated normal `TN(mean, sd, lower, upper)` using inverse CDF or Robert (1995) exponential rejection.
    pub fn truncated_normal(&mut self, mean: f64, sd: f64, lower: f64, upper: f64) -> Result<f64> {
        if !sd.is_finite()
            || !mean.is_finite()
            || lower.is_nan()
            || upper.is_nan()
            || sd <= 0.0
            || lower >= upper
        {
            return Err(MiceError::InvalidInput(format!(
                "invalid truncated normal bounds: sd={sd}, lower={lower}, upper={upper}"
            )));
        }
        let a = if lower.is_finite() {
            (lower - mean) / sd
        } else {
            f64::NEG_INFINITY
        };
        let b = if upper.is_finite() {
            (upper - mean) / sd
        } else {
            f64::INFINITY
        };
        let z = self.std_truncated_normal(a, b)?;
        Ok(mean + sd * z)
    }

    fn std_truncated_normal(&mut self, a: f64, b: f64) -> Result<f64> {
        if a.is_infinite() && a < 0.0 && b.is_infinite() && b > 0.0 {
            return Ok(self.normal());
        }
        // Try inverse CDF when mass in [a, b] is well-behaved (> 1e-6)
        let fa = if a.is_finite() { normal_cdf(a) } else { 0.0 };
        let fb = if b.is_finite() { normal_cdf(b) } else { 1.0 };
        if fb - fa > 1e-5 {
            let u = fa + self.uniform_open01() * (fb - fa);
            let u_clamped = u.clamp(1e-15, 1.0 - 1e-15);
            return normal_ppf(u_clamped);
        }
        // Robert (1995) rejection sampling for extreme tails
        if b < 0. {
            return Ok(-self.std_truncated_normal(-b, -a)?);
        }
        if a > 0. && (b - a) * a > 1. {
            let alpha = 0.5 * a + 0.5 * a.hypot(2.);
            loop {
                let z = a - self.uniform_open01().ln() / alpha;
                let rho = (-0.5 * (z - alpha) * (z - alpha)).exp();
                if z <= b && self.uniform_open01() <= rho {
                    return Ok(z);
                }
            }
        }
        if a.is_infinite() && a < 0.0 {
            let z = self.std_truncated_normal(-b, f64::INFINITY)?;
            return Ok(-z);
        }
        // Narrow two-sided interval in tail: uniform proposal on [a, b]
        let max_phi_log = if a <= 0.0 && b >= 0.0 {
            0.0
        } else if a > 0.0 {
            -0.5 * a * a
        } else {
            -0.5 * b * b
        };
        for _ in 0..10_000 {
            let z = a + self.uniform_open01() * (b - a);
            let log_rho = -0.5 * z * z - max_phi_log;
            if self.uniform_open01().ln() <= log_rho {
                return Ok(z);
            }
        }
        Err(MiceError::NumericalError(
            "truncated normal rejection limit".into(),
        ))
    }

    /// Sample multivariate normal `N(mean, L * L^T)` given lower Cholesky factor `chol` (`p x p` row-major).
    pub fn mvn_from_chol(&mut self, mean: &[f64], chol: &[f64]) -> Result<Vec<f64>> {
        let p = mean.len();
        if chol.len() != p * p {
            return Err(MiceError::DimensionMismatch(
                "MVN Cholesky factor dimension mismatch".to_string(),
            ));
        }
        let z: Vec<f64> = (0..p).map(|_| self.normal()).collect();
        let mut out = mean.to_vec();
        for i in 0..p {
            let mut acc = 0.0;
            let row = &chol[i * p..(i + 1) * p];
            for j in 0..=i {
                acc += row[j] * z[j];
            }
            out[i] += acc;
        }
        Ok(out)
    }

    /// Sample from Inverse-Wishart `IW(df, scale)` where `scale` (`p x p`) is symmetric positive definite.
    /// Uses Bartlett decomposition for `Wishart(df, scale^-1)` and Cholesky inversion.
    pub fn inv_wishart(&mut self, df: f64, scale: &[f64], p: usize) -> Result<Vec<f64>> {
        if df <= (p as f64) - 1.0 {
            return Err(MiceError::InvalidInput(format!(
                "Inverse-Wishart df={df} must exceed p-1={}",
                p.saturating_sub(1)
            )));
        }
        let scale_inv = crate::linalg::cholesky_inverse(scale, p)?;
        let chol_inv = crate::linalg::cholesky(&scale_inv, p)?;

        // Bartlett factor A (lower triangular) for Wishart(df, I_p)
        let mut a = vec![0.0_f64; p * p];
        for i in 0..p {
            let chi = self.chi_square(df - (i as f64))?;
            a[i * p + i] = chi.sqrt();
            for j in 0..i {
                a[i * p + j] = self.normal();
            }
        }
        // L_w = chol_inv * A (lower triangular)
        let mut lw = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..=i {
                let mut acc = 0.0;
                for k in j..=i {
                    acc += chol_inv[i * p + k] * a[k * p + j];
                }
                lw[i * p + j] = acc;
            }
        }
        // Solve L_w * X = I -> L_w^{-1}, then IW = (L_w^{-1})^T * L_w^{-1}
        let mut lw_inv = vec![0.0_f64; p * p];
        for j in 0..p {
            for i in j..p {
                let mut sum = if i == j { 1.0 } else { 0.0 };
                for k in j..i {
                    sum -= lw[i * p + k] * lw_inv[k * p + j];
                }
                let diag = lw[i * p + i];
                if diag.abs() < 1e-15 {
                    return Err(MiceError::NumericalError(
                        "singular Bartlett factor in Inverse-Wishart".to_string(),
                    ));
                }
                lw_inv[i * p + j] = sum / diag;
            }
        }
        let mut iw = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..=i {
                let mut acc = 0.0;
                for k in i.max(j)..p {
                    acc += lw_inv[k * p + i] * lw_inv[k * p + j];
                }
                iw[i * p + j] = acc;
                iw[j * p + i] = acc;
            }
        }
        Ok(iw)
    }
}

fn ln_factorial(k: u64) -> f64 {
    if k <= 1 {
        0.0
    } else if k < 20 {
        let mut prod = 1.0_f64;
        for i in 2..=k {
            prod *= i as f64;
        }
        prod.ln()
    } else {
        crate::dist::ln_gamma((k as f64) + 1.0)
    }
}

/// Euler's constant unused placeholder avoided; expose `E` check if needed.
#[allow(dead_code)]
fn _euler_e() -> f64 {
    E
}
