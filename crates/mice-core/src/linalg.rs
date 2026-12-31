//! Dense linear algebra routines (`std`-only, row-major `f64` slices).

use crate::error::{MiceError, Result};

/// Compute lower Cholesky factor `L` (`p x p` row-major) such that `A = L * L^T`.
pub fn cholesky(a: &[f64], p: usize) -> Result<Vec<f64>> {
    if a.len() != p * p {
        return Err(MiceError::DimensionMismatch(format!(
            "expected {} elements for {p}x{p} matrix, got {}",
            p * p,
            a.len()
        )));
    }
    let mut l = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * p + j] + a[j * p + i]);
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(MiceError::NumericalError(format!(
                        "matrix is not positive definite at index {i} (pivot={sum:.3e})"
                    )));
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    Ok(l)
}

/// Compute Cholesky factor `L`, falling back to minimal diagonal ridge jitter if near-singular.
pub fn cholesky_with_jitter(a: &[f64], p: usize) -> Result<Vec<f64>> {
    if let Ok(l) = cholesky(a, p) {
        return Ok(l);
    }
    let mut trace_scale = 0.0_f64;
    for i in 0..p {
        trace_scale += a[i * p + i].abs();
    }
    let base = (trace_scale / (p.max(1) as f64)).max(1.0);
    let mut jitter = 1e-10 * base;
    for _ in 0..10 {
        let mut reg = a.to_vec();
        for i in 0..p {
            reg[i * p + i] += jitter;
        }
        if let Ok(l) = cholesky(&reg, p) {
            return Ok(l);
        }
        jitter *= 10.0;
    }
    Err(MiceError::NumericalError(
        "matrix remained non-positive-definite even after ridge stabilization".to_string(),
    ))
}

/// Solve `L * L^T * x = b` given lower Cholesky factor `L` (`p x p`).
pub fn cholesky_solve_from_factor(l: &[f64], p: usize, b: &[f64]) -> Result<Vec<f64>> {
    if l.len() != p * p || b.len() != p {
        return Err(MiceError::DimensionMismatch(
            "cholesky_solve_from_factor dimension mismatch".to_string(),
        ));
    }
    let mut y = vec![0.0_f64; p];
    for i in 0..p {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i * p + j] * y[j];
        }
        y[i] = sum / l[i * p + i];
    }
    let mut x = vec![0.0_f64; p];
    for i in (0..p).rev() {
        let mut sum = y[i];
        for j in (i + 1)..p {
            sum -= l[j * p + i] * x[j];
        }
        x[i] = sum / l[i * p + i];
    }
    Ok(x)
}

/// Solve `A * x = b` via Cholesky decomposition.
pub fn cholesky_solve(a: &[f64], p: usize, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky(a, p)?;
    cholesky_solve_from_factor(&l, p, b)
}

/// Invert a symmetric positive definite `p x p` matrix via Cholesky factor `L`.
pub fn cholesky_inverse_from_factor(l: &[f64], p: usize) -> Result<Vec<f64>> {
    if l.len() != p * p {
        return Err(MiceError::DimensionMismatch(
            "cholesky_inverse_from_factor dimension mismatch".to_string(),
        ));
    }
    let mut inv_l = vec![0.0_f64; p * p];
    for j in 0..p {
        for i in j..p {
            let mut sum = if i == j { 1.0 } else { 0.0 };
            for k in j..i {
                sum -= l[i * p + k] * inv_l[k * p + j];
            }
            inv_l[i * p + j] = sum / l[i * p + i];
        }
    }
    let mut inv = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..p {
                sum += inv_l[k * p + i] * inv_l[k * p + j];
            }
            inv[i * p + j] = sum;
            inv[j * p + i] = sum;
        }
    }
    Ok(inv)
}

/// Invert a symmetric positive definite `p x p` matrix.
pub fn cholesky_inverse(a: &[f64], p: usize) -> Result<Vec<f64>> {
    let l = cholesky(a, p)?;
    cholesky_inverse_from_factor(&l, p)
}

/// Solve general `p x p` linear system `A x = b` via Gaussian elimination with scaled partial pivoting.
pub fn solve_linear(a: &[f64], p: usize, b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != p * p || b.len() != p {
        return Err(MiceError::DimensionMismatch(
            "solve_linear dimension mismatch".to_string(),
        ));
    }
    if p == 0 {
        return Ok(Vec::new());
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..p {
        let mut pivot_row = col;
        let mut max_val = mat[col * p + col].abs();
        for row in (col + 1)..p {
            let v = mat[row * p + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-14 {
            return Err(MiceError::NumericalError(format!(
                "singular linear system at column {col}"
            )));
        }
        if pivot_row != col {
            for k in col..p {
                mat.swap(col * p + k, pivot_row * p + k);
            }
            rhs.swap(col, pivot_row);
        }
        let piv = mat[col * p + col];
        for row in (col + 1)..p {
            let factor = mat[row * p + col] / piv;
            if factor != 0.0 {
                mat[row * p + col] = 0.0;
                for k in (col + 1)..p {
                    mat[row * p + k] -= factor * mat[col * p + k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
    }

    let mut x = vec![0.0_f64; p];
    for row in (0..p).rev() {
        let mut sum = rhs[row];
        for k in (row + 1)..p {
            sum -= mat[row * p + k] * x[k];
        }
        x[row] = sum / mat[row * p + row];
    }
    Ok(x)
}

/// Invert symmetric matrix with diagonal ridge fallback if singular.
pub fn symmetric_inverse_with_ridge(a: &[f64], p: usize) -> Result<Vec<f64>> {
    if let Ok(inv) = cholesky_inverse(a, p) {
        return Ok(inv);
    }
    let l = cholesky_with_jitter(a, p)?;
    cholesky_inverse_from_factor(&l, p)
}

/// Identify linearly independent columns of `n x p` row-major design matrix `x`
/// via modified Gram-Schmidt QR with tolerance check. Returns kept column indices.
/// Column 0 (intercept when present) is always tested first.
pub fn independent_columns(x: &[f64], n: usize, p: usize, tol: f64) -> Result<Vec<usize>> {
    if x.len() != n * p {
        return Err(MiceError::DimensionMismatch(
            "independent_columns dimension mismatch".to_string(),
        ));
    }
    let mut kept = Vec::with_capacity(p);
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
    for j in 0..p {
        let mut v: Vec<f64> = (0..n).map(|i| x[i * p + j]).collect();
        let orig_norm_sq: f64 = v.iter().map(|val| val * val).sum();
        if orig_norm_sq <= tol * tol {
            continue;
        }
        for q in &q_cols {
            let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * qi;
            }
        }
        let rem_norm_sq: f64 = v.iter().map(|val| val * val).sum();
        if rem_norm_sq > tol * tol * orig_norm_sq {
            let inv_norm = 1.0 / rem_norm_sq.sqrt();
            for vi in &mut v {
                *vi *= inv_norm;
            }
            q_cols.push(v);
            kept.push(j);
        }
    }
    Ok(kept)
}

/// Compute `X^T * X` for `n x p` row-major `x`.
pub fn xt_x(x: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; p * p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            let xij = row[j];
            for k in j..p {
                out[j * p + k] += xij * row[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            out[j * p + k] = out[k * p + j];
        }
    }
    out
}

/// Compute `X^T * W * X` with diagonal weights `w` (`len == n`).
pub fn xt_w_x(x: &[f64], w: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; p * p];
    for i in 0..n {
        let wi = w[i];
        if wi == 0.0 {
            continue;
        }
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            let wx = wi * row[j];
            for k in j..p {
                out[j * p + k] += wx * row[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            out[j * p + k] = out[k * p + j];
        }
    }
    out
}

/// Compute `X^T * y` for `n x p` row-major `x` and `n`-vector `y`.
pub fn xt_y(x: &[f64], y: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; p];
    for i in 0..n {
        let yi = y[i];
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            out[j] += row[j] * yi;
        }
    }
    out
}

/// Matrix-vector product `A * v` for `m x n` row-major `a`.
pub fn mat_vec(a: &[f64], m: usize, n: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; m];
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        let mut s = 0.0;
        for j in 0..n {
            s += row[j] * v[j];
        }
        out[i] = s;
    }
    out
}

/// Matrix multiplication `A * B` where `A` is `m x k` and `B` is `k x n`.
pub fn mat_mul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        for l in 0..k {
            let ail = a[i * k + l];
            if ail == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += ail * b[l * n + j];
            }
        }
    }
    c
}

/// Forward sweep operator (Schafer 1997 / Goodnight 1979) on symmetric `d x d` matrix `g` at pivot `k`.
///
/// Sign convention (Schafer 1997, Section 5.2.3):
/// - `g'[k, k] = -1 / g[k, k]`
/// - `g'[i, k] = g'[k, i] = g[i, k] / g[k, k]` for `i != k`
/// - `g'[i, j] = g[i, j] - g[i, k] * g[k, j] / g[k, k]` for `i, j != k`
pub fn sweep(g: &mut [f64], d: usize, k: usize) -> Result<()> {
    if g.len() != d * d || k >= d {
        return Err(MiceError::DimensionMismatch(
            "sweep dimension or pivot index out of range".to_string(),
        ));
    }
    let diag = g[k * d + k];
    if !diag.is_finite() || diag.abs() < 1e-15 {
        return Err(MiceError::NumericalError(format!(
            "zero or near-zero pivot in sweep at index {k}: {diag:.3e}"
        )));
    }
    let inv_diag = 1.0 / diag;
    for i in 0..d {
        if i == k {
            continue;
        }
        let gik = g[i * d + k];
        for j in 0..d {
            if j == k {
                continue;
            }
            g[i * d + j] -= gik * g[k * d + j] * inv_diag;
        }
    }
    for i in 0..d {
        if i != k {
            g[i * d + k] *= inv_diag;
            g[k * d + i] *= inv_diag;
        }
    }
    g[k * d + k] = -inv_diag;
    Ok(())
}

/// Reverse sweep operator (inverse of `sweep` at pivot `k`).
pub fn rev_sweep(g: &mut [f64], d: usize, k: usize) -> Result<()> {
    if g.len() != d * d || k >= d {
        return Err(MiceError::DimensionMismatch(
            "rev_sweep dimension or pivot index out of range".to_string(),
        ));
    }
    let diag = g[k * d + k];
    if !diag.is_finite() || diag.abs() < 1e-15 {
        return Err(MiceError::NumericalError(format!(
            "zero or near-zero pivot in rev_sweep at index {k}: {diag:.3e}"
        )));
    }
    let inv_diag = 1.0 / diag;
    for i in 0..d {
        if i == k {
            continue;
        }
        let gik = g[i * d + k];
        for j in 0..d {
            if j == k {
                continue;
            }
            g[i * d + j] -= gik * g[k * d + j] * inv_diag;
        }
    }
    for i in 0..d {
        if i != k {
            g[i * d + k] *= -inv_diag;
            g[k * d + i] *= -inv_diag;
        }
    }
    g[k * d + k] = -inv_diag;
    Ok(())
}
