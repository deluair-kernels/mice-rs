//! Statistical special functions and distribution CDF/PPF helpers.

use crate::error::{MiceError, Result};
use std::f64::consts::{LN_2, PI, SQRT_2};

/// Natural logarithm of the Gamma function `ln(Gamma(x))` via Lanczos approximation.
pub fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        if sin_pi_x.abs() < 1e-300 {
            return f64::INFINITY;
        }
        return PI.ln() - sin_pi_x.abs().ln() - ln_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Error function `erf(x)` accurate to ~1.5e-16 using Abramowitz-Stegun / Cody rational approximations.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return x.signum();
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 0.46875 {
        // Rational approximation for |x| < 0.46875
        let x2 = ax * ax;
        const P: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const Q: [f64; 5] = [
            2.360_129_095_234_412e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
            1.0,
        ];
        let num = (((P[4] * x2 + P[0]) * x2 + P[1]) * x2 + P[2]) * x2 + P[3];
        let den = (((x2 + Q[0]) * x2 + Q[1]) * x2 + Q[2]) * x2 + Q[3];
        return sign * ax * num / den;
    }
    let erfc_val = erfc_pos(ax);
    sign * (1.0 - erfc_val)
}

fn erfc_pos(ax: f64) -> f64 {
    if ax > 27.0 {
        return 0.0;
    }
    if ax <= 4.0 {
        const P: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_376,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_4e-8,
        ];
        const Q: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut num = P[8];
        for &c in &P[..8] {
            num = num * ax + c;
        }
        let mut den = 1.0;
        for &c in &Q {
            den = den * ax + c;
        }
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * num / den
    } else {
        let x2 = 1.0 / (ax * ax);
        const P: [f64; 6] = [
            3.053_266_349_612_323_5e-1,
            3.603_448_999_498_044e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_6e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_4,
            5.279_051_029_514_284e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_8e-3,
        ];
        let mut num = P[5];
        for &c in &P[..5] {
            num = num * x2 + c;
        }
        let mut den = 1.0;
        for &c in &Q {
            den = den * x2 + c;
        }
        let res = x2 * num / den;
        let val = (1.0 / PI.sqrt() - res) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * val
    }
}

/// Complementary error function `erfc(x) = 1 - erf(x)`.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() < 0.46875 {
        return 1.0 - erf(x);
    }
    if x >= 0.0 {
        erfc_pos(x)
    } else {
        2.0 - erfc_pos(-x)
    }
}

/// Standard normal CDF `Phi(x)`.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / SQRT_2)
}

/// Standard normal PDF `phi(x)`.
pub fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Inverse standard normal CDF (Acklam's rational approximation + 1 Halley refinement step).
pub fn normal_ppf(p: f64) -> Result<f64> {
    if !(0.0..=1.0).contains(&p) || p.is_nan() {
        return Err(MiceError::InvalidInput(format!(
            "probability out of range [0,1]: {p}"
        )));
    }
    if p == 0.0 {
        return Ok(f64::NEG_INFINITY);
    }
    if p == 1.0 {
        return Ok(f64::INFINITY);
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full machine precision
    let e = normal_cdf(x) - p;
    let pdf = normal_pdf(x);
    if pdf > 0.0 {
        let u = e / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Regularized incomplete beta function `I_x(a, b)` via Lentz continued fraction.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> Result<f64> {
    if a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) || x.is_nan() {
        return Err(MiceError::InvalidInput(format!(
            "invalid incomplete beta args: a={a}, b={b}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok(bt * betacf(a, b, x)? / a)
    } else {
        Ok(1.0 - bt * betacf(b, a, 1.0 - x)? / b)
    }
}

fn betacf(a: f64, b: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 300;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            return Ok(h);
        }
    }
    Ok(h)
}

/// Student-t two-sided CDF at `t` with `df` degrees of freedom: `P(T <= t)`.
pub fn t_cdf(t: f64, df: f64) -> Result<f64> {
    if df <= 0.0 || df.is_nan() {
        return Err(MiceError::InvalidInput(format!("invalid t df: {df}")));
    }
    if t.is_nan() {
        return Err(MiceError::InvalidInput("NaN passed to t_cdf".to_string()));
    }
    if df.is_infinite() || df > 1e12 {
        return Ok(normal_cdf(t));
    }
    let x = df / (df + t * t);
    let ib = regularized_incomplete_beta(0.5 * df, 0.5, x)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Inverse Student-t CDF `t_{p, df}` via bisection + Newton polish.
pub fn t_ppf(p: f64, df: f64) -> Result<f64> {
    if !(0.0 < p && p < 1.0) {
        return Err(MiceError::InvalidInput(format!(
            "t_ppf probability must be in (0, 1): {p}"
        )));
    }
    if df <= 0.0 || df.is_nan() {
        return Err(MiceError::InvalidInput(format!("invalid t df: {df}")));
    }
    if df.is_infinite() || df > 1e12 {
        return normal_ppf(p);
    }
    if (p - 0.5).abs() < 1e-16 {
        return Ok(0.0);
    }
    let sign = if p < 0.5 { -1.0 } else { 1.0 };
    let target = if p < 0.5 { 1.0 - p } else { p };

    let z = normal_ppf(target)?;
    let mut lo = 0.0_f64;
    let mut hi = (z * (1.0 + (z * z + 1.0) / (4.0 * df)) + 2.0).max(2.0);
    while t_cdf(hi, df)? < target {
        lo = hi;
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let cdf = t_cdf(mid, df)?;
        if cdf < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-14 * (1.0 + mid.abs()) {
            break;
        }
    }
    Ok(sign * 0.5 * (lo + hi))
}

/// F-distribution survival function `P(F >= x)` with `(df1, df2)` degrees of freedom.
pub fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if df1 <= 0.0 || df2 <= 0.0 || df1.is_nan() || df2.is_nan() {
        return Err(MiceError::InvalidInput(format!(
            "invalid F degrees of freedom: ({df1}, {df2})"
        )));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        return Ok(0.0);
    }
    if df2.is_infinite() || df2 > 1e12 {
        return chi2_sf(df1 * x, df1);
    }
    let z = df2 / (df2 + df1 * x);
    regularized_incomplete_beta(0.5 * df2, 0.5 * df1, z)
}

/// Regularized lower incomplete gamma `P(a, x)` and upper incomplete gamma `Q(a, x)`.
fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    if a <= 0.0 || x < 0.0 {
        return Err(MiceError::InvalidInput(format!(
            "invalid gamma args: a={a}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let ln_a = ln_gamma(a);
    if x < a + 1.0 {
        // Series representation for P(a, x)
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 3e-15 {
                let p = sum * (-x + a * x.ln() - ln_a).exp();
                return Ok((1.0 - p).clamp(0.0, 1.0));
            }
        }
        let p = sum * (-x + a * x.ln() - ln_a).exp();
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        // Continued fraction for Q(a, x)
        const FPMIN: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
            let i_f = i as f64;
            let an = -i_f * (i_f - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 3e-15 {
                break;
            }
        }
        Ok(((-x + a * x.ln() - ln_a).exp() * h).clamp(0.0, 1.0))
    }
}

/// Chi-square survival function `P(chi^2_k >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if df <= 0.0 {
        return Err(MiceError::InvalidInput(format!("invalid chi2 df: {df}")));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_gamma_q(0.5 * df, 0.5 * x)
}

/// Log of `Phi(x)` stable for extreme negative `x`.
pub fn log_normal_cdf(x: f64) -> f64 {
    if x >= -5.0 {
        normal_cdf(x).max(1e-300).ln()
    } else {
        // Asymptotic expansion: ln(phi(x)) - ln(|x|) + ln(1 - 1/x^2 + 3/x^4 - 15/x^6)
        let ax = -x;
        let inv2 = 1.0 / (ax * ax);
        let series = 1.0 - inv2 + 3.0 * inv2 * inv2 - 15.0 * inv2 * inv2 * inv2;
        -0.5 * x * x - 0.5 * (2.0 * PI).ln() - ax.ln() + series.max(1e-12).ln()
    }
}

/// Inverse Mills ratio `phi(x) / Phi(x)` stable for extreme negative `x`.
pub fn inverse_mills(x: f64) -> f64 {
    if x >= -10.0 {
        let cdf = normal_cdf(x);
        if cdf > 1e-300 {
            normal_pdf(x) / cdf
        } else {
            -x + 1.0 / (-x)
        }
    } else {
        let ax = -x;
        let inv = 1.0 / ax;
        let inv2 = inv * inv;
        ax + inv - 2.0 * inv * inv2 + 10.0 * inv * inv2 * inv2
    }
}

/// Log of `Phi(b) - Phi(a)` stably computed for arbitrary `a < b` (including `+/- inf`).
pub fn log_normal_interval_prob(a: f64, b: f64) -> f64 {
    if a.is_infinite() && a < 0.0 {
        return if b.is_infinite() && b > 0.0 {
            0.0
        } else {
            log_normal_cdf(b)
        };
    }
    if b.is_infinite() && b > 0.0 {
        return log_normal_cdf(-a);
    }
    if a > 0.0 && b > 0.0 {
        // Phi(b) - Phi(a) = Phi(-a) - Phi(-b)
        let la = log_normal_cdf(-a);
        let lb = log_normal_cdf(-b);
        if la > lb {
            la + (1.0 - (lb - la).exp()).max(1e-300).ln()
        } else {
            -700.0
        }
    } else if a < 0.0 && b < 0.0 {
        let lb = log_normal_cdf(b);
        let la = log_normal_cdf(a);
        if lb > la {
            lb + (1.0 - (la - lb).exp()).max(1e-300).ln()
        } else {
            -700.0
        }
    } else {
        (normal_cdf(b) - normal_cdf(a)).max(1e-300).ln()
    }
}

/// Helper constant `ln(2)` exposed if needed.
pub fn ln_two() -> f64 {
    LN_2
}
