"""Deterministic synthetic dataset generator for mice-rs parity and scale benchmarks."""

from __future__ import annotations

import numpy as np


def generate_chained_fixture(n: int, seed: int = 20261231) -> dict:
    """Generate a mixed-type MAR dataset for FCS/MICE chained imputation and Rubin pooling."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)

    y_reg = 1.5 + 1.8 * x1 - 0.9 * x2 + rng.normal(0.0, 0.8, size=n)
    y_pmm = -0.5 + 1.1 * x1 + 0.6 * y_reg + rng.normal(0.0, 0.7, size=n)

    logit_p = 1.0 / (1.0 + np.exp(-(0.2 + 1.2 * x1 - 0.7 * x2)))
    y_bin = (rng.uniform(0.0, 1.0, size=n) < logit_p).astype(np.float64)

    rate = np.exp(np.clip(0.3 + 0.4 * x1 - 0.25 * x2, -3.0, 4.0))
    y_cnt = rng.poisson(rate).astype(np.float64)

    # Induce ~20% MAR missingness driven by fully observed x1, x2
    p_mis_reg = 1.0 / (1.0 + np.exp(-(-1.4 + 0.8 * x1)))
    p_mis_pmm = 1.0 / (1.0 + np.exp(-(-1.5 + 0.7 * x2)))
    p_mis_bin = 1.0 / (1.0 + np.exp(-(-1.6 + 0.6 * x1)))
    p_mis_cnt = 1.0 / (1.0 + np.exp(-(-1.5 - 0.7 * x2)))

    m_reg = rng.uniform(size=n) < p_mis_reg
    m_pmm = rng.uniform(size=n) < p_mis_pmm
    m_bin = rng.uniform(size=n) < p_mis_bin
    m_cnt = rng.uniform(size=n) < p_mis_cnt

    def to_col(arr: np.ndarray, mask: np.ndarray) -> list[float | None]:
        return [None if bool(m) else float(v) for v, m in zip(arr, mask)]

    return {
        "names": ["x1", "x2", "y_reg", "y_pmm", "y_bin", "y_cnt"],
        "types": ["continuous", "continuous", "continuous", "continuous", "binary", "count"],
        "columns": {
            "x1": [float(v) for v in x1],
            "x2": [float(v) for v in x2],
            "y_reg": to_col(y_reg, m_reg),
            "y_pmm": to_col(y_pmm, m_pmm),
            "y_bin": to_col(y_bin, m_bin),
            "y_cnt": to_col(y_cnt, m_cnt),
        },
    }


def generate_mvn_fixture(n: int, p: int = 4, seed: int = 20261230) -> dict:
    """Generate a correlated multivariate normal MAR dataset for MVN EM + DA parity."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 0.5, size=(p, p))
    cov = a @ a.T + np.eye(p)
    mu = np.linspace(-1.0, 2.0, p)
    y = rng.multivariate_normal(mu, cov, size=n)

    names = [f"v{j}" for j in range(p)]
    cols: dict[str, list[float | None]] = {names[0]: [float(v) for v in y[:, 0]]}
    for j in range(1, p):
        prob_m = 1.0 / (1.0 + np.exp(-(-1.5 + 0.6 * y[:, 0] * (1 if j % 2 else -1))))
        mask = rng.uniform(size=n) < prob_m
        cols[names[j]] = [None if bool(m) else float(v) for v, m in zip(y[:, j], mask)]

    return {
        "names": names,
        "types": ["continuous"] * p,
        "columns": cols,
    }


def generate_rubin_estimates_fixture(m: int = 10, p: int = 4, seed: int = 20261229) -> list[dict]:
    """Generate deterministic completed-data parameter + VCE draws for exact Rubin/D1/D2 parity."""
    rng = np.random.default_rng(seed)
    true_beta = np.array([1.2, -0.8, 0.5, 2.1], dtype=np.float64)[:p]
    base_u = np.array(
        [
            [0.04, 0.005, -0.002, 0.001],
            [0.005, 0.06, 0.004, -0.003],
            [-0.002, 0.004, 0.05, 0.002],
            [0.001, -0.003, 0.002, 0.08],
        ],
        dtype=np.float64,
    )[:p, :p]

    ests = []
    for _ in range(m):
        beta = true_beta + rng.normal(0.0, 0.12, size=p)
        jitter = rng.uniform(0.85, 1.15, size=p)
        u = np.diag(jitter) @ base_u @ np.diag(jitter)
        u = 0.5 * (u + u.T)
        ests.append(
            {
                "names": [f"b{j}" for j in range(p)],
                "beta": [float(v) for v in beta],
                "vce": [float(v) for v in u.ravel()],
                "df_complete": 120.0,
            }
        )
    return ests
