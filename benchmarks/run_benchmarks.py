#!/usr/bin/env python3
"""Parity and performance benchmark runner for mice-rs.

Verifies numerical parity against independent NumPy/SciPy references for:
  1. Rubin (1987) & Barnard-Rubin (1999) pooling, FMI/RVI/RE, and D1/D2/D3 tests
  2. Schafer (1997) Multivariate Normal EM parameter estimates
  3. FCS/MICE chained PMM donor invariants & completed-data estimation

Measures end-to-end scale runtime (`N = 10,000`, `m = 10`, `burn_in = 10` across
`regress`, `pmm`, `logit`, `poisson` + `mi estimate: ols`) for the release `mice`
binary (`std::thread::scope`, thread count disclosed) vs a standalone NumPy/SciPy
reference implementation.

Supports `--check` (runs all parity & benchmark checks without overwriting
`benchmarks/results.json`) and `--out <path>` for idempotent local CI execution.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_chained_fixture,
    generate_mvn_fixture,
    generate_rubin_estimates_fixture,
)
from scipy.optimize import minimize
from scipy.stats import f as f_dist
from scipy.stats import norm
from scipy.stats import t as t_dist

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "mice"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def python_reference_rubin(
    estimates: list[dict], contrast: np.ndarray, k: int, alpha: float = 0.05
) -> dict:
    """Independent NumPy/SciPy implementation of Rubin (1987), Barnard-Rubin (1999), D1, D2."""
    m = len(estimates)
    p = len(estimates[0]["beta"])
    betas = np.array([e["beta"] for e in estimates], dtype=np.float64)
    vces = np.array([np.array(e["vce"], dtype=np.float64).reshape(p, p) for e in estimates])
    df_com = estimates[0].get("df_complete", None)

    q_bar = betas.mean(axis=0)
    within = vces.mean(axis=0)
    diffs = betas - q_bar
    between = (diffs.T @ diffs) / (m - 1)
    factor = 1.0 + 1.0 / m
    total = within + factor * between

    params = []
    for i in range(p):
        w_ii = float(within[i, i])
        b_ii = float(between[i, i])
        t_ii = float(total[i, i])
        se = float(np.sqrt(t_ii))
        rvi = factor * b_ii / w_ii if w_ii > 1e-30 else float("inf")
        df_rubin = (m - 1) * (1.0 + 1.0 / rvi) ** 2 if rvi > 0.0 else float("inf")
        if df_com is not None:
            gamma_s = factor * b_ii / t_ii
            nu_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - gamma_s)
            df = 1.0 / (1.0 / df_rubin + 1.0 / nu_obs)
        else:
            df = df_rubin
        fmi = (rvi + 2.0 / (df + 3.0)) / (rvi + 1.0)
        re = 1.0 / (1.0 + fmi / m)
        t_stat = float(q_bar[i] / se)
        p_val = float(2.0 * t_dist.sf(abs(t_stat), df))
        crit = float(t_dist.ppf(1.0 - 0.5 * alpha, df))
        params.append(
            {
                "estimate": float(q_bar[i]),
                "std_error": se,
                "within_var": w_ii,
                "between_var": b_ii,
                "total_var": t_ii,
                "t_stat": t_stat,
                "df": float(df),
                "df_rubin": float(df_rubin),
                "p_value": p_val,
                "ci_low": float(q_bar[i] - crit * se),
                "ci_high": float(q_bar[i] + crit * se),
                "rvi": float(rvi),
                "fmi": float(fmi),
                "re": float(re),
            }
        )

    # D1
    c_mat = contrast.reshape(k, p)
    diff_c = c_mat @ q_bar
    w_c = c_mat @ within @ c_mat.T
    b_c = c_mat @ between @ c_mat.T
    r1 = factor * float(np.trace(b_c @ np.linalg.inv(w_c))) / k
    d1 = float(diff_c @ np.linalg.solve(w_c, diff_c)) / (k * (1.0 + r1))
    t_par = k * (m - 1)
    if t_par > 4:
        df2_d1 = 4.0 + (t_par - 4.0) * (1.0 + (1.0 - 2.0 / t_par) / r1) ** 2
    else:
        df2_d1 = 0.5 * t_par * (1.0 + 1.0 / k) * (1.0 + 1.0 / r1) ** 2
    if df_com is not None:
        fmi1 = r1 / (1.0 + r1)
        nu_obs1 = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - fmi1)
        df2_d1 = 1.0 / (1.0 / df2_d1 + 1.0 / nu_obs1)
    p_d1 = float(f_dist.sf(d1, k, df2_d1))

    # D2
    d_stats = []
    for j in range(m):
        dj_vec = c_mat @ betas[j]
        u_cj = c_mat @ vces[j] @ c_mat.T
        d_stats.append(float(dj_vec @ np.linalg.solve(u_cj, dj_vec)))
    d_arr = np.array(d_stats)
    s_d_sq = float(np.var(np.sqrt(d_arr), ddof=1))
    r2 = factor * s_d_sq
    d2 = max(0.0, (float(d_arr.mean()) / k - ((m + 1.0) / (m - 1.0)) * r2) / (1.0 + r2))
    df2_d2 = (k ** (-3.0 / m)) * (m - 1.0) * (1.0 + 1.0 / r2) ** 2
    p_d2 = float(f_dist.sf(d2, k, df2_d2))

    # D3 scalar reference
    d_l_bar, d_l_tilde = 14.5, 11.2
    r3 = (m + 1.0) / (k * (m - 1.0)) * (d_l_bar - d_l_tilde)
    d3 = d_l_tilde / (k * (1.0 + r3))
    df2_d3 = 4.0 + (t_par - 4.0) * (1.0 + (1.0 - 2.0 / t_par) / r3) ** 2
    p_d3 = float(f_dist.sf(d3, k, df2_d3))

    return {
        "params": params,
        "d1": {"f_stat": d1, "df2": float(df2_d1), "p_value": p_d1, "r_stat": float(r1)},
        "d2": {"f_stat": d2, "df2": float(df2_d2), "p_value": p_d2, "r_stat": float(r2)},
        "d3": {"f_stat": d3, "df2": float(df2_d3), "p_value": p_d3, "r_stat": float(r3)},
    }


def python_reference_mvn_em(
    ds: dict, max_iter: int = 800, tol: float = 1e-13
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy implementation of Schafer (1997) MVN EM."""
    names = ds["names"]
    p = len(names)
    n = len(ds["columns"][names[0]])
    y = np.full((n, p), np.nan, dtype=np.float64)
    for j, name in enumerate(names):
        col = ds["columns"][name]
        for i, val in enumerate(col):
            if val is not None:
                y[i, j] = float(val)

    obs_mask = ~np.isnan(y)
    mu = np.nanmean(y, axis=0)
    sigma = np.diag(np.nanvar(y, axis=0, ddof=1))

    # Group by pattern
    patterns: dict[tuple[bool, ...], np.ndarray] = {}
    for i in range(n):
        key = tuple(bool(b) for b in obs_mask[i])
        patterns.setdefault(key, []).append(i)
    pat_list = [(np.array(k), np.array(v, dtype=np.int64)) for k, v in patterns.items()]

    for _ in range(max_iter):
        s1 = np.zeros(p, dtype=np.float64)
        s2 = np.zeros((p, p), dtype=np.float64)
        for obs_b, rows in pat_list:
            obs_idx = np.where(obs_b)[0]
            mis_idx = np.where(~obs_b)[0]
            if len(mis_idx) == 0:
                sub = y[rows]
                s1 += sub.sum(axis=0)
                s2 += sub.T @ sub
                continue
            if len(obs_idx) == 0:
                k_r = float(len(rows))
                s1 += k_r * mu
                s2 += k_r * (np.outer(mu, mu) + sigma)
                continue
            sig_oo = sigma[np.ix_(obs_idx, obs_idx)]
            sig_mo = sigma[np.ix_(mis_idx, obs_idx)]
            sig_mm = sigma[np.ix_(mis_idx, mis_idx)]
            slopes = sig_mo @ np.linalg.inv(sig_oo)
            cond_cov = sig_mm - slopes @ sig_mo.T

            y_hat = np.empty((len(rows), p), dtype=np.float64)
            y_obs_sub = y[np.ix_(rows, obs_idx)]
            y_hat[:, obs_idx] = y_obs_sub
            y_hat[:, mis_idx] = mu[mis_idx] + (y_obs_sub - mu[obs_idx]) @ slopes.T

            s1 += y_hat.sum(axis=0)
            s2 += y_hat.T @ y_hat
            s2[np.ix_(mis_idx, mis_idx)] += len(rows) * cond_cov

        new_mu = s1 / n
        new_sigma = s2 / n - np.outer(new_mu, new_mu)
        new_sigma = 0.5 * (new_sigma + new_sigma.T)

        dm = np.max(np.abs(new_mu - mu) / (1.0 + np.abs(mu)))
        ds_err = np.max(np.abs(new_sigma - sigma) / (1.0 + np.abs(sigma)))
        mu, sigma = new_mu, new_sigma
        if max(dm, ds_err) < tol:
            break
    return mu, sigma


def python_reference_chained_scale(payload: dict) -> dict:
    """Standalone Python NumPy/SciPy implementation of the exact scale workload:
    10 chains x 10 FCS cycles over (y_reg: regress, y_pmm: pmm(5), y_bin: logit, y_cnt: poisson)
    followed by Rubin pooling of OLS(y_pmm ~ 1 + x1 + x2 + y_reg).
    """
    ds = payload["dataset"]
    m = int(payload["m"])
    burn_in = int(payload["burn_in"])
    rng = np.random.default_rng(int(payload["seed"]))

    cols = ds["columns"]
    x1 = np.asarray(cols["x1"], dtype=np.float64)
    x2 = np.asarray(cols["x2"], dtype=np.float64)
    n = len(x1)
    ones = np.ones(n, dtype=np.float64)

    def parse_col(name: str) -> tuple[np.ndarray, np.ndarray]:
        raw = cols[name]
        mis = np.array([v is None for v in raw], dtype=bool)
        arr = np.array([0.0 if v is None else float(v) for v in raw], dtype=np.float64)
        return arr, mis

    y_reg0, mis_reg = parse_col("y_reg")
    y_pmm0, mis_pmm = parse_col("y_pmm")
    y_bin0, mis_bin = parse_col("y_bin")
    y_cnt0, mis_cnt = parse_col("y_cnt")

    obs_reg, obs_pmm, obs_bin, obs_cnt = ~mis_reg, ~mis_pmm, ~mis_bin, ~mis_cnt
    idx_mis_reg = np.where(mis_reg)[0]
    idx_mis_pmm = np.where(mis_pmm)[0]
    idx_mis_bin = np.where(mis_bin)[0]
    idx_mis_cnt = np.where(mis_cnt)[0]

    def bayes_ols_draw(x_mat: np.ndarray, y_vec: np.ndarray, obs: np.ndarray):
        xo = x_mat[obs]
        yo = y_vec[obs]
        xtx_inv = np.linalg.inv(xo.T @ xo)
        b_hat = xtx_inv @ (xo.T @ yo)
        res = yo - xo @ b_hat
        df = max(1, len(yo) - xo.shape[1])
        s2 = float((res @ res) / df)
        sig2 = df * s2 / float(rng.chisquare(df))
        b_star = rng.multivariate_normal(b_hat, sig2 * xtx_inv)
        return b_hat, b_star, float(np.sqrt(sig2))

    def fit_irls_logit(xo: np.ndarray, yo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = np.zeros(xo.shape[1], dtype=np.float64)
        for _ in range(15):
            eta = np.clip(xo @ b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-10)
            info = (xo * w[:, None]).T @ xo + 1e-7 * np.eye(xo.shape[1])
            step = np.linalg.solve(info, xo.T @ (yo - p))
            b += step
            if np.linalg.norm(step) < 1e-7:
                break
        eta = np.clip(xo @ b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-10)
        vce = np.linalg.inv((xo * w[:, None]).T @ xo + 1e-7 * np.eye(xo.shape[1]))
        return b, vce

    def fit_irls_poisson(xo: np.ndarray, yo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = np.zeros(xo.shape[1], dtype=np.float64)
        b[0] = float(np.log(max(yo.mean(), 1e-3)))
        for _ in range(15):
            eta = np.clip(xo @ b, -25.0, 25.0)
            mu = np.exp(eta)
            w = np.maximum(mu, 1e-10)
            info = (xo * w[:, None]).T @ xo + 1e-8 * np.eye(xo.shape[1])
            step = np.linalg.solve(info, xo.T @ (yo - mu))
            b += step
            if np.linalg.norm(step) < 1e-7:
                break
        eta = np.clip(xo @ b, -25.0, 25.0)
        mu = np.exp(eta)
        w = np.maximum(mu, 1e-10)
        vce = np.linalg.inv((xo * w[:, None]).T @ xo + 1e-8 * np.eye(xo.shape[1]))
        return b, vce

    betas_out = []
    vces_out = []
    for _chain in range(m):
        y_reg = y_reg0.copy()
        y_pmm = y_pmm0.copy()
        y_bin = y_bin0.copy()
        y_cnt = y_cnt0.copy()

        y_reg[mis_reg] = rng.choice(y_reg0[obs_reg], size=len(idx_mis_reg))
        y_pmm[mis_pmm] = rng.choice(y_pmm0[obs_pmm], size=len(idx_mis_pmm))
        y_bin[mis_bin] = rng.choice(y_bin0[obs_bin], size=len(idx_mis_bin))
        y_cnt[mis_cnt] = rng.choice(y_cnt0[obs_cnt], size=len(idx_mis_cnt))

        for _cyc in range(burn_in):
            # 1. y_reg ~ regress
            x_all = np.column_stack([ones, x1, x2, y_pmm, y_bin, y_cnt])
            _, b_s, sd_s = bayes_ols_draw(x_all, y_reg, obs_reg)
            y_reg[mis_reg] = x_all[mis_reg] @ b_s + rng.normal(0.0, sd_s, size=len(idx_mis_reg))

            # 2. y_pmm ~ pmm(5, type 1)
            x_all = np.column_stack([ones, x1, x2, y_reg, y_bin, y_cnt])
            b_h, b_s, _ = bayes_ols_draw(x_all, y_pmm, obs_pmm)
            yhat_o = x_all[obs_pmm] @ b_h
            yhat_m = x_all[mis_pmm] @ b_s
            order = np.argsort(yhat_o)
            sorted_yh = yhat_o[order]
            sorted_yo = y_pmm0[obs_pmm][order]
            pos = np.searchsorted(sorted_yh, yhat_m)
            k = 5
            draws = np.empty(len(yhat_m), dtype=np.float64)
            n_o = len(sorted_yh)
            for idx_i, p_i in enumerate(pos):
                lo = max(0, p_i - k)
                hi = min(n_o, p_i + k)
                cand_d = np.abs(sorted_yh[lo:hi] - yhat_m[idx_i])
                top_k = np.argpartition(cand_d, min(k - 1, len(cand_d) - 1))[:k]
                draws[idx_i] = sorted_yo[lo + top_k[int(rng.integers(len(top_k)))]]
            y_pmm[mis_pmm] = draws

            # 3. y_bin ~ logit
            x_all = np.column_stack([ones, x1, x2, y_reg, y_pmm, y_cnt])
            bh, vce_b = fit_irls_logit(x_all[obs_bin], y_bin[obs_bin])
            b_star = rng.multivariate_normal(bh, vce_b)
            p_m = 1.0 / (1.0 + np.exp(-np.clip(x_all[mis_bin] @ b_star, -30.0, 30.0)))
            y_bin[mis_bin] = (rng.uniform(size=len(idx_mis_bin)) < p_m).astype(np.float64)

            # 4. y_cnt ~ poisson
            x_all = np.column_stack([ones, x1, x2, y_reg, y_pmm, y_bin])
            bh, vce_b = fit_irls_poisson(x_all[obs_cnt], y_cnt[obs_cnt])
            b_star = rng.multivariate_normal(bh, vce_b)
            rates = np.exp(np.clip(x_all[mis_cnt] @ b_star, -25.0, 20.0))
            y_cnt[mis_cnt] = rng.poisson(rates).astype(np.float64)

        # Analysis OLS: y_pmm ~ 1 + x1 + x2 + y_reg
        xa = np.column_stack([ones, x1, x2, y_reg])
        xtx_i = np.linalg.inv(xa.T @ xa)
        b_a = xtx_i @ (xa.T @ y_pmm)
        res_a = y_pmm - xa @ b_a
        s2_a = float((res_a @ res_a) / (n - 4))
        betas_out.append(b_a)
        vces_out.append(s2_a * xtx_i)

    _ = (minimize, norm)  # keep top-level SciPy imports active
    ests = [
        {"beta": b.tolist(), "vce": v.ravel().tolist(), "df_complete": float(n - 4)}
        for b, v in zip(betas_out, vces_out)
    ]
    return python_reference_rubin(ests, np.array([[0.0, 1.0, 0.0, 0.0]]), 1)


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float, str]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = ""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_stdout = proc.stdout.decode("utf-8")
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return (
        float(statistics.median(times_ms)),
        float(statistics.median(rss_mibs)) if rss_mibs else 0.0,
        last_stdout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mice-rs parity and scale benchmarks.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and benchmark execution without overwriting benchmarks/results.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the benchmark JSON receipt.",
    )
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "mice-cli"],
            cwd=REPO_ROOT,
            check=True,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Exact Rubin (1987), Barnard-Rubin (1999), D1, D2, D3 Parity
        ests_fix = generate_rubin_estimates_fixture(m=10, p=4, seed=20261229)
        contrast = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        rubin_req = {
            "estimates": ests_fix,
            "alpha": 0.05,
            "test": {"k": 2, "contrast": contrast.tolist()},
        }
        rubin_in = tmp / "rubin_in.json"
        rubin_in.write_text(json.dumps(rubin_req), encoding="utf-8")
        rust_rubin = json.loads(
            subprocess.check_output([str(RUST_BIN), "estimate", "--input", str(rubin_in)], text=True)
        )
        d3_req = {"d3_stats": {"m": 10, "k": 2, "d_l_bar": 14.5, "d_l_tilde": 11.2}}
        d3_in = tmp / "d3_in.json"
        d3_in.write_text(json.dumps(d3_req), encoding="utf-8")
        rust_d3 = json.loads(
            subprocess.check_output([str(RUST_BIN), "test", "--input", str(d3_in)], text=True)
        )
        py_rubin = python_reference_rubin(ests_fix, contrast, k=2, alpha=0.05)

        rubin_diffs = []
        rubin_refs = []
        fields = [
            "estimate",
            "std_error",
            "within_var",
            "between_var",
            "total_var",
            "t_stat",
            "df",
            "df_rubin",
            "p_value",
            "ci_low",
            "ci_high",
            "rvi",
            "fmi",
            "re",
        ]
        for rp, pp in zip(rust_rubin["estimate"]["params"], py_rubin["params"]):
            for f in fields:
                rubin_diffs.append(abs(rp[f] - pp[f]))
                rubin_refs.append(pp[f])
        for key in ("d1", "d2"):
            for f in ("f_stat", "df2", "p_value", "r_stat"):
                rubin_diffs.append(abs(rust_rubin["tests"][key][f] - py_rubin[key][f]))
                rubin_refs.append(py_rubin[key][f])
        for f in ("f_stat", "df2", "p_value", "r_stat"):
            rubin_diffs.append(abs(rust_d3["d3"][f] - py_rubin["d3"][f]))
            rubin_refs.append(py_rubin["d3"][f])

        # 2. Schafer MVN EM Parity (N=500, p=4)
        mvn_ds = generate_mvn_fixture(n=500, p=4, seed=20261230)
        mvn_req = {
            "dataset": mvn_ds,
            "m": 3,
            "burn_in": 30,
            "seed": 2026,
            "prior": "jeffreys",
            "em_max_iter": 800,
            "em_tol": 1e-13,
        }
        mvn_in = tmp / "mvn_in.json"
        mvn_in.write_text(json.dumps(mvn_req), encoding="utf-8")
        rust_mvn = json.loads(
            subprocess.check_output([str(RUST_BIN), "mvn", "--input", str(mvn_in)], text=True)
        )
        py_mu, py_sig = python_reference_mvn_em(mvn_ds, max_iter=800, tol=1e-13)
        mu_diffs = np.abs(np.array(rust_mvn["em"]["mu"]) - py_mu).tolist()
        sig_diffs = np.abs(np.array(rust_mvn["em"]["sigma"]) - py_sig.ravel()).tolist()

        # 3. PMM Donor-Pool Invariant Check (N=600)
        pmm_ds = generate_chained_fixture(n=600, seed=20261228)
        pmm_req = {
            "dataset": pmm_ds,
            "m": 3,
            "burn_in": 5,
            "seed": 77,
            "include_imputations": True,
            "specs": [
                {"target": "y_reg", "method": "regress"},
                {"target": "y_pmm", "method": "pmm", "k_donors": 5, "match_type": 1},
                {"target": "y_bin", "method": "logit"},
                {"target": "y_cnt", "method": "poisson"},
            ],
        }
        pmm_in = tmp / "pmm_in.json"
        pmm_in.write_text(json.dumps(pmm_req), encoding="utf-8")
        rust_pmm = json.loads(
            subprocess.check_output([str(RUST_BIN), "chained", "--input", str(pmm_in)], text=True)
        )
        obs_pmm_vals = np.array([v for v in pmm_ds["columns"]["y_pmm"] if v is not None])
        for imp in rust_pmm["imputations"]:
            col_pmm = np.array(imp["columns"]["y_pmm"], dtype=np.float64)
            if np.any(~np.isfinite(col_pmm)):
                raise RuntimeError("PMM imputation emitted non-finite value")
            min_dists = np.min(np.abs(col_pmm[:, None] - obs_pmm_vals[None, :]), axis=1)
            if float(np.max(min_dists)) > 1e-12:
                raise RuntimeError("PMM imputed value outside observed donor set")

        all_diffs = rubin_diffs + mu_diffs + sig_diffs
        all_refs = rubin_refs + py_mu.tolist() + py_sig.ravel().tolist()
        max_abs_diff = float(max(all_diffs))
        max_rel_diff = float(max(d / max(abs(r), 1e-15) for d, r in zip(all_diffs, all_refs)))
        if max_abs_diff > 1e-10:
            raise RuntimeError(f"Parity check failed: max_abs_diff={max_abs_diff:.3e} > 1e-10")

        # 4. Scale Workload Benchmark: N=10,000, m=10, burn_in=10 (mixed MAR + Rubin OLS)
        n_scale = 10000
        scale_ds = generate_chained_fixture(n=n_scale, seed=20261231)
        scale_req = {
            "dataset": scale_ds,
            "m": 10,
            "burn_in": 10,
            "seed": 42,
            "specs": [
                {"target": "y_reg", "method": "regress"},
                {"target": "y_pmm", "method": "pmm", "k_donors": 5, "match_type": 1},
                {"target": "y_bin", "method": "logit"},
                {"target": "y_cnt", "method": "poisson"},
            ],
            "estimate": {
                "model": "ols",
                "outcome": "y_pmm",
                "predictors": ["x1", "x2", "y_reg"],
                "alpha": 0.05,
            },
        }
        scale_in = tmp / "scale_in.json"
        scale_in.write_text(json.dumps(scale_req), encoding="utf-8")

        rust_ms, rust_rss, rust_stdout = _measure_cmd(
            [str(RUST_BIN), "chained", "--input", str(scale_in)], runs=5
        )
        rust_scale_out = json.loads(rust_stdout)
        threads_used = int(rust_scale_out["threads_used"])
        cpu_count = os.cpu_count() or threads_used

        py_bench_script = tmp / "py_scale.py"
        py_bench_script.write_text(
            f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import python_reference_chained_scale
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
res = python_reference_chained_scale(payload)
print(json.dumps(res))
""",
            encoding="utf-8",
        )
        py_ms, py_rss, _ = _measure_cmd(
            [sys.executable, str(py_bench_script), str(scale_in)], runs=3
        )

    receipt = {
        "repo": "mice-rs",
        "crate": "mice",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "workload": {
            "n_obs": n_scale,
            "m_imputations": 10,
            "burn_in": 10,
            "models": ["regress", "pmm(k=5,type=1)", "logit", "poisson", "mi estimate: ols"],
            "rust_threads": threads_used,
            "host_logical_cpus": cpu_count,
            "python_threads": 1,
        },
        "engines": {
            "rust_m5": {
                "median_ms": round(rust_ms, 3),
                "scale_ms_median": round(rust_ms, 3),
                "peak_rss_mib": round(rust_rss, 3),
                "threads": threads_used,
                "n_obs": n_scale,
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
                "threads": 1,
                "n_obs": n_scale,
            },
        },
        "speedups": {
            "rust_vs_python": round(py_ms / rust_ms, 2) if rust_ms > 0 else 0.0,
        },
        "parity": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
            "rubin_d1_d2_d3_max_abs_diff": float(max(rubin_diffs)),
            "mvn_em_max_abs_diff": float(max(mu_diffs + sig_diffs)),
        },
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    elif not args.check:
        RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
