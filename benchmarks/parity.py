"""Independent distribution, pooling, MVN EM and donor regression checks."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from generate_data import (
    generate_chained_fixture,
    generate_mvn_fixture,
    generate_rubin_estimates_fixture,
)
from scipy.stats import f as f_dist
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
    vces = np.array(
        [np.array(e["vce"], dtype=np.float64).reshape(p, p) for e in estimates]
    )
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
        "d1": {
            "f_stat": d1,
            "df2": float(df2_d1),
            "p_value": p_d1,
            "r_stat": float(r1),
        },
        "d2": {
            "f_stat": d2,
            "df2": float(df2_d2),
            "p_value": p_d2,
            "r_stat": float(r2),
        },
        "d3": {
            "f_stat": d3,
            "df2": float(df2_d3),
            "p_value": p_d3,
            "r_stat": float(r3),
        },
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


def check():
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
            subprocess.check_output(
                [str(RUST_BIN), "estimate", "--input", str(rubin_in)], text=True
            )
        )
        d3_req = {"d3_stats": {"m": 10, "k": 2, "d_l_bar": 14.5, "d_l_tilde": 11.2}}
        d3_in = tmp / "d3_in.json"
        d3_in.write_text(json.dumps(d3_req), encoding="utf-8")
        rust_d3 = json.loads(
            subprocess.check_output(
                [str(RUST_BIN), "test", "--input", str(d3_in)], text=True
            )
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
            subprocess.check_output(
                [str(RUST_BIN), "mvn", "--input", str(mvn_in)], text=True
            )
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
            subprocess.check_output(
                [str(RUST_BIN), "chained", "--input", str(pmm_in)], text=True
            )
        )
        obs_pmm_vals = np.array(
            [v for v in pmm_ds["columns"]["y_pmm"] if v is not None]
        )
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
        max_rel_diff = float(
            max(d / max(abs(r), 1e-15) for d, r in zip(all_diffs, all_refs))
        )
        if not np.isfinite(all_diffs).all() or max_abs_diff > 1e-10:
            raise RuntimeError(
                f"Parity check failed: max_abs_diff={max_abs_diff:.3e} > 1e-10"
            )

        return {
            "pooling": max(rubin_diffs),
            "mvn_em": max(mu_diffs + sig_diffs),
            "max_relative": max_rel_diff,
        }
