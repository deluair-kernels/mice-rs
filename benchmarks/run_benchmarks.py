#!/usr/bin/env python3
"""Rebuild, verify the panel, then time fresh processes in rotating order."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import parity
import scipy
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
DATA = ROOT / "data/nlswork.csv"
PANEL = ROOT / "target/release/examples/panel"
CLI = ROOT / "target/release/mice"
R = os.environ.get("RSCRIPT", "Rscript")
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
FLAGS = ["-O3", "-mcpu=native"]
RUNS = 7
ENGINES = ["Rust", "Clang", "Python", "R", "Stata"]
TOL = 1e-10


def run(*cmd, cwd=ROOT, stdin=None):
    return subprocess.check_output(
        cmd, text=True, cwd=cwd, input=stdin, timeout=180
    ).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def diff(values, reference):
    a, b = np.asarray(values), np.asarray(reference)
    require(a.shape == b.shape, "parity shape mismatch")
    error = float(np.max(np.abs(a - b)))
    require(error <= TOL, f"absolute parity error {error} exceeds {TOL}")
    return error


def empirical(tmp, panel):
    raw = pd.read_csv(
        DATA,
        converters={"tenure": lambda v: float(v) if v else np.nan, "ln_wage": float},
    )
    long = pd.read_csv(
        panel,
        converters={"tenure": lambda v: float(v) if v else np.nan, "ln_wage": float},
    )
    n = len(raw)
    require(raw.shape == (28534, 5) and len(long) == 11 * n, "unexpected panel size")
    x = long.tenure.to_numpy().reshape(11, n)
    y = long.ln_wage.to_numpy().reshape(11, n)
    missing = raw.tenure.isna().to_numpy()
    require(
        np.array_equal(x[0], raw.tenure, equal_nan=True)
        and np.all(y == raw.ln_wage.to_numpy()),
        "source values changed",
    )
    require(
        np.all(x[:, ~missing] == x[0, ~missing])
        and np.isin(x[1:, missing], x[0, ~missing]).all(),
        "invalid PMM donors",
    )
    ids = raw.idcode.to_numpy()
    g = raw.idcode.nunique()
    first = tmp / "first.csv"
    pd.DataFrame({"idcode": ids, "tenure": x[1], "ln_wage": y[1]}).to_csv(
        first, index=False
    )
    dataset = {"names": ["idcode", "tenure", "ln_wage"], "csv": str(first)}
    model = {"model": "ols", "predictors": ["tenure"], "outcome": "ln_wage"}
    fit = sm.OLS(y[1], sm.add_constant(x[1])).fit()
    refs = {f"hc{i}": getattr(fit, f"cov_HC{i}") for i in range(4)}
    refs["hac"] = fit.get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=False
    ).cov_params()
    refs["crv1"] = fit.get_robustcov_results(
        cov_type="cluster", groups=ids
    ).cov_params()
    values = run(
        R,
        "-e",
        """
d <- read.csv(commandArgs(TRUE)[1])
f <- lm(ln_wage~tenure,d)
for (kind in c("CR2","CR3")) cat(sprintf("%.17g",clubSandwich::vcovCR(f,cluster=d$idcode,type=kind))," ")
""",
        first,
    )
    cr2, cr3 = np.fromstring(values, sep=" ").reshape(2, 2, 2)
    refs.update(crv2=cr2, crv3=cr3 * (g - 1) / g)
    errors = {}
    for name, ref in refs.items():
        req = dict(
            model, imputations=[dataset, dataset], vce=name, cluster="idcode", lags=3
        )
        result = json.loads(
            run(CLI, "estimate", "--input", "-", stdin=json.dumps(req))
        )["estimate"]
        errors[name] = diff(result["within_cov"], ref.ravel())
    req = {
        "dataset": dict(dataset, csv=str(DATA)),
        "m": 10,
        "seed": 42,
        "burn_in": 1,
        "specs": [{"target": "tenure", "method": "pmm", "predictors": ["ln_wage"]}],
        "estimate": dict(model, vce="crv1", cluster="idcode"),
    }
    analysis = json.loads(run(CLI, "chained", "--input", "-", stdin=json.dumps(req)))[
        "estimate"
    ]
    fits = [
        sm.OLS(y[j], sm.add_constant(x[j])).fit(
            cov_type="cluster", cov_kwds={"groups": ids}
        )
        for j in range(1, 11)
    ]
    params = np.array([f.params for f in fits])
    total = np.mean([f.cov_params() for f in fits], axis=0) + 1.1 * np.cov(params.T)
    errors["pooled_crv1"] = diff(analysis["total_cov"], total.ravel())
    errors["pooled_beta"] = diff(
        [r["estimate"] for r in analysis["params"]], params.mean(axis=0)
    )
    mvn_names = ["tenure", "ln_wage"]
    mvn_req = {
        "dataset": {"csv": str(DATA), "names": mvn_names},
        "m": 3,
        "burn_in": 30,
        "em_max_iter": 800,
        "em_tol": 1e-13,
    }
    em = json.loads(run(CLI, "mvn", "--input", "-", stdin=json.dumps(mvn_req)))["em"]
    require(em["converged"], "MVN EM failed to converge")
    mu, sigma = parity.python_reference_mvn_em(
        {"names": mvn_names, "columns": raw[mvn_names].to_dict("list")}
    )
    errors["panel_em"] = max(diff(em["mu"], mu), diff(em["sigma"], sigma.ravel()))
    return {
        "rows": n,
        "women": g,
        "years": [int(raw.year.min()), int(raw.year.max())],
        "missing": raw.isna().sum().to_dict(),
        "observed_means": raw[["tenure", "ln_wage"]].mean().to_dict(),
        "imputed_tenure_mean": float(x[1:, missing].mean()),
        "completed_rows": 10 * n,
        "clustered": analysis,
        "reference_errors": errors,
    }


def measure(tmp, commands, mode):
    records = {e: {"kernel_ms": [], "wall_ms": [], "outputs": []} for e in ENGINES}
    result = tmp / "result.txt"
    for i in range(RUNS):
        for e in ENGINES[i % 5 :] + ENGINES[: i % 5]:
            result.unlink(missing_ok=True)
            start = time.perf_counter_ns()
            stdout = run(*commands[e], cwd=tmp)
            wall = (time.perf_counter_ns() - start) / 1e6
            if e == "Stata":
                require(result.exists(), "Stata did not finish, check batch log")
                stdout = result.read_text()
            elapsed, *out = map(float, stdout.split())
            require(
                0 < elapsed <= wall
                and len(out) == (5 if mode == "pool" else 1)
                and np.isfinite(out).all(),
                (e, stdout),
            )
            records[e]["kernel_ms"].append(elapsed)
            records[e]["wall_ms"].append(wall)
            records[e]["outputs"].append(out)
    for e, row in records.items():
        for key in ("kernel_ms", "wall_ms"):
            row["median_" + key] = statistics.median(row[key])
        if mode == "pool":
            row["max_abs_vs_rust"] = max(
                diff(a, b) for a, b in zip(row["outputs"], records["Rust"]["outputs"])
            )
        else:
            row["mean_imputed_years"] = statistics.mean(x[0] for x in row["outputs"])
    return records


def main(tmp):
    os.environ.update(
        RUSTFLAGS="-C target-cpu=native",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    run("cargo", "build", "--release", "--locked", "--bins", "--examples")
    run(
        "clang",
        *FLAGS,
        "-Wall",
        "-Wextra",
        "-Werror",
        BENCH / "bench.c",
        "-o",
        tmp / "bench",
    )
    shutil.copy(BENCH / "bench_stata.do", tmp)
    panel = tmp / "completed.csv"
    run(PANEL, "prepare", DATA, panel)
    versions = {
        "Rust": run("rustc", "--version"),
        "Clang": run("clang", "--version").splitlines()[0],
        "Python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": sm.__version__,
        "pandas": pd.__version__,
        "R": run(R, "-e", "cat(R.version.string)"),
        **{
            pkg: run(R, "-e", f'cat(as.character(packageVersion("{pkg}")))')
            for pkg in ["data.table", "clubSandwich"]
        },
    }
    receipt = {
        "utc": datetime.now(UTC).isoformat(),
        "runs": RUNS,
        "threads": 1,
        "versions": versions,
        "host": {
            "cpu": run("sysctl", "-n", "machdep.cpu.brand_string"),
            "os": platform.platform(),
            "memory_bytes": int(run("sysctl", "-n", "hw.memsize")),
            "logical_cpus": os.cpu_count(),
        },
        "flags": {"rust": os.environ["RUSTFLAGS"], "clang": FLAGS},
        "sha256": {DATA.name: sha(DATA), panel.name: sha(panel)},
        "empirical": empirical(tmp, panel),
        "reference": parity.check(),
        "seed": 42,
        "m": 10,
        "knn": 5,
        "burn_in": 1,
        "outputs": {
            "pool": ["intercept", "tenure", "V00", "V01", "V11"],
            "pmm": ["mean imputed tenure in years"],
        },
    }
    for mode, path in [("pool", panel), ("pmm", DATA)]:
        print(f"Measuring {mode}", flush=True)
        commands = {
            "Rust": [PANEL],
            "Clang": [tmp / "bench"],
            "R": [R, BENCH / "bench.R"],
            "Python": [sys.executable, BENCH / "bench.py"],
            "Stata": [STATA, "-b", "do", "bench_stata.do"],
        }
        receipt[mode] = measure(
            tmp, {e: [*cmd, mode, path] for e, cmd in commands.items()}, mode
        )
    logs = " ".join(f.read_text(errors="replace")[:500] for f in tmp.glob("*.log"))
    version = re.search(r"StataNow\s+[0-9.]+", logs)
    require(version and "SE" in logs, "missing Stata SE version banner")
    versions["Stata"] = version[0] + " SE"
    diff(
        [receipt["pmm"]["Rust"]["mean_imputed_years"]],
        [receipt["empirical"]["imputed_tenure_mean"]],
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        data = main(Path(work))
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
