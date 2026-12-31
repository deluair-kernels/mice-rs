"""NumPy reference. Timed work starts after loading the arrays."""

import sys
import time

import numpy as np
import pandas as pd

pool = sys.argv[1] == "pool"
data = pd.read_csv(sys.argv[2])
rng = np.random.default_rng(42)
if pool:
    panels = [
        (d.tenure.to_numpy(), d.ln_wage.to_numpy())
        for _, d in data[data.imp > 0].groupby("imp")
    ]
    start = time.perf_counter()
    estimates, variances = [], []
    for x, y in panels:
        design = np.column_stack([np.ones(len(x)), x])
        beta, rss, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        estimates.append(beta)
        variances.append(np.linalg.inv(design.T @ design) * rss[0] / (len(x) - rank))
    cov = np.mean(variances, axis=0) + (1 + 1 / len(panels)) * np.cov(
        estimates, rowvar=False
    )
    result = [*np.mean(estimates, axis=0), cov[0, 0], cov[0, 1], cov[1, 1]]
else:
    x, y = data.ln_wage.to_numpy(), data.tenure.to_numpy()
    start = time.perf_counter()
    obs = np.isfinite(y)
    design = np.column_stack([np.ones(obs.sum()), x[obs]])
    beta, rss, rank, _ = np.linalg.lstsq(design, y[obs], rcond=None)
    chol = np.linalg.cholesky(np.linalg.inv(design.T @ design))
    scores = design @ beta
    ix = scores.argsort()
    sorted_scores, donors = scores[ix], y[obs][ix]
    completed = np.tile(y, (10, 1))
    for out in completed:
        draw = beta + (chol @ rng.normal(size=2)) * np.sqrt(
            rss[0] / rng.chisquare(len(ix) - rank)
        )
        q = draw[0] + draw[1] * x[~obs]
        left = np.clip(sorted_scores.searchsorted(q) - 5, 0, len(ix) - 10)
        ids = left[:, None] + np.arange(10)
        order = np.argsort(abs(sorted_scores[ids] - q[:, None]), axis=1)
        chosen = sorted_scores[
            left + order[np.arange(len(q)), rng.integers(5, size=len(q))]
        ]
        lo = sorted_scores.searchsorted(chosen)
        hi = sorted_scores.searchsorted(chosen, side="right")
        out[~obs] = donors[rng.integers(lo, hi)]
    result = [completed[:, ~obs].mean()]
print((time.perf_counter() - start) * 1000, *result)
