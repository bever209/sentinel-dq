"""Calibrate the error tolerance (epsilon) on generated data with known errors.

From one column alone, an optional field and a required field with bad rows look the same,
so epsilon cannot be derived from the data being checked (see sentinel.stats). Instead it is
chosen by validation, like a regularization constant:

  1. Generate datasets with planted errors at several dirt levels (0.5% to 2.5% broken rows
     per issue type), plus the default demo, which has a legitimately optional column.
  2. For each candidate epsilon, run heuristics + constraint discovery and score recall and
     false-positive rows against the planted ground truth.
  3. Find, by bisection, the feasible band [low, high): every epsilon in it gives the best recall with
     zero false positives. Choose its maximum-margin point, the geometric mean sqrt(low * high),
     which is equally far (in ratio terms) from dropping a real rule and from inventing one.

Run with `sentinel calibrate`; it prints the table and the choice and changes no files.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from sentinel import demo_data, discovery, evaluate, pipeline, profile, source, stats

GRID = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)
DATASETS = {
    "demo": dict(per_issue=12),
    "0.5% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=60),
    "1.2% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=150),
    "2.5% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=300),
}


def _score(cons, eps: float, now_sql: str) -> tuple[float, int]:
    """(mean single+cross recall, total false-positive rows) over the validation datasets at one epsilon."""
    saved = stats.ERROR_TOLERANCE, discovery.EPS
    try:
        stats.ERROR_TOLERANCE = discovery.EPS = eps
        rec, fp = [], 0
        for con, profs in cons:
            h, d, _ = pipeline.find_rules(con, profs, now_sql=now_sql)
            s = evaluate.score(con, h + d, profs)
            rec.append((s["recall_profile"] + s["recall_business"]) / 2)
            fp += s["false_positive_rows"]
        return sum(rec) / len(rec), fp
    finally:
        stats.ERROR_TOLERANCE, discovery.EPS = saved


def _datasets(tmp: str, seeds):
    out = []
    for name, kw in DATASETS.items():
        for seed in seeds:
            path = str(Path(tmp) / f"{name.replace(' ', '_').replace('%', '')}_{seed}.duckdb")
            demo_data.write(path, seed=seed, **kw)
            con = source.open_source(path)
            out.append((con, profile.profile_all(con)))
    return out


def sweep(seeds=(1, 2), grid=GRID, now_sql: str = "TIMESTAMP '2026-05-01'") -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        cons = _datasets(tmp, seeds)
        for eps in grid:
            rec, fp = _score(cons, eps, now_sql)
            rows.append({"epsilon": eps, "recall": rec, "false_positive_rows": fp})
        for con, _ in cons:
            con.close()
    return pd.DataFrame(rows)


def band(seeds=(1, 2), now_sql: str = "TIMESTAMP '2026-05-01'", tol: float = 0.001) -> tuple[float, float, float]:
    """Exact feasible interval [low, high) and the best recall, by bisection.

    low  = smallest epsilon that reaches the best recall with zero false positives
    high = smallest epsilon at which a false positive appears
    Every epsilon in [low, high) makes the same, fully correct decisions on the validation data; outside
    it, a real rule is dropped (below low) or an optional column is called required (at or above high).
    """
    with tempfile.TemporaryDirectory() as tmp:
        cons = _datasets(tmp, seeds)
        best = max(_score(cons, e, now_sql)[0] for e in (0.10, 0.15))

        def good(e):
            r, fp = _score(cons, e, now_sql)
            return r >= best - 1e-12 and fp == 0

        lo, hi = 0.001, 0.10          # good(0.10) holds; find where it starts
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if good(mid) else (mid, hi)
        low = hi
        lo, hi = 0.10, 0.30           # no false positives at 0.10; find where they start
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _score(cons, mid, now_sql)[1] == 0 else (lo, mid)
        high = hi
        for con, _ in cons:
            con.close()
    return low, high, best


def max_margin(low: float, high: float) -> float:
    """The point of [low, high) farthest from both edges in ratio terms: low * k = x = high / k."""
    return (low * high) ** 0.5


def choose(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Smallest grid epsilon with zero false positives everywhere and the best mean recall."""
    tab = df.groupby("epsilon").agg(recall=("recall", "mean"), false_positive_rows=("false_positive_rows", "sum")).reset_index()
    safe = tab[tab["false_positive_rows"] == 0]
    best = safe["recall"].max()
    return float(safe.loc[safe["recall"] >= best - 1e-12, "epsilon"].min()), tab
