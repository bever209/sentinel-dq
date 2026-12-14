"""Calibrate the error tolerance (epsilon) on generated data with known errors.

From one column alone, an optional field and a required field with bad rows look the same,
so epsilon cannot be derived from the data being checked (see sentinel.stats). Instead it is
chosen by validation, like a regularization constant:

  1. Generate datasets with planted errors at several dirt levels (0.5% to 2.5% broken rows
     per issue type), plus the default demo, which has a legitimately optional column.
  2. For each candidate epsilon, run heuristics + constraint discovery and score recall and
     false-positive rows against the planted ground truth.
  3. Choose the SMALLEST epsilon that reaches the best recall with zero false positives:
     the most conservative value that loses nothing.

Run with `sentinel calibrate`; it prints the table and the choice and changes no files.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from sentinel import demo_data, discovery, evaluate, heuristics, profile, source, stats

GRID = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)
DATASETS = {
    "demo": dict(per_issue=12),
    "0.5% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=60),
    "1.2% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=150),
    "2.5% dirty": dict(n_users=3000, n_listings=5000, n_orders=12000, per_issue=300),
}


def sweep(seeds=(1, 2), grid=GRID, now_sql: str = "TIMESTAMP '2026-05-01'") -> pd.DataFrame:
    saved = stats.ERROR_TOLERANCE, discovery.EPS
    rows = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for name, kw in DATASETS.items():
                for seed in seeds:
                    path = str(Path(tmp) / f"{name.replace(' ', '_').replace('%', '')}_{seed}.duckdb")
                    demo_data.write(path, seed=seed, **kw)
                    con = source.open_source(path)
                    profs = profile.profile_all(con)
                    for eps in grid:
                        stats.ERROR_TOLERANCE = discovery.EPS = eps
                        h = heuristics.propose(con, profs, now_sql=now_sql)
                        s = evaluate.score(con, h + discovery.discover(con, profs, h), profs)
                        rows.append({"dataset": name, "seed": seed, "epsilon": eps,
                                     "recall": s["recall_profile"] * 84 / 168 + s["recall_business"] * 84 / 168,
                                     "false_positive_rows": s["false_positive_rows"]})
                    con.close()
    finally:
        stats.ERROR_TOLERANCE, discovery.EPS = saved
    return pd.DataFrame(rows)


def choose(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Smallest epsilon with zero false positives everywhere and the best mean recall."""
    tab = (df.groupby("epsilon").agg(recall=("recall", "mean"), false_positive_rows=("false_positive_rows", "sum"))
             .reset_index())
    safe = tab[tab["false_positive_rows"] == 0]
    best = safe["recall"].max()
    return float(safe.loc[safe["recall"] >= best - 1e-12, "epsilon"].min()), tab
