"""Measure a rule set against the demo dataset's ground truth of planted issues."""

from __future__ import annotations

import duckdb
import pandas as pd

from sentinel import demo_data, rules as R
from sentinel.profile import TableProfile


def score(con: duckdb.DuckDBPyConnection, rule_set: list[R.Rule], profiles: dict[str, TableProfile]) -> dict:
    truth = con.execute("SELECT issue, table_name, pk FROM _truth").df()
    pks = {t: p.primary_key for t, p in profiles.items()}
    results = R.run(con, rule_set)
    flagged_all = R.flagged_keys(results, pks)
    flagged_err = R.flagged_keys([r for r in results if r.rule.severity == "error"], pks)

    rows = []
    present = set(truth.issue)
    for issue, (table, kind, desc) in demo_data.ALL_ISSUES.items():
        if issue not in present and issue in demo_data.ISSUES_EXT:
            continue  # extended issue types only count on the extended demo
        keys = [(table, k) for k in truth.loc[truth.issue == issue, "pk"]]
        caught = sum(k in flagged_all for k in keys)
        rows.append({"issue": issue, "kind": kind, "planted": len(keys), "caught": caught,
                     "recall": caught / len(keys) if keys else 0.0})
    by_issue = pd.DataFrame(rows)
    truth_keys = {(t, k) for t, k in zip(truth.table_name, truth.pk)}
    false_pos = len(flagged_err - truth_keys)
    return {
        "by_issue": by_issue,
        "recall": by_issue["caught"].sum() / by_issue["planted"].sum(),
        "recall_profile": by_issue.query("kind == 'profile'")["caught"].sum() / by_issue.query("kind == 'profile'")["planted"].sum(),
        "recall_business": by_issue.query("kind == 'business'")["caught"].sum() / by_issue.query("kind == 'business'")["planted"].sum(),
        "recall_semantic": by_issue.query("kind == 'semantic'")["caught"].sum() / max(1, by_issue.query("kind == 'semantic'")["planted"].sum()),
        "false_positive_rows": false_pos,
        "rules": len(rule_set),
        "rule_errors": [r.rule.name for r in results if r.error],
    }
