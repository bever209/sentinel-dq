"""Measure a rule set against the demo dataset's ground truth of planted issues."""

from __future__ import annotations

import duckdb
import pandas as pd

from sentinel import demo_data, links, rules as R
from sentinel.profile import TableProfile, key_columns


def _parent_explained(results, pks: dict, truth_keys: set) -> set:
    """Child rows flagged by a cross-table rule whose linked parent row is itself a planted error.

    "order price = its listing's price" breaks when either side is wrong; if the listing's price was
    corrupted, the correct order is flagged too. The rule found a real inconsistency, so those rows
    are not counted as false positives (they are reported separately as flagged_via_bad_parent).
    """
    out = set()
    for r in results:
        cols = [c for c in r.violations.columns if c.startswith(links.PARENT_PREFIX)]
        ckeys = key_columns(pks.get(r.rule.table))
        if r.rule.severity != "error" or not cols or not ckeys or any(k not in r.violations.columns for k in ckeys):
            continue
        parent = cols[0][len(links.PARENT_PREFIX):].rsplit("__", 1)[0]
        for row in r.violations.itertuples(index=False):
            vals = dict(zip(r.violations.columns, row))
            pk = vals[cols[0]] if len(cols) == 1 else tuple(vals[c] for c in cols)
            if (parent, pk) in truth_keys:
                out.add((r.rule.table, vals[ckeys[0]] if len(ckeys) == 1 else tuple(vals[k] for k in ckeys)))
    return out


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
    by_parent = _parent_explained(results, pks, truth_keys)
    false_pos = len(flagged_err - truth_keys - by_parent)
    return {
        "by_issue": by_issue,
        "recall": by_issue["caught"].sum() / by_issue["planted"].sum(),
        "recall_profile": by_issue.query("kind == 'profile'")["caught"].sum() / by_issue.query("kind == 'profile'")["planted"].sum(),
        "recall_business": by_issue.query("kind == 'business'")["caught"].sum() / by_issue.query("kind == 'business'")["planted"].sum(),
        "recall_semantic": by_issue.query("kind == 'semantic'")["caught"].sum() / max(1, by_issue.query("kind == 'semantic'")["planted"].sum()),
        "false_positive_rows": false_pos,
        "flagged_via_bad_parent": len(by_parent - truth_keys),
        "rules": len(rule_set),
        "rule_errors": [r.rule.name for r in results if r.error],
    }
