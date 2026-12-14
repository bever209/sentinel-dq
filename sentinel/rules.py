"""Rules, rule testing, running, and scoring.

A rule is a SQL query that returns the rows that VIOLATE it, always including the
table's primary key so violations can be traced back to records.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from sentinel import guard
from sentinel.profile import key_columns
from sentinel.source import user_tables
from sentinel.stats import ERROR_TOLERANCE, within_tolerance

# A rule may flag at most epsilon of its table's rows (sentinel.stats.ERROR_TOLERANCE, calibrated),
# tested for significance like every other rule: the same standard for agent-written rules as for
# heuristic and discovered ones.


@dataclass
class Rule:
    name: str
    table: str
    sql: str
    description: str = ""
    severity: str = "error"      # error | warn
    source: str = "heuristic"    # heuristic | agent | manual
    rationale: str = ""


@dataclass
class RuleTest:
    ok: bool
    reason: str = ""
    violations: int = 0
    rate: float = 0.0
    sample: list = field(default_factory=list)


def test_rule(con: duckdb.DuckDBPyConnection, rule: Rule, pk: str | None,
              alpha: float | None = None) -> RuleTest:
    """Check a candidate rule: safe, runs, returns the primary key, and flags no more rows than a rule may.

    The last check is sentinel.stats.within_tolerance: the violation rate must not be significantly above
    epsilon (at level `alpha`; agent sessions pass a per-test level from sentinel.stats.spending_alpha).
    """
    tables = set(user_tables(con))
    if rule.table not in tables:
        return RuleTest(False, f"unknown table {rule.table}")
    g = guard.check(rule.sql, tables)
    if not g.ok:
        return RuleTest(False, g.reason)
    try:
        df = con.execute(g.sql).df()
    except duckdb.Error as e:
        return RuleTest(False, f"SQL error: {str(e).splitlines()[0]}")
    missing = [k for k in key_columns(pk) if k not in df.columns]
    if missing:
        return RuleTest(False, f"rule must return the primary key column(s) {', '.join(key_columns(pk))}")
    total = con.execute(f'SELECT count(*) FROM "{rule.table}"').fetchone()[0]
    rate = len(df) / total if total else 0.0
    sample = df.head(5).astype(str).to_dict(orient="records")
    if not within_tolerance(rate, total, alpha):
        return RuleTest(False, f"{rate:.1%} of rows violate it, significantly more than the {ERROR_TOLERANCE:.0%} a rule "
                               "may flag; too strict or wrong", len(df), rate, sample)
    return RuleTest(True, "", len(df), rate, sample)


@dataclass
class RuleResult:
    rule: Rule
    violations: pd.DataFrame
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.violations.empty


def run(con: duckdb.DuckDBPyConnection, rules: list[Rule]) -> list[RuleResult]:
    tables = set(user_tables(con))
    out = []
    for r in rules:
        g = guard.check(r.sql, tables)
        if not g.ok:
            out.append(RuleResult(r, pd.DataFrame(), error=g.reason))
            continue
        try:
            out.append(RuleResult(r, con.execute(g.sql).df()))
        except duckdb.Error as e:
            out.append(RuleResult(r, pd.DataFrame(), error=str(e).splitlines()[0]))
    return out


def _row_keys(df: pd.DataFrame, pk: str | None) -> set:
    cols = key_columns(pk)
    if not cols or any(c not in df.columns for c in cols):
        return set()
    sub = df.loc[:, ~df.columns.duplicated()][cols].dropna()
    return set(sub[cols[0]].tolist()) if len(cols) == 1 else set(map(tuple, sub.values.tolist()))


def flagged_keys(results: list[RuleResult], pks: dict[str, str | None]) -> set[tuple[str, object]]:
    """(table, primary key value) for every violating row; composite keys give a tuple."""
    keys = set()
    for r in results:
        keys |= {(r.rule.table, k) for k in _row_keys(r.violations, pks.get(r.rule.table))}
    return keys


def quality_score(con: duckdb.DuckDBPyConnection, results: list[RuleResult], pks: dict[str, str | None]) -> pd.DataFrame:
    """Per table: share of rows with no error-severity violation."""
    rows = []
    for t, pk in pks.items():
        total = con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
        bad = set()
        for r in results:
            if r.rule.table == t and r.rule.severity == "error":
                bad |= _row_keys(r.violations, pk)
        n_rules = sum(r.rule.table == t for r in results)
        rows.append({"table": t, "rows": total, "rules": n_rules, "bad_rows": len(bad),
                     "quality_score": 1 - len(bad) / total if total else 1.0})
    return pd.DataFrame(rows)


def save(rules: list[Rule], path: str | Path) -> None:
    data = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "rules": [asdict(r) for r in rules]}
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False, width=110))


def load(path: str | Path) -> list[Rule]:
    return [Rule(**r) for r in yaml.safe_load(Path(path).read_text())["rules"]]
