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
from sentinel.source import user_tables

MAX_VIOLATION_RATE = 0.2  # a "rule" broken by >20% of rows is probably wrong, not the data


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
              max_rate: float = MAX_VIOLATION_RATE) -> RuleTest:
    """Check a candidate rule: safe, runs, returns the primary key, and isn't absurdly strict."""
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
    if pk and pk not in df.columns:
        return RuleTest(False, f"rule must return the primary key column '{pk}'")
    total = con.execute(f'SELECT count(*) FROM "{rule.table}"').fetchone()[0]
    rate = len(df) / total if total else 0.0
    sample = df.head(5).astype(str).to_dict(orient="records")
    if rate > max_rate:
        return RuleTest(False, f"{rate:.0%} of rows violate it; too strict or wrong", len(df), rate, sample)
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


def flagged_keys(results: list[RuleResult], pks: dict[str, str | None]) -> set[tuple[str, object]]:
    """(table, primary key) for every violating row."""
    keys = set()
    for r in results:
        pk = pks.get(r.rule.table)
        if pk and pk in r.violations.columns:
            keys |= {(r.rule.table, v) for v in r.violations[pk].dropna().tolist()}
    return keys


def quality_score(con: duckdb.DuckDBPyConnection, results: list[RuleResult], pks: dict[str, str | None]) -> pd.DataFrame:
    """Per table: share of rows with no error-severity violation."""
    rows = []
    for t, pk in pks.items():
        total = con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
        bad = set()
        for r in results:
            if r.rule.table == t and r.rule.severity == "error" and pk and pk in r.violations.columns:
                bad |= set(r.violations[pk].dropna().tolist())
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
