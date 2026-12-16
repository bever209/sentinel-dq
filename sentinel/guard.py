"""Only read-only SELECTs over the dataset's own tables may run (LLM-written SQL included)."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

_FORBIDDEN = tuple(getattr(exp, n) for n in [
    "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command", "Copy", "Set", "Pragma",
    "Attach", "Detach", "Use", "Transaction", "Merge", "Install", "LoadData", "Export"] if hasattr(exp, n))
_BAD_FUNCS = ("read_", "glob", "getenv", "query", "sniff_", "parquet_", "duckdb_", "pragma_", "load", "install")


@dataclass
class GuardResult:
    ok: bool
    reason: str = ""
    sql: str = ""


def check(sql: str, allowed_tables: set[str]) -> GuardResult:
    if not sql or not sql.strip():
        return GuardResult(False, "empty query")
    try:
        stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        return GuardResult(False, f"could not parse SQL: {str(e).splitlines()[0]}")
    if len(stmts) != 1:
        return GuardResult(False, "send exactly one SQL statement")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        return GuardResult(False, f"only SELECT queries are allowed (got {type(tree).__name__})")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN):
            return GuardResult(False, f"{type(node).__name__} is not allowed")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name.startswith(_BAD_FUNCS) or type(node).__name__.lower().startswith("read"):
                return GuardResult(False, f"function {name} is not allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            return GuardResult(False, "table functions are not allowed")
        name = t.name.lower()
        if t.db and t.db.lower() != "main":
            return GuardResult(False, f"schema '{t.db}' is not allowed")
        if name not in allowed and name not in ctes:
            return GuardResult(False, f"unknown table '{t.name}'; allowed: {', '.join(sorted(allowed))}")
    return GuardResult(True, sql=tree.sql(dialect="duckdb"))


def single_filter_column(sql: str) -> str | None:
    """The one column a rule's filter tests, or None if it tests several or can't be told.

    A rule is "one column" only if it is a plain SELECT ... FROM one table ... WHERE <conditions on one
    column>: no joins, subqueries, CTEs, GROUP BY/HAVING or set operations, since each of those can bring
    in other rows or columns (WHERE price > (SELECT avg(price) ...) compares a row to other rows).
    When in doubt, the answer is None (treat it as multi-column).
    """
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        return None
    if not isinstance(tree, exp.Select) or tree.args.get("joins") or tree.args.get("group") \
            or tree.args.get("having") or tree.args.get("with") or len(list(tree.find_all(exp.Table))) != 1:
        return None
    where = tree.args.get("where")
    if where is None or any(isinstance(n, (exp.Select, exp.Subquery)) for n in where.walk()):
        return None
    cols = {c.name.lower() for c in where.find_all(exp.Column)}
    return cols.pop() if len(cols) == 1 else None
