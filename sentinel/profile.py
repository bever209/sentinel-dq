"""Column profiling with SQL: the facts both the heuristics and the agent reason from."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import duckdb

from sentinel.source import user_tables

EMAIL_RE = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
NUMERIC = ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "UBIGINT")
TEMPORAL = ("DATE", "TIMESTAMP", "TIME")


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    rows: int
    nulls: int
    distinct: int
    null_rate: float
    distinct_ratio: float
    min: object = None
    max: object = None
    mean: float | None = None
    p01: float | None = None
    p99: float | None = None
    negative_rate: float | None = None
    log_median: float | None = None   # median and MAD of ln(x) over x > 0 (robust scale for outliers)
    log_mad: float | None = None
    positive: int | None = None
    top_values: list = field(default_factory=list)  # [(value, count)]
    email_like_rate: float | None = None

    @property
    def is_numeric(self) -> bool:
        return self.dtype.upper().startswith(NUMERIC)

    @property
    def is_temporal(self) -> bool:
        return self.dtype.upper().startswith(TEMPORAL)

    @property
    def is_text(self) -> bool:
        return self.dtype.upper().startswith("VARCHAR")


@dataclass
class TableProfile:
    name: str
    rows: int
    columns: list[ColumnProfile]
    primary_key: str | None = None

    def col(self, name: str) -> ColumnProfile:
        return next(c for c in self.columns if c.name == name)

    def to_dict(self) -> dict:
        d = asdict(self)
        for c in d["columns"]:
            c["top_values"] = [(str(v), n) for v, n in c["top_values"]]
            for k in ("min", "max"):
                c[k] = None if c[k] is None else str(c[k])
        return d


def key_columns(pk: str | None) -> list[str]:
    """A primary key is one column name, or several joined with '+' (composite key)."""
    return pk.split("+") if pk else []


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def profile_table(con: duckdb.DuckDBPyConnection, table: str, top_k: int = 8) -> TableProfile:
    cols = con.execute(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ? AND table_schema = 'main' "
        "ORDER BY ordinal_position", [table]).fetchall()
    rows = con.execute(f"SELECT count(*) FROM {_q(table)}").fetchone()[0]
    profiles = []
    for name, dtype in cols:
        c = _q(name)
        nulls, distinct = con.execute(f"SELECT count(*) - count({c}), count(DISTINCT {c}) FROM {_q(table)}").fetchone()
        p = ColumnProfile(name=name, dtype=dtype, rows=rows, nulls=nulls, distinct=distinct,
                          null_rate=nulls / rows if rows else 0.0,
                          distinct_ratio=distinct / max(rows - nulls, 1))
        if p.is_numeric or p.is_temporal:
            p.min, p.max = con.execute(f"SELECT min({c}), max({c}) FROM {_q(table)}").fetchone()
        if p.is_numeric:
            p.mean, p.p01, p.p99, p.negative_rate = con.execute(
                f"SELECT avg({c}), quantile_cont({c}, 0.01), quantile_cont({c}, 0.99), "
                f"avg(CASE WHEN {c} < 0 THEN 1.0 ELSE 0.0 END) FROM {_q(table)} WHERE {c} IS NOT NULL").fetchone()
            p.log_median, p.log_mad, p.positive = con.execute(
                f"SELECT median(ln({c})), mad(ln({c})), count(*) FROM {_q(table)} WHERE {c} > 0").fetchone()
        if p.is_text:
            p.email_like_rate = con.execute(
                f"SELECT avg(CASE WHEN regexp_matches({c}, ?) THEN 1.0 ELSE 0.0 END) FROM {_q(table)} WHERE {c} IS NOT NULL",
                [EMAIL_RE]).fetchone()[0]
        if distinct <= 50 or p.is_text:
            p.top_values = con.execute(
                f"SELECT {c}, count(*) n FROM {_q(table)} WHERE {c} IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT {top_k}"
            ).fetchall()
        profiles.append(p)
    tp = TableProfile(table, rows, profiles)
    tp.primary_key = guess_primary_key(tp) or guess_composite_key(con, tp)
    return tp


def guess_composite_key(con: duckdb.DuckDBPyConnection, tp: TableProfile) -> str | None:
    """Two non-null columns that are unique together, e.g. (game_id, player_id) in a box score.

    Tries *_id columns first, then other low-null text/integer columns; returns 'a+b'.
    """
    ids = [c.name for c in tp.columns if c.null_rate == 0 and (c.name.endswith("_id") or c.name == "id")]
    others = [c.name for c in tp.columns if c.null_rate == 0 and c.name not in ids
              and (c.is_text or c.dtype.upper().startswith(("INT", "BIGINT"))) and c.distinct_ratio < 0.98]
    for group in (ids, ids + others):
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                n = con.execute(f"SELECT count(*) FROM (SELECT DISTINCT {_q(a)}, {_q(b)} FROM {_q(tp.name)})").fetchone()[0]
                if n == tp.rows and tp.rows > 0:
                    return f"{a}+{b}"
    return None


def guess_primary_key(tp: TableProfile) -> str | None:
    """Prefer `<table singular>_id` / `id`, else the first nearly-unique *_id column."""
    stem = re.sub(r"s$", "", tp.name)
    names = [c.name for c in tp.columns]
    for cand in (f"{stem}_id", "id", f"{tp.name}_id"):
        if cand in names:
            return cand
    for c in tp.columns:
        if c.name.endswith("_id") and c.distinct_ratio > 0.98 and c.null_rate == 0:
            return c.name
    return None


def profile_all(con: duckdb.DuckDBPyConnection) -> dict[str, TableProfile]:
    return {t: profile_table(con, t) for t in user_tables(con)}
