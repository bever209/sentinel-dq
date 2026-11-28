"""Open a dataset as DuckDB: an existing .duckdb file, or CSV/Parquet files loaded into memory."""

from __future__ import annotations

from pathlib import Path

import duckdb

INTERNAL_PREFIX = "_"  # tables like _truth are hidden from profiling and agents


def open_source(paths: list[str] | str, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    paths = [paths] if isinstance(paths, str) else list(paths)
    if len(paths) == 1 and paths[0].endswith((".duckdb", ".db")):
        return duckdb.connect(paths[0], read_only=read_only)
    con = duckdb.connect(":memory:")
    for p in paths:
        path = Path(p)
        name = path.stem.replace("-", "_").replace(" ", "_").lower()
        reader = "read_parquet" if path.suffix == ".parquet" else "read_csv_auto"
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {reader}(?)", [str(path)])
    return con


def user_tables(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name"
    ).fetchall()
    return [r[0] for r in rows if not r[0].startswith(INTERNAL_PREFIX)]
