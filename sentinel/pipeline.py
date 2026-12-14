"""The deterministic rule search (heuristics + constraint discovery) under family-wise error control."""

from __future__ import annotations

import duckdb

from sentinel import discovery, heuristics, stats
from sentinel.profile import TableProfile
from sentinel.rules import Rule


def find_rules(con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile],
               now_sql: str = "current_timestamp") -> tuple[list[Rule], list[Rule], dict]:
    """(heuristic rules, discovered rules, test counts).

    The search runs once to count its tests, then again with significance levels of 0.05 divided by
    those counts (sentinel.stats.run_with_family_control), so the chance of inventing even one rule
    by luck stays at or below 5% however many candidates a dataset produces.
    """
    def search():
        h = heuristics.propose(con, profiles, now_sql=now_sql)
        return h, discovery.discover(con, profiles, h)

    (h, d), m = stats.run_with_family_control(search)
    return h, d, m
