"""Exhaustive cross-table search: every column pair across every link, tested against chance.

Earlier versions only compared a child with its parent where a rule was likely: same-named
columns (equality, sums) and date pairs (a child event can't precede its parent). That misses
rules whose columns have different names or other relations, such as a part never exceeding its
whole (a player's points <= the team's points), a count of children, or rules through two links.

Tried and removed: "part" rules w * child <= parent for w = 2..5. On real NBA box scores they only
found tendencies (a player's steals <= a third of the team's: false for 1.3% of rows), and the one
true case, a player's minutes <= the game length / 5, can't pass any chance test: the game length is
almost always 240, so shuffling it changes nothing.

This module instead enumerates a fixed grammar of candidate rules completely, like the per-column
heuristics do for one column. The grammar is as wide as the acceptance test can safely check:

  links       every foreign key (single-column or composite), plus every two-step chain
              child -> parent -> grandparent through single-column foreign keys
  row-level   for EVERY pair (child column a, parent column b) of compatible types:
                equality   a = b        numbers (within rounding), text, dates
                order      a <= b, a >= b       any two timestamps; numbers with the same name
                                                (a player's points <= the team's points)
  aggregate   over direct links, for every parent number b:
                count      number of children = b
                sum        SUM(child.a) = w * b for every child number a with a different name
                           (same-named sums, with one-sided and rounded forms, stay in discovery.py)

Nothing is chosen by name. Every candidate passes or fails the same test as all other discovered
patterns (sentinel.stats.beats_chance): it breaks on at most epsilon of rows, clearly less often
than when the parent side is shuffled, at the run's Bonferroni-corrected level. Patterns that hold
only because of value ranges (an order quantity is always below a listing price) also hold after
shuffling, so they fail the chance test. Tests are counted per candidate before any is run, so
the count, and with it the significance level, doesn't depend on which candidates pass.
"""

from __future__ import annotations

import itertools

import duckdb
import numpy as np
import pandas as pd

from sentinel import stats
from sentinel.profile import ColumnProfile, TableProfile, _q, key_columns
from sentinel.rules import Rule
from sentinel.stats import beats_chance, resolution, within_tolerance

SAMPLE_ROWS = 200_000
MAX_SUM_WEIGHT = 5
PARENT_PREFIX = "__parent__"   # result columns holding the linked parent row's key


def _kind(c: ColumnProfile) -> str | None:
    if c.is_numeric:
        return "num"
    if c.is_temporal:
        return "date"
    if c.is_text:
        return "text"
    return None


def _is_id(name: str, tp: TableProfile) -> bool:
    return name == "id" or name.endswith("_id") or name in key_columns(tp.primary_key)


def _orderable(a: ColumnProfile, b: ColumnProfile, ctp: TableProfile, ptp: TableProfile) -> bool:
    """Order candidates: any two timestamps, or two numbers with the SAME name (a part vs its whole).

    Numbers with different names are compared for equality only. Ordering them exhaustively was tried
    on real NBA box scores: among thousands of pairs, statistical tendencies that hold for 98%+ of rows
    passed the tests (a player's free throws <= the team's personal fouls), and none was a real rule.
    """
    if _is_id(a.name, ctp) or _is_id(b.name, ptp):
        return False
    return _kind(a) == "date" or (_kind(a) == "num" and a.name == b.name)


def links(profiles: dict[str, TableProfile], fks: list[tuple], composite: list[tuple]) -> list[dict]:
    """Every direct link and every two-step chain, as SQL with aliases c (child) and p (parent)."""
    out = []
    for child, col, parent, ppk in fks:
        out.append(dict(child=child, parent=parent, direct=True, ccols=[col], pcols=[ppk], via=col,
                        join=f"FROM {_q(child)} c JOIN {_q(parent)} p ON c.{_q(col)} = p.{_q(ppk)}"))
    for child, ccols, parent, pcols in composite:
        if any(l["child"] == child and l["parent"] == parent and l["ccols"] == list(ccols) for l in out):
            continue
        on = " AND ".join(f"c.{_q(a)} = p.{_q(b)}" for a, b in zip(ccols, pcols))
        out.append(dict(child=child, parent=parent, direct=True, ccols=list(ccols), pcols=list(pcols),
                        via="+".join(ccols), join=f"FROM {_q(child)} c JOIN {_q(parent)} p ON {on}"))
    for (c1, f1, mid, pk1), (c2, f2, top, pk2) in itertools.product(fks, fks):
        if c2 != mid or top in (c1, mid):
            continue
        out.append(dict(child=c1, parent=top, direct=False, ccols=[f1], pcols=[pk2], via=f"{f1}.{f2}",
                        join=(f"FROM {_q(c1)} c JOIN {_q(mid)} m ON c.{_q(f1)} = m.{_q(pk1)} "
                              f"JOIN {_q(top)} p ON m.{_q(f2)} = p.{_q(pk2)}")))
    return out


def _arrays(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(f"SELECT * FROM ({sql}) USING SAMPLE {SAMPLE_ROWS} ROWS").df()


def _num(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").astype(float).to_numpy()


def _judge(bad: np.ndarray, bad_shuffled: np.ndarray, valid: np.ndarray, valid_shuffled: np.ndarray) -> tuple[bool, float, int]:
    """(accepted, violation rate, rows) by the shared acceptance test; tests are counted by the caller."""
    n = int(valid.sum())
    if n == 0:
        return False, 1.0, 0
    r = float(bad[valid].mean())
    if not within_tolerance(r, n):
        return False, r, n
    c = float(bad_shuffled[valid_shuffled].mean()) if valid_shuffled.any() else 0.0
    return beats_chance(r, n, c), r, n


def _row_rules(con, profiles: dict[str, TableProfile], link: dict, rng_seed: int = 0) -> list[Rule]:
    child, parent = link["child"], link["parent"]
    ctp, ptp = profiles[child], profiles[parent]
    ccols = [c for c in ctp.columns if _kind(c) and c.name not in link["ccols"]]
    pcols = [c for c in ptp.columns if _kind(c) and c.name not in link["pcols"]]
    pairs = [(a, b) for a in ccols for b in pcols if _kind(a) == _kind(b)]
    # count every possible test up front (structural), so the Bonferroni level is fixed before testing
    for a, b in pairs:
        stats.count_test("chance", 1 + 2 * _orderable(a, b, ctp, ptp))
    if not pairs:
        return []

    def expr(alias: str, col: ColumnProfile) -> str:
        # timestamps as epoch milliseconds, so every orderable column is a plain number in NumPy
        e = f"{alias}.{_q(col.name)}"
        return f"epoch_ms(CAST({e} AS TIMESTAMP))" if _kind(col) == "date" else e
    sel = ", ".join([f"{expr('c', a)} AS {_q('c__' + a.name)}" for a in ccols] +
                    [f"{expr('p', b)} AS {_q('p__' + b.name)}" for b in pcols])
    dates = {"c__" + a.name for a in ccols if _kind(a) == "date"} | {"p__" + b.name for b in pcols if _kind(b) == "date"}
    df = _arrays(con, f"SELECT {sel} {link['join']}")
    if df.empty:
        return []
    perm = np.random.default_rng(rng_seed).permutation(len(df))
    cpk = key_columns(ctp.primary_key)
    sel_pk = "".join(f"c.{_q(k)}, " for k in cpk)
    via, same_named_link = link["via"], link["direct"] and len(link["ccols"]) == 1
    num_cache: dict[str, np.ndarray] = {}
    unit: dict[str, float] = {}

    def num(col: str) -> np.ndarray:
        if col not in num_cache:
            num_cache[col] = _num(df[col])
            # numbers may be off by half their recorded unit; timestamps are compared exactly
            unit[col] = 0.0 if col in dates else resolution(num_cache[col])
        return num_cache[col]

    rules = []

    # the parent row is reported too: a cross-table mismatch can be the parent's fault (sentinel.evaluate)
    parent_key = "".join(f", p.{_q(k)} AS {_q(PARENT_PREFIX + parent + '__' + k)}"
                         for k in (key_columns(ptp.primary_key) or link["pcols"]))

    def add(name, cond, label, rate, n):
        rules.append(Rule(name, child,
                          f"SELECT {sel_pk}c.{_q(a.name)}, p.{_q(b.name)} AS {_q(parent + '_' + b.name)}{parent_key} "
                          f"{link['join']} WHERE {cond}",
                          f"{label} (via {via})", "error", "discovered",
                          f"holds for {1 - rate:.2%} of {n:,} joined rows"))

    for a, b in pairs:
        kind = _kind(a)
        A, B = f"c.{_q(a.name)}", f"p.{_q(b.name)}"
        ca, pb = "c__" + a.name, "p__" + b.name
        nm = b.name if a.name != b.name else ""
        stem = f"{child}_{a.name}"
        tail = f"{parent}{'_' + nm if nm else ''}_via_{via.replace('.', '_').replace('+', '_')}"

        # ---- equality a = b ----
        if kind == "text":
            x, y = df[ca].astype(object).to_numpy(), df[pb].astype(object).to_numpy()
            vx, vy = ~pd.isna(x), ~pd.isna(y)
            bad, bad_s = np.zeros(len(x), bool), np.zeros(len(x), bool)
            both, both_s = vx & vy, vx & vy[perm]
            bad[both] = x[both] != y[both]
            bad_s[both_s] = x[both_s] != y[perm][both_s]
            ok, r, n = _judge(bad, bad_s, both, both_s)
            if ok:
                add(f"{stem}_matches_{tail}", f"{A} <> {B}", f"{child}.{a.name} equals {parent}.{b.name}", r, n)
            continue

        x, y = num(ca), num(pb)
        tol_v = (unit[ca] + unit[pb]) / 2 + 1e-9 * np.abs(y)
        tol_sql = f"{(unit[ca] + unit[pb]) / 2:.10g} + 1e-9 * abs({B})"
        valid, valid_s = ~(np.isnan(x) | np.isnan(y)), ~(np.isnan(x) | np.isnan(y[perm]))
        with np.errstate(invalid="ignore"):
            eq_bad, eq_bad_s = np.abs(x - y) > tol_v, np.abs(x - y[perm]) > tol_v[perm]
        ok, r, n = _judge(eq_bad, eq_bad_s, valid, valid_s)
        if ok:
            cond = f"{A} <> {B}" if kind == "date" else f"abs({A} - {B}) > {tol_sql}"
            add(f"{stem}_matches_{tail}", cond, f"{child}.{a.name} equals {parent}.{b.name}", r, n)
            continue
        if not _orderable(a, b, ctp, ptp):
            continue

        # ---- order a <= b and a >= b (if both hold, the columns are equal within noise: skip) ----
        with np.errstate(invalid="ignore"):
            le = _judge(x > y + tol_v, x > y[perm] + tol_v[perm], valid, valid_s)
            ge = _judge(x < y - tol_v, x < y[perm] - tol_v[perm], valid, valid_s)
        if le[0] and ge[0]:
            continue
        if ge[0]:
            word = "after" if kind == "date" else "ge"
            add(f"{stem}_{word}_{tail}", f"{A} < {B} - {tol_sql}" if kind == "num" else f"{A} < {B}",
                f"{child}.{a.name} is {'not before' if kind == 'date' else 'at least'} {parent}.{b.name}", ge[1], ge[2])
        if le[0]:
            add(f"{stem}_{'before' if kind == 'date' else 'le'}_{tail}",
                f"{A} > {B}" if kind == "date" else f"{A} > {B} + {tol_sql}",
                f"{child}.{a.name} is {'not after' if kind == 'date' else 'at most'} {parent}.{b.name}", le[1], le[2])
    return rules


def _aggregate_rules(con, profiles: dict[str, TableProfile], link: dict) -> list[Rule]:
    """count(children) = b, and SUM(child.a) = w * b for differently named numbers (direct links only)."""
    child, parent = link["child"], link["parent"]
    ctp, ptp = profiles[child], profiles[parent]
    pnum = [c.name for c in ptp.columns if c.is_numeric and c.name not in link["pcols"] and not _is_id(c.name, ptp)]
    cnum = [c.name for c in ctp.columns if c.is_numeric and c.name not in link["ccols"] and not _is_id(c.name, ctp)]
    sum_pairs = [(a, b) for a in cnum for b in pnum if a != b]
    stats.count_test("chance", len(pnum) + 2 * len(sum_pairs))
    if not pnum:
        return []
    pkeys = key_columns(ptp.primary_key) or link["pcols"]
    on = " AND ".join(f"c.{_q(a)} = p.{_q(b)}" for a, b in zip(link["ccols"], link["pcols"]))
    keys = ", ".join(f"p.{_q(k)}" for k in pkeys)
    first = _q(link["ccols"][0])
    sums = "".join(f", sum(c.{_q(a)}) AS {_q('s__' + a)}, count(c.{_q(a)}) AS {_q('k__' + a)}" for a in cnum)
    pv = "".join(f", p.{_q(b)} AS {_q('p__' + b)}" for b in pnum)
    df = _arrays(con, f"SELECT {keys}, count(c.{first}) AS n_children{pv}{sums} FROM {_q(parent)} p "
                      f"LEFT JOIN {_q(child)} c ON {on} GROUP BY ALL")
    if df.empty:
        return []
    perm = np.random.default_rng(1).permutation(len(df))
    rules, via = [], link["via"]
    kids = df["n_children"].to_numpy(dtype=float)
    base = f"FROM {_q(parent)} p LEFT JOIN {_q(child)} c ON {on} GROUP BY {keys}"

    for b in pnum:
        y = _num(df["p__" + b])
        valid = ~np.isnan(y)
        ok, r, n = _judge(kids != y, kids != y[perm], valid, valid & ~np.isnan(y[perm]))
        if ok:
            B = f"p.{_q(b)}"
            rules.append(Rule(f"{parent}_{b}_eq_count_of_{child}", parent,
                              f"SELECT {keys}, {B} AS {_q(parent + '_' + b)}, count(c.{first}) AS n_{child} "
                              f"{base}, {B} HAVING count(c.{first}) <> {B}",
                              f"{parent}.{b} = number of {child} rows (via {via})", "error", "discovered",
                              f"holds for {1 - r:.2%} of {n:,} {parent} rows"))

    for a, b in sum_pairs:
        s, k, y = _num(df["s__" + a]), _num(df["k__" + a]), _num(df["p__" + b])
        valid = ~(np.isnan(s) | np.isnan(y)) & (k > 0)
        nz = valid & (y != 0)
        if not nz.any():
            continue
        w = float(np.round(np.median(s[nz] / y[nz])))
        if not 1 <= abs(w) <= MAX_SUM_WEIGHT:
            continue
        unit = resolution(s[valid] / np.maximum(k[valid], 1))  # unit of the summed child values
        for form, tol in (("exact", 1e-9 * np.abs(s)), ("rounded", k * unit / 2 + 1e-9 * np.abs(s))):
            valid_s = valid & ~np.isnan(y[perm])
            with np.errstate(invalid="ignore"):
                ok, r, n = _judge(np.abs(s - w * y) > tol, np.abs(s - w * y[perm]) > tol, valid, valid_s)
            if ok:
                A, B = f"c.{_q(a)}", f"p.{_q(b)}"
                slack = "" if form == "exact" else f"count({A}) * {unit / 2:.10g} + "
                rules.append(Rule(f"{parent}_{b}_eq_sum_of_{child}_{a}", parent,
                                  f"SELECT {keys}, {B} AS {_q(parent + '_' + b)}, sum({A}) AS {_q('sum_' + child + '_' + a)} "
                                  f"{base}, {B} HAVING abs(sum({A}) - {w:g} * {B}) > {slack}1e-9 * abs(sum({A}))",
                                  f"sum of {child}.{a} = {'' if w == 1 else f'{w:g} * '}{parent}.{b} (via {via})",
                                  "error", "discovered", f"{form} sum; holds for {1 - r:.2%} of {n:,} {parent} rows"))
                break
    return rules


def discover_links(con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile],
                   fks: list[tuple], composite: list[tuple]) -> list[Rule]:
    rules: list[Rule] = []
    for link in links(profiles, fks, composite):
        rules += _row_rules(con, profiles, link)
        if link["direct"]:
            rules += _aggregate_rules(con, profiles, link)
    return rules
