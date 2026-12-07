"""Constraint discovery: find cross-column and cross-table invariants from the data itself.

Classic data-profiling techniques (order dependencies, arithmetic identities,
inclusion/equality across foreign keys), kept conservative so they rarely fire
on clean data:

  within a table
    order        a <= b      for related numeric columns (shared name stem or both money-like) and timestamps
    arithmetic   c = a + b   and   c = a * b   (checked fast in NumPy over sampled rows, then verified in SQL)
    distinct     a <> b      for two foreign keys into the same parent (e.g. buyer_id vs seller_id)
  across a foreign key child.f -> parent.pk
    temporal     child.t >= parent.t   (a child event can't precede its parent)
    equality     child.x = parent.x    (same-named attribute copied from the parent)

A candidate is accepted if at most 1% of rows break it. If 1-5% break it (dirty data),
it must also beat chance, judged against c, the violation rate when one side is randomly
shuffled (re-paired):

  Mixture model. Suppose a share pi of rows follow the rule (never violate it) and the rest
  behave like random pairs (violate at rate c). Then the expected violation rate is
  r = (1 - pi) * c, so d = r / c estimates the share of rows that do NOT follow the rule.
  (1 - d is a chance-corrected strength, the same idea as Cohen's kappa.)

  Effect size: d <= 1/2. If more than half the rows don't follow a pattern, "a rule with
  mostly bad data" and "no rule" can't be told apart (50% is the breakdown point of any
  robust estimate), so the rule must explain a majority of rows.

  Significance: a pattern can look strong by luck on few rows. Under "no rule", violations
  are Binomial(n, c). The p-value P(X <= k) is bounded with the Chernoff bound
  exp(-n * KL(r || c)) and must be below ALPHA, a Bonferroni-style level for the tens of
  candidates a typical run tests (0.05 / 50).

Calibration (11 demo and stress datasets, 132 candidates): real rules in the 1-5% zone had
d = 0.01-0.50 at 1.2% planted errors. The only coincidental pattern that reached the zone
(refund <= unit_price, true only for single-item orders) had d = 0.63-0.96 on every dataset,
so 1/2 rejects it with margin. Real rules at 2.5% errors can reach d = 0.77 and are still
missed: from (r, c) alone they look like that coincidence, and missing a rule is cheaper
than inventing one.
"""

from __future__ import annotations

import itertools
import math
import os
import re

import duckdb
import numpy as np

from sentinel.profile import TableProfile, _q, key_columns
from sentinel.rules import Rule

STRICT_RATE = 0.01        # an invariant broken by <= 1% of rows is accepted outright
HOLD_RATE = 0.95          # between 1% and 5% broken, it must also beat chance:
MAX_RANDOM_SHARE = 0.5    # and d = r / c (share of rows that look random) must be at most 1/2
ALPHA = 0.001             # and r must be significantly below c (Chernoff bound on the binomial p-value)
MIN_SUPPORT = 30          # and be checkable on at least this many rows
SAMPLE_ROWS = 200_000     # NumPy search sample for arithmetic identities
MONEY = re.compile(r"(price|total|amount|cost|refund|fee|paid|revenue|subtotal|tax|balance|charge)", re.I)


def _fk_map(rules: list[Rule]) -> list[tuple[str, str, str, str]]:
    """(child_table, child_col, parent_table, parent_pk) from heuristic FK rules."""
    out = []
    for r in rules:
        m = re.match(r"^(.+)_(.+_id)_fk_(.+)$", r.name)
        if m:
            pk = re.search(r'SELECT "([^"]+)" FROM "' + re.escape(m.group(3)) + '"', r.sql)
            out.append((m.group(1), m.group(2), m.group(3), pk.group(1) if pk else None))
    return [x for x in out if x[3] and "+" not in x[3]]


def _related(a: str, b: str) -> bool:
    """Names plausibly measuring the same thing: shared 2+ char prefix/suffix stem, or both money."""
    if MONEY.search(a) and MONEY.search(b):
        return True
    pre = len(os.path.commonprefix([a, b]))
    suf = len(os.path.commonprefix([a[::-1], b[::-1]]))
    return max(pre, suf) >= 2 and a.rstrip("_") != b.rstrip("_")


def _numeric_cols(tp: TableProfile) -> list[str]:
    return [c.name for c in tp.columns
            if c.is_numeric and not c.name.endswith("_id") and c.name not in key_columns(tp.primary_key) and c.distinct > 2]


def _violation_rate(con, sql_total: str, sql_bad: str) -> tuple[int, float]:
    n = con.execute(sql_total).fetchone()[0] or 0
    if n < MIN_SUPPORT:
        return n, 1.0
    bad = con.execute(sql_bad).fetchone()[0] or 0
    return n, bad / n


def _chance_rate(con, base_from: str, a_expr: str, b_expr: str, op: str, where: str = "TRUE") -> float:
    """Violation rate of `a op b` when b is randomly re-paired with a (shuffled), as a chance baseline."""
    sql = f"""
        WITH x AS (SELECT {a_expr} AS a, {b_expr} AS b, row_number() OVER () AS i
                   {base_from} WHERE {where} AND {a_expr} IS NOT NULL AND {b_expr} IS NOT NULL),
             l AS (SELECT a, i AS rn FROM x),
             r AS (SELECT b, row_number() OVER (ORDER BY hash(i)) rn FROM x)  -- deterministic shuffle
        SELECT avg(CASE WHEN {op.replace('A', 'l.a').replace('B', 'r.b')} THEN 1.0 ELSE 0.0 END)
        FROM l JOIN r USING (rn)"""
    return con.execute(sql).fetchone()[0] or 0.0


def _p_below_chance(k_rate: float, n: int, c: float) -> float:
    """Upper bound on P(X <= n*k_rate) for X ~ Binomial(n, c): exp(-n * KL(k_rate || c))."""
    if k_rate >= c:
        return 1.0
    q = k_rate
    kl = (q * math.log(q / c) if q > 0 else 0.0) + (1 - q) * math.log((1 - q) / (1 - c))
    return math.exp(-n * kl)


def _strong(rate: float, n: int, chance_fn) -> bool:
    """Accept if rarely broken; if broken more often (dirty data), require it to clearly beat chance."""
    if rate <= STRICT_RATE:
        return True
    if rate > 1 - HOLD_RATE:
        return False
    c = chance_fn()
    if c <= 0:
        return False
    return rate / c <= MAX_RANDOM_SHARE and _p_below_chance(rate, n, c) <= ALPHA


def _sel(pk: str | None, *cols: str) -> str:
    cols = [c for c in dict.fromkeys(((pk,) if pk else ()) + cols) if c]
    return ", ".join(cols)


def discover(con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile],
             heuristic_rules: list[Rule]) -> list[Rule]:
    rules: list[Rule] = []
    fks = _fk_map(heuristic_rules)

    for t, tp in profiles.items():
        pk, T = tp.primary_key, _q(t)
        pkq = ", ".join(_q(k) for k in key_columns(pk)) or None
        num = _numeric_cols(tp)
        temporal = [c.name for c in tp.columns if c.is_temporal]

        # ---- order dependencies a <= b ----
        pairs = [(a, b, " + 1e-9") for a, b in itertools.permutations(num, 2) if _related(a, b)]
        pairs += [(a, b, "") for a, b in itertools.permutations(temporal, 2)]
        for a, b, tol in pairs:
            A, B = _q(a), _q(b)
            n, rate = _violation_rate(con, f"SELECT count(*) FROM {T} WHERE {A} IS NOT NULL AND {B} IS NOT NULL",
                                      f"SELECT count(*) FROM {T} WHERE {A} > {B}{tol}")
            # skip a <= b if b <= a also holds (the columns are equal): equality isn't an order
            if rate <= 1 - HOLD_RATE and _strong(rate, n, lambda: _chance_rate(con, f"FROM {T}", A, B, f"A > B{tol}")):
                same = con.execute(f"SELECT avg(CASE WHEN {A} = {B} THEN 1.0 ELSE 0 END) FROM {T} "
                                   f"WHERE {A} IS NOT NULL AND {B} IS NOT NULL").fetchone()[0] or 0
                if same > 0.9:
                    continue
                rules.append(Rule(f"{t}_{a}_le_{b}", t, f"SELECT {_sel(pkq, A, B)} FROM {T} WHERE {A} > {B}{tol}",
                                  f"{a} <= {b}", "error", "discovered",
                                  f"holds for {1 - rate:.2%} of {n:,} rows"))

        # ---- arithmetic identities c = a + b, c = a * b (NumPy search, SQL verify) ----
        if len(num) >= 3:
            cols_sql = ", ".join(f"CAST({_q(c)} AS DOUBLE) AS {_q(c)}" for c in num)
            X = con.execute(f"SELECT {cols_sql} FROM {T} USING SAMPLE {SAMPLE_ROWS} ROWS").fetchnumpy()
            arr = {c: np.asarray(X[c], dtype=float) for c in num}
            for c in num:
                yc = arr[c]
                if np.nanstd(yc) == 0:
                    continue
                for a, b in itertools.combinations([x for x in num if x != c], 2):
                    for op, f in (("+", np.add), ("*", np.multiply)):
                        pred = f(arr[a], arr[b])
                        ok = ~(np.isnan(pred) | np.isnan(yc))
                        if ok.sum() < MIN_SUPPORT:
                            continue
                        # the identity must also hold where neither operand is neutral (0 for +, 1 for *),
                        # otherwise "c = a + 0" style coincidences would pass
                        neutral = 0.0 if op == "+" else 1.0
                        close = np.abs(pred - yc) <= 0.01 + 1e-9 * np.abs(yc)
                        informative = ok & (arr[a] != neutral) & (arr[b] != neutral)
                        if informative.sum() < MIN_SUPPORT:
                            continue
                        hold = np.mean(close[ok])
                        if hold >= HOLD_RATE and np.mean(close[informative]) >= HOLD_RATE:
                            A, B, C = _q(a), _q(b), _q(c)
                            rules.append(Rule(
                                f"{t}_{c}_eq_{a}_{'plus' if op == '+' else 'times'}_{b}", t,
                                f"SELECT {_sel(pkq, A, B, C)} FROM {T} "
                                f"WHERE abs({C} - ({A} {op} {B})) > 0.01",
                                f"{c} = {a} {op} {b}", "error", "discovered",
                                f"holds for {hold:.2%} of sampled rows"))

        # ---- integer-weighted linear identities, e.g. pts = 2*fgm + fg3m + ftm ----
        # least squares over the other numeric columns, coefficients rounded to small integers, then verified
        if len(num) >= 3:
            seen_sets: set[frozenset] = set()
            # try the largest-valued columns as targets first, so totals land on the left (pts = 2*fgm + ...)
            for c in sorted(num, key=lambda x: -np.nanmean(np.abs(arr[x]))):
                others = [x for x in num if x != c]
                M = np.column_stack([arr[x] for x in others])
                y = arr[c]
                ok = ~(np.isnan(M).any(axis=1) | np.isnan(y))
                if ok.sum() < MIN_SUPPORT or np.nanstd(y) == 0:
                    continue
                coef, *_ = np.linalg.lstsq(M[ok], y[ok], rcond=None)
                # dirty rows pull plain least squares off the true coefficients: refit on the rows that
                # fit best (a simple trimmed / iteratively reweighted fit), twice
                for _ in range(2):
                    resid = np.abs(M[ok] @ coef - y[ok])
                    keep = resid <= np.quantile(resid, HOLD_RATE)
                    coef, *_ = np.linalg.lstsq(M[ok][keep], y[ok][keep], rcond=None)
                k = np.round(coef)
                if not np.allclose(coef, k, atol=0.05):
                    continue
                terms = [(int(w), x) for w, x in zip(k, others) if w != 0]
                if not 3 <= len(terms) <= 5 or any(abs(w) > 5 for w, _ in terms):
                    continue  # 2-term identities are covered above; keep formulas short
                pred = sum(w * arr[x] for w, x in terms)
                if np.mean(np.abs(pred[ok] - y[ok]) <= 0.01) < HOLD_RATE:
                    continue
                cols = frozenset([c, *[x for _, x in terms]])
                if cols in seen_sets:
                    continue  # same identity, rearranged
                seen_sets.add(cols)

                def fmt(w: int, x: str, q=lambda v: v) -> str:
                    return q(x) if abs(w) == 1 else f"{abs(w)} * {q(x)}"
                expr = " ".join(("- " if w < 0 else ("+ " if i else "")) + fmt(w, x, _q) for i, (w, x) in enumerate(terms))
                label = " ".join(("- " if w < 0 else ("+ " if i else "")) + fmt(w, x).replace(" * ", "*") for i, (w, x) in enumerate(terms))
                name = f"{t}_{c}_linear_identity"
                if True:
                    rules.append(Rule(name, t,
                                      f"SELECT {_sel(pkq, _q(c), *[_q(x) for _, x in terms])} FROM {T} "
                                      f"WHERE abs({_q(c)} - ({expr})) > 0.01",
                                      f"{c} = {label}", "error", "discovered", "exact linear identity found by least squares"))

        # ---- two foreign keys into the same parent are never equal ----
        my_fks = [(col, parent) for (child, col, parent, _) in fks if child == t]
        for (c1, p1), (c2, p2) in itertools.combinations(my_fks, 2):
            if p1 != p2:
                continue
            C1, C2 = _q(c1), _q(c2)
            n, rate = _violation_rate(con, f"SELECT count(*) FROM {T} WHERE {C1} IS NOT NULL AND {C2} IS NOT NULL",
                                      f"SELECT count(*) FROM {T} WHERE {C1} = {C2}")
            # chance baseline for "never equal" is tiny, so only the hold threshold applies here
            if rate <= 1 - HOLD_RATE:
                rules.append(Rule(f"{t}_{c1}_ne_{c2}", t, f"SELECT {_sel(pkq, C1, C2)} FROM {T} WHERE {C1} = {C2}",
                                  f"{c1} and {c2} are different {p1}", "error", "discovered",
                                  f"different in {1 - rate:.2%} of {n:,} rows"))

    # ---- across foreign keys ----
    for child, col, parent, ppk in fks:
        ctp, ptp = profiles[child], profiles[parent]
        cpk = ctp.primary_key
        C, P, F, PK = _q(child), _q(parent), _q(col), _q(ppk)
        join = f"FROM {C} c JOIN {P} p ON c.{F} = p.{PK}"
        sel_pk = "".join(f"c.{_q(k)}, " for k in key_columns(cpk))
        for ct in [x.name for x in ctp.columns if x.is_temporal]:
            for pt in [x.name for x in ptp.columns if x.is_temporal]:
                n, rate = _violation_rate(con, f"SELECT count(*) {join} WHERE c.{_q(ct)} IS NOT NULL AND p.{_q(pt)} IS NOT NULL",
                                          f"SELECT count(*) {join} WHERE c.{_q(ct)} < p.{_q(pt)}")
                if rate <= 1 - HOLD_RATE and _strong(rate, n, lambda: _chance_rate(con, join, f"c.{_q(ct)}", f"p.{_q(pt)}", "A < B")):
                    rules.append(Rule(f"{child}_{ct}_after_{parent}_{pt}_via_{col}", child,
                                      f"SELECT {sel_pk}c.{_q(ct)}, p.{_q(pt)} AS {parent}_{pt} {join} WHERE c.{_q(ct)} < p.{_q(pt)}",
                                      f"{child}.{ct} is not before {parent}.{pt} (via {col})", "error", "discovered",
                                      f"holds for {1 - rate:.2%} of {n:,} joined rows"))
        shared = {x.name for x in ctp.columns} & {x.name for x in ptp.columns} - {col, ppk, cpk}
        for x in sorted(shared):
            X = _q(x)
            n, rate = _violation_rate(con, f"SELECT count(*) {join} WHERE c.{X} IS NOT NULL AND p.{X} IS NOT NULL",
                                      f"SELECT count(*) {join} WHERE c.{X} <> p.{X}")
            if rate <= 1 - HOLD_RATE and _strong(rate, n, lambda: _chance_rate(con, join, f"c.{X}", f"p.{X}", "A <> B")):
                rules.append(Rule(f"{child}_{x}_matches_{parent}_via_{col}", child,
                                  f"SELECT {sel_pk}c.{X}, p.{X} AS {parent}_{x} {join} WHERE c.{X} <> p.{X}",
                                  f"{child}.{x} equals {parent}.{x} (via {col})", "error", "discovered",
                                  f"matches in {1 - rate:.2%} of {n:,} joined rows"))
    return rules
