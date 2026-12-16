"""Constraint discovery: find cross-column and cross-table invariants from the data itself.

Classic data-profiling techniques (order dependencies, arithmetic identities,
inclusion/equality across foreign keys), kept conservative so they rarely fire
on clean data:

  within a table
    order        a <= b      for related numeric columns (shared name stem or both money-like) and timestamps
    arithmetic   c = a + b   and   c = a * b   (checked fast in NumPy over sampled rows, then verified in SQL)
    distinct     a <> b      for two foreign keys into the same parent (e.g. buyer_id vs seller_id)
  across a foreign key child.f -> parent.pk (single-column or composite), and two-step chains
    every column pair, exhaustively (sentinel.links): equality, order (<=, >=), part-of
                 (w * child <= parent), count of children, and sums over differently named columns
  conditional  S = v implies P(y)   (a cancelled order has no ship date; a win has a positive margin)
    sum          SUM(child.y) = w * parent.y for a small integer w (team points = sum of player points;
                 player plus-minus sums to 5x the team margin), allowing the rounding of the k summed values

Every candidate is judged by one test, sentinel.stats.beats_chance: it may break on at most
epsilon = 10% of rows, the share of rows that look random (d = r / c, with c the violation rate
after a random shuffle) must be at most 1/2, and a Chernoff bound on the binomial p-value must
be at most the run's significance level (0.05 / number of pattern tests). The one exception is "two foreign keys differ" (buyer <> seller): random pairs
are almost never equal, so chance can't show it; it comes from the schema (two references to
the same table) and only needs r within epsilon.

Arithmetic identities allow exactly the rounding error the data can have: half the unit the
target column is recorded in (0.005 for cents, 0.5 for integers), found by sentinel.stats.resolution.

Calibration (11 demo and stress datasets, 132 candidates): real rules had d = 0.00-0.50 at
1.2% planted errors. The only coincidental pattern under the epsilon cap (refund <= unit_price,
true only for single-item orders) had d = 0.63-0.96 on every dataset, so 1/2 rejects it
with margin. Real rules at 2.5% errors can reach d = 0.77 and are still missed: from (r, c)
alone they look like that coincidence, and missing a rule is cheaper than inventing one.
"""

from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field

import duckdb
import numpy as np

from sentinel.profile import TableProfile, _q, key_columns
from sentinel.rules import Rule
from sentinel import links, stats
from sentinel.stats import ERROR_TOLERANCE as EPS, beats_chance, resolution, within_tolerance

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
    if n == 0:
        return 0, 1.0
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


def _strong(rate: float, n: int, chance_fn) -> bool:
    """beats_chance, skipping the shuffle query when the pattern already breaks too often."""
    stats.count_test("chance")
    return within_tolerance(rate, n) and beats_chance(rate, n, chance_fn())


def _tol_sql(res: float, col: str) -> str:
    """SQL tolerance: half the recorded unit, plus float noise."""
    return f"({res / 2:.10g} + 1e-9 * abs({col}))"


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
            stats.count_test("chance")  # the reverse check (b <= a) below, counted whether or not it runs
            A, B = _q(a), _q(b)
            n, rate = _violation_rate(con, f"SELECT count(*) FROM {T} WHERE {A} IS NOT NULL AND {B} IS NOT NULL",
                                      f"SELECT count(*) FROM {T} WHERE {A} > {B}{tol}")
            # if b <= a also passes, the columns are (almost always) equal: that's equality, not an order
            if _strong(rate, n, lambda: _chance_rate(con, f"FROM {T}", A, B, f"A > B{tol}")):
                n2, rate2 = _violation_rate(con, f"SELECT count(*) FROM {T} WHERE {A} IS NOT NULL AND {B} IS NOT NULL",
                                            f"SELECT count(*) FROM {T} WHERE {B} > {A}{tol}")
                if _strong(rate2, n2, lambda: _chance_rate(con, f"FROM {T}", B, A, f"A > B{tol}")):
                    continue
                rules.append(Rule(f"{t}_{a}_le_{b}", t, f"SELECT {_sel(pkq, A, B)} FROM {T} WHERE {A} > {B}{tol}",
                                  f"{a} <= {b}", "error", "discovered",
                                  f"holds for {1 - rate:.2%} of {n:,} rows"))

        # ---- arithmetic identities c = a + b, c = a * b (NumPy search, SQL verify) ----
        # Clean rows may differ only by rounding: half the unit c is recorded in. The chance baseline
        # re-pairs c with another row's (a, b) via one fixed random permutation of the sample.
        if len(num) >= 3:
            cols_sql = ", ".join(f"CAST({_q(c)} AS DOUBLE) AS {_q(c)}" for c in num)
            X = con.execute(f"SELECT {cols_sql} FROM {T} USING SAMPLE {SAMPLE_ROWS} ROWS").fetchnumpy()
            arr = {c: np.asarray(X[c], dtype=float) for c in num}
            res = {c: resolution(arr[c]) for c in num}
            perm = np.random.default_rng(0).permutation(len(arr[num[0]]))

            def judge(pred: np.ndarray, y: np.ndarray, rows: np.ndarray, unit: float) -> tuple[bool, float]:
                """(accepted, violation rate) for y = pred on `rows`, via beats_chance against shuffled y."""
                stats.count_test("chance")
                tol = unit / 2 + 1e-9 * np.abs(y)
                if not rows.any():
                    return False, 1.0
                r = 1 - np.mean((np.abs(pred - y) <= tol)[rows])
                if not within_tolerance(r, int(rows.sum())):
                    return False, r
                rows_s = rows & ~np.isnan(y[perm])
                c_ch = 1 - np.mean((np.abs(pred - y[perm]) <= tol[perm])[rows_s]) if rows_s.any() else 0.0
                return beats_chance(r, int(rows.sum()), c_ch), r

            for c in num:
                yc = arr[c]
                if np.nanstd(yc) == 0:
                    continue
                for a, b in itertools.combinations([x for x in num if x != c], 2):
                    for op, f in (("+", np.add), ("*", np.multiply)):
                        pred = f(arr[a], arr[b])
                        ok = ~(np.isnan(pred) | np.isnan(yc))
                        # it must hold on all rows AND where neither operand is neutral (0 for +, 1 for *),
                        # otherwise "c = a + 0" style coincidences would pass
                        neutral = 0.0 if op == "+" else 1.0
                        informative = ok & (arr[a] != neutral) & (arr[b] != neutral)
                        ok_all, r_all = judge(pred, yc, ok, res[c])
                        ok_inf, _ = judge(pred, yc, informative, res[c])
                        if ok_all and ok_inf:
                            A, B, C = _q(a), _q(b), _q(c)
                            rules.append(Rule(
                                f"{t}_{c}_eq_{a}_{'plus' if op == '+' else 'times'}_{b}", t,
                                f"SELECT {_sel(pkq, A, B, C)} FROM {T} "
                                f"WHERE abs({C} - ({A} {op} {B})) > {_tol_sql(res[c], C)}",
                                f"{c} = {a} {op} {b}", "error", "discovered",
                                f"holds for {1 - r_all:.2%} of sampled rows (within ±{res[c] / 2:g})"))

        # ---- integer-weighted linear identities, e.g. pts = 2*fgm + fg3m + ftm ----
        # Search: least squares over the other numeric columns, coefficients rounded to small integers.
        # (The search limits, |w| <= 5 and 3-5 terms, only bound what is tried; acceptance is judge().)
        if len(num) >= 3:
            seen_sets: set[frozenset] = set()
            # try the largest-valued columns as targets first, so totals land on the left (pts = 2*fgm + ...)
            for c in sorted(num, key=lambda x: -np.nanmean(np.abs(arr[x]))):
                others = [x for x in num if x != c]
                M = np.column_stack([arr[x] for x in others])
                y = arr[c]
                ok = ~(np.isnan(M).any(axis=1) | np.isnan(y))
                if ok.sum() < len(others) + 1 or np.nanstd(y) == 0:
                    continue  # fewer rows than unknowns: least squares is underdetermined
                coef, *_ = np.linalg.lstsq(M[ok], y[ok], rcond=None)
                # up to epsilon of rows may be dirty and pull plain least squares off the true coefficients:
                # refit on the 1 - epsilon best-fitting rows (a trimmed fit), twice
                for _ in range(2):
                    resid = np.abs(M[ok] @ coef - y[ok])
                    keep = resid <= np.quantile(resid, 1 - EPS)
                    coef, *_ = np.linalg.lstsq(M[ok][keep], y[ok][keep], rcond=None)
                k = np.round(coef)
                if not np.allclose(coef, k, atol=0.05):
                    continue
                terms = [(int(w), x) for w, x in zip(k, others) if w != 0]
                if not 3 <= len(terms) <= 5 or any(abs(w) > 5 for w, _ in terms):
                    continue  # 2-term identities are covered above; keep formulas short
                pred = sum(w * arr[x] for w, x in terms)
                accepted, r_lin = judge(pred, y, ok, res[c])
                if not accepted:
                    continue
                cols = frozenset([c, *[x for _, x in terms]])
                if cols in seen_sets:
                    continue  # same identity, rearranged
                seen_sets.add(cols)

                def fmt(w: int, x: str, q=lambda v: v) -> str:
                    return q(x) if abs(w) == 1 else f"{abs(w)} * {q(x)}"
                expr = " ".join(("- " if w < 0 else ("+ " if i else "")) + fmt(w, x, _q) for i, (w, x) in enumerate(terms))
                label = " ".join(("- " if w < 0 else ("+ " if i else "")) + fmt(w, x).replace(" * ", "*") for i, (w, x) in enumerate(terms))
                rules.append(Rule(f"{t}_{c}_linear_identity", t,
                                  f"SELECT {_sel(pkq, _q(c), *[_q(x) for _, x in terms])} FROM {T} "
                                  f"WHERE abs({_q(c)} - ({expr})) > {_tol_sql(res[c], _q(c))}",
                                  f"{c} = {label}", "error", "discovered",
                                  f"exact linear identity found by least squares; holds for {1 - r_lin:.2%} of sampled rows"))

        # ---- conditional rules: S = v implies P(y) (a single-row denial constraint with a constant) ----
        rules += _conditional_rules(con, t, tp)

        # ---- two foreign keys into the same parent are never equal ----
        my_fks = [(col, parent) for (child, col, parent, _) in fks if child == t]
        for (c1, p1), (c2, p2) in itertools.combinations(my_fks, 2):
            if p1 != p2:
                continue
            C1, C2 = _q(c1), _q(c2)
            n, rate = _violation_rate(con, f"SELECT count(*) FROM {T} WHERE {C1} IS NOT NULL AND {C2} IS NOT NULL",
                                      f"SELECT count(*) FROM {T} WHERE {C1} = {C2}")
            # chance baseline for "never equal" is tiny, so only the hold threshold applies here
            if within_tolerance(rate, n):
                rules.append(Rule(f"{t}_{c1}_ne_{c2}", t, f"SELECT {_sel(pkq, C1, C2)} FROM {T} WHERE {C1} = {C2}",
                                  f"{c1} and {c2} are different {p1}", "error", "discovered",
                                  f"different in {1 - rate:.2%} of {n:,} rows"))

    # ---- sums over a link: SUM(child.y) = w * parent.y ----
    composite = _composite_links(con, profiles)
    # composite foreign keys: every child key combination must exist in the parent (orphan check)
    for child, ccols, parent, pcols in composite:
        cpk = key_columns(profiles[child].primary_key)
        on = " AND ".join(f"p.{_q(b)} = c.{_q(a)}" for a, b in zip(ccols, pcols))
        sel = ", ".join(f"c.{_q(k)}" for k in dict.fromkeys(cpk + ccols))
        rules.append(Rule(f"{child}_{'_'.join(ccols)}_fk_{parent}", child,
                          f"SELECT {sel} FROM {_q(child)} c WHERE " + " AND ".join(f"c.{_q(a)} IS NOT NULL" for a in ccols)
                          + f" AND NOT EXISTS (SELECT 1 FROM {_q(parent)} p WHERE {on})",
                          f"({', '.join(ccols)}) references {parent}", "error", "discovered",
                          "composite foreign key: (nearly) every combination exists in the parent"))
    # every column pair across every link (and two-step chain): equality, order, part-of, count, sum
    rules += links.discover_links(con, profiles, fks, composite)

    links_ = [(child, [col], parent, [ppk]) for child, col, parent, ppk in fks] + composite
    for child, ccols, parent, pcols in links_:
        ctp, ptp = profiles[child], profiles[parent]
        shared = [x for x in _numeric_cols(ptp) if x in set(_numeric_cols(ctp)) and x not in ccols + pcols]
        if not shared:
            continue
        C, P = _q(child), _q(parent)
        on = " AND ".join(f"c.{_q(a)} = p.{_q(b)}" for a, b in zip(ccols, pcols))
        keys = ", ".join(f"p.{_q(k)}" for k in key_columns(ptp.primary_key)) or ", ".join(f"p.{_q(b)}" for b in pcols)
        for y in shared:
            stats.count_test("chance", 4)  # up to four forms are tried below: exact, <=, >=, rounded
            Y = _q(y)
            df = con.execute(f"SELECT p.{Y} AS x, sum(c.{Y}) AS s, count(c.{Y}) AS k FROM {P} p JOIN {C} c ON {on} "
                             f"WHERE p.{Y} IS NOT NULL GROUP BY {keys}, p.{Y}").fetchnumpy()
            x, sm, k = (np.asarray(df[v], dtype=float) for v in ("x", "s", "k"))
            if len(x) == 0 or not (x != 0).any():
                continue
            w = float(np.round(np.median(sm[x != 0] / x[x != 0])))
            if not 1 <= abs(w) <= 5:
                continue  # small integer weights only, as for linear identities (e.g. plus-minus: 5 players on court)
            n = len(x)
            perm = np.random.default_rng(0).permutation(n)
            resid = w * x - sm                       # parent side minus the children's sum
            noise = 1e-9 * np.abs(sm)

            def accept(bad: np.ndarray, bad_shuffled: np.ndarray) -> tuple[bool, float]:
                r = float(np.mean(bad))
                return (within_tolerance(r, n) and beats_chance(r, n, float(np.mean(bad_shuffled)))), r

            # Try the strictest form first and keep the first that passes the same tests as every other pattern:
            # 1. exact (points, steals, plus-minus)  2. one-sided, when the parent holds something the children
            # don't (team turnovers no player is charged with)  3. equal within the rounding of the k summed
            # values, each off by at most half its recorded unit (rounded player minutes)
            form, (ok, r) = "exact", accept(np.abs(resid) > noise, np.abs(w * x[perm] - sm) > noise)
            for sign, name in ((1, "le"), (-1, "ge")):
                if not ok:
                    form, (ok, r) = name, accept(sign * resid < -noise, sign * (w * x[perm] - sm) < -noise)
            if not ok:
                child_vals = con.execute(f"SELECT CAST({Y} AS DOUBLE) FROM {C} USING SAMPLE {SAMPLE_ROWS} ROWS").fetchnumpy()
                unit = resolution(np.asarray(next(iter(child_vals.values())), dtype=float))
                tol = k * unit / 2 + noise
                form, (ok, r) = "rounded", accept(np.abs(resid) > tol, np.abs(w * x[perm] - sm) > tol)
            if not ok:
                continue
            wtxt = "" if w == 1 else f"{w:g} * "
            if form == "exact":
                cond, rel = f"abs(sum(c.{Y}) - {w:g} * p.{Y}) > 1e-9 * abs(sum(c.{Y}))", "="
            elif form == "le":
                cond, rel = f"sum(c.{Y}) > {w:g} * p.{Y} + 1e-9 * abs(sum(c.{Y}))", "<="
            elif form == "ge":
                cond, rel = f"sum(c.{Y}) < {w:g} * p.{Y} - 1e-9 * abs(sum(c.{Y}))", ">="
            else:
                cond, rel = f"abs(sum(c.{Y}) - {w:g} * p.{Y}) > count(c.{Y}) * {unit / 2:.10g} + 1e-9 * abs(sum(c.{Y}))", "= (within rounding)"
            rules.append(Rule(
                f"{parent}_{y}_{'le' if form == 'le' else 'ge' if form == 'ge' else 'eq'}_sum_of_{child}", parent,
                f"SELECT {keys}, p.{Y} AS {parent}_{y}, sum(c.{Y}) AS sum_{child}_{y} FROM {P} p JOIN {C} c ON {on} "
                f"GROUP BY {keys}, p.{Y} HAVING {cond}",
                f"sum of {child}.{y} {rel} {wtxt}{parent}.{y} (via {' + '.join(ccols)})", "error", "discovered",
                f"{form} sum; holds for {1 - r:.2%} of {n:,} {parent} rows"))
    return rules


def _composite_links(con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile]) -> list[tuple]:
    """(child, cols, parent, cols) where the child holds all columns of a parent's composite key,
    and (nearly) every child key combination exists in the parent (same epsilon test as foreign keys)."""
    out = []
    for parent, ptp in profiles.items():
        pk = key_columns(ptp.primary_key)
        if len(pk) < 2:
            continue
        for child, ctp in profiles.items():
            names = {c.name for c in ctp.columns}
            if child == parent or not set(pk) <= names:
                continue
            on = " AND ".join(f"c.{_q(k)} = p.{_q(k)}" for k in pk)
            n, found = con.execute(
                f"SELECT count(*), count(*) FILTER (WHERE EXISTS (SELECT 1 FROM {_q(parent)} p WHERE {on})) "
                f"FROM {_q(child)} c WHERE " + " AND ".join(f"c.{_q(k)} IS NOT NULL" for k in pk)).fetchone()
            if n and within_tolerance(1 - found / n, n):
                out.append((child, pk, parent, pk))
    return out


def _conditional_rules(con: duckdb.DuckDBPyConnection, t: str, tp: TableProfile) -> list[Rule]:
    """Rules of the form "when S = v, then P(y)", e.g. a cancelled order has no ship date.

    As a denial constraint: for all rows, NOT (S = v AND NOT P(y)), with S a categorical column, v one of
    its values, and P one of: y IS NULL, y IS NOT NULL, y = 0, y > 0, y < 0. The pattern must be specific
    to v: judged by the same test as every other pattern, with the chance baseline c = how often P fails on
    rows where S is NOT v. If P holds everywhere (c near 0) it isn't conditional (a global rule covers it).
    """
    out: list[Rule] = []
    pk = key_columns(tp.primary_key)
    T = _q(t)
    sel_pk = ", ".join(_q(k) for k in pk)
    cats = [c for c in tp.columns if c.name not in pk and 1 < c.distinct <= 20 and c.null_rate == 0
            and (c.is_text or c.dtype.upper().startswith("BOOL"))]
    for s_col in cats:
        S = _q(s_col.name)
        values = [v for v, n in con.execute(f"SELECT {S}, count(*) FROM {T} GROUP BY 1").fetchall()]
        for y in tp.columns:
            if y.name in pk or y.name == s_col.name:
                continue
            Y = _q(y.name)
            props = [("is null", f"{Y} IS NULL"), ("is not null", f"{Y} IS NOT NULL")]
            if y.is_numeric:
                props += [("= 0", f"{Y} = 0"), ("> 0", f"{Y} > 0"), ("< 0", f"{Y} < 0")]
            for label, P in props:
                # per value of S: rows, and how many fail P; computed for all values in one query
                rows = con.execute(f"SELECT {S}, count(*), count(*) FILTER (WHERE NOT coalesce({P}, FALSE)) "
                                   f"FROM {T} GROUP BY 1").fetchall()
                total_n = sum(r[1] for r in rows)
                total_bad = sum(r[2] for r in rows)
                for v, n_v, bad_v in rows:
                    stats.count_test("chance")
                    n_rest, bad_rest = total_n - n_v, total_bad - bad_v
                    if n_v == 0 or n_rest == 0:
                        continue
                    r, c = bad_v / n_v, bad_rest / n_rest
                    if not (within_tolerance(r, n_v) and beats_chance(r, n_v, c)):
                        continue
                    lit = "'" + str(v).replace("'", "''") + "'" if isinstance(v, str) else str(v).upper()
                    # errors are scattered at random; if the rows breaking the rule pile up in one category of
                    # another column, they follow a reason (dorm empty for Teachers College students) and the
                    # "rule" is a side effect of that structure, not a data invariant
                    others = [g.name for g in cats if g.name != s_col.name]
                    if bad_v and _depends(con, T, f"{S} = {lit}", f"NOT coalesce({P}, FALSE)", others):
                        continue
                    out.append(Rule(
                        conditional_name(t, s_col.name, v, y.name, label), t,
                        f"SELECT {sel_pk}, {S}, {Y} FROM {T} WHERE {S} = {lit} AND NOT coalesce({P}, FALSE)",
                        f"when {s_col.name} = {v}, {y.name} {label}", "error", "discovered",
                        f"holds for {1 - r:.2%} of {n_v:,} rows with {s_col.name} = {v}, vs {1 - c:.2%} elsewhere"))
    return out


def _depends(con: duckdb.DuckDBPyConnection, T: str, where: str, bad: str, cats: list[str]) -> bool:
    """Do the rows matching `bad` (within `where`) depend on another categorical column?

    Under independence, the bad rows in a category with n_g rows follow Binomial(n_g, p), p = the overall
    bad rate. A category significantly off (Chernoff bound, Bonferroni over every category cell tested,
    at the run's tolerance level) means the bad rows follow that column.
    """
    if not cats:
        return False
    n, k = con.execute(f"SELECT count(*), count(*) FILTER (WHERE {bad}) FROM {T} WHERE {where}").fetchone()
    if not n or not k:
        return False
    p = k / n
    cells = []
    for g in cats:
        cells += con.execute(f"SELECT count(*), count(*) FILTER (WHERE {bad}) FROM {T} WHERE {where} GROUP BY {_q(g)}").fetchall()
    m = max(len(cells), 1)
    for n_g, k_g in cells:
        if n_g:
            q = k_g / n_g
            pv = stats.p_below(q, n_g, p) if q < p else stats.p_above(q, n_g, p)
            if pv * m <= stats.TOL_ALPHA:
                return True
    return False


# ---------------------------------------------------------------------------
# Conditional rules proposed from outside the search (the Gemini rule author)
# ---------------------------------------------------------------------------
# A conditional rule names its parts (condition column, value, target column, property), so the code
# knows what the chance baseline is: how often the property fails on rows with a DIFFERENT value of
# the condition column. That lets an agent's rule face exactly the tests a discovered rule faces,
# instead of only the error tolerance that is all free-form SQL allows.

CONDITIONAL_PROPS = {"is null": "{Y} IS NULL", "is not null": "{Y} IS NOT NULL",
                     "= 0": "{Y} = 0", "> 0": "{Y} > 0", "< 0": "{Y} < 0"}
NUMERIC_PROPS = {"= 0", "> 0", "< 0"}


def conditional_name(t: str, s: str, v, y: str, label: str) -> str:
    """The rule name discovery gives "when s = v, y label", so an agent can't save a duplicate under another name."""
    return (f"{t}_{s}_{re.sub(r'[^a-z0-9]+', '_', str(v).lower())}_implies_{y}_"
            f"{label.replace(' ', '_').replace('>', 'pos').replace('<', 'neg').replace('=', 'zero')}")


@dataclass
class ConditionalTest:
    ok: bool
    reason: str = ""
    rule: Rule | None = None
    rate: float = 0.0          # r: share of rows with s = v that break the property
    chance_rate: float = 0.0   # c: share of the other rows that break it
    rows: int = 0              # rows with s = v
    violations: int = 0
    sample: list = field(default_factory=list)


def judge_conditional(con: duckdb.DuckDBPyConnection, tp: TableProfile, s: str, value, y: str, prop: str,
                      alpha: float | None = None, source: str = "agent") -> ConditionalTest:
    """Hold "when s = value, y prop" to the full discovery standard.

    Passes only if (1) the rows with s = value break it within epsilon, (2) it is specific to that value
    (d = r / c <= 1/2, with c the break rate on the other rows), (3) a Chernoff bound puts the chance of
    so few breaks, if the property were no more likely here than elsewhere, at or below `alpha`, and
    (4) the breaking rows are scattered rather than following another categorical column.
    `alpha` is the caller's per-test level (an agent session passes sentinel.stats.spending_alpha(i)).
    """
    t, pk = tp.name, key_columns(tp.primary_key)
    cols = {c.name: c for c in tp.columns}
    for col in (s, y):
        if col not in cols:
            return ConditionalTest(False, f"{t} has no column {col}")
    if s == y or s in pk or y in pk:
        return ConditionalTest(False, "the condition and target must be two different non-key columns")
    if prop not in CONDITIONAL_PROPS:
        return ConditionalTest(False, f"property must be one of: {', '.join(CONDITIONAL_PROPS)}")
    if prop in NUMERIC_PROPS and not cols[y].is_numeric:
        return ConditionalTest(False, f"'{prop}' needs a numeric target column; {y} is {cols[y].dtype}")
    T, S, Y = _q(t), _q(s), _q(y)
    P = CONDITIONAL_PROPS[prop].format(Y=Y)
    cond = f"CAST({S} AS VARCHAR) = '{str(value).replace(chr(39), chr(39) * 2)}'"
    bad = f"NOT coalesce({P}, FALSE)"
    n_v, bad_v, n_all, bad_all = con.execute(
        f"SELECT count(*) FILTER (WHERE {cond}), count(*) FILTER (WHERE {cond} AND {bad}), "
        f"count(*) FILTER (WHERE {S} IS NOT NULL), count(*) FILTER (WHERE {S} IS NOT NULL AND {bad}) FROM {T}").fetchone()
    n_rest, bad_rest = n_all - n_v, bad_all - bad_v
    if not n_v:
        return ConditionalTest(False, f"no rows have {s} = {value}")
    if not n_rest:
        return ConditionalTest(False, f"every row has {s} = {value}, so the rule is not conditional")
    r, c = bad_v / n_v, bad_rest / n_rest
    out = ConditionalTest(False, "", None, r, c, n_v, bad_v)
    if not within_tolerance(r, n_v, alpha):
        out.reason = (f"{r:.1%} of rows with {s} = {value} break it, significantly more than the "
                      f"{EPS:.0%} a rule may flag; too strict or wrong")
    elif c == 0:
        out.reason = (f"{y} {prop} holds on every other row too, so it is not specific to {s} = {value}; "
                      "a table-wide rule covers it")
    elif r / c > stats.MAX_RANDOM_SHARE:
        out.reason = (f"breaks on {r:.1%} of rows with {s} = {value} vs {c:.1%} of other rows (d = {r / c:.2f} > 1/2): "
                      "not much better than chance, likely a coincidence")
    elif stats.p_below(r, n_v, c) > (stats.ALPHA if alpha is None else alpha):
        out.reason = (f"not enough evidence: with only {n_v} rows, {bad_v} breaks could happen by chance "
                      f"(Chernoff bound {stats.p_below(r, n_v, c):.2g})")
    elif bad_v and _depends(con, T, cond, bad, [g.name for g in tp.columns if g.name not in pk and g.name != s
                                                and 1 < g.distinct <= 20 and g.null_rate == 0
                                                and (g.is_text or g.dtype.upper().startswith("BOOL"))]):
        out.reason = ("the rows breaking it cluster in one category of another column, so they likely follow a "
                      "legitimate reason rather than being errors")
    else:
        sel = ", ".join(dict.fromkeys([*(_q(k) for k in pk), S, Y]))
        out.ok = True
        out.rule = Rule(conditional_name(t, s, value, y, prop), t,
                        f"SELECT {sel} FROM {T} WHERE {cond} AND {bad}",
                        f"when {s} = {value}, {y} {prop}", "error", source,
                        f"holds for {1 - r:.2%} of {n_v:,} rows with {s} = {value}, vs {1 - c:.2%} elsewhere")
    if bad_v:
        sel = ", ".join(dict.fromkeys([*(_q(k) for k in pk), S, Y]))
        out.sample = con.execute(f"SELECT {sel} FROM {T} WHERE {cond} AND {bad} LIMIT 5").df().astype(str).to_dict("records")
    return out
