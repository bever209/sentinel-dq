"""Deterministic rule proposals from column profiles (no LLM needed).

These catch what one column's statistics reveal. Cross-column and cross-table
business logic is left to the Gemini rule-author agent (sentinel.agent).
"""

from __future__ import annotations

import math
import re

import numpy as np

import duckdb

from sentinel.profile import EMAIL_RE, TableProfile, _q, key_columns
from sentinel.rules import Rule
from sentinel import stats
from sentinel.stats import ERROR_TOLERANCE, MAD_TO_SIGMA, outlier_z, p_below, within_tolerance

# Every "almost all rows" threshold is the same epsilon (sentinel.stats.ERROR_TOLERANCE = 10%, a validated baseline),
# tested with sentinel.stats.within_tolerance: a rule is proposed unless its exception rate is
# significantly above epsilon, whether it checks nulls, signs, formats, keys or typos.
ACCEPTED_GAP = 4.0           # effect size: a typo is at least 4x rarer than the rarest real value (see _accepted_values)
CATEGORICAL_MIN_PER_VALUE = 20  # a column is categorical if each value appears 20+ times on average (distinct_ratio < 1/20)
SIGNED_HINT = re.compile(r"(delta|diff|change|margin|balance|net|lat|lon|offset|score|plus_minus)", re.I)


def _accepted_values(counts: list[tuple]) -> list:
    """Split a value histogram (sorted by count, descending) into real values and typos.

    Real values are the head of the distribution; typos are a thin tail. Cut at the LARGEST
    drop between consecutive counts, and only if
      - the tail below it is within epsilon (10%) of rows, like every other rule;
      - the drop is big (>= ACCEPTED_GAP x), so a skewed but legitimate value (e.g. 'completed'
        4x more common than 'shipped') is not mistaken for a typo;
      - the drop is not luck: if the head's smallest count m and the tail's largest count t
        came from equally common values, t ~ Binomial(m + t, 1/2); P(X <= t) must be <= ALPHA (sentinel.stats).
        So 20 vs 5 (4x, p ~ 0.008) is not enough evidence, while 232 vs 6 is.
    Values that are only a case/whitespace variant of a kept value (COMPLETE vs completed) are typos.
    """
    total = sum(n for _, n in counts)
    keep = [v for v, _ in counts]
    if len(counts) > 1:
        stats.count_test("chance")  # a found gap invents a typo rule, so it is in the chance family
        ratios = [counts[i - 1][1] / counts[i][1] for i in range(1, len(counts))]
        cut = max(range(len(ratios)), key=lambda i: ratios[i]) + 1
        tail = sum(n for _, n in counts[cut:])
        m, t = counts[cut - 1][1], counts[cut][1]
        if ratios[cut - 1] >= ACCEPTED_GAP and within_tolerance(tail / total, total) \
                and p_below(t / (m + t), m + t, 0.5) <= stats.ALPHA:
            # A typo breaks the format; a new valid value keeps it. If every common value is a code with
            # one exact format that contains digits (seasons like 2024-25, years, versions), a rare value
            # in that same format is a new value (the in-progress season), not a typo.
            shapes = {_shape(v) for v in keep[:cut]}
            fmt = next(iter(shapes)) if len(shapes) == 1 else None
            keep = keep[:cut] + [v for v in keep[cut:] if fmt and "9" in fmt and _shape(v) == fmt]
    norm = {}
    for v in keep:  # keep the most frequent spelling of each case-folded value
        norm.setdefault(str(v).strip().lower(), v)
    return list(norm.values())


# Placeholders that stand in for "missing" (compared lower-cased and trimmed). A rule is proposed only
# for placeholders that actually occur, and only when they are rare (within epsilon).
PLACEHOLDER_TEXT = ("", "n/a", "na", "null", "none", "nil", "nan", "-", "--", "?", "missing", "tbd", "unknown")
PLACEHOLDER_NUM = (-999999, -99999, -9999, -999, -99, 999, 9999, 99999, 999999)
PLACEHOLDER_DATES = ("1900-01-01", "1970-01-01", "9999-12-31")
KEY_HINT = re.compile(r"(email|user_?name|handle|login|sku|slug|serial|uuid|guid|phone|code)$", re.I)
RANGE_HINTS = [  # (name pattern, low, high): bounded quantities whose limits come from what the number means
    (re.compile(r"(pct|percent|percentage)$", re.I), 0, 100),
    (re.compile(r"(rate|ratio|share|fraction|prob|probability)$", re.I), 0, 1),
    (re.compile(r"(^|_)age$", re.I), 0, 130),
]


def _regex(shape: str) -> str:
    """The exact format a shape describes, as a regular expression ('999-99' -> '[0-9]{3}\\-[0-9]{2}')."""
    out, i = [], 0
    while i < len(shape):
        j = i
        while j < len(shape) and shape[j] == shape[i]:
            j += 1
        ch, n = shape[i], j - i
        cls = {"9": "[0-9]", "a": "[a-z]", "A": "[A-Z]"}.get(ch, re.escape(ch))
        out.append(cls + (f"{{{n}}}" if n > 1 else ""))
        i = j
    return "".join(out)


def _null_depends_on_category(con, table: str, col: str, cats: list[str], n_rows: int, nulls: int) -> str | None:
    """Is a column's missingness tied to another column? Returns that column's name, or None.

    Random errors are spread evenly; a field that is legitimately empty for some kinds of rows
    (no ship date on pending orders) is not. Under independence, the nulls in a category with n_g rows
    follow Binomial(n_g, p), p = the overall null rate. A category whose null rate is significantly off
    (Chernoff bound, Bonferroni over the categories tested, at the run's level) means the nulls depend on it.
    """
    if not nulls or not cats:
        return None
    p = nulls / n_rows
    for g in cats:
        rows = con.execute(f"SELECT count(*), count(*) - count({_q(col)}) FROM {_q(table)} GROUP BY {_q(g)}").fetchall()
        m = len(rows)
        for n_g, k_g in rows:
            if not n_g:
                continue
            q = k_g / n_g
            pv = p_below(q, n_g, p) if q < p else stats.p_above(q, n_g, p)
            if pv * m * len(cats) <= stats.TOL_ALPHA:
                return g
    return None


def _shape(v) -> str:
    """The format of a value: digits -> 9, lower-case letters -> a, upper-case -> A ('2024-25' -> '9999-99')."""
    return re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"[0-9]", "9", str(v))))


def _family(dtype: str) -> str:
    d = dtype.upper()
    if d.startswith(("INT", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "UBIGINT", "UINTEGER", "DECIMAL", "DOUBLE", "FLOAT")):
        return "number"
    return "text" if d.startswith("VARCHAR") else d


def _select(pk: str | None, *cols: str) -> str:
    cols = [c for c in dict.fromkeys(tuple(key_columns(pk)) + cols) if c]
    return ", ".join(_q(c) for c in cols) if cols else "*"


def propose(con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile],
            now_sql: str = "current_timestamp") -> list[Rule]:
    rules: list[Rule] = []
    pks = {t: p.primary_key for t, p in profiles.items()}

    for t, tp in profiles.items():
        pk, T = tp.primary_key, _q(t)
        if pk:
            keys = ", ".join(_q(k) for k in key_columns(pk))
            label = " + ".join(key_columns(pk))
            rules.append(Rule(f"{t}_{pk.replace('+', '_')}_unique", t,
                              f"SELECT {keys}, count(*) AS n FROM {T} GROUP BY ALL HAVING count(*) > 1",
                              f"{label} is unique", "error", rationale="primary key" if "+" not in pk else "composite primary key"))
        cats = [x.name for x in tp.columns if x.name not in key_columns(pk) and 1 < x.distinct <= 20
                and x.null_rate == 0 and (x.is_text or x.dtype.upper().startswith("BOOL"))]
        for c in tp.columns:
            C = _q(c.name)
            dep = _null_depends_on_category(con, t, c.name, [g for g in cats if g != c.name], c.rows, c.nulls) \
                if within_tolerance(c.null_rate, c.rows) and c.nulls > 0 else None
            if dep:
                pass  # empty only for some kinds of rows: optional by design, not a data error
            elif within_tolerance(c.null_rate, c.rows) and (c.nulls > 0 or c.name in key_columns(pk) or c.name.endswith("_id")):
                rules.append(Rule(f"{t}_{c.name}_not_null", t, f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NULL",
                                  f"{c.name} is never null", "error",
                                  rationale=f"null in only {c.null_rate:.2%} of rows"))
            if c.is_numeric and c.negative_rate is not None and within_tolerance(c.negative_rate, c.rows - c.nulls) \
                    and not SIGNED_HINT.search(c.name) and not c.name.endswith("_id"):
                rules.append(Rule(f"{t}_{c.name}_non_negative", t, f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} < 0",
                                  f"{c.name} is never negative", "error",
                                  rationale=f"negative in only {c.negative_rate:.2%} of rows"))
            # outliers on a log scale with a robust (median / MAD) spread: the cutoff z is set so that
            # n clean values would raise at most 0.05 false warnings in expectation (z = Phi^-1(1 - 0.05/n))
            if c.is_numeric and c.log_mad and c.positive and c.name not in key_columns(pk) and not c.name.endswith("_id"):
                # upper tail only: on real data (NBA minutes, steals) the low tail of counts near zero is far from
                # log-normal, and a low-side test raised thousands of false warnings (players with 1-2 minutes)
                z = outlier_z(c.positive)
                cut = math.exp(c.log_median + z * MAD_TO_SIGMA * c.log_mad)
                rules.append(Rule(f"{t}_{c.name}_extreme", t, f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} > {cut:.6g}",
                                  f"{c.name} is not above {cut:.4g}", "warn",
                                  rationale=f"{z:.1f} robust standard deviations above the median on a log scale"))
            if c.is_text and c.email_like_rate and within_tolerance(1 - c.email_like_rate, c.rows - c.nulls):
                rules.append(Rule(f"{t}_{c.name}_email_format", t,
                                  f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NOT NULL AND NOT regexp_matches({C}, '{EMAIL_RE}')",
                                  f"{c.name} is a valid email address", "error",
                                  rationale=f"{c.email_like_rate:.1%} of values look like emails"))
            if c.is_text and 1 < c.distinct <= 20 and c.distinct_ratio < 1 / CATEGORICAL_MIN_PER_VALUE:
                counts = sorted(con.execute(f"SELECT {C}, count(*) FROM {T} WHERE {C} IS NOT NULL GROUP BY 1").fetchall(),
                                key=lambda x: -x[1])
                accepted = _accepted_values(counts)
                if accepted and len(accepted) < len(counts):
                    vals = ", ".join("'" + str(v).replace("'", "''") + "'" for v in sorted(accepted))
                    rules.append(Rule(f"{t}_{c.name}_accepted_values", t,
                                      f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NOT NULL AND {C} NOT IN ({vals})",
                                      f"{c.name} is one of: {', '.join(map(str, sorted(accepted)))}", "error",
                                      rationale="rare values, or case/spacing variants of common ones"))
            if c.is_temporal:
                rules.append(Rule(f"{t}_{c.name}_not_future", t, f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} > {now_sql}",
                                  f"{c.name} is not in the future", "error", rationale="timestamp column"))
            # foreign keys: *_id columns whose values (almost) all exist in another table's primary key.
            # Integer id ranges overlap a lot, so prefer a name match, else the smallest containing table.
            if c.name.endswith("_id") and c.name != pk:  # (columns of a composite key can still be FKs)
                cands = []
                for t2, pk2 in pks.items():
                    if t2 == t or not pk2 or "+" in pk2:
                        continue
                    if _family(profiles[t2].col(pk2).dtype) != _family(c.dtype):
                        continue  # only compare type-compatible keys
                    contained, size = con.execute(
                        f"SELECT avg(CASE WHEN {C} IN (SELECT {_q(pk2)} FROM {_q(t2)}) THEN 1.0 ELSE 0.0 END), "
                        f"(SELECT count(DISTINCT {_q(pk2)}) FROM {_q(t2)}) FROM {T} WHERE {C} IS NOT NULL").fetchone()
                    if within_tolerance(1 - (contained or 0), c.rows - c.nulls):
                        cands.append((c.name != pk2, size, t2, pk2, contained))
                if cands:
                    _, _, t2, pk2, contained = min(cands)
                    rules.append(Rule(f"{t}_{c.name}_fk_{t2}", t,
                                      f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NOT NULL "
                                      f"AND {C} NOT IN (SELECT {_q(pk2)} FROM {_q(t2)})",
                                      f"{c.name} references {t2}.{pk2}", "error",
                                      rationale=f"{contained:.1%} of values found in {t2}.{pk2}"))
            rules += _more_rules(con, t, tp, c)
        rules += _table_rules(con, t, tp)
    return rules


def _more_rules(con: duckdb.DuckDBPyConnection, t: str, tp: TableProfile, c) -> list[Rule]:
    """Format, placeholder, whole-number, natural-key, range, whitespace and low-outlier recipes.

    Each is proposed only when the data supports it with the same tolerance test as every other rule
    (exceptions not significantly above epsilon) and, for placeholders, only when they actually occur.
    """
    out: list[Rule] = []
    pk, T, C = tp.primary_key, _q(t), _q(c.name)
    n = c.rows - c.nulls
    if n == 0 or c.name in key_columns(pk):
        return out

    if c.is_text:
        vals = con.execute(f"SELECT {C} AS v, count(*) AS k FROM {T} WHERE {C} IS NOT NULL GROUP BY 1").fetchall()
        # format: one exact format containing digits covers (almost) every value, e.g. phone 999-999-9999
        if not c.email_like_rate or c.email_like_rate < 0.5:
            shapes: dict[str, int] = {}
            for v, k in vals:
                shapes[_shape(v)] = shapes.get(_shape(v), 0) + k
            top, k_top = max(shapes.items(), key=lambda x: x[1]) if shapes else ("", 0)
            if "9" in top and len(top) >= 3 and c.distinct > 20 and k_top < n and within_tolerance(1 - k_top / n, n):
                out.append(Rule(f"{t}_{c.name}_format", t,
                                f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NOT NULL AND NOT regexp_full_match({C}, '{_regex(top)}')",
                                f"{c.name} has the format {top}", "error",
                                rationale=f"{k_top / n:.1%} of values have this format (9 = digit, a/A = letter)"))
        # disguised missing values
        found = [v for v, k in vals if str(v).strip().lower() in PLACEHOLDER_TEXT]
        k_ph = sum(k for v, k in vals if v in found)
        if found and within_tolerance(k_ph / n, n):
            lits = ", ".join("'" + str(v).replace("'", "''") + "'" for v in found)
            out.append(Rule(f"{t}_{c.name}_no_placeholder", t,
                            f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IN ({lits})",
                            f"{c.name} has no placeholder for a missing value", "error",
                            rationale=f"{k_ph} value(s) like {found[0]!r} stand in for missing data"))
        # leading / trailing spaces
        k_sp = sum(k for v, k in vals if str(v) != str(v).strip() and str(v).strip())
        if 0 < k_sp and within_tolerance(k_sp / n, n):
            out.append(Rule(f"{t}_{c.name}_trimmed", t,
                            f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} <> trim({C}) AND trim({C}) <> ''",
                            f"{c.name} has no leading or trailing spaces", "warn",
                            rationale=f"{k_sp} value(s) have stray spaces"))

    if c.is_temporal:
        k_d = con.execute(f"SELECT count(*) FROM {T} WHERE CAST({C} AS DATE) IN ({', '.join(f'DATE {chr(39)}{d}{chr(39)}' for d in PLACEHOLDER_DATES)})").fetchone()[0]
        if k_d and within_tolerance(k_d / n, n):
            out.append(Rule(f"{t}_{c.name}_no_placeholder_date", t,
                            f"SELECT {_select(pk, c.name)} FROM {T} WHERE CAST({C} AS DATE) IN "
                            f"({', '.join(f'DATE {chr(39)}{d}{chr(39)}' for d in PLACEHOLDER_DATES)})",
                            f"{c.name} is not a placeholder date ({', '.join(PLACEHOLDER_DATES)})", "error",
                            rationale=f"{k_d} row(s) use a placeholder date"))

    if c.is_numeric and not c.name.endswith("_id"):
        # numeric placeholders: repeated 9s / -99s far outside the column's normal range
        if c.p99 is not None:
            hits = con.execute(f"SELECT {C}, count(*) FROM {T} WHERE {C} IN ({', '.join(map(str, PLACEHOLDER_NUM))}) GROUP BY 1").fetchall()
            hits = [(v, k) for v, k in hits if (v > 0 and v >= 10 * max(abs(c.p99), 1)) or (v < 0 and (c.negative_rate or 0) < 0.5)]
            k_n = sum(k for _, k in hits)
            if k_n and within_tolerance(k_n / n, n):
                out.append(Rule(f"{t}_{c.name}_no_placeholder_number", t,
                                f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IN ({', '.join(str(v) for v, _ in hits)})",
                                f"{c.name} has no placeholder number ({', '.join(str(v) for v, _ in hits)})", "error",
                                rationale="far outside the column's normal range, a code for missing"))
        # whole numbers: a decimal-typed column whose NONZERO values are (almost) all whole. Zeros are left out:
        # a refund column that is 0 on 95% of orders is not "whole numbers" just because 0 is whole.
        if not c.dtype.upper().startswith(("INT", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "UBIGINT", "UINTEGER")):
            n_nz, k_frac = con.execute(f"SELECT count(*), count(*) FILTER (WHERE {C} <> round({C})) FROM {T} "
                                       f"WHERE {C} IS NOT NULL AND {C} <> 0").fetchone()
            if n_nz and k_frac < n_nz and within_tolerance(k_frac / n_nz, n_nz) and c.distinct > 2:
                out.append(Rule(f"{t}_{c.name}_whole_number", t,
                                f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IS NOT NULL AND {C} <> round({C})",
                                f"{c.name} is a whole number", "error",
                                rationale=f"{1 - k_frac / n_nz:.2%} of nonzero values are whole numbers"))
        # natural ranges from what the number means (percent, rate, age)
        for pat, lo, hi in RANGE_HINTS:
            if pat.search(c.name):
                k_out = con.execute(f"SELECT count(*) FROM {T} WHERE {C} < {lo} OR {C} > {hi}").fetchone()[0]
                if within_tolerance(k_out / n, n):
                    out.append(Rule(f"{t}_{c.name}_in_range", t,
                                    f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} < {lo} OR {C} > {hi}",
                                    f"{c.name} is between {lo} and {hi}", "error",
                                    rationale=f"a {pat.pattern.strip('()$').split('|')[0]} is bounded"))
                break
        # low-side outliers, only for continuous values recorded in fractions (counts near zero are not log-normal)
        if c.log_mad and c.positive and c.distinct > 50:
            arr = np.asarray(next(iter(con.execute(f"SELECT CAST({C} AS DOUBLE) FROM {T} USING SAMPLE 100000 ROWS").fetchnumpy().values())), dtype=float)
            if stats.resolution(arr) < 1:
                z = outlier_z(c.positive)
                low = math.exp(c.log_median - z * MAD_TO_SIGMA * c.log_mad)
                out.append(Rule(f"{t}_{c.name}_extreme_low", t, f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} > 0 AND {C} < {low:.6g}",
                                f"{c.name} is not below {low:.4g}", "warn",
                                rationale=f"{z:.1f} robust standard deviations below the median on a log scale"))

    # natural keys: identifying columns (email, username, phone, code...) that are unique apart from errors
    if (c.is_text or c.dtype.upper().startswith(("INT", "BIGINT"))) and KEY_HINT.search(c.name) and not c.name.endswith("_id"):
        dup = con.execute(f"SELECT coalesce(sum(k - 1), 0) FROM (SELECT count(*) k FROM {T} WHERE {C} IS NOT NULL GROUP BY {C})").fetchone()[0]
        if within_tolerance(dup / n, n) and c.distinct_ratio > 0.5:
            out.append(Rule(f"{t}_{c.name}_unique", t,
                            f"SELECT {_select(pk, c.name)} FROM {T} WHERE {C} IN "
                            f"(SELECT {C} FROM {T} WHERE {C} IS NOT NULL GROUP BY {C} HAVING count(*) > 1)",
                            f"{c.name} is unique", "error",
                            rationale=f"identifying column; {dup} duplicate value(s)"))
    return out


def _table_rules(con: duckdb.DuckDBPyConnection, t: str, tp: TableProfile) -> list[Rule]:
    """Rows that are copies of another row except for their key (the same record entered twice)."""
    pk = key_columns(tp.primary_key)
    cols = [c.name for c in tp.columns if c.name not in pk]
    # Only for a single surrogate key (order_id): with a composite natural key (game_id + player_id) the key
    # itself carries meaning, and the same stat line in two games is legitimate. And only if some content
    # column is nearly unique (a timestamp), so two genuinely different records can't match by chance.
    if len(pk) != 1 or len(cols) < 4 or not any(c.distinct_ratio > 0.9 for c in tp.columns if c.name in cols):
        return []
    T, cl = _q(t), ", ".join(_q(c) for c in cols)
    n = tp.rows
    dup = con.execute(f"SELECT coalesce(sum(k - 1), 0) FROM (SELECT count(*) k FROM {T} GROUP BY {cl})").fetchone()[0]
    if not dup or not within_tolerance(dup / n, n):
        return []
    keys = ", ".join(_q(k) for k in pk)
    return [Rule(f"{t}_no_duplicate_content", t,
                 f"SELECT {keys} FROM (SELECT {keys}, count(*) OVER (PARTITION BY {cl}) AS k FROM {T}) WHERE k > 1",
                 "no two rows are identical apart from their key", "warn",
                 rationale=f"{dup} row(s) repeat another row's content under a different key")]
