"""Deterministic rule proposals from column profiles (no LLM needed).

These catch what one column's statistics reveal. Cross-column and cross-table
business logic is left to the Gemini rule-author agent (sentinel.agent).
"""

from __future__ import annotations

import math
import re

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
        for c in tp.columns:
            C = _q(c.name)
            if within_tolerance(c.null_rate, c.rows) and (c.nulls > 0 or c.name in key_columns(pk) or c.name.endswith("_id")):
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
    return rules
