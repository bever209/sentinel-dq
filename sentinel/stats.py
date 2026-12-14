"""The statistics every rule decision uses, in one place.

Two numbers set every threshold in Sentinel:

  ERROR_TOLERANCE (epsilon = 10%)   the largest share of rows a rule may flag and still be
                                  called a rule. The same epsilon is used for not-null,
                                  non-negative, email format, foreign keys, the typo tail of
                                  allowed values, and discovered patterns.
  ALPHA, TOL_ALPHA                significance levels, set for each run by family-wise error
                                  control (see run_with_family_control): 0.05 divided by the
                                  number of tests the run actually performs (Bonferroni).

Why epsilon is calibrated rather than derived. From one column's counts alone, "a required
field with 11% bad rows" and "an optional field that is empty 11% of the time" produce exactly
the same data, so no function of that column can tell them apart (the two are not identifiable).
Epsilon is therefore a prior on how dirty data gets, and it is set by validation
(`sentinel calibrate`) on generated datasets with known errors (0.5% to 2.5% broken rows per issue
type, plus a demo with a legitimately optional column):

  1. Feasible band, computed exactly by bisection: every epsilon in [8.9%, 18.7%) makes the same,
     fully correct decisions (best recall, zero false positives). Below 8.9% a real rule is dropped
     (the dirtiest users table has 11% malformed emails); from 18.7% an optional column (shipped_at,
     about 21% empty) is called required. Held-out seeds give the same band ([8.9%, 18.4%)).
  2. The value used is a round baseline inside that band, 10%: there is provably no universal
     percentage (see above), and the only hard mathematical limit is the 50% breakdown point, above
     which "a rule with mostly bad rows" and "no rule" can't be told apart by any method. 10% sits
     well under that limit and inside the validated band (1.12x above its lower edge, 1.87x below
     its upper edge); the band's geometric middle, 12.9%, gives identical results.
  3. Real NBA box scores: 0 false positives anywhere from 5% to 15%.

Contamination model. A pattern is judged against chance: c is how often it breaks when one
side is randomly re-paired (shuffled). If a share pi of rows follow the pattern and the rest
behave like random pairs, the expected violation rate is r = (1 - pi) * c, so d = r / c
estimates the share of rows that don't follow it (1 - d is a chance-corrected strength,
like Cohen's kappa). A pattern is accepted only if

  r within epsilon      it flags few rows: r is not significantly above epsilon (see within_tolerance),
  d <= 1/2              it explains most rows (above 1/2, "a rule with mostly bad data" and
                        "no rule" can't be told apart: the breakdown point of robust estimation),
  p <= ALPHA            it is not luck: under "no rule", violations are Binomial(n, c), and the
                        p-value P(X <= k) is bounded by the Chernoff bound exp(-n * KL(r || c)).
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

ERROR_TOLERANCE = 0.10   # baseline inside the validated band [8.9%, 18.7%); see above and sentinel.calibrate

# Significance levels (family-wise error control). Two kinds of mistake, two families of tests:
#   ALPHA      "is this pattern better than chance?" A false pass INVENTS a rule. Bonferroni over the
#              m_chance candidate patterns a run tests keeps P(inventing any rule by luck) <= 5%.
#   TOL_ALPHA  "is this exception rate significantly above epsilon?" A false pass DROPS a valid rule.
#              Bonferroni over the m_tol tolerance tests keeps P(dropping any valid rule by noise) <= 5%.
# Bonferroni's inequality, P(any of m events) <= sum of their probabilities = m * (0.05 / m) = 0.05,
# holds whether or not the tests are independent. 0.05 is the conventional family-wise level (1 run in
# 20 may contain one mistake); everything else is derived from the run's own test counts.
# The defaults below (0.05 / 50) apply only when a function is called outside a run.
FAMILY_ALPHA = 0.05
ALPHA = FAMILY_ALPHA / 50
TOL_ALPHA = FAMILY_ALPHA / 50
_COUNTS: dict | None = None


def count_test(kind: str, k: int = 1) -> None:
    """Record that a run is about to perform k tests of one kind ('chance' or 'tol')."""
    if _COUNTS is not None:
        _COUNTS[kind] += k


def run_with_family_control(search):
    """Run a rule search twice: once to count its tests, then with Bonferroni levels for that count.

    search() must be deterministic. Returns (result, {"chance": m_chance, "tol": m_tol}).
    The counts are structural (one per candidate considered, whether or not it passes), so they do
    not depend on the levels themselves.
    """
    global ALPHA, TOL_ALPHA, _COUNTS
    saved = ALPHA, TOL_ALPHA
    try:
        _COUNTS = {"chance": 0, "tol": 0}
        search()
        m = {k: max(v, 1) for k, v in _COUNTS.items()}
        _COUNTS = None
        ALPHA, TOL_ALPHA = FAMILY_ALPHA / m["chance"], FAMILY_ALPHA / m["tol"]
        return search(), m
    finally:
        ALPHA, TOL_ALPHA = saved
        _COUNTS = None
MAX_RANDOM_SHARE = 0.5
MAD_TO_SIGMA = 1.4826        # MAD * 1.4826 estimates sigma for normal data


def kl_bernoulli(q: float, c: float) -> float:
    """KL divergence between Bernoulli(q) and Bernoulli(c)."""
    out = 0.0
    if q > 0:
        out += q * math.log(q / c)
    if q < 1:
        out += (1 - q) * math.log((1 - q) / (1 - c))
    return out


def p_below(rate: float, n: int, c: float) -> float:
    """Upper bound on P(X <= n * rate) for X ~ Binomial(n, c) (Chernoff). 1.0 if rate >= c."""
    if n <= 0 or c <= 0 or rate >= c:
        return 1.0
    if c >= 1:
        return 0.0 if rate < 1 else 1.0
    return math.exp(-n * kl_bernoulli(rate, c))


def p_above(rate: float, n: int, c: float) -> float:
    """Upper bound on P(X >= n * rate) for X ~ Binomial(n, c) (Chernoff). 1.0 if rate <= c."""
    if n <= 0 or rate <= c:
        return 1.0
    if c <= 0:
        return 0.0
    return math.exp(-n * kl_bernoulli(rate, c))


def spending_alpha(i: int) -> float:
    """Level for the i-th test when the number of tests isn't known in advance (an agent session).

    alpha_i = 0.05 * 6 / (pi^2 * i^2). Since sum over i of 1/i^2 = pi^2 / 6, the levels add up to at
    most 0.05 however many tests are run, so the union bound still caps the family-wise error at 5%.
    """
    return FAMILY_ALPHA * 6 / (math.pi ** 2 * max(i, 1) ** 2)


def within_tolerance(rate: float, n: int, alpha: float | None = None) -> bool:
    """Is an observed exception rate consistent with at most epsilon?

    Every "almost all rows" check uses this instead of a hard cutoff. A rule is rejected only
    when its exception rate is significantly above epsilon (p <= TOL_ALPHA), so 300 bad values in
    2,850 (10.5%) passes as sampling noise around 10%, while 13% in the same table does not.
    """
    count_test("tol")
    return rate <= ERROR_TOLERANCE or p_above(rate, n, ERROR_TOLERANCE) > (TOL_ALPHA if alpha is None else alpha)


def beats_chance(rate: float, n: int, c: float) -> bool:
    """The acceptance test for a discovered pattern (see module docstring)."""
    return (n > 0 and within_tolerance(rate, n) and c > 0
            and rate / c <= MAX_RANDOM_SHARE and p_below(rate, n, c) <= ALPHA)


def resolution(x: np.ndarray, max_decimals: int = 6) -> float:
    """Smallest unit the values are recorded in (1, 0.1, 0.01, ...), from at least 1 - epsilon of them.

    A value rounded to this unit is off by at most half of it, so an identity like
    total = quantity * unit_price can only be off by resolution / 2 on clean rows.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)][:100_000]
    if not len(x):
        return 1.0
    for k in range(max_decimals + 1):
        s = x * 10.0 ** k
        if np.mean(np.abs(s - np.round(s)) <= 1e-6 * np.maximum(1.0, np.abs(s)) ) >= 1 - ERROR_TOLERANCE:
            return 10.0 ** -k
    return 10.0 ** -max_decimals


def outlier_z(n: int, alpha: float = 0.05) -> float:
    """z so that n clean normal values have at most `alpha` expected false flags: Phi^-1(1 - alpha / n)."""
    return NormalDist().inv_cdf(1 - alpha / max(n, 1))
