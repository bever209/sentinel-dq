import duckdb
import numpy as np
import pandas as pd

from sentinel import discovery, evaluate, heuristics, profile


def test_discovery_catches_cross_column_issues_without_false_positives(con, profiles, heur):
    found = discovery.discover(con, profiles, heur)
    names = {r.name for r in found}
    assert "orders_total_eq_quantity_times_unit_price" in names
    assert "orders_buyer_id_ne_seller_id" in names
    assert "orders_seller_id_matches_listings_via_listing_id" in names
    s = evaluate.score(con, heur + found, profiles)
    assert s["recall_business"] == 1.0
    assert s["recall_semantic"] == 0.0        # conditional rules are left to the agents
    assert s["false_positive_rows"] == 0


def _box_scores(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    fga = rng.integers(0, 25, n); fgm = rng.binomial(fga, 0.47)
    fg3a = rng.binomial(fga, 0.4); fg3m = np.minimum(rng.binomial(fg3a, 0.36), fgm)
    fta = rng.integers(0, 12, n); ftm = rng.binomial(fta, 0.78)
    oreb = rng.integers(0, 5, n); dreb = rng.integers(0, 10, n)
    return pd.DataFrame({"row_id": np.arange(n), "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m,
                         "fta": fta, "ftm": ftm, "oreb": oreb, "dreb": dreb, "reb": oreb + dreb,
                         "pts": 2 * fgm + fg3m + ftm, "ast": rng.integers(0, 12, n)})


def test_rediscovers_basketball_identities():
    con = duckdb.connect(":memory:")
    con.register("df", _box_scores())
    con.execute("CREATE TABLE box AS SELECT * FROM df")
    con.unregister("df")
    profs = profile.profile_all(con)
    found = {r.description for r in discovery.discover(con, profs, heuristics.propose(con, profs))}
    assert {"fgm <= fga", "fg3m <= fg3a", "ftm <= fta", "reb = oreb + dreb", "pts = 2*fgm + fg3m + ftm"} <= found
    assert not any("ast" in d for d in found)   # unrelated columns produce no rules


def test_no_rules_on_independent_random_columns():
    rng = np.random.default_rng(1)
    con = duckdb.connect(":memory:")
    con.register("df", pd.DataFrame({"item_id": np.arange(2000), "a": rng.normal(size=2000),
                                     "b": rng.normal(size=2000), "c": rng.normal(size=2000)}))
    con.execute("CREATE TABLE t AS SELECT * FROM df")
    con.unregister("df")
    profs = profile.profile_all(con)
    assert discovery.discover(con, profs, heuristics.propose(con, profs)) == []


def test_chance_gate_math():
    from sentinel.discovery import _p_below_chance, _strong
    # tier 1: rarely broken is accepted outright
    assert _strong(0.005, 1000, lambda: 0.01)
    # over the 5% cap: rejected without computing chance
    assert not _strong(0.06, 10_000, lambda: 1 / 0)
    # real rule in dirty data: 3% broken, 48% broken when shuffled (d = 0.06)
    assert _strong(0.03, 12_000, lambda: 0.48)
    # coincidence: breaks about as often as random pairs (d = 0.8)
    assert not _strong(0.03, 12_000, lambda: 0.0375)
    # strong-looking ratio but too few rows to be sure: 1 violation in 40 rows vs chance 10%
    assert _p_below_chance(1 / 40, 40, 0.10) > 0.001
    assert not _strong(1 / 40, 40, lambda: 0.10)
    # Chernoff bound is a valid upper bound on the exact binomial tail
    from math import comb
    n, c, k = 200, 0.1, 8
    exact = sum(comb(n, i) * c**i * (1 - c) ** (n - i) for i in range(k + 1))
    assert exact <= _p_below_chance(k / n, n, c)
