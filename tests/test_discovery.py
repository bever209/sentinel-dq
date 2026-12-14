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
    assert s["recall_semantic"] == 1.0        # conditional rules (status = v implies P) are now discovered too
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
    from math import comb
    from sentinel.discovery import _strong
    from sentinel.stats import beats_chance, p_below, resolution
    # rarely broken AND far below chance: accepted
    assert _strong(0.005, 1000, lambda: 0.3)
    # rarely broken but chance would break it about as rarely: no evidence (5 vs 10 expected in 1,000 rows)
    assert not _strong(0.005, 1000, lambda: 0.01)
    # significantly over the epsilon cap: rejected without computing chance
    assert not _strong(0.17, 10_000, lambda: 1 / 0)
    # real rule in dirty data: 3% broken, 48% broken when shuffled (d = 0.06)
    assert beats_chance(0.03, 12_000, 0.48)
    # coincidence: breaks about as often as random pairs (d = 0.8)
    assert not beats_chance(0.03, 12_000, 0.0375)
    # strong-looking ratio but too few rows to be sure: 1 violation in 40 rows vs chance 10%
    assert p_below(1 / 40, 40, 0.10) > 0.001 and not beats_chance(1 / 40, 40, 0.10)
    # zero violations needs enough rows: (1 - c)^n <= 0.001
    assert not beats_chance(0.0, 20, 0.2) and beats_chance(0.0, 40, 0.2)
    # the Chernoff bound is a valid upper bound on the exact binomial tail
    for n, c, k in [(200, 0.1, 8), (50, 0.3, 3), (1000, 0.05, 20)]:
        exact = sum(comb(n, i) * c**i * (1 - c) ** (n - i) for i in range(k + 1))
        assert exact <= p_below(k / n, n, c)
    # recorded unit: cents, integers, tenths (robust to a few dirty values)
    import numpy as np
    assert resolution(np.array([19.99, 5.5, 3.0, 100.25])) == 0.01
    assert resolution(np.array([3.0, 10.0, 41.0])) == 1.0
    assert resolution(np.array([1.5] * 99 + [1.23456])) == 0.1


def test_family_wise_levels_follow_the_run_and_are_restored(con, profiles):
    from sentinel import pipeline, stats
    profs = profiles
    before = stats.ALPHA, stats.TOL_ALPHA
    h, d, m = pipeline.find_rules(con, profs)
    assert m["chance"] > 1 and m["tol"] > 1
    assert (stats.ALPHA, stats.TOL_ALPHA) == before  # levels are per run, not left behind
    # the same search under Bonferroni levels for its own counts
    seen = {}
    stats.run_with_family_control(lambda: seen.setdefault(len(seen), (stats.ALPHA, stats.TOL_ALPHA)))
    assert seen[1][0] == stats.FAMILY_ALPHA / 1 and seen[1][1] == stats.FAMILY_ALPHA / 1  # no tests counted -> m = 1


def test_sum_over_a_composite_link_exact_one_sided_and_rounded():
    import duckdb
    import numpy as np
    from sentinel import discovery, heuristics, pipeline, profile
    rng = np.random.default_rng(1)
    con = duckdb.connect(":memory:")
    teams, players = [], []
    for g in range(1, 301):
        for t in (1, 2):
            pts = rng.integers(0, 30, 10)
            tov = rng.integers(0, 4, 10)
            sec = rng.integers(60, 2400, 10)                      # true seconds; minutes are rounded
            team_tov = int(tov.sum()) + int(rng.integers(0, 3))   # team turnovers no player is charged with
            teams.append((g, t, int(pts.sum()), team_tov, round(sec.sum() / 60)))
            players += [(g, t, i, int(pts[i]), int(tov[i]), round(sec[i] / 60)) for i in range(10)]
    teams[0] = (1, 1, teams[0][2] + 7, teams[0][3], teams[0][4])        # one bad team total
    con.execute("CREATE TABLE team_games (game_id INT, team_id INT, pts INT, tov INT, min DOUBLE)")
    con.executemany("INSERT INTO team_games VALUES (?, ?, ?, ?, ?)", teams)
    con.execute("CREATE TABLE player_box (game_id INT, team_id INT, player_id INT, pts INT, tov INT, min DOUBLE)")
    con.executemany("INSERT INTO player_box VALUES (?, ?, ?, ?, ?, ?)", players)
    profs = profile.profile_all(con)
    _, found, _ = pipeline.find_rules(con, profs)
    desc = {r.description for r in found}
    assert "sum of player_box.pts = team_games.pts (via game_id + team_id)" in desc
    assert "sum of player_box.tov <= team_games.tov (via game_id + team_id)" in desc
    assert "sum of player_box.min = (within rounding) team_games.min (via game_id + team_id)" in desc
    pts_rule = next(r for r in found if r.name == "team_games_pts_eq_sum_of_player_box")
    assert con.execute(pts_rule.sql).df()[["game_id", "team_id"]].values.tolist() == [[1, 1]]


def test_a_new_value_in_the_same_format_is_not_a_typo():
    from sentinel.heuristics import _accepted_values
    seasons = [("2021-22", 1230), ("2022-23", 1230), ("2023-24", 1230), ("2024-25", 1230), ("2026-27", 60)]
    assert "2026-27" in _accepted_values(seasons)                    # the in-progress season is valid
    statuses = [("completed", 1800), ("shipped", 600), ("pending", 300), ("cancelled", 232), ("done", 6)]
    assert "done" not in _accepted_values(statuses)                  # a word typo is still caught
