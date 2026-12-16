import duckdb
import numpy as np
import pandas as pd

from sentinel import discovery, evaluate, links, pipeline, profile
from sentinel import rules as R

NOW = "TIMESTAMP '2026-05-01'"


def test_exhaustive_links_find_renamed_and_two_step_rules(con, profiles):
    h, d, _ = pipeline.find_rules(con, profiles, now_sql=NOW)
    names = {r.name for r in d}
    # different column names: an order's unit price is its listing's price
    assert "orders_unit_price_matches_listings_price_via_listing_id" in names
    # two links: order -> listing -> seller (an order can't precede the seller's signup)
    assert "orders_ordered_at_after_users_created_at_via_listing_id_seller_id" in names
    s = evaluate.score(con, h + d, profiles)
    assert s["false_positive_rows"] == 0


def _league(n_games=1500, seed=0, bad_parts=0, bad_counts=0):
    """Teams (parent) and players (child): a player's points never exceed the team's; teams store a roster count."""
    rng = np.random.default_rng(seed)
    players, teams = [], []
    for g in range(n_games):
        k = int(rng.integers(1, 5))   # small groups: a whole is often smaller than another group's part
        pts = rng.integers(0, 30, k)
        teams.append({"game_id": g, "pts": int(pts.sum()), "players_used": k, "attendance": int(rng.integers(10_000, 20_000))})
        players += [{"row_id": len(players) + i, "game_id": g, "pts": int(p), "seconds": int(rng.integers(60, 2400))}
                    for i, p in enumerate(pts)]
    players, teams = pd.DataFrame(players), pd.DataFrame(teams)
    for i in rng.choice(len(players), bad_parts, replace=False):
        players.loc[i, "pts"] = teams.loc[players.loc[i, "game_id"], "pts"] + 5   # a part bigger than its whole
    for g in rng.choice(n_games, bad_counts, replace=False):
        teams.loc[g, "players_used"] += 3
    con = duckdb.connect()
    con.execute("CREATE TABLE teams AS SELECT * FROM teams")
    con.execute("CREATE TABLE players AS SELECT * FROM players")
    return con


def test_part_never_exceeds_whole_and_child_counts_are_found():
    con = _league(bad_parts=6, bad_counts=4)
    profs = profile.profile_all(con)
    h, d, _ = pipeline.find_rules(con, profs, now_sql=NOW)
    by_name = {r.name: r for r in d}
    part = by_name["players_pts_le_teams_via_game_id"]
    count = by_name["teams_players_used_eq_count_of_players"]
    assert len(con.execute(part.sql).df()) >= 6
    assert len(con.execute(count.sql).df()) == 4
    # no ordering between differently named numbers, and nothing about the unrelated attendance column
    assert not any("attendance" in r.name or "seconds" in r.name for r in d)


def test_tests_are_counted_before_they_run():
    """The Bonferroni count is structural: the same with and without the planted errors."""
    m_clean = pipeline.find_rules(_league(), profile.profile_all(_league()), now_sql=NOW)[2]
    dirty = _league(bad_parts=6, bad_counts=4)
    m_dirty = pipeline.find_rules(dirty, profile.profile_all(dirty), now_sql=NOW)[2]
    assert m_clean["chance"] == m_dirty["chance"]


def test_bad_parent_is_not_counted_against_a_cross_table_rule(con, profiles):
    """Orders pointing at a corrupted listing are flagged by 'order price = listing price', and the
    scorer attributes them to the listing (a real inconsistency), not to false positives."""
    h, d, _ = pipeline.find_rules(con, profiles, now_sql=NOW)
    rule = next(r for r in d if r.name == "orders_unit_price_matches_listings_price_via_listing_id")
    res = R.run(con, [rule])[0]
    assert any(c.startswith(links.PARENT_PREFIX) for c in res.violations.columns)
    s = evaluate.score(con, h + d, profiles)
    assert s["false_positive_rows"] == 0
