import duckdb
import numpy as np
import pandas as pd

from sentinel import demo_data, discovery, evaluate, heuristics, profile, rules as R
from sentinel.heuristics import _accepted_values

NOW = "TIMESTAMP '2026-05-01'"


def _score(path):
    con = duckdb.connect(path, read_only=True)
    pr = profile.profile_all(con)
    h = heuristics.propose(con, pr, now_sql=NOW)
    return evaluate.score(con, h + discovery.discover(con, pr, h), pr)


def test_dirty_data_still_caught(tmp_path):
    # ~1.2% of orders broken per issue type (about 20% of all orders touched by some issue)
    p = str(tmp_path / "dirty.duckdb")
    demo_data.write(p, seed=3, n_users=3000, n_listings=5000, n_orders=12000, per_issue=150)
    s = _score(p)
    assert s["recall_profile"] == 1.0
    assert s["recall_business"] >= 0.8
    assert s["false_positive_rows"] == 0


def test_skewed_but_valid_values_are_not_typos():
    counts = [("completed", 2952), ("shipped", 713), ("pending", 572), ("cancelled", 531),
              ("refunded", 232), ("done", 6), ("unknown", 5), ("COMPLETE", 4)]
    assert sorted(_accepted_values(counts)) == ["cancelled", "completed", "pending", "refunded", "shipped"]
    assert sorted(_accepted_values([("Columbia", 700), ("Barnard", 200), ("TC", 100)])) == ["Barnard", "Columbia", "TC"]
    # case variant of a kept value is a typo even when it's common enough
    assert "Completed" not in _accepted_values([("completed", 500), ("Completed", 300), ("shipped", 200)])


def test_composite_key_detected_and_duplicates_traced():
    rng = np.random.default_rng(0)
    df = pd.DataFrame([(g, p, int(rng.integers(0, 40))) for g in range(200) for p in range(10)],
                      columns=["game_id", "player_id", "pts"])
    df = pd.concat([df, df.iloc[[5, 77, 1234]]], ignore_index=True)  # 3 duplicate rows
    con = duckdb.connect(":memory:")
    con.register("df", df)
    con.execute("CREATE TABLE box AS SELECT * FROM df")
    con.unregister("df")
    clean = con.execute("SELECT DISTINCT * FROM box").df()
    # key is detected on clean data
    c2 = duckdb.connect(":memory:"); c2.register("x", clean); c2.execute("CREATE TABLE box AS SELECT * FROM x"); c2.unregister("x")
    assert profile.profile_all(c2)["box"].primary_key == "game_id+player_id"
    # ...and the uniqueness rule written for it catches the duplicates as (game_id, player_id) tuples
    rule = [r for r in heuristics.propose(c2, profile.profile_all(c2)) if r.name.endswith("_unique")][0]
    res = R.run(con, [rule])
    keys = R.flagged_keys(res, {"box": "game_id+player_id"})
    assert keys == {("box", (int(df.game_id[i]), int(df.player_id[i]))) for i in [5, 77, 1234]}
