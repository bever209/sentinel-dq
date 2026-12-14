from sentinel import evaluate, rules as R, source


def test_hidden_tables_are_not_profiled(con):
    assert "_truth" not in source.user_tables(con)


def test_primary_keys_are_guessed(profiles):
    assert {t: p.primary_key for t, p in profiles.items()} == {
        "users": "user_id", "listings": "listing_id", "orders": "order_id"}


def test_foreign_keys_pick_the_right_parent(heur):
    fks = {r.name for r in heur if "_fk_" in r.name}
    assert fks == {"orders_buyer_id_fk_users", "orders_seller_id_fk_users",
                   "orders_listing_id_fk_listings", "listings_seller_id_fk_users"}


def test_heuristics_catch_all_profile_issues_with_no_false_positives(con, profiles, heur):
    s = evaluate.score(con, heur, profiles)
    assert s["recall_profile"] == 1.0
    assert s["recall_business"] < 0.2       # business logic needs the agent (outlier rule may catch a 10x total)
    assert s["false_positive_rows"] == 0
    assert not s["rule_errors"]


def test_reference_rules_reach_full_recall(con, profiles, heur):
    ref = R.load("examples/marketplace_business_rules.yaml")
    s = evaluate.score(con, heur + ref, profiles)
    assert s["recall"] == 1.0 and s["false_positive_rows"] == 0


def test_rules_round_trip_yaml(tmp_path, heur):
    p = tmp_path / "rules.yaml"
    R.save(heur, p)
    assert [r.name for r in R.load(p)] == [r.name for r in heur]


def test_quality_score(con, profiles, heur):
    pks = {t: p.primary_key for t, p in profiles.items()}
    df = R.quality_score(con, R.run(con, heur), pks)
    assert (df["quality_score"] < 1).all() and (df["quality_score"] > 0.9).all()


def test_csv_sources(tmp_path, con):
    con.execute(f"COPY (SELECT * FROM users) TO '{tmp_path / 'users.csv'}' (HEADER)")
    c2 = source.open_source([str(tmp_path / "users.csv")])
    assert source.user_tables(c2) == ["users"]


def test_extended_demo_new_recipes_catch_everything_with_no_false_positives(tmp_path):
    from sentinel import demo_data, evaluate, pipeline, profile, source
    p = str(tmp_path / "ext.duckdb")
    demo_data.write(p, seed=3, extended=True)
    con = source.open_source(p)
    profs = profile.profile_all(con)
    h, d, _ = pipeline.find_rules(con, profs, now_sql="TIMESTAMP '2026-05-01'")
    s = evaluate.score(con, h + d, profs)
    new = s["by_issue"][s["by_issue"].issue.isin(demo_data.ISSUES_EXT)]
    assert (new.caught == new.planted).all(), new
    assert s["false_positive_rows"] == 0
    # dorm is legitimately empty for some Teachers College students: no "never null" rule
    assert not any(r.name == "users_dorm_not_null" for r in h)


def test_format_regex_and_placeholders():
    from sentinel.heuristics import _regex, _shape
    assert _shape("212-555-0123") == "999-999-9999"
    import re
    assert re.fullmatch(_regex("999-999-9999"), "212-555-0123") and not re.fullmatch(_regex("999-999-9999"), "2125550123")
