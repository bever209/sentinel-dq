import pytest

from sentinel import agent as ag
from sentinel import rules as R


@pytest.fixture
def ws(con, profiles, heur):
    w = ag.Workspace(con, profiles, heur)
    ag.bind(w)
    return w


def test_rule_tester_rejections(con):
    assert not R.test_rule(con, R.Rule("x", "orders", "DROP TABLE orders"), "order_id").ok
    no_pk = R.test_rule(con, R.Rule("x", "orders", "SELECT total FROM orders WHERE total < 0"), "order_id")
    assert not no_pk.ok and "primary key" in no_pk.reason
    strict = R.test_rule(con, R.Rule("x", "orders", "SELECT order_id FROM orders WHERE quantity >= 1"), "order_id")
    assert not strict.ok and "too strict" in strict.reason


def test_save_rule_tests_before_saving(ws):
    bad = ag.save_rule("total_rule", "orders", "SELECT total FROM orders", "x", "y")
    assert not bad["saved"]
    good = ag.save_rule("Orders Total Matches", "orders",
                        "SELECT order_id FROM orders WHERE abs(total - quantity * unit_price) > 0.01",
                        "total = qty x price", "arithmetic identity")
    assert good["saved"] and good["violations"] > 0
    assert "orders_total_matches" in ws.saved
    assert ag.list_saved_rules()["agent_rules"][0]["source"] == "agent"
    assert ag.drop_rule("orders_total_matches", "test")["dropped"]
    assert not ws.saved


def test_cannot_shadow_heuristic_rule(ws, heur):
    r = ag.save_rule(heur[0].name, heur[0].table, heur[0].sql, "d", "r")
    assert not r["saved"]


def test_exploration_tools(ws):
    assert set(ag.list_tables()) == {"users", "listings", "orders"}
    assert ag.profile_table("orders")["primary_key"] == "order_id"
    assert len(ag.sample_rows("users", 3)["rows"]) == 3
    assert ag.run_sql("SELECT count(*) FROM orders")["ok"]
    assert not ag.run_sql("SELECT * FROM _truth")["ok"]
    assert ag.check_rule("orders", "SELECT order_id FROM orders WHERE buyer_id = seller_id")["ok"]


def test_agent_pipeline_structure():
    p = ag.build(model="gemini-2.5-flash")
    assert [a.name for a in p.sub_agents] == ["rule_author", "rule_reviewer"]
    author_tools = {f.__name__ for f in p.sub_agents[0].tools}
    assert {"check_rule", "save_rule", "run_sql"} <= author_tools
    assert "drop_rule" not in author_tools


def test_agent_rules_use_the_calibrated_tolerance(con):
    # a rule flagging about 16% of orders used to pass the old 20% cap; it is significantly above epsilon (12.9%)
    t = R.test_rule(con, R.Rule("x", "orders", "SELECT order_id FROM orders WHERE quantity >= 3"), "order_id")
    assert 0.11 < t.rate < 0.2 and not t.ok and "too strict" in t.reason
    # every hand-written reference rule still passes
    for r in R.load("examples/marketplace_business_rules.yaml"):
        assert R.test_rule(con, r, "order_id" if r.table == "orders" else None).ok, r.name


def test_alpha_spending_never_exceeds_the_family_level():
    import math
    from sentinel import stats
    assert sum(stats.spending_alpha(i) for i in range(1, 100_000)) < stats.FAMILY_ALPHA
    assert math.isclose(stats.spending_alpha(1), 0.05 * 6 / math.pi ** 2)
