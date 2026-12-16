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
    assert {"check_rule", "save_rule", "run_sql", "check_conditional_rule", "save_conditional_rule"} <= author_tools
    assert "drop_rule" not in author_tools


def test_agent_rules_use_the_calibrated_tolerance(con):
    # a rule flagging about 16% of orders used to pass the old 20% cap; it is significantly above epsilon (10%)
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


# ---- structured conditional rules: the full discovery tests for agent rules ----

def test_conditional_rule_passes_the_full_tests(ws):
    t = ag.check_conditional_rule("orders", "status", "cancelled", "shipped_at", "is null")
    assert t["ok"] and t["violations"] > 0 and t["chance_rate"] > 0.5 and t["sample"]
    s = ag.save_conditional_rule("orders", "status", "cancelled", "shipped_at", "is null", "a cancelled order never ships")
    assert s["saved"]
    rule = ws.saved[s["name"]]
    assert rule.severity == "error" and rule.source == "agent" and "cancelled" in rule.sql


def test_conditional_rule_rejections(ws):
    def reason(*args):
        r = ag.check_conditional_rule(*args)
        assert not r["ok"]
        return r["reason"]
    assert "not specific" in reason("orders", "status", "completed", "quantity", "> 0")        # true on every row
    assert "too strict" in reason("orders", "status", "completed", "refund_amount", "> 0")    # false on most rows
    assert "no rows" in reason("orders", "status", "nonexistent", "shipped_at", "is null")
    assert "property must be" in reason("orders", "status", "completed", "total", "is big")
    assert "numeric" in reason("users", "school", "Columbia", "email", "> 0")
    assert "no column" in reason("orders", "status", "completed", "nope", "is null")


def test_conditional_rule_already_found_by_discovery(con, profiles, heur):
    from sentinel import discovery
    disc = discovery.discover(con, profiles, heur)
    ag.bind(ag.Workspace(con, profiles, heur + disc))
    r = ag.save_conditional_rule("orders", "status", "cancelled", "shipped_at", "is null", "r")
    assert not r["saved"] and "already found" in r["reason"]


def _toy(rows):
    import duckdb
    from sentinel import profile
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE t (id INTEGER, kind VARCHAR, grp VARCHAR, val DOUBLE)")
    c.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows)
    return c, profile.profile_all(c)


def test_conditional_rule_coincidence_and_clustering():
    from sentinel import discovery
    # coincidence: "when kind = A, val is not null" breaks on 6% of A rows and 9% of the rest (d = 0.67 > 1/2)
    rows = [(i, "A" if i < 2000 else "B", "XY"[i % 2], None if (i < 2000 and i % 50 < 3) or (i >= 2000 and i % 100 < 9) else 1.0)
            for i in range(4000)]
    c, p = _toy(rows)
    t = discovery.judge_conditional(c, p["t"], "kind", "A", "val", "is not null")
    assert not t.ok and "chance" in t.reason and t.rate < 0.1
    # clustered: when kind = A, val is not null ... except on every A row in group Y (a legitimate reason)
    rows = [(i, "A" if i < 2000 else "B", "Y" if i % 40 == 0 else "X",
             None if i >= 2000 or i % 40 == 0 else 1.0) for i in range(4000)]
    c, p = _toy(rows)
    t = discovery.judge_conditional(c, p["t"], "kind", "A", "val", "is not null")
    assert not t.ok and "cluster" in t.reason


def test_free_form_rules_by_column_count(ws):
    # two columns: can't be tested against chance -> unverified warning
    s = ag.save_rule("refund_le_total", "orders",
                     "SELECT order_id FROM orders WHERE refund_amount > total", "refund <= total", "money")
    assert s["saved"] and "warn" in s["severity"]
    rule = ws.saved["refund_le_total"]
    assert rule.severity == "warn" and rule.rationale.startswith("unverified")
    # one column: same standard as a heuristic -> error
    s = ag.save_rule("quantity_at_most_ten", "orders",
                     "SELECT order_id FROM orders WHERE quantity > 10 OR quantity < 1", "1 <= quantity <= 10", "cart cap")
    assert s["saved"] and ws.saved["quantity_at_most_ten"].severity == "error"


def test_single_filter_column():
    from sentinel.guard import single_filter_column as one
    assert one("SELECT order_id FROM orders WHERE quantity > 10 OR quantity < 1") == "quantity"
    assert one("SELECT order_id, total FROM orders WHERE total < 0") == "total"   # extra SELECT columns don't count
    assert one("SELECT order_id FROM orders WHERE refund_amount > total") is None
    assert one("SELECT order_id FROM orders WHERE total > (SELECT avg(total) FROM orders)") is None   # subquery
    assert one("SELECT o.order_id FROM orders o JOIN users u ON o.buyer_id = u.user_id WHERE u.age > 100") is None
    assert one("SELECT buyer_id, count(*) FROM orders GROUP BY 1 HAVING count(*) > 50") is None
    assert one("SELECT order_id FROM orders") is None
