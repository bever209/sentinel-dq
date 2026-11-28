import pytest

from sentinel.guard import check

T = {"orders", "users", "listings"}


@pytest.mark.parametrize("sql", [
    "SELECT * FROM orders",
    "SELECT o.order_id FROM orders o JOIN listings l USING (listing_id) WHERE o.seller_id <> l.seller_id",
    "WITH x AS (SELECT * FROM users) SELECT * FROM x",
])
def test_allows(sql):
    assert check(sql, T).ok


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders", "DELETE FROM users", "SELECT 1; SELECT 2",
    "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM 'x.csv'", "SELECT * FROM _truth",
    "SELECT * FROM secret_table", "ATTACH 'x.db'", "SELECT getenv('HOME')",
])
def test_blocks(sql):
    assert not check(sql, T).ok
