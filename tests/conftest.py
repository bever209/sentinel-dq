import duckdb
import pytest

from sentinel import demo_data, heuristics, profile

NOW = "TIMESTAMP '2026-05-01'"


@pytest.fixture(scope="session")
def demo_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "demo.duckdb"
    demo_data.write(str(p), n_users=300, n_listings=500, n_orders=1200, per_issue=6)
    return str(p)


@pytest.fixture
def con(demo_path):
    c = duckdb.connect(demo_path, read_only=True)
    yield c
    c.close()


@pytest.fixture
def profiles(con):
    return profile.profile_all(con)


@pytest.fixture
def heur(con, profiles):
    return heuristics.propose(con, profiles, now_sql=NOW)
