"""Gemini agents that author and review data-quality rules (Google ADK).

    sentinel_pipeline  (SequentialAgent)
      1. rule_author    explores the data, writes conditional / domain rules as SQL,
                        tests each one against the data, saves the ones that hold up
      2. rule_reviewer  re-reads every saved rule, drops ones that are redundant,
                        too strict, or likely to flag legitimate rows

The agents only touch the data through the tools below: read-only SQL (sqlglot
guard), a rule tester, and a rule store. A rule is only saved if it parses, runs,
returns the primary key, and flags no more rows than any other rule may: not significantly more
than epsilon (10%, a validated baseline). Each test in a session gets level sentinel.stats.spending_alpha(i),
so the whole session's family-wise error stays at or below 5% however many rules are tried.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

import duckdb
from google.adk.agents import Agent, SequentialAgent

from sentinel import config, guard, stats
from sentinel.profile import TableProfile
from sentinel.rules import Rule, test_rule
from sentinel.source import user_tables


class Workspace:
    """Shared state for one agent session: the dataset, its profiles, and the rule store."""

    def __init__(self, con: duckdb.DuckDBPyConnection, profiles: dict[str, TableProfile],
                 existing: list[Rule] | None = None):
        self.con = con
        self.profiles = profiles
        self.existing = existing or []
        self.saved: dict[str, Rule] = {}
        self.log: list[dict] = []
        self.n_tests = 0

    def test(self, rule: Rule, pk: str | None):
        """test_rule at the next level of the session's alpha-spending sequence."""
        self.n_tests += 1
        return test_rule(self.con, rule, pk, alpha=stats.spending_alpha(self.n_tests))


_WS: Workspace | None = None


def bind(ws: Workspace) -> None:
    global _WS
    _WS = ws


def _ws() -> Workspace:
    if _WS is None:
        raise RuntimeError("no workspace bound; call sentinel.agent.bind() first")
    return _WS


# ----------------------------- tools -----------------------------

def list_tables() -> dict:
    """List the dataset's tables with row counts, primary keys, and column names/types."""
    ws = _ws()
    return {t: {"rows": p.rows, "primary_key": p.primary_key,
                "columns": {c.name: c.dtype for c in p.columns}} for t, p in ws.profiles.items()}


def profile_table(table: str) -> dict:
    """Column statistics for one table: null rate, distinct count, min/max, percentiles, top values."""
    ws = _ws()
    if table not in ws.profiles:
        return {"error": f"unknown table {table}"}
    d = ws.profiles[table].to_dict()
    for c in d["columns"]:
        for k in list(c):
            if c[k] in (None, [], 0.0) and k not in ("null_rate", "nulls"):
                c.pop(k)
    return d


def sample_rows(table: str, n: int = 5) -> dict:
    """A few example rows from a table."""
    ws = _ws()
    if table not in user_tables(ws.con):
        return {"error": f"unknown table {table}"}
    df = ws.con.execute(f'SELECT * FROM "{table}" USING SAMPLE {max(1, min(int(n), 20))} ROWS').df()
    return {"rows": json.loads(df.to_json(orient="records", date_format="iso"))}


def run_sql(query: str) -> dict:
    """Run one read-only SELECT to explore the data (max 50 rows returned)."""
    ws = _ws()
    g = guard.check(query, set(user_tables(ws.con)))
    if not g.ok:
        return {"ok": False, "error": g.reason}
    try:
        cur = ws.con.execute(g.sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(50)
    except duckdb.Error as e:
        return {"ok": False, "error": str(e).splitlines()[0]}
    return {"ok": True, "columns": cols, "rows": [[str(v) for v in r] for r in rows]}


def check_rule(table: str, sql: str) -> dict:
    """Test a candidate rule without saving it.

    Args:
        table: The table the rule is about.
        sql: A SELECT returning the VIOLATING rows; it must include that table's primary key column.

    Returns:
        ok, violations (row count), rate (share of the table), sample violating rows, or the reason it failed.
    """
    ws = _ws()
    pk = ws.profiles[table].primary_key if table in ws.profiles else None
    return asdict(ws.test(Rule("candidate", table, sql), pk))


def save_rule(name: str, table: str, sql: str, description: str, rationale: str, severity: str = "error") -> dict:
    """Save a rule after it passes check_rule. Saving re-tests it; failing rules are rejected.

    Args:
        name: snake_case name, e.g. orders_total_matches_quantity_times_price.
        table: The table the rule is about.
        sql: SELECT returning violating rows, including the table's primary key.
        description: The invariant in plain English.
        rationale: Why this should hold for this dataset.
        severity: 'error' for definite data errors, 'warn' for suspicious-but-possible.
    """
    ws = _ws()
    name = re.sub(r"[^a-z0-9_]", "_", name.lower())[:80]
    if name in {r.name for r in ws.existing}:
        return {"saved": False, "reason": "a heuristic rule with this name already exists"}
    rule = Rule(name, table, sql, description, severity if severity in ("error", "warn") else "error", "agent", rationale)
    pk = ws.profiles[table].primary_key if table in ws.profiles else None
    t = ws.test(rule, pk)
    ws.log.append({"action": "save", "name": name, "ok": t.ok, "reason": t.reason, "violations": t.violations})
    if not t.ok:
        return {"saved": False, "reason": t.reason}
    ws.saved[name] = rule
    return {"saved": True, "violations": t.violations, "rate": round(t.rate, 4)}


def list_saved_rules() -> dict:
    """Rules saved so far by the agents, plus the heuristic rules that already exist."""
    ws = _ws()
    return {"agent_rules": [asdict(r) for r in ws.saved.values()],
            "heuristic_rules": [{"name": r.name, "description": r.description} for r in ws.existing]}


def drop_rule(name: str, reason: str) -> dict:
    """Remove a saved agent rule (reviewer only), with the reason."""
    ws = _ws()
    removed = ws.saved.pop(name, None)
    ws.log.append({"action": "drop", "name": name, "reason": reason, "ok": removed is not None})
    return {"dropped": removed is not None}


# ----------------------------- agents -----------------------------

AUTHOR_INSTRUCTION = """You are a senior data-quality engineer auditing an unfamiliar database.
Two kinds of rules ALREADY exist (call list_saved_rules to see them; do NOT repeat them):
  - single-column checks: not null, unique keys, non-negative, formats, allowed values, foreign keys, future dates
  - discovered patterns: a <= b orderings, arithmetic identities (c = a * b, linear formulas), child events
    not before parent events, attributes copied from a parent row, two foreign keys never equal

Your job is what pattern search cannot find: rules that depend on what values MEAN. Focus on:
- conditional rules: when a status/type/category column has a given value, other fields must be set,
  empty, zero, positive, or within a range (e.g. what each order status implies about shipping or refunds)
- domain rules a human would state but that don't show up as a simple numeric pattern
- anything else you are confident is a real invariant and is not already covered

Process:
1. list_tables, then profile_table and sample_rows for each table. Use run_sql to explore hypotheses,
   e.g. GROUP BY a status column and look at null rates or value ranges of other columns per status.
2. For each candidate invariant, call check_rule. A rule's SQL returns VIOLATING rows and must select
   the table's primary key column(s) (a key like 'game_id+player_id' means both). Handle NULLs explicitly.
3. If check_rule shows a high violation rate, the rule is probably wrong for this data: refine or drop it.
4. save_rule only rules you are confident express a real invariant. Aim for 3-10 high-quality rules.
Finish with a short summary of what you saved."""

REVIEWER_INSTRUCTION = """You review data-quality rules written by another agent. Call list_saved_rules.
For each agent rule, decide if it (a) duplicates a heuristic or another agent rule, (b) could flag
legitimate records (e.g. ignores NULLs, timezones, valid edge cases, or status-dependent behavior),
or (c) is fine. Use check_rule or run_sql to inspect violating rows when unsure. drop_rule anything in
(a) or (b) with a one-line reason. End with a short list of kept and dropped rules."""


def build(model: str | None = None) -> SequentialAgent:
    model = model or config.gemini_model()
    author = Agent(name="rule_author", model=model, instruction=AUTHOR_INSTRUCTION,
                   description="Explores the data and writes tested business-logic rules.",
                   tools=[list_tables, profile_table, sample_rows, run_sql, check_rule, save_rule, list_saved_rules])
    reviewer = Agent(name="rule_reviewer", model=model, instruction=REVIEWER_INSTRUCTION,
                     description="Removes redundant or risky rules.",
                     tools=[list_saved_rules, check_rule, run_sql, drop_rule])
    # SequentialAgent is the documented pattern; ADK 2.x also offers a graph-based Workflow.
    return SequentialAgent(name="sentinel_pipeline", sub_agents=[author, reviewer],
                           description="Author then review data-quality rules.")


def author_rules(ws: Workspace, model: str | None = None) -> tuple[list[Rule], str]:
    """Run the author -> reviewer pipeline on a workspace; return kept rules and the final message."""
    import asyncio
    import uuid

    from google.adk.runners import InMemoryRunner
    from google.genai import types

    if not config.has_gemini_key():
        raise RuntimeError("Set GOOGLE_API_KEY (see .env.example) to run the Sentinel agents.")
    bind(ws)

    async def _run() -> str:
        runner = InMemoryRunner(agent=build(model), app_name="sentinel")
        s = await runner.session_service.create_session(app_name="sentinel", user_id="cli", session_id=uuid.uuid4().hex)
        msg = types.Content(role="user", parts=[types.Part(text="Audit this database and write data-quality rules.")])
        last = ""
        async for ev in runner.run_async(user_id="cli", session_id=s.id, new_message=msg):
            if ev.content and ev.content.parts:
                text = "".join(p.text or "" for p in ev.content.parts)
                if text.strip():
                    last = text
        await runner.close()
        return last

    summary = asyncio.run(_run())
    return list(ws.saved.values()), summary
