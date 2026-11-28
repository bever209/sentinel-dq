# 🛡️ Sentinel

**An agentic data-quality auditor. Point it at any database. It profiles the data, proposes SQL validation rules, and uses Gemini agents (Google ADK) to write and test the business-logic rules that profiling alone can't find.**

Most data-quality tools need someone to hand-write every check. Sentinel splits the work:

1. **Profiler + heuristics (deterministic):** column statistics produce rules for nulls, unique keys, non-negative values, formats, allowed values, foreign keys, future dates and extreme outliers.
2. **Rule-author agent (Gemini via Google ADK):** explores the tables, forms hypotheses about *business logic* (arithmetic identities, time ordering, cross-table consistency, impossible relationships), and writes each one as SQL. It tests every rule against the data before saving it.
3. **Rule-reviewer agent:** re-reads the saved rules and drops any that are redundant or likely to flag legitimate rows.
4. **Runner + report:** runs everything, scores each table, and writes a Markdown report. Gemini can add an executive summary.

```
sentinel_pipeline (ADK SequentialAgent)
 ├─ rule_author    list_tables · profile_table · sample_rows · run_sql · check_rule · save_rule
 └─ rule_reviewer  list_saved_rules · check_rule · run_sql · drop_rule
```

**Guardrails.** Agents only reach the data through tools. All SQL passes a `sqlglot` guard: a single read-only `SELECT` over the dataset's own tables, with no file-reading functions and no hidden tables. A rule is saved only if it **parses, runs, returns the table's primary key, and is violated by fewer than 20% of rows**. A rule broken by most rows is probably wrong, not the data.

## Results

### Demo: campus marketplace with 168 planted issues

`sentinel demo` builds a three-table marketplace (users, listings, orders) modeled on a student trading app, with 12 planted rows for each of 14 issue types. The ground truth is stored in a hidden `_truth` table, so every rule set can be scored exactly.

| Rule set | Rules | Recall | Profile-level issues | Business-logic issues | False-positive rows |
| --- | --- | --- | --- | --- | --- |
| Heuristics only | 31 | 50% | **100%** (84/84) | 0% (0/84) | 0 |
| Heuristics + hand-written reference rules | 38 | 100% | 100% | 100% | 0 |
| Heuristics + Gemini agents | run `sentinel evaluate --agent` | | | | |

The heuristics catch every single-column problem (missing and malformed emails, duplicate orders, negative prices, orphan buyers, invalid statuses, future dates) with zero false positives. They catch **none** of the business-logic problems:

| Business-logic issue | Why profiling misses it |
| --- | --- |
| `total ≠ quantity × unit_price` | Each column looks normal on its own |
| shipped before ordered | Needs two columns compared |
| refund larger than the order total | Needs two columns compared |
| buyer = seller (self-purchase) | Needs two columns compared |
| order's seller ≠ listing's seller | Needs a join to another table |
| order placed before the listing existed | Needs a join plus time ordering |
| buyer ordered before signing up | Needs a join plus time ordering |

That gap is the agents' job. The hand-written reference set ([`examples/marketplace_business_rules.yaml`](examples/marketplace_business_rules.yaml)) shows the ceiling, and `sentinel evaluate --agent` measures how close the agents get on their own.

### Real data: NBA box scores (zero configuration)

Run on 104,640 real NBA player box scores and 4,920 games (exported from [Courtside AI](https://github.com/bever209/courtside-ai)), with no setup, Sentinel:

- inferred the primary key of `games` and found the foreign key `box_scores.game_id → games.game_id` on its own;
- proposed 45 rules (non-negative stats, outlier bounds, non-null keys, no future dates), and correctly skipped the non-negative rule for `plus_minus`, a signed stat;
- raised **0 false positives** across 109,560 rows of already-validated data.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

sentinel demo                                   # build the demo marketplace
sentinel evaluate                               # score heuristic + reference rule sets
sentinel profile data/marketplace.duckdb        # column profiles
sentinel propose data/marketplace.duckdb        # write rules.yaml (heuristics)
sentinel check data/marketplace.duckdb          # run rules, write reports/report.md

# With Gemini (free key: https://aistudio.google.com/apikey)
cp .env.example .env                            # paste GOOGLE_API_KEY
sentinel propose data/marketplace.duckdb --agent
sentinel evaluate --agent
adk web agents                                  # watch the agents work in ADK's dev UI
```

It works on your own data too: `sentinel propose sales.csv customers.parquet` loads files into DuckDB, and `.duckdb` files are opened directly.

## Rule format

Rules are plain YAML and SQL, so people can review them and keep them in version control:

```yaml
- name: orders_seller_matches_listing
  table: orders
  severity: error            # error | warn
  source: agent              # heuristic | agent | manual
  description: the order's seller is the listing's seller
  rationale: seller_id is copied from the listing at purchase time
  sql: >
    SELECT o.order_id, o.seller_id, l.seller_id AS listing_seller
    FROM orders o JOIN listings l USING (listing_id)
    WHERE o.seller_id <> l.seller_id
```

Each rule returns the **violating rows, including the primary key**, so every failure traces back to a record.

## How the heuristics avoid false alarms

- **Not null** only when a column is almost never null (≤ 2%), or it is a key.
- **Non-negative** only when negatives are under 2%, and never for signed-looking names (`plus_minus`, `delta`, `margin`, ...).
- **Allowed values** only for low-cardinality text columns; values under 0.5% of rows are treated as typos.
- **Foreign keys** by value containment (≥ 98%). Integer ID ranges overlap, so a name match is preferred, otherwise the *smallest* containing table, and only type-compatible columns are compared.
- **Outliers** are warnings, not errors (more than 20× the 99th percentile).

## Project layout

```
sentinel/
  source.py      open .duckdb / CSV / Parquet as DuckDB
  profile.py     SQL column profiling, primary-key inference
  heuristics.py  rule proposals from profiles
  guard.py       read-only SQL guard (sqlglot)
  rules.py       Rule model, tester, runner, quality score, YAML I/O
  agent.py       ADK rule_author → rule_reviewer pipeline and its tools
  evaluate.py    recall / false positives against planted ground truth
  report.py      Markdown report (+ Gemini executive summary)
  demo_data.py   campus marketplace generator with 14 planted issue types
  cli.py         `sentinel` command
agents/sentinel_agent/   `adk web` entry point
examples/                hand-written reference business rules
tests/                   25 tests (no network or API key needed)
```

## Testing

```bash
pytest -q
```

The tests cover the SQL guard, primary- and foreign-key inference, full profile-level recall with zero false positives, full recall with the reference rules, the rule tester (rejecting unsafe SQL, rules missing the primary key, and over-strict rules), the agent tools (save, test, drop, no shadowing of heuristic rules, hidden tables blocked), the agent pipeline structure, and CSV loading.

## Next steps

- A BigQuery connector, and running the agents on Vertex AI Agent Engine.
- Detect composite primary keys (for example `game_id + player_id`).
- Track rule results over time and alert when a new data load breaks a rule.
- Let the agent propose fixes (SQL `UPDATE` previews) for a human to approve.

*Built with AI coding tools; correctness is checked by the tests and the measured results above.*
