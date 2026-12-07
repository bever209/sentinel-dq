# Sentinel  

**An agentic data-quality auditor. Point it at any database. It profiles the data, proposes SQL validation rules, and uses Gemini agents (Google ADK) to write and test the business-logic rules that profiling alone can't find.**

**At a glance**

- **Demo with 204 planted errors:** found 100% of single-column and cross-column errors with 0 false positives, using no hand-written rules.
- **Real NBA data, zero setup:** inferred keys and rediscovered basketball's scoring rules (`pts = 2*fgm + fg3m + ftm`, `reb = oreb + dreb`) with 0 false positives across 109K rows in under 2 seconds.
- **Agents with guardrails:** Gemini agents (Google ADK) write business-logic rules, and a rule is saved only if it is valid read-only SQL that returns the primary key and flags under 20% of rows.

Most data-quality tools need someone to hand-write every check. Sentinel uses three layers, each catching what the one before can't:

1. **Profiler + heuristics (deterministic):** column statistics produce rules for nulls, unique keys, non-negative values, formats, allowed values, foreign keys, future dates and extreme outliers.
2. **Constraint discovery (deterministic):** searches the data for invariants that span columns and tables: `a ≤ b` orderings, arithmetic identities (`total = quantity × unit_price`, and integer-weighted linear formulas found by least squares), child events that can't precede their parent, attributes copied from a parent row, and two foreign keys that must differ.
3. **Rule-author agent (Gemini via Google ADK):** explores the tables and writes the rules that depend on what values *mean*, such as what each order status implies about shipping and refunds. It tests every rule against the data before saving it.
4. **Rule-reviewer agent:** re-reads the saved rules and drops any that are redundant or likely to flag legitimate rows.
5. **Runner + report:** runs everything, scores each table, and writes a Markdown report. Gemini can add an executive summary.

```
profile → heuristics → constraint discovery → sentinel_pipeline (ADK SequentialAgent)
 ├─ rule_author    list_tables · profile_table · sample_rows · run_sql · check_rule · save_rule
 └─ rule_reviewer  list_saved_rules · check_rule · run_sql · drop_rule
```

**Guardrails.** Agents only reach the data through tools. All SQL passes a `sqlglot` guard: a single read-only `SELECT` over the dataset's own tables, with no file-reading functions and no hidden tables. A rule is saved only if it **parses, runs, returns the table's primary key, and is violated by fewer than 20% of rows**. A rule broken by most rows is probably wrong, not the data.

## Results

### Demo: campus marketplace with 204 planted issues

`sentinel demo` builds a three-table marketplace (users, listings, orders) modeled on a student trading app, with 12 planted rows for each of 17 issue types in three kinds. The ground truth is stored in a hidden `_truth` table, so every rule set can be scored exactly.

| Rule set | Rules | Recall | Single-column (84) | Cross-column/table (84) | Conditional (36) | False-positive rows |
| --- | --- | --- | --- | --- | --- | --- |
| Heuristics only | 31 | 41% | **100%** | 0% | 0% | 0 |
| + constraint discovery | 44 | 82% | 100% | **100%** | 0% | 0 |
| + hand-written reference rules | 41 | 100% | 100% | 100% | 100% | 0 |
| + Gemini agents | not benchmarked yet (needs a Gemini key: `sentinel evaluate --agent`) | | | | | |

- **Single-column issues:** missing and malformed emails, duplicate orders, negative prices, orphan buyers, invalid statuses, future dates.
- **Cross-column/table issues** (all found by discovery, none by heuristics): `total ≠ quantity × unit_price`, shipped before ordered, refund > total, buyer = seller, order seller ≠ listing seller, order before the listing existed, order before the buyer signed up.
- **Conditional issues** (the agents' job): a cancelled order with a ship date, a refund on an order not marked refunded, a completed order that never shipped. These depend on what a status *means*, which pattern search can't express.

Discovery reached 100% cross-column recall with 0 false positives on **5 freshly generated datasets (seeds 1–5)**, not just the default one.

### Stress test: dirtier data

Real tables are often dirtier than 1%. Fixed "holds for 99% of rows" thresholds collapse once errors pass that level, so discovery uses two tiers. A pattern broken by ≤ 1% of rows is accepted. One broken by 1–5% must also clearly beat chance, where chance `c` is how often it breaks after one column is randomly shuffled:

- **Mixture model:** if some rows follow the rule and the rest behave like random pairs, the violation rate is `r = (share not following) × c`. So `d = r / c` estimates the share of rows that don't follow the rule (`1 − d` is a chance-corrected strength, like Cohen's kappa).
- **Effect size, `d ≤ 1/2`:** if more than half the rows don't follow a pattern, "a rule with mostly bad data" and "no rule" can't be told apart (50% is the breakdown point of robust estimation).
- **Significance:** under "no rule", violations are Binomial(n, c). The p-value, bounded with a Chernoff bound, must be below 0.001 (0.05 spread over about 50 candidates), so small tables can't produce a rule by luck.
- **Checked against data:** across 11 generated datasets, real rules in the 1–5% zone had `d` = 0.01–0.50 at 1.2% errors. The one coincidental pattern that reached the zone (`refund ≤ unit_price`, true only for single-item orders) had `d` = 0.63–0.96, so 1/2 rejects it with margin. An earlier fixed cutoff of `d ≤ 1/4` was a guess and rejected real rules.

Allowed values are found by the largest frequency drop (plus case-folding, so `COMPLETE` vs `completed` is caught) instead of a fixed share.

Same 12,000-order datasets (5 seeds each), fixed 99% threshold → `d ≤ 1/4` → current version. False positives were 0 in every run:

| Broken rows per issue type | Single-column | Cross-column |
| --- | --- | --- |
| 0.5% | 100% → 100% → 100% | 100% → 100% → 100% |
| 1.2% (about 20% of orders touched) | 71% → 100% → 100% | 6% → 86% → **100%** (4 of 5 seeds; 86% on the fifth) |
| 2.5% (about 40% of orders touched) | 29% → 57% → 57% | 6% → 71% → **86%** |

At 2.5%, what remains missed are issues affecting 6–10% of a table on their own (beyond the 5% tolerance), and `refund ≤ total`: only about 6% of orders have a refund, so 2.5% bad rows means about 40% of the informative rows are bad (`d` ≈ 0.7–0.77), which looks the same as a coincidence.

### Real data: NBA box scores (zero configuration)

Run on 104,640 real NBA player box scores and 4,920 games (exported from [Courtside AI](https://github.com/bever209/courtside-ai)), with no setup, Sentinel:

- inferred the primary key of `games`, the **composite key `game_id + player_id`** of `box_scores`, and the foreign key `box_scores.game_id → games.game_id`, all on its own;
- proposed 45 heuristic rules, correctly skipping the non-negative rule for `plus_minus`, a signed stat;
- **rediscovered basketball's scoring rules from the data alone:** `pts = 2*fgm + fg3m + ftm`, `reb = oreb + dreb`, `fgm ≤ fga`, `fg3m ≤ fg3a`, `ftm ≤ fta`, `fg3m ≤ fgm`. These are the same checks hand-written in Courtside's StatGuard;
- raised **0 false positives** across 109,560 rows, in under 2 seconds.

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

- **Not null** only when a column is almost never null (≤ 5%), or it is a key.
- **Non-negative** only when negatives are under 5%, and never for signed-looking names (`plus_minus`, `delta`, `margin`, ...).
- **Allowed values** only for low-cardinality text columns, cut at the largest frequency drop (at least 4×) and only if the values below it total ≤ 5% of rows, so a skewed but legitimate value is never called a typo. Case and whitespace variants of a kept value are typos.
- **Primary keys:** `<table>_id` / `id` / a unique `*_id` column, otherwise a **composite key** of two columns that are unique together.
- **Foreign keys** by value containment (≥ 95%). Integer ID ranges overlap, so a name match is preferred, otherwise the *smallest* containing table, and only type-compatible columns are compared.
- **Outliers** are warnings, not errors (more than 20× the 99th percentile).

## Project layout

```
sentinel/
  source.py      open .duckdb / CSV / Parquet as DuckDB
  profile.py     SQL column profiling, primary-key inference
  heuristics.py  rule proposals from profiles
  discovery.py   cross-column / cross-table constraint discovery
  guard.py       read-only SQL guard (sqlglot)
  rules.py       Rule model, tester, runner, quality score, YAML I/O
  agent.py       ADK rule_author → rule_reviewer pipeline and its tools
  evaluate.py    recall / false positives against planted ground truth
  report.py      Markdown report (+ Gemini executive summary)
  demo_data.py   campus marketplace generator with 17 planted issue types
  cli.py         `sentinel` command
agents/sentinel_agent/   `adk web` entry point
examples/                hand-written reference business rules
tests/                   32 tests (no network or API key needed)
```

## Testing

```bash
pytest -q
```

The tests cover the chance test (real rules pass, coincidences and small-sample flukes fail, the Chernoff bound is a valid upper bound), dirty-data robustness (1.2% broken rows per issue type), composite keys with duplicate tracing, skewed-but-valid allowed values, the SQL guard, constraint discovery (rediscovering basketball identities and finding nothing in independent random columns), primary- and foreign-key inference, full profile-level recall with zero false positives, full recall with the reference rules, the rule tester (rejecting unsafe SQL, rules missing the primary key, and over-strict rules), the agent tools (save, test, drop, no shadowing of heuristic rules, hidden tables blocked), the agent pipeline structure, and CSV loading.

## Next steps

- A BigQuery connector, and running the agents on Vertex AI Agent Engine.
- Track rule results over time and alert when a new data load breaks a rule.
- Let the agent propose fixes (SQL `UPDATE` previews) for a human to approve.

*Built with AI coding tools; correctness is checked by the tests and the measured results above.*
