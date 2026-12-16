# Sentinel  

**An agentic data-quality auditor. Point it at any database. It profiles the data, proposes SQL validation rules, and uses Gemini agents (Google ADK) to write and test the business-logic rules that profiling alone can't find.**

**At a glance**

- **Demo with 204 planted errors:** found all of them (single-column, cross-column and conditional) with 0 false positives, using no hand-written rules and no AI.
- **Real dirty NBA data:** caught the live-feed errors a hand-written checker found (a game logged at 168 minutes, 31 plus-minus mismatches) with 0 false positives.
- **Real NBA data, zero setup:** inferred keys and rediscovered basketball's scoring rules (`pts = 2*fgm + fg3m + ftm`, `reb = oreb + dreb`) with 0 false positives across 109K rows in about 4 seconds.
- **Agents with guardrails:** Gemini agents (Google ADK) write business-logic rules, and a rule is saved only if it is valid read-only SQL that returns the primary key and passes the same calibrated error tolerance as every other rule. Agent rules that link columns must also beat chance, exactly like discovered rules; free-form rules across several columns are saved only as unverified warnings.

Most data-quality tools need someone to hand-write every check. Sentinel uses three layers, each catching what the one before can't:

1. **Profiler + heuristics (deterministic):** column statistics produce rules for nulls (skipping columns whose emptiness depends on another column), unique keys and natural keys, non-negative values, email and learned formats (phone, zip, codes), placeholders standing in for missing values (`N/A`, `9999`, `1970-01-01`), whole numbers, bounded ranges (percent, rate, age), allowed values, foreign keys (including composite), future dates, stray spaces, duplicate records and extreme outliers.
2. **Constraint discovery (deterministic):** searches the data for invariants that span columns and tables, including sums of child rows (team totals = sum of player stats): `a ≤ b` orderings, arithmetic identities (`total = quantity × unit_price`, and integer-weighted linear formulas found by least squares), and, across every foreign key and two-step chain, an exhaustive search over every column pair: equal values (even under different names), timestamp order, a part never exceeding its whole, and child counts. Two foreign keys that must differ are checked too.
3. **Rule-author agent (Gemini via Google ADK):** explores the tables and writes the rules that depend on what values *mean*, such as what each order status implies about shipping and refunds. It tests every rule against the data before saving it: conditional rules go through a structured tool that applies the full discovery tests, and anything free-form is graded by how many columns it checks (see Guardrails).
4. **Rule-reviewer agent:** re-reads the saved rules and drops any that are redundant or likely to flag legitimate rows.
5. **Runner + report:** runs everything, scores each table, and writes a Markdown report. Gemini can add an executive summary.

```
profile → heuristics → constraint discovery → sentinel_pipeline (ADK SequentialAgent)
 ├─ rule_author    list_tables · profile_table · sample_rows · run_sql · check_conditional_rule ·
 │                save_conditional_rule · check_rule · save_rule
 └─ rule_reviewer  list_saved_rules · check_rule · run_sql · drop_rule
```

**Guardrails.** Agents only reach the data through tools. All SQL passes a `sqlglot` guard: a single read-only `SELECT` over the dataset's own tables, with no file-reading functions and no hidden tables. A rule is saved only if it **parses, runs, returns the table's primary key, and flags no more rows than any rule may**: not significantly more than ε = 10% (the baseline tolerance below). A rule broken by many rows is probably wrong, not the data. Since an agent's number of attempts isn't known in advance, its i-th test uses level 0.05 · 6 / (π² i²); these add up to at most 0.05 because Σ 1/i² = π²/6, so a whole session keeps the 5% family-wise error. (This replaced a fixed 20% cap, which was about 7× looser than any real rule needed: the hand-written reference rules flag 0.4–2.9% of rows even in the dirtiest data.)

**Agent rules face the same tests as discovered ones.** A rule that links columns can be a coincidence, so it should have to beat chance, not just stay under ε. How much an agent rule is tested depends on its shape:

| Agent rule | Example | Tests | Saved as |
| --- | --- | --- | --- |
| Conditional, via `save_conditional_rule` | when `status = refunded`, `refund_amount > 0` | all discovery tests: within ε, d ≤ ½ against the other values of the condition column, Chernoff-significant, breaking rows scattered (`discovery.judge_conditional`) | error |
| Free-form SQL testing **one** column | `WHERE quantity > 10 OR quantity < 1` | within ε, like a heuristic (one column has no link that could be a coincidence) | error |
| Free-form SQL linking **several** columns, or using joins/subqueries | `WHERE refund_amount > total` | within ε only: the code can't tell which column to shuffle for a chance baseline | unverified warning |

The column count comes from the same `sqlglot` parse the guard uses (`guard.single_filter_column`); anything it can't classify, such as a comparison against a subquery, counts as several columns. A conditional rule Sentinel's own search already found is rejected as a duplicate.

## Results

### Demo: campus marketplace with 204 planted issues

`sentinel demo` builds a three-table marketplace (users, listings, orders) modeled on a student trading app, with 12 planted rows for each of 17 issue types in three kinds. The ground truth is stored in a hidden `_truth` table, so every rule set can be scored exactly.

| Rule set | Rules | Recall | Single-column (84) | Cross-column/table (84) | Conditional (36) | False-positive rows |
| --- | --- | --- | --- | --- | --- | --- |
| Heuristics only | 37 | 41% | **100%** | 0% | 0% | 0 |
| + constraint discovery | 63 | **100%** | 100% | **100%** | **100%** | 0 |
| + hand-written reference rules | 47 | 100% | 100% | 100% | 100% | 0 |
| + Gemini agents | not benchmarked yet (needs a Gemini key: `sentinel evaluate --agent`) | | | | | |

- **Single-column issues:** missing and malformed emails, duplicate orders, negative prices, orphan buyers, invalid statuses, future dates.
- **Cross-column/table issues** (all found by discovery, none by heuristics): `total ≠ quantity × unit_price`, shipped before ordered, refund > total, buyer = seller, order seller ≠ listing seller, order before the listing existed, order before the buyer signed up.
- **Conditional issues:** a cancelled order with a ship date, a refund on an order not marked refunded, a completed order that never shipped. These were first left to the agents; conditional-rule discovery (`when status = v, P(column)`, judged by the same chance test, with violations required to be scattered rather than following another column) now finds all three deterministically: `when status = cancelled, shipped_at is null`, `when status = completed, shipped_at is not null`, `when status = completed, refund_amount = 0`. The agents remain for rules that need knowledge beyond the data's own patterns.

Discovery reached 100% cross-column and conditional recall with 0 false positives on **5 freshly generated datasets (seeds 1–5)**, not just the default one.

### Extended demo: the newer heuristics

The original demo only plants issue types the first heuristics were built for, so the newer recipes are measured on an **extended demo** (`demo_data.generate(..., extended=True)`) that adds columns and 10 more issue types, 12 each, using a separate random stream so the original demo is unchanged:

| Issue (12 planted each) | Caught by | Recall |
| --- | --- | --- |
| phone not in `999-999-9999` | learned format | 100% |
| phone is `N/A` / `none` / `-` | placeholder | 100% |
| two accounts share an email (both counted) | natural key `email is unique` | 100% |
| age above 130 | range (an age is bounded) | 100% |
| display name with stray spaces | trimmed (warning) | 100% |
| listing dated `1970-01-01` | placeholder date | 100% |
| listing priced `9999` | placeholder number | 100% |
| listing priced `0.01` | low-side outlier, continuous values only (warning) | 100% |
| listing entered twice under a new id | duplicate content (warning) | 100% |
| order quantity `2.5` (total adjusted to match) | whole number | 100% |

On the default seed and seeds 1–5: **132/132 caught, the original issue types still at 100%, 0 false-positive rows.** The extended demo also has a `dorm` column that is legitimately empty for some Teachers College students (5–8% of users). Without the dependency check, Sentinel proposed "dorm is never null" and flagged 49 legitimate rows; with it, no rule is proposed on any seed.

### How Sentinel decides a pattern is a rule

Every threshold comes from two numbers, defined once in [`sentinel/stats.py`](sentinel/stats.py): the error tolerance **ε = 10%** (the most rows a rule may flag) and a **family-wise error level of 5%**, split by Bonferroni over the tests each run actually performs.

- **How the significance levels are set (family-wise error control).** There are two kinds of mistake. A pattern wrongly judged *better than chance* invents a rule; an exception rate wrongly judged *above ε* drops a valid rule. Each run first counts its tests of each kind, then uses α = 0.05 / count for that kind. By Bonferroni's inequality, P(any mistake of that kind) ≤ count × (0.05 / count) = 5%, whether or not the tests are independent. The demo runs 80 pattern tests (α = 0.000625) and 127 tolerance tests; the NBA data runs about 8,200 of each (α ≈ 0.000006), so a bigger search is held to a stricter bar automatically. 5% is the conventional family-wise level; everything else comes from the run's own counts. Moving from the earlier fixed α = 0.001 changed no result on any dataset.

- **How ε is chosen (`sentinel calibrate`).** From one column alone, "a required field with 11% bad rows" and "an optional field that is empty 11% of the time" produce identical data, so ε can't be derived from the data being checked; it is a prior on how dirty data gets. It is set by validation, like a regularization constant, on generated datasets with known errors (0.5–2.5% broken rows per issue type, plus a demo with a legitimately optional column):
  1. **Feasible band, computed exactly by bisection:** every ε in **[8.9%, 18.7%)** makes the same, fully correct decisions (best recall, zero false positives). Below 8.9% a real rule is dropped (the dirtiest users table has 11% malformed emails); from 18.7% an optional column (`shipped_at`, about 21% empty) is called required. Held-out seeds give the same band, [8.9%, 18.4%).
  2. **The value used is a 10% baseline inside that band.** There is provably no universal percentage: a column alone can't distinguish "required with bad rows" from "optional", so any threshold is a prior about how dirty data gets. The only hard limit is the 50% breakdown point, above which "a rule with mostly bad rows" and "no rule" can't be told apart by any method. 10% is well under it and inside the validated band; the band's geometric middle (12.9%) gives identical results.
  3. Real NBA data: 0 false positives anywhere from 5% to 15%.

- **Tolerance, tested rather than cut off.** A rule is dropped only if its exception rate is *significantly* above ε (Chernoff bound on the binomial tail, p below the run's tolerance level). 300 bad emails out of 2,850 (10.5%) is sampling noise around 10%; 13% is not. The same test is used for not-null, non-negative, email format, foreign keys, the typo tail of allowed values, and discovered patterns.
- **Beating chance.** For a discovered pattern, `c` is how often it breaks after one column is randomly shuffled. If some rows follow the pattern and the rest behave like random pairs, the violation rate is `r = (share not following) × c`, so `d = r / c` estimates the share of rows that don't follow it (`1 − d` is a chance-corrected strength, like Cohen's kappa).
  - **Effect size, `d ≤ 1/2`:** if more than half the rows don't follow a pattern, "a rule with mostly bad data" and "no rule" can't be told apart (50% is the breakdown point of robust estimation).
  - **Significance:** under "no rule", violations are Binomial(n, c), and the p-value (Chernoff bound) must be at most the run's α. For a pattern that random pairs break 20% of the time, 0 violations in 20 rows proves nothing (chance gives that 1% of the time), while 0 in 40 does (0.01%).
  - **Checked against data:** across 11 generated datasets, real rules had `d` = 0.00–0.50 at 1.2% errors. The one coincidental pattern under the ε cap (`refund ≤ unit_price`, true only for single-item orders) had `d` = 0.63–0.96, so 1/2 rejects it with margin.
- **Formulas allow exactly the rounding error the data can have:** half the unit the column is recorded in (±0.005 for cents, ±0.5 for integers), detected from the values.
- **Category typos** must be at least 4× rarer than the rarest real value *and* that gap must be statistically real: if the two counts came from equally common values, the smaller would follow Binomial(m + t, ½). So 232 vs 6 counts as a gap, but 20 vs 5 doesn't. A rare value that keeps the format of the common ones (a new season `2026-27` among `2021-22`…`2025-26`) is not a typo.
- **Outliers** (warnings) use a robust z-score on a log scale (median and MAD), with the cutoff set so that n clean values would raise at most 0.05 false warnings in expectation: z = Φ⁻¹(1 − 0.05 / n).

What is still a judgment call, not derived or calibrated: the 4× effect size for typos and the name hints (`plus_minus` is signed, `price` and `total` are money).

### Stress test: dirtier data

Same 12,000-order datasets (5 seeds each): fixed 99% thresholds → a guessed `d ≤ 1/4` → the statistics with ε = 5% → **ε = 10% baseline (current; inside the validated band, identical to 12.9%)**. False positives were 0 in every run:

| Broken rows per issue type | Single-column | Cross-column |
| --- | --- | --- |
| 0.5% | 100% → 100% → 100% → 100% | 100% → 100% → 100% → 100% |
| 1.2% (about 20% of orders touched) | 71% → 100% → 100% → **100%** | 6% → 86% → 100% → **100%** (4 of 5 seeds; 86% on the fifth) |
| 2.5% (about 40% of orders touched) | 29% → 57% → 71% → **100%** | 6% → 71% → 86% → **86%** |

At 2.5%, the calibrated ε now also catches the users table's missing (10%) and malformed (11%) emails, which the 5% tolerance rejected. What remains missed is beyond what any rule should tolerate:
- `refund ≤ total`: only about 6% of orders have a refund, so 2.5% bad rows means about 40% of the informative rows are bad (`d` ≈ 0.7–0.77), which looks the same as a coincidence.

### Real data: NBA box scores (zero configuration)

Run on 104,640 real NBA player box scores and 4,920 games (exported from [Courtside AI](https://github.com/bever209/courtside-ai)), with no setup, Sentinel:

- inferred the primary key of `games`, the **composite key `game_id + player_id`** of `box_scores`, and the foreign key `box_scores.game_id → games.game_id`, all on its own;
- proposed 60 heuristic rules, correctly skipping the non-negative rule for `plus_minus`, a signed stat;
- **rediscovered basketball's scoring rules from the data alone:** `pts = 2*fgm + fg3m + ftm`, `reb = oreb + dreb`, `fgm ≤ fga`, `fg3m ≤ fg3a`, `ftm ≤ fta`, `fg3m ≤ fgm`. These are the same checks hand-written in Courtside's StatGuard;
- raised **0 false positives** across 109,560 rows, in about 4 seconds.

### Real *dirty* data: raw NBA tables, scored against Courtside's StatGuard

The clean export above has no errors left to find, so Sentinel was also run on Courtside's **raw** tables (137,557 player rows and 12,862 team rows, before any validation), with no setup, and its output compared with what StatGuard's hand-written rules found.

| Real issue (found by StatGuard) | First version of Sentinel | Now |
| --- | --- | --- |
| Denver's 2026-11-14 game logged at 168 team minutes | missed | **caught**: player minutes sum to 242 (`sum of player_box.min = team_games.min` within rounding) |
| 31 games where player plus-minus doesn't sum to 5 × team margin | missed | **caught, all 31**, plus 16 smaller mismatches StatGuard's ±5 allowance lets through (`sum of player_box.plus_minus = 5 * team_games.plus_minus`, exact) |
| Team turnovers no player is charged with | — | **learned the right rule**: `sum of player_box.tov <= team_games.tov` (0 violations), the same rule StatGuard uses |
| Player minutes vs team minutes (StatGuard: 6 games at ±3) | missed | 1 game (Denver); the other 5 are within the rounding of 10+ rounded minutes |
| 11 neutral-site games (both teams listed as away) | missed | missed (needs comparing two rows of the same game) |
| 2 players with more minutes than the game length | missed | missed (a per-row comparison against the team row) |
| **False alarms** | **6,828 rows**: the in-progress 2026-27 season called a typo | **0** |

What changed:
- **Sum checks across a link** (`discovery.py`): `SUM(child.y) = w × parent.y` for a small integer w, over single-column or composite foreign keys (`player_box (game_id, team_id) → team_games`). The strictest form that passes the usual tests wins: exact, then one-sided (`≤`/`≥`, when the parent holds something the children don't), then equal within the rounding of the k summed values (k × half the recorded unit).
- **Format-aware typo detection:** a rare value is a typo only if it breaks the format; when every common value is a code with one format containing digits (seasons, years), a rare value in that same format is a new value.
- **Tried and removed:** low-side outlier warnings. On real data the low tail of small counts isn't log-normal, and they raised 4,598 false warnings (players with 1–2 minutes).

Demo, stress-test and clean-NBA results are unchanged by these additions.

## What kinds of rules Sentinel can find (formally)

Data rules can be written in one language from database theory, **denial constraints** (Chu, Ilyas & Papotti, 2013): a rule says that no k rows satisfy a conjunction of predicates,

  ∀ t₁…tₖ : ¬( p₁ ∧ … ∧ pₘ ),  each pᵢ of the form tᵢ.A op tⱼ.B or tᵢ.A op c,  op ∈ {=, ≠, <, ≤, >, ≥},

extended here with `IS NULL`, pattern membership, arithmetic terms, aggregates over linked rows, and inclusion dependencies (∀t ∃s, i.e. foreign keys). Keys, functional dependencies, check constraints, order dependencies and conditional rules are all special cases. Discovering *all* denial constraints is exponential in the number of predicates (any subset of them can form a rule), so no tool searches the whole space; Sentinel searches the bounded classes below **exhaustively** (every candidate in a class is enumerated and tested), and each accepted rule passes the same statistical tests, with the run's family-wise error at most 5%. So within each class: **complete** (a rule of that form that holds in the data is found) and **sound up to 5% family-wise error** (the chance that a run accepts even one rule by luck).

| Rows (k) | Class (formal form) | Searched by | Bounds of the search | Not covered (gaps) |
| --- | --- | --- | --- | --- |
| 1 row, 1 column | domain: `t.A IS NOT NULL`, `t.A ≥ 0`, `l ≤ t.A ≤ u`, `t.A ∈ S`, `t.A ∈ L(format)`, `t.A ∈ ℤ·unit`, `t.A ≤ now`, `t.A ∉ placeholders` | heuristics | all columns; sets of ≤ 20 values; one exact format containing digits; ranges from meaning (percent, rate, age); placeholder lists | formats that are a union of shapes, text length bounds, numeric domains that are a union of intervals |
| 1 row, 2 columns | `t.A ≤ t.B`, `t.A ≠ t.B` | discovery | all pairs of related numeric columns (shared stem or both money) and all timestamp pairs; ≠ for two keys into one table | ≤ between unrelated-named numeric columns; equality `t.A = t.B` within a row |
| 1 row, arithmetic | `t.C = t.A ⊕ t.B` (⊕ ∈ {+, ×}); `t.C = Σ wᵢ t.Aᵢ` | discovery | all triples; integer weights \|w\| ≤ 5, 3–5 terms, by trimmed least squares | decimal coefficients (a tax rate), ratios, non-linear forms |
| 1 row, with a constant | conditional: `t.S = v → P(t.Y)`, P ∈ {null, not null, = 0, > 0, < 0} | discovery | every categorical column (≤ 20 values) × value × column × P | conditions on numeric ranges, two-part conditions, `P = (Y ∈ set)` |
| 2 rows, one table | keys: `t₁.K = t₂.K → t₁ = t₂`; duplicate content | heuristics | primary and composite keys; identifying columns (email, username, phone, code); content duplicates under a surrogate key | functional dependencies `A → B`, and constraints within a group of rows (both teams of one game) |
| 2 rows, two tables | inclusion `∀c ∃p: c.F = p.K`; `c.A = p.B`; `c.t {≤, ≥} p.t`; `c.x {≤, ≥} p.x` | heuristics, discovery (`links.py`) | single-column and composite links **and two-step chains** (order → listing → seller); **every** type-compatible column pair for equality, whatever the names; every timestamp pair for order; same-named numbers for order (a part vs its whole) | order between differently named numbers (tried: only tendencies passed, see below); scaled parts `w · c.x ≤ p.x` |
| many rows | aggregate: `Σ child.y {=, ≤, ≥} w · parent.y`; `count(children) = parent.y` | discovery (`links.py` for counts and differently named sums) | every numeric pair across each direct link; integer w ≤ 5; exact, then one-sided, then within rounding | averages, min/max over children |
| any | rules that need outside knowledge | agents | Gemini, every rule re-tested | measured once a Gemini key is available |

**How far "exhaustive" can go across tables.** Every pair of columns across a link is now a candidate, so the search no longer depends on names lining up (`orders.unit_price = listings.price` is found). Each candidate's tests are counted before any is run, so the Bonferroni level is fixed in advance (about 19,000 tests on the NBA tables, still 0 false positives). Two extensions were tried and removed after running on real NBA box scores:
- **Order between differently named numbers:** among thousands of pairs, tendencies that hold for 98%+ of rows passed the tests (a player's free throws ≤ the team's personal fouls). None was a real rule.
- **Scaled parts `w · child ≤ parent`:** these found only tendencies too (a player's steals ≤ a third of the team's, false for 1.3% of rows). The one true case, a player's minutes ≤ the game length / 5, can't pass any chance test, because the game length is almost always 240 and shuffling it changes nothing. So "players with more minutes than the game" stays a known miss.

A cross-table rule flags a pair of rows, and either one can be wrong. When the generator corrupts a listing's price, the correct orders pointing to it break `order price = listing price`. Rule results therefore include the parent's key, and the scorer reports those rows as `flagged_via_bad_parent` instead of counting them as false positives.

**Why functional dependencies aren't searched.** An approximate dependency like `player_id → team` holds for about 95% of rows, and the exceptions (traded players) are legitimate. From the data alone that is indistinguishable from a true dependency with 5% bad rows (the same identifiability limit as for nulls), and the sum check already catches the cases that matter (Denver's minutes). The two theoretical limits that shape every class are this **identifiability** limit (a pattern's exceptions can be errors or legitimate, and the data alone can't always tell) and the **½ breakdown point** (if more than half the rows break a pattern, "a rule with mostly bad rows" and "no rule" can't be told apart by any method). Sentinel handles the first with the dependency checks (errors are scattered; legitimate exceptions follow another column) and the second with the `d ≤ ½` test.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

sentinel demo                                   # build the demo marketplace
sentinel evaluate                               # score heuristic + reference rule sets
sentinel calibrate                              # choose the error tolerance by validation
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

- **Not null, non-negative, email format, foreign keys:** proposed only when the exceptions are within ε (see above). Non-negative is never proposed for signed-looking names (`plus_minus`, `delta`, `margin`, ...).
- **Required vs. optional:** random errors are spread evenly, while a field that is empty by design depends on another column (no ship date on pending orders). Before proposing "never null", the null rate in each category of the table's categorical columns is tested against the overall rate (binomial, Chernoff bound, Bonferroni over the categories, at the run's level). If any category differs significantly, the column is treated as optional and no rule is proposed.
- **Formats** are learned, not listed: when one exact format containing digits (`999-999-9999`, `99999`, `AAA-9999`) covers all but ε of a text column with many distinct values, values that break it are flagged.
- **Placeholders** (`N/A`, `null`, `none`, `-`, `unknown`, `9999`, `-999`, `1900-01-01`, `1970-01-01`, ...) are flagged only where they actually occur and are rare; numeric ones only when far outside the column's range (10× its 99th percentile) or negative in a mostly non-negative column.
- **Whole numbers** are judged on nonzero values (a refund column that is 0 on most orders is not "whole").
- **Natural keys** (email, username, phone, sku, code, ...) are checked for duplicates; **duplicate records** (same content under a different key) only for tables with a single surrogate key and a nearly unique column such as a timestamp, since with a composite key like `game_id + player_id` the same stat line in two games is legitimate.
- **Allowed values** only for text columns with at most 20 values, each appearing 20+ times on average. The cut is at the largest frequency drop, with the 4× and significance tests above, so a skewed but legitimate value is never called a typo. Case and whitespace variants of a kept value are typos.
- **Primary keys:** `<table>_id` / `id` / a unique `*_id` column, otherwise a **composite key** of two columns that are unique together.
- **Foreign keys** by value containment. Integer ID ranges overlap, so a name match is preferred, otherwise the *smallest* containing table, and only type-compatible columns are compared.
- **Outliers** are warnings, not errors (robust log-scale z-score, see above). The low side is checked only for continuous values recorded in fractions (prices): for counts near zero (NBA minutes) the low tail isn't log-normal and a low-side test raised thousands of false warnings. Columns where most values are identical (MAD = 0) get no outlier rule, since their spread can't be estimated.

## Project layout

```
sentinel/
  source.py      open .duckdb / CSV / Parquet as DuckDB
  profile.py     SQL column profiling, primary-key inference
  heuristics.py  rule proposals from profiles
  discovery.py   cross-column / cross-table constraint discovery
  links.py       exhaustive cross-table search (every column pair across every link and chain)
  stats.py       the shared statistics: tolerance test, chance test, rounding units, outlier cutoff
  calibrate.py   chooses the error tolerance by validation on generated data (`sentinel calibrate`)
  pipeline.py    heuristics + discovery under per-run family-wise error control
  guard.py       read-only SQL guard (sqlglot)
  rules.py       Rule model, tester, runner, quality score, YAML I/O
  agent.py       ADK rule_author → rule_reviewer pipeline and its tools
  evaluate.py    recall / false positives against planted ground truth
  report.py      Markdown report (+ Gemini executive summary)
  demo_data.py   campus marketplace generator with 17 planted issue types
  cli.py         `sentinel` command
agents/sentinel_agent/   `adk web` entry point
examples/                hand-written reference business rules
tests/                   43 tests (no network or API key needed)
```

## Testing

```bash
pytest -q
```

The tests cover the statistics (real rules pass, coincidences and small-sample flukes fail, the Chernoff bound is a valid upper bound on exact binomial tails, recorded-unit detection), dirty-data robustness (1.2% broken rows per issue type), composite keys with duplicate tracing, skewed-but-valid allowed values, the SQL guard, constraint discovery (rediscovering basketball identities and finding nothing in independent random columns), primary- and foreign-key inference, full profile-level recall with zero false positives, full recall with the reference rules, the rule tester (rejecting unsafe SQL, rules missing the primary key, and rules flagging significantly more than ε), the alpha-spending levels, the agent tools (save, test, drop, no shadowing of heuristic rules, hidden tables blocked), the agent pipeline structure, and CSV loading.

## Next steps

- A BigQuery connector, and running the agents on Vertex AI Agent Engine.
- Track rule results over time and alert when a new data load breaks a rule.
- Let the agent propose fixes (SQL `UPDATE` previews) for a human to approve.
