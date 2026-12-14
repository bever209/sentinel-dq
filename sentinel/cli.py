"""`sentinel` command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from sentinel import demo_data, discovery, heuristics, pipeline, profile, rules as R, source

app = typer.Typer(help="Sentinel: an agentic data-quality auditor.", no_args_is_help=True)
console = Console()
DEMO_DB = "data/marketplace.duckdb"
DEMO_NOW = "TIMESTAMP '2026-05-01'"  # the demo dataset's "today"


def _table(df, title: str) -> None:
    t = Table(title=title)
    for c in df.columns:
        t.add_column(str(c))
    for row in df.itertuples(index=False):
        t.add_row(*[f"{v:.1%}" if isinstance(v, float) and 0 <= v <= 1 else str(v) for v in row])
    console.print(t)


def _now(db: List[str], as_of: Optional[str]) -> str:
    if as_of:
        return f"TIMESTAMP '{as_of}'"
    return DEMO_NOW if db == [DEMO_DB] else "current_timestamp"


@app.command()
def demo(out: str = DEMO_DB, seed: int = 11):
    """Create the demo campus-marketplace database with planted data issues."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    truth = demo_data.write(out, seed=seed)
    console.print(f"[green]Wrote {out}[/green]: users, listings, orders with {len(truth)} planted issues "
                  f"across {truth.issue.nunique()} issue types (ground truth in table _truth).")


@app.command("profile")
def profile_cmd(db: List[str] = typer.Argument(..., help=".duckdb file, or CSV/Parquet files")):
    """Profile every table and column."""
    con = source.open_source(db)
    for t, p in profile.profile_all(con).items():
        rows = [{"column": c.name, "type": c.dtype, "null_rate": c.null_rate, "distinct": c.distinct,
                 "min": c.min, "max": c.max} for c in p.columns]
        import pandas as pd
        _table(pd.DataFrame(rows), f"{t}: {p.rows:,} rows, primary key = {p.primary_key}")


@app.command()
def propose(
    db: List[str] = typer.Argument(..., help=".duckdb file, or CSV/Parquet files"),
    out: Path = typer.Option(Path("rules.yaml"), help="Where to write the rules."),
    agent: bool = typer.Option(False, help="Also run the Gemini rule-author + reviewer agents."),
    as_of: Optional[str] = typer.Option(None, help="Treat this timestamp as 'now' for future-date checks."),
):
    """Propose rules: profile heuristics, plus agent-written business rules with --agent."""
    con = source.open_source(db)
    profs = profile.profile_all(con)
    rules, found, m = pipeline.find_rules(con, profs, now_sql=_now(db, as_of))
    console.print(f"Heuristics proposed [bold]{len(rules)}[/bold] rules; constraint discovery found [bold]{len(found)}[/bold] more "
                  f"({m['chance']} pattern tests and {m['tol']} tolerance tests, each at 0.05 / count).")
    rules += found
    if agent:
        from sentinel import agent as ag
        with console.status("Gemini agents are exploring the data and writing rules..."):
            new, summary = ag.author_rules(ag.Workspace(con, profs, rules))  # agents see every rule found so far
        console.print(Markdown(summary))
        console.print(f"Agents kept [bold]{len(new)}[/bold] tested rules.")
        rules += new
    R.save(rules, out)
    console.print(f"[green]Saved {len(rules)} rules to {out}[/green]")


@app.command()
def check(
    db: List[str] = typer.Argument(..., help=".duckdb file, or CSV/Parquet files"),
    rules_file: Path = typer.Option(Path("rules.yaml"), "--rules"),
    report: Path = typer.Option(Path("reports/report.md"), help="Markdown report path."),
):
    """Run a rule file against the data and write a report."""
    from sentinel import report as rep

    con = source.open_source(db)
    profs = profile.profile_all(con)
    pks = {t: p.primary_key for t, p in profs.items()}
    results = R.run(con, R.load(rules_file))
    _table(R.quality_score(con, results, pks), "Quality score")
    failing = [r for r in results if not r.passed]
    import pandas as pd
    if failing:
        _table(pd.DataFrame([{"rule": r.rule.name, "severity": r.rule.severity, "source": r.rule.source,
                              "violations": len(r.violations), "error": r.error or ""} for r in failing]), "Failing rules")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(rep.build(con, results, pks))
    console.print(f"[green]Report written to {report}[/green]")


@app.command()
def calibrate(seeds: int = typer.Option(2, help="Generated datasets per dirt level.")):
    """Choose the error tolerance (epsilon) by validation on generated data (prints only)."""
    from sentinel import calibrate as cal, stats

    s = tuple(range(1, seeds + 1))
    with console.status("Sweeping epsilon over generated datasets..."):
        df = cal.sweep(seeds=s)
    _table(df, "Mean single- and cross-column recall, total false-positive rows")
    with console.status("Finding the exact feasible band by bisection..."):
        low, high, best = cal.band(seeds=s)
    console.print(f"Feasible band (best recall {best:.1%}, zero false positives): [{low:.1%}, {high:.1%})")
    eps = stats.ERROR_TOLERANCE
    inside = "inside" if low <= eps < high else "OUTSIDE"
    console.print(f"Configured epsilon: [bold]{eps:.1%}[/bold] ({inside} the band); "
                  f"max-margin alternative sqrt(low x high) = {cal.max_margin(low, high):.1%}")


@app.command()
def evaluate(
    agent: bool = typer.Option(False, help="Include the Gemini agents (needs GOOGLE_API_KEY)."),
    db: str = DEMO_DB,
):
    """Score rule sets against the demo's planted issues: recall by issue type and false positives."""
    import pandas as pd

    from sentinel import evaluate as ev

    if not Path(db).exists():
        demo(out=db)
    con = source.open_source(db)
    profs = profile.profile_all(con)
    heur, disc, _ = pipeline.find_rules(con, profs, now_sql=DEMO_NOW)
    sets = {"heuristics only": heur,
            "heuristics + constraint discovery": heur + disc,
            "heuristics + hand-written reference": heur + R.load("examples/marketplace_business_rules.yaml")}
    if agent:
        from sentinel import agent as ag
        with console.status("Running Gemini agents..."):
            new, _ = ag.author_rules(ag.Workspace(con, profs, heur + disc))
        sets["heuristics + discovery + Gemini agents"] = heur + disc + new
        R.save(new, "reports/agent_rules.yaml")
    summary, detail = [], None
    for name, rs in sets.items():
        s = ev.score(con, rs, profs)
        summary.append({"rule set": name, "rules": s["rules"], "recall": s["recall"],
                        "profile": s["recall_profile"], "cross-column": s["recall_business"],
                        "conditional": s["recall_semantic"],
                        "false-positive rows": s["false_positive_rows"]})
        col = s["by_issue"][["issue", "kind", "planted", "caught"]].rename(columns={"caught": name})
        detail = col if detail is None else detail.merge(col[["issue", name]], on="issue")
    _table(pd.DataFrame(summary), "Rule-set evaluation on planted issues")
    _table(detail, "Caught by issue type")


if __name__ == "__main__":
    app()
