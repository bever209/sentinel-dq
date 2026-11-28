"""Markdown data-quality report (optionally summarized by Gemini)."""

from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from sentinel import config
from sentinel.rules import RuleResult, quality_score


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.1%}" if isinstance(v, float) and 0 <= v <= 1 else str(v) for v in row) + " |")
    return "\n".join(lines)


def build(con: duckdb.DuckDBPyConnection, results: list[RuleResult], pks: dict[str, str | None],
          summarize: bool = True) -> str:
    scores = quality_score(con, results, pks)
    failing = [r for r in results if not r.passed]
    parts = [f"# Sentinel data-quality report\n\n_Generated {dt.datetime.now():%Y-%m-%d %H:%M}_\n",
             "## Quality score by table\n", _md_table(scores), ""]
    parts.append(f"## Rules: {len(results)} checked, {len(failing)} failing\n")
    summary = pd.DataFrame([{
        "status": "pass" if r.passed else ("ERROR" if r.error else r.rule.severity),
        "rule": r.rule.name, "source": r.rule.source, "violations": len(r.violations),
        "description": r.rule.description} for r in sorted(results, key=lambda r: (r.passed, r.rule.table))])
    parts += [_md_table(summary), ""]
    for r in failing[:25]:
        parts.append(f"### {r.rule.name}\n\n{r.rule.description}. Source: {r.rule.source}.\n")
        if r.error:
            parts.append(f"Rule error: `{r.error}`\n")
        else:
            parts.append(f"```sql\n{r.rule.sql}\n```\n")
            parts.append(_md_table(r.violations.head(5).astype(str)) + "\n")
    text = "\n".join(parts)
    if summarize and config.has_gemini_key() and failing:
        from google import genai

        prompt = ("Summarize this data-quality report for a data team lead in 5 bullet points: the most serious "
                  "problems, likely root causes, and what to fix first. Use only facts in the report.\n\n" + text[:15000])
        resp = genai.Client().models.generate_content(model=config.gemini_model(), contents=prompt)
        text = text.replace("## Quality score by table", f"## Executive summary (Gemini)\n\n{resp.text}\n\n## Quality score by table", 1)
    return text
