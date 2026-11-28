"""Entry point for `adk web agents`: audits SENTINEL_DB (default: the demo marketplace)."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sentinel import agent as ag, demo_data, heuristics, profile, source  # noqa: E402

db = os.environ.get("SENTINEL_DB", str(ROOT / "data" / "marketplace.duckdb"))
if not Path(db).exists():
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    demo_data.write(db)
_con = source.open_source(db)
_profiles = profile.profile_all(_con)
ag.bind(ag.Workspace(_con, _profiles, heuristics.propose(_con, _profiles)))

root_agent = ag.build()
