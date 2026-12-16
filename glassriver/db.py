"""Open the published and working databases, schemas applied."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _open(path: Path, schema: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=120)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript((HERE / schema).read_text())
    return con


# Columns added after the first release. A database made earlier gets them on open.
ADDED_COLUMNS = {"results": {"interp_raw": "TEXT", "layer": "TEXT"}}


def published(cfg: dict) -> sqlite3.Connection:
    con = _open(cfg["db"], "schema.sql")
    for table, cols in ADDED_COLUMNS.items():
        have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    return con


def work(cfg: dict) -> sqlite3.Connection:
    con = _open(cfg["work_db"], "work.sql")
    con.execute("PRAGMA journal_mode = WAL")
    return con


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
