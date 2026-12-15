"""Ingest: load arXiv listings into the corpus table.

Source: las-new-papers' raw daily listings, data/raw/YYYY-MM-DD.jsonl.gz,
from a local checkout. Every listing it fetched, not only the papers it kept.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from . import db

ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


def from_las_new_papers(cfg: dict, since: str | None = None) -> tuple[int, int]:
    """Returns (files read, new papers)."""
    raw = Path(cfg["las_new_papers"]) / "data" / "raw"
    files = sorted(raw.glob("*.jsonl.gz"))
    if since:
        files = [f for f in files if f.name[:10] >= since]
    con = db.work(cfg)
    before = con.execute("SELECT count(*) FROM corpus").fetchone()[0]
    for f in files:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                p = json.loads(line)
                aid = re.sub(r"v\d+$", "", str(p.get("arxiv_id", "")))
                if not ARXIV_ID.match(aid) or not p.get("abstract"):
                    continue
                con.execute(
                    "INSERT OR IGNORE INTO corpus "
                    "(arxiv_id, title, abstract, url, published, categories) VALUES (?,?,?,?,?,?)",
                    (
                        aid,
                        " ".join(str(p.get("title", "")).split()),
                        " ".join(str(p["abstract"]).split()),
                        f"https://arxiv.org/abs/{aid}",
                        str(p.get("published", ""))[:10] or None,
                        json.dumps(p.get("categories", [])),
                    ),
                )
        con.commit()
    after = con.execute("SELECT count(*) FROM corpus").fetchone()[0]
    return len(files), after - before
