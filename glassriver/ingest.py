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


def from_las_new_papers(
    cfg: dict, since: str | None = None, skip_ids: set[str] | None = None
) -> tuple[int, int]:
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
                if not ARXIV_ID.match(aid) or not p.get("abstract") or (skip_ids and aid in skip_ids):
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


ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ID_IN_TEXT = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})|arxiv[:\s]*(\d{4}\.\d{4,5})", re.I)


def glassbay_arxiv_ids(glassbay: Path) -> dict[str, list[str]]:
    """arXiv id -> GlassBay entry keys, from every arXiv link or id in the catalogue JSON."""
    out: dict[str, list[str]] = {}
    for p in sorted((Path(glassbay) / "catalogs").glob("[egi]*/*.json")):
        key = f"{p.parent.name}/{p.stem}"
        for m in ID_IN_TEXT.finditer(p.read_text()):
            out.setdefault(m[1] or m[2], [])
            if key not in out[m[1] or m[2]]:
                out[m[1] or m[2]].append(key)
    return out


def from_arxiv_ids(cfg: dict, ids: list[str], pass_gate: bool = False) -> dict[str, int]:
    """Add papers by arXiv id, with metadata from the arXiv API (100 ids a request, one request per
    `arxiv_delay_s`). Papers already in the corpus are not fetched again. `pass_gate` sets gate = 'yes' on
    every listed paper no gate has judged (reason: named as a source by a GlassBay entry), so it skips the gate LLM."""
    import time
    import xml.etree.ElementTree as ET

    import httpx

    con = db.work(cfg)
    have = {r[0] for r in con.execute("SELECT arxiv_id FROM corpus")}
    if pass_gate:  # also for papers already in the corpus that no gate has judged
        con.executemany("UPDATE corpus SET gate = 'yes', gate_reason = 'source paper of a GlassBay entry' WHERE arxiv_id = ? AND gate IS NULL",
                        [(i,) for i in ids])
    todo = [i for i in dict.fromkeys(ids) if ARXIV_ID.match(i) and i not in have]
    counts = {"requested": len(ids), "already": len(ids) - len(todo), "added": 0, "not_found": 0}
    with httpx.Client(timeout=60, headers={"User-Agent": "glassriver/0.1 (research pipeline)"}) as http:
        for n, i in enumerate(range(0, len(todo), 100)):
            batch = todo[i : i + 100]
            if n:
                time.sleep(cfg["arxiv_delay_s"])
            r = http.get(ARXIV_API, params={"id_list": ",".join(batch), "max_results": len(batch)})
            r.raise_for_status()
            found = set()
            for e in ET.fromstring(r.text).iter(ATOM + "entry"):
                aid = re.sub(r"v\d+$", "", (e.findtext(ATOM + "id") or "").rsplit("/", 1)[-1])
                title = " ".join((e.findtext(ATOM + "title") or "").split())
                abstract = " ".join((e.findtext(ATOM + "summary") or "").split())
                if aid not in batch or not abstract or title.lower() == "error":
                    continue
                found.add(aid)
                cats = [c.get("term") for c in e.iter(ATOM + "category")]
                con.execute(
                    "INSERT OR IGNORE INTO corpus (arxiv_id, title, abstract, url, published, categories, gate, gate_reason) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (aid, title, abstract, f"https://arxiv.org/abs/{aid}", (e.findtext(ATOM + "published") or "")[:10] or None,
                     json.dumps(cats), "yes" if pass_gate else None,
                     "source paper of a GlassBay entry" if pass_gate else None),
                )
            counts["added"] += len(found)
            counts["not_found"] += len(set(batch) - found)
    con.commit()
    return counts
