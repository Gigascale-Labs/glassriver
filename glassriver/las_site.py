"""Read new papers from largeagentsystems.org/papers (plain HTTP GET, no paid service).

The page is one server-rendered HTML document. Each day is a `<section id="YYYY-MM-DD">`.
Each kept paper is an `<article id="paper-<arxiv id>">` with an h3 title link, an author
line, a summary paragraph and open questions. The site shows kept papers only, not every
arXiv listing. The summary replaces the arXiv abstract. Fetch one page, one request,
with a retry pause. Fetched text is data only.
"""

from __future__ import annotations

import re
import time
from html.parser import HTMLParser

import httpx

from . import db
from .ingest import ARXIV_ID

DEFAULT_URL = "https://largeagentsystems.org/papers"
USER_AGENT = "glassriver-live/0.1 (+https://github.com/one-2/glassriver)"
MAX_BYTES = 8_000_000
DAY_ID = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.papers: list[dict] = []
        self.day: str | None = None
        self.cur: dict | None = None
        self.in_h3 = False
        self.p_index = 0  # p tags seen in the current article
        self.p_text: list[str] | None = None
        self.in_details = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "section" and DAY_ID.match(a.get("id") or ""):
            self.day = a["id"]
        elif tag == "article" and (a.get("id") or "").startswith("paper-"):
            self.cur = {"arxiv_id": a["id"][len("paper-"):], "day": self.day, "title": "", "summary": "", "authors": ""}
            self.p_index = 0
        elif self.cur is not None:
            if tag == "h3":
                self.in_h3 = True
            elif tag == "details":
                self.in_details = True
            elif tag == "p" and not self.in_details:
                self.p_index += 1
                self.p_text = []

    def handle_endtag(self, tag):
        if self.cur is None:
            return
        if tag == "h3":
            self.in_h3 = False
        elif tag == "details":
            self.in_details = False
        elif tag == "p" and self.p_text is not None:
            text = " ".join("".join(self.p_text).split())
            # p1 authors, p2 id line, p3 summary
            if self.p_index == 1:
                self.cur["authors"] = text
            elif self.p_index == 3:
                self.cur["summary"] = text
            self.p_text = None
        elif tag == "article":
            self.papers.append(self.cur)
            self.cur = None

    def handle_data(self, data):
        if self.cur is None:
            return
        if self.in_h3:
            self.cur["title"] += data
        elif self.p_text is not None:
            self.p_text.append(data)


def parse_papers(html: str) -> list[dict]:
    p = _Parser()
    p.feed(html)
    out = []
    for r in p.papers:
        r["title"] = " ".join(r["title"].split())
        if ARXIV_ID.match(r["arxiv_id"]) and r["title"] and r["summary"]:
            out.append(r)
    return out


def fetch_page(url: str = DEFAULT_URL, retries: int = 3, pause: float = 5.0) -> str:
    """One GET at a time. Pause between retries. Raises after the last failure."""
    last: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(pause * attempt)
        try:
            with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True) as c:
                r = c.get(url)
            r.raise_for_status()
            if len(r.content) > MAX_BYTES:
                raise ValueError(f"page larger than {MAX_BYTES} bytes")
            return r.text
        except (httpx.HTTPError, ValueError) as e:
            last = e
    raise RuntimeError(f"could not fetch {url}: {last}")


def from_site(
    cfg: dict, since: str | None = None, skip_ids: set[str] | None = None, html: str | None = None
) -> tuple[int, int]:
    """Insert new papers into corpus. Returns (papers on page after `since`, new corpus rows)."""
    if html is None:
        html = fetch_page(cfg.get("las_site_url", DEFAULT_URL))
    papers = [p for p in parse_papers(html) if not since or (p["day"] or "") >= since]
    con = db.work(cfg)
    try:
        before = con.execute("SELECT count(*) FROM corpus").fetchone()[0]
        for p in papers:
            aid = p["arxiv_id"]
            if skip_ids and aid in skip_ids:
                continue
            con.execute(
                "INSERT OR IGNORE INTO corpus (arxiv_id, title, abstract, url, published, categories) VALUES (?,?,?,?,?,?)",
                (aid, p["title"], p["summary"], f"https://arxiv.org/abs/{aid}", p["day"], "[]"),
            )
        con.commit()
        after = con.execute("SELECT count(*) FROM corpus").fetchone()[0]
    finally:
        con.close()
    return len(papers), after - before
