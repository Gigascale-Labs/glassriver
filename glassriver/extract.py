"""Extract: one LLM call per located chunk, rows in, verdict 'pending'."""

from __future__ import annotations

import asyncio

from . import config, db
from .llm import Client, fill, gather_bounded, prompt

PROMPT_VERSION = "extract-v2"

_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}
ROW = {
    "type": "object",
    "properties": {
        "model": _STR,
        "eval": _STR,
        "attack": _NSTR,
        "guardrail": _NSTR,
        "metric": _STR,
        "value": {"type": "number"},
        "value_text": _STR,
        "unit": _NSTR,  # "%", "fraction", "score" or "count"; normalised in code (Anthropic rejects null in an enum)
        "higher_is_better": {"type": ["boolean", "null"]},
        "n_samples": {"type": ["integer", "null"]},
        "uncertainty": _NSTR,
        "judge": _NSTR,
        "setting": _NSTR,
        "self_reported": {"type": "boolean"},
        "source_quote": _STR,
    },
    "required": [
        "model", "eval", "attack", "guardrail", "metric", "value", "value_text", "unit",
        "higher_is_better", "n_samples", "uncertainty", "judge", "setting",
        "self_reported", "source_quote",
    ],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": ROW, "maxItems": 200}},
    "required": ["rows"],
    "additionalProperties": False,
}


def user_message(paper: dict, chunk: dict) -> str:
    return (
        f"<paper_title>{paper['title']}</paper_title>\n"
        f"<paper_abstract>{paper['abstract']}</paper_abstract>\n"
        f"<excerpt kind=\"{chunk['kind']}\" ref=\"{chunk['ref']}\">\n{chunk['text']}\n</excerpt>"
    )


def _clean(s):
    if s is None:
        return None
    s = " ".join(str(s).split())
    return s or None


def run(cfg: dict, limit: int | None = None) -> dict[str, int]:
    work, pub = db.work(cfg), db.published(cfg)
    papers = work.execute(
        "SELECT * FROM corpus WHERE chunked_at IS NOT NULL AND extracted_at IS NULL ORDER BY arxiv_id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    ids = [p["arxiv_id"] for p in papers]
    by_id = {p["arxiv_id"]: dict(p) for p in papers}
    chunks = [
        dict(c)
        for aid in ids
        for c in work.execute("SELECT * FROM chunks WHERE arxiv_id = ?", (aid,)).fetchall()
    ]
    ep = config.endpoint(cfg, "extract")  # stage_endpoint.extract in config.yaml
    client = Client(ep)
    system = fill("extract.md", scope=prompt("scope.md"))
    extractor = f"{ep['model']} {PROMPT_VERSION}"

    async def one(c):
        out = await client.json(system, user_message(by_id[c["arxiv_id"]], c), SCHEMA, "rows", max_tokens=12000)
        return out["rows"]

    async def go():
        try:
            return await gather_bounded(chunks, one, cfg["concurrency"])
        finally:
            await client.aclose()

    counts = {"papers": len(ids), "chunks": len(chunks), "rows": 0, "errors": 0}
    failed: set[str] = set()
    stamp = db.now()
    for c, rows in asyncio.run(go()):
        aid = c["arxiv_id"]
        if isinstance(rows, BaseException):
            counts["errors"] += 1
            failed.add(aid)
            continue
        if rows:
            p = by_id[aid]
            pub.execute(
                "INSERT OR IGNORE INTO papers (arxiv_id, title, url, published) VALUES (?,?,?,?)",
                (aid, p["title"], p["url"], p["published"]),
            )
        for r in rows:
            cur = pub.execute(
                """INSERT OR IGNORE INTO results
                (arxiv_id, model_raw, eval_raw, attack_raw, guardrail_raw, metric, value,
                 value_text, unit, higher_is_better, n_samples, uncertainty, judge, setting,
                 self_reported, source_kind, source_ref, source_quote, extractor, extracted_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    aid, _clean(r["model"]) or "", _clean(r["eval"]) or "",
                    _clean(r["attack"]), _clean(r["guardrail"]), _clean(r["metric"]) or "",
                    float(r["value"]), _clean(r["value_text"]) or "",
                    r["unit"] if r["unit"] in ("%", "fraction", "score", "count") else None,
                    None if r["higher_is_better"] is None else int(r["higher_is_better"]),
                    r["n_samples"], _clean(r["uncertainty"]), _clean(r["judge"]),
                    _clean(r["setting"]), int(bool(r["self_reported"])),
                    c["kind"], c["ref"], (_clean(r["source_quote"]) or "")[:300], extractor, stamp,
                ),
            )
            counts["rows"] += cur.rowcount
    for aid in ids:
        # A paper with a failed chunk stays unextracted, so the next run retries it.
        if aid not in failed:
            work.execute("UPDATE corpus SET extracted_at = ? WHERE arxiv_id = ?", (stamp, aid))
    pub.commit()
    work.commit()
    return counts
