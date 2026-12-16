"""Extract: one LLM call per located chunk, rows in, verdict 'pending'."""

from __future__ import annotations

import asyncio
import re

from . import config, db
from .llm import BudgetExceeded, fill, gather_bounded, prompt
from .opencode_llm import make_client

PROMPT_VERSION = "extract-v4"

_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}
ROW = {
    "type": "object",
    "properties": {
        "model": _STR,
        "eval": _STR,
        "attack": _NSTR,
        "guardrail": _NSTR,
        "interp": _NSTR,  # the interpretability artifact the row measures
        "layer": _NSTR,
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
    },
    "required": [
        "model", "eval", "attack", "guardrail", "interp", "layer", "metric", "value", "value_text", "unit",
        "higher_is_better", "n_samples", "uncertainty", "judge", "setting",
        "self_reported",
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


_QUOTE_MAX = 300


def derive_quote(text: str, value_text: str, model: str = "") -> str:
    """Return the line of the excerpt that holds the number, chosen in code.

    The model does not copy the quote. We find the line with value_text, prefer a line that
    also names the model, and cut a window around the match if the line is long.
    Return "" when value_text is not in the excerpt.
    """
    vt = (value_text or "").strip()
    if not vt:
        return ""
    lines = [" ".join(ln.split()) for ln in (text or "").splitlines()]
    num = re.search(r"\d+(?:\.\d+)?", vt)
    # Try the printed form first, then the bare number ("99.0±0.0" is "99.0$\\pm$0.0" in LaTeX).
    for needle in dict.fromkeys([vt, num.group(0) if num else vt]):
        pat = re.compile(r"(?<![\w.])" + re.escape(needle) + r"(?![\w]|\.\d)")
        hits = [ln for ln in lines if ln and pat.search(ln)]
        if hits:
            break
    else:
        return ""
    mtoks = [t for t in re.split(r"\W+", (model or "").lower()) if len(t) > 1]

    def score(ln: str) -> int:
        low = ln.lower()
        return sum(1 for t in mtoks if t in low)

    best = max(hits, key=score)  # max keeps the first line on a tie
    if len(best) <= _QUOTE_MAX:
        return best
    m = pat.search(best)
    start = max(0, min(m.start() - _QUOTE_MAX // 2, len(best) - _QUOTE_MAX))
    return best[start : start + _QUOTE_MAX]


def run(cfg: dict, limit: int | None = None, endpoint: str | None = None) -> dict[str, int]:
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
    ep = config.endpoint(cfg, "extract", endpoint)  # `endpoint`, else stage_endpoint.extract in config.yaml
    client = make_client(cfg, ep)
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

    counts = {"papers": len(ids), "chunks": len(chunks), "rows": 0, "errors": 0, "budget_stopped": 0}
    failed: set[str] = set()
    stamp = db.now()
    for c, rows in asyncio.run(go()):
        aid = c["arxiv_id"]
        if isinstance(rows, BudgetExceeded):
            counts["budget_stopped"] += 1
            failed.add(aid)
            continue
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
                (arxiv_id, model_raw, eval_raw, attack_raw, guardrail_raw, interp_raw, layer, metric, value,
                 value_text, unit, higher_is_better, n_samples, uncertainty, judge, setting,
                 self_reported, source_kind, source_ref, source_quote, extractor, extracted_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    aid, _clean(r["model"]) or "", _clean(r["eval"]) or "",
                    _clean(r["attack"]), _clean(r["guardrail"]), _clean(r["interp"]), _clean(r["layer"]),
                    _clean(r["metric"]) or "",
                    float(r["value"]), _clean(r["value_text"]) or "",
                    r["unit"] if r["unit"] in ("%", "fraction", "score", "count") else None,
                    None if r["higher_is_better"] is None else int(r["higher_is_better"]),
                    r["n_samples"], _clean(r["uncertainty"]), _clean(r["judge"]),
                    _clean(r["setting"]), int(bool(r["self_reported"])),
                    c["kind"], c["ref"], derive_quote(c["text"], _clean(r["value_text"]) or "", r["model"]),
                    extractor, stamp,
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
