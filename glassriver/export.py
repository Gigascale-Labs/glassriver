"""Export: the results_export view to data/results.json, for the site."""

from __future__ import annotations

import json

from . import db

FIELDS_BOOL = ("higher_is_better", "self_reported")


def run(cfg: dict) -> dict[str, int]:
    pub = db.published(cfg)
    rows = []
    for r in pub.execute("SELECT * FROM results_export ORDER BY paper_published DESC, arxiv_id, id"):
        d = dict(r)
        for f in FIELDS_BOOL:
            d[f] = None if d[f] is None else bool(d[f])
        rows.append(d)
    verdicts = dict(pub.execute("SELECT verdict, count(*) FROM results GROUP BY verdict").fetchall())
    doc = {
        "generated_at": db.now(),
        "counts": {
            "rows": len(rows),
            "papers": len({r["arxiv_id"] for r in rows}),
            "models": len({r["model"] for r in rows}),
            "evals": len({r["eval"] for r in rows}),
            "uncertain": sum(r["verdict"] == "uncertain" for r in rows),
            "extracted": sum(verdicts.values()),
            "failed": verdicts.get("fail", 0),
            "pending": verdicts.get("pending", 0),
        },
        "rows": rows,
    }
    cfg["export"].parent.mkdir(parents=True, exist_ok=True)
    cfg["export"].write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc["counts"]
