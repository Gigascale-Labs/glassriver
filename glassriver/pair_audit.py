"""Judge a fixed list of name pairs with a chosen endpoint and rubric.

Used to audit merges with a second model family (GR 18) and to compare judge B
prompts on held-out pairs (GR 17). It writes nothing to the database.

Pairs file: one JSON object per line:
  {"kind", "a", "b", "spell_a", "spell_b", "label"}
`a` and `b` are consolidate.key() values. `label` is optional: "same" or "different".
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from . import config
from .consolidate import _ask

MAX_CONCURRENCY = 8  # the local server is shared


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def judge(cfg: dict, items: list[dict], endpoint: str, rubric: str, runs: int = 1) -> list[list[bool | None]]:
    """For each item, one verdict per run: True (same), False (different) or None (call failed)."""
    ep = config.endpoint(cfg, "consolidate", endpoint)
    limit = min(cfg.get("concurrency", MAX_CONCURRENCY), MAX_CONCURRENCY)
    out: list[list[bool | None]] = [[] for _ in items]
    for _ in range(runs):
        by_kind: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            by_kind.setdefault(it["kind"], []).append(i)
        for kind, idx in by_kind.items():
            spelling = {}
            for i in idx:
                spelling[items[i]["a"]] = items[i]["spell_a"]
                spelling[items[i]["b"]] = items[i]["spell_b"]
            pairs = [(items[i]["a"], items[i]["b"]) for i in idx]
            res = dict(asyncio.run(_ask(ep, kind, pairs, spelling, limit, rubric)))
            for i in idx:
                r = res[(items[i]["a"], items[i]["b"])]
                out[i].append(None if isinstance(r, BaseException) else bool(r["same"]))
    return out


def summarise(items: list[dict], verdicts: list[list[bool | None]]) -> dict:
    """Counts of 'same' verdicts per run; with labels, false and true merges per run."""
    runs = len(verdicts[0]) if verdicts else 0
    s = {"n_pairs": len(items), "runs": runs,
         "same_per_run": [sum(v[r] is True for v in verdicts) for r in range(runs)],
         "failed_per_run": [sum(v[r] is None for v in verdicts) for r in range(runs)]}
    if any("label" in it for it in items):
        s["false_merges_per_run"] = [sum(v[r] is True and it.get("label") == "different" for it, v in zip(items, verdicts)) for r in range(runs)]
        s["true_merges_per_run"] = [sum(v[r] is True and it.get("label") == "same" for it, v in zip(items, verdicts)) for r in range(runs)]
        s["n_labelled_different"] = sum(it.get("label") == "different" for it in items)
        s["n_labelled_same"] = sum(it.get("label") == "same" for it in items)
    return s
