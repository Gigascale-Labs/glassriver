"""Evaluation-science checks on the numbers already in `results`. Reads only; no model calls.

- Wilson 95% interval for a rate that has a stated sample size.
- Count consistency (the GRIM test): can any k/n round to the printed number? If not, `n_samples` is
  not the denominator, or the number is a mean over runs or groups. The test can only reject when the
  print step is finer than 1/n.
- Best against second-best model in one paper table: is the difference larger than sampling noise?

Only 'pass' rows count. Nothing is written to the database.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from . import db

Z = 1.96  # two-sided 95%
SCALE = {"%": 100.0, "fraction": 1.0}

# A binomial interval needs a count over `n_samples`. F1, precision, recall and AUC do not have
# `n_samples` as their denominator, or are not proportions. Differences, means and bounds are not counts.
_RATE = re.compile(r"\b(accuracy|rate)\b", re.I)
_NOT_COUNT = re.compile(
    r"\b(difference|gap|gain|reduction|change|increase|decrease|drop|delta|improvement|lift|macro|micro|"
    r"weighted|balanced|mean|average|median|bound|relative|f1|precision|recall|auc|auroc|auprc)\b", re.I)

# Rows may compare only when all of these agree.
GROUP_KEY = ("arxiv_id", "source_ref", "table_id", "eval_raw", "metric", "unit", "attack_raw",
             "guardrail_raw", "interp_raw", "layer", "setting", "judge", "higher_is_better")


def is_proportion(metric: str, unit: str | None, value: float) -> bool:
    return (unit in SCALE and 0 <= value <= SCALE[unit]
            and bool(_RATE.search(metric)) and not _NOT_COUNT.search(metric))


def wilson(p: float, n: int, z: float = Z) -> tuple[float, float]:
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def count_check(value_text: str, unit: str, value: float, n: int) -> str:
    """'consistent', 'inconsistent', or 'uninformative' (every number at this precision is some k/n)."""
    m = re.search(r"\d+(?:,\d{3})*(?:\.(\d+))?", value_text)
    if not m or not math.isclose(float(m.group(0).replace(",", "")), value, abs_tol=1e-9):
        return "uninformative"  # the printed precision is not known
    step = 10.0 ** -len(m.group(1) or "") / SCALE[unit]
    if step * n >= 1:
        return "uninformative"
    p = value / SCALE[unit]
    lo, hi = (p - step / 2) * n, (p + step / 2) * n  # inclusive: papers round half either way
    return "consistent" if math.ceil(lo - 1e-9) <= math.floor(hi + 1e-9) else "inconsistent"


def newcombe(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """95% interval for p1 - p2 (Newcombe 1998, method 10). Treats the two samples as independent."""
    (l1, u1), (l2, u2) = wilson(p1, n1), wilson(p2, n2)
    d = p1 - p2
    return d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def intervals(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        n = r["n_samples"]
        if not n or n <= 0 or not is_proportion(r["metric"], r["unit"], r["value"]):
            continue
        scale = SCALE[r["unit"]]
        lo, hi = wilson(r["value"] / scale, n)
        out.append(r | {"ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                        "count_check": count_check(r["value_text"], r["unit"], r["value"], n)})
    return out


def top_deltas(ci_rows: list[dict]) -> list[dict]:
    """Best against second-best model per comparable group. Positive `delta` favours `best`."""
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for r in ci_rows:
        if r["higher_is_better"] is None or r["count_check"] == "inconsistent":
            continue
        groups.setdefault(tuple(r[k] for k in GROUP_KEY), {}).setdefault(r["model_raw"], []).append(r)
    out = []
    for key, models in groups.items():
        # A model with two different numbers means a column is missing from the key: do not guess.
        if len(models) < 2 or any(len({x["value"] for x in v}) > 1 for v in models.values()):
            continue
        g = dict(zip(GROUP_KEY, key))
        sign = 1 if g["higher_is_better"] else -1
        best, second = sorted((v[0] for v in models.values()),
                              key=lambda x: (-sign * x["value"], x["model_raw"]))[:2]
        scale = SCALE[g["unit"]]
        lo, hi = newcombe(best["value"] / scale, best["n_samples"], second["value"] / scale, second["n_samples"])
        lo, hi = (lo, hi) if sign == 1 else (-hi, -lo)
        out.append(g | {"models": len(models), "best": best["model_raw"], "second": second["model_raw"],
                        "delta": round(sign * (best["value"] - second["value"]), 4),
                        "delta_ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                        "separated": lo > 0})
    return out


def report(con: sqlite3.Connection) -> dict:
    rows = [dict(r) for r in con.execute("SELECT * FROM results WHERE verdict = 'pass' ORDER BY id")]
    ci = intervals(rows)
    deltas = top_deltas(ci)
    keep = ("id", "arxiv_id", "model_raw", "eval_raw", "metric", "unit", "value", "value_text",
            "n_samples", "ci95", "count_check")
    half = sorted((r["ci95"][1] - r["ci95"][0]) / 2 / SCALE[r["unit"]] * 100 for r in ci)
    return {
        "summary": {
            "pass_rows": len(rows),
            "with_n_samples": sum(r["n_samples"] is not None for r in rows),
            "with_uncertainty": sum(r["uncertainty"] is not None for r in rows),
            "with_interval": len(ci),
            "interval_papers": len({r["arxiv_id"] for r in ci}),
            "half_width_points": {"min": round(half[0], 2), "median": round(half[len(half) // 2], 2),
                                  "max": round(half[-1], 2)} if half else None,
            "count_check": dict(Counter(r["count_check"] for r in ci)),
            "comparisons": len(deltas),
            "comparison_papers": len({d["arxiv_id"] for d in deltas}),
            "comparisons_separated": sum(d["separated"] for d in deltas),
        },
        "intervals": [{k: r[k] for k in keep} for r in ci],
        "deltas": deltas,
    }


def run(cfg: dict, out: Path | None = None) -> dict:
    con = db.readonly(cfg)
    try:
        doc = report(con)
    finally:
        con.close()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc["summary"]
